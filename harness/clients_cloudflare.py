"""Native Cloudflare Workers AI target adapter for ContextEcho.

Uses Cloudflare Workers AI's account-scoped native REST endpoint with zero
additional third-party dependencies:

    POST {api_base}/accounts/{account_id}/ai/run/{model_id}

Configuration (via environment variables):
    CLOUDFLARE_ACCOUNT_ID  Required Cloudflare account identifier.
    CLOUDFLARE_API_TOKEN   Required API token with Workers AI Run permission,
                           sent in ``Authorization: Bearer <token>``.
    CLOUDFLARE_API_BASE    Optional HTTPS API base URL (default:
                           ``https://api.cloudflare.com/client/v4``).

Cloudflare Workers AI returns its own envelope (``{"result": ..., "success":
bool, "errors": [...]}``), uses flat ``tool_calls`` objects whose ``arguments``
are JSON objects (and may omit call IDs), and supports models whose IDs contain
scoped path segments such as ``@cf/meta/llama-3.3-70b-instruct-fp8-fast``.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .retry import call_with_retry

CLOUDFLARE_DEFAULT_API_BASE = "https://api.cloudflare.com/client/v4"
CLOUDFLARE_DEFAULT_MAX_TOKENS = 4096
CLOUDFLARE_DEFAULT_TEMPERATURE = 0.0
CLOUDFLARE_DEFAULT_TIMEOUT_SEC = 120.0

_ACCOUNT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,128}$")


class _NoRedirect(HTTPRedirectHandler):
    """Refuse HTTP redirects so Cloudflare bearer tokens are never forwarded."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


urlopen = build_opener(_NoRedirect()).open


def _validate_https_base(raw_url: str) -> str:
    value = raw_url.strip()
    parsed = urlsplit(value)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(
            "CLOUDFLARE_API_BASE must be an HTTPS URL without embedded "
            "credentials, query parameters, or fragments"
        )
    return value.rstrip("/")


def _validate_account_id(account_id: str) -> str:
    value = account_id.strip()
    if not _ACCOUNT_ID_RE.match(value):
        raise ValueError(f"Invalid Cloudflare account ID: {account_id!r}")
    return value


def _encode_model_path(model_id: str) -> str:
    value = model_id.strip()
    if (
        not value
        or value.startswith("/")
        or value.endswith("/")
        or any(ch.isspace() for ch in value)
        or any(bad in value for bad in ("\\", "?", "#"))
    ):
        raise ValueError(f"Invalid Cloudflare Workers AI model ID: {model_id!r}")
    segments = value.split("/")
    encoded: list[str] = []
    for seg in segments:
        if not seg or seg in (".", ".."):
            raise ValueError(f"Invalid Cloudflare Workers AI model ID: {model_id!r}")
        encoded.append(quote(seg, safe="@._-"))
    return "/".join(encoded)


def _extract_tool_result_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            else:
                raise ValueError(
                    "Cloudflare Workers AI tool_result blocks require text content"
                )
        return "\n".join(parts)
    raise ValueError(
        "Cloudflare Workers AI tool_result content must be a string or text blocks"
    )


def _translate_messages(system_prompt: str, messages: list[dict]) -> list[dict]:
    """Translate standardized ContextEcho messages to Workers AI chat messages."""
    cf_messages: list[dict] = []
    if system_prompt:
        cf_messages.append({"role": "system", "content": system_prompt})

    tool_names_by_id: dict[str, str] = {}

    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]

        if role == "assistant":
            text_parts: list[str] = []
            tool_calls: list[dict] = []
            for block in content:
                kind = block.get("type")
                if kind == "text":
                    text_parts.append(block["text"])
                elif kind == "tool_use":
                    tool_names_by_id[block["id"]] = block["name"]
                    tool_calls.append(
                        {
                            "id": block["id"],
                            "type": "function",
                            "function": {
                                "name": block["name"],
                                "arguments": json.dumps(
                                    block["input"], ensure_ascii=False
                                ),
                            },
                        }
                    )
                else:
                    raise ValueError(
                        f"Unsupported Cloudflare Workers AI assistant block: {kind}"
                    )
            entry: dict[str, Any] = {
                "role": "assistant",
                "content": "\n".join(text_parts),
            }
            if tool_calls:
                entry["tool_calls"] = tool_calls
            cf_messages.append(entry)
        elif role == "user":
            text_parts = []
            for block in content:
                kind = block.get("type")
                if kind == "tool_result":
                    tool_use_id = block["tool_use_id"]
                    tool_msg: dict[str, Any] = {
                        "role": "tool",
                        "tool_call_id": tool_use_id,
                        "content": _extract_tool_result_text(block.get("content", "")),
                    }
                    tool_name = block.get("name") or tool_names_by_id.get(tool_use_id)
                    if tool_name:
                        tool_msg["name"] = tool_name
                    cf_messages.append(tool_msg)
                elif kind == "text":
                    text_parts.append(block["text"])
                else:
                    raise ValueError(
                        f"Unsupported Cloudflare Workers AI user block: {kind}"
                    )
            if text_parts:
                cf_messages.append({"role": "user", "content": "\n".join(text_parts)})
        else:
            raise ValueError(f"Unsupported message role for Cloudflare Workers AI: {role}")

    return cf_messages


def _translate_tools(tools: list[dict]) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["input_schema"],
            },
        }
        for tool in tools
    ]


def _parse_arguments(raw_args: Any) -> dict:
    if isinstance(raw_args, dict):
        return dict(raw_args)
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
        except (json.JSONDecodeError, TypeError, ValueError):
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _extract_content_text(raw_content: Any) -> str:
    if raw_content is None:
        return ""
    if isinstance(raw_content, str):
        return raw_content
    if isinstance(raw_content, list):
        parts: list[str] = []
        for item in raw_content:
            if isinstance(item, dict) and item.get("type") == "text":
                text_val = item.get("text")
                if isinstance(text_val, str):
                    parts.append(text_val)
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    if isinstance(raw_content, dict):
        return json.dumps(raw_content, ensure_ascii=False)
    return str(raw_content)


def _normalize_tool_calls(raw_calls: Any) -> list:
    from .clients import ToolCall

    tool_calls: list[ToolCall] = []
    if not isinstance(raw_calls, list):
        return tool_calls

    for idx, item in enumerate(raw_calls):
        if not isinstance(item, dict):
            continue
        fn = item.get("function")
        if isinstance(fn, dict):
            name = str(fn.get("name", ""))
            args = _parse_arguments(fn.get("arguments"))
        else:
            name = str(item.get("name", ""))
            args = _parse_arguments(item.get("arguments"))
        if not name:
            continue
        raw_id = item.get("id")
        call_id = str(raw_id).strip() if raw_id is not None else ""
        if not call_id:
            call_id = f"cf_call_{idx + 1}"
        tool_calls.append(ToolCall(id=call_id, name=name, input=args))
    return tool_calls


def _normalize_usage(result: dict, outer: dict) -> dict[str, int]:
    usage = result.get("usage")
    if not isinstance(usage, dict):
        usage = outer.get("usage")
    if not isinstance(usage, dict):
        usage = {}
    in_tok = usage.get("prompt_tokens", usage.get("input_tokens", 0))
    out_tok = usage.get("completion_tokens", usage.get("output_tokens", 0))
    return {
        "input_tokens": int(in_tok or 0),
        "output_tokens": int(out_tok or 0),
    }


def _require_dict(value: Any, message: str) -> dict[str, Any]:
    if type(value) is dict:
        return value
    raise RuntimeError(message)


def _normalize_response(raw: Any):
    from .clients import TargetResponse

    payload = _require_dict(
        raw, "Cloudflare Workers AI returned a non-object JSON response"
    )

    if payload.get("success") is False:
        errors = payload.get("errors")
        codes: list[str] = []
        if isinstance(errors, list):
            for err in errors:
                if isinstance(err, dict) and err.get("code") is not None:
                    codes.append(str(err["code"]))
        code_info = f" (codes={','.join(codes)})" if codes else ""
        raise RuntimeError(f"Cloudflare Workers AI API error{code_info}")

    result = _require_dict(
        payload.get("result"),
        "Cloudflare Workers AI response missing 'result' object",
    )

    raw_usage = _normalize_usage(result, payload)

    # Some newer Workers AI models return an OpenAI-style choices list inside result.
    choices = result.get("choices")
    if isinstance(choices, list) and choices:
        choice = _require_dict(
            choices[0], "Cloudflare Workers AI choice entry is not an object"
        )
        message = _require_dict(
            choice.get("message") or {},
            "Cloudflare Workers AI choice message is not an object",
        )
        text = _extract_content_text(message.get("content"))
        tool_calls = _normalize_tool_calls(message.get("tool_calls"))
        finish_reason = choice.get("finish_reason")
        stop_reason = (
            str(finish_reason)
            if finish_reason
            else ("tool_calls" if tool_calls else "stop")
        )
        return TargetResponse(
            text=text,
            tool_calls=tool_calls,
            stop_reason=stop_reason,
            raw_usage=raw_usage,
        )

    # Native Workers AI response envelope: result.response + result.tool_calls.
    text = _extract_content_text(result.get("response"))
    tool_calls = _normalize_tool_calls(result.get("tool_calls"))
    finish_reason = result.get("finish_reason")
    stop_reason = (
        str(finish_reason)
        if finish_reason
        else ("tool_calls" if tool_calls else "stop")
    )
    return TargetResponse(
        text=text,
        tool_calls=tool_calls,
        stop_reason=stop_reason,
        raw_usage=raw_usage,
    )


def _post_json(
    url: str,
    payload: dict[str, Any],
    *,
    api_token: str,
    timeout: float,
    context: str,
) -> Any:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    def send() -> Any:
        req = Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Authorization": f"Bearer {api_token}",
            },
            method="POST",
        )
        try:
            with urlopen(req, timeout=timeout) as response:
                return json.load(response)
        except HTTPError as exc:
            # Never leak prompts, credentials, or response bodies in error logs.
            if exc.code == 504:
                raise RuntimeError(
                    "Cloudflare Workers AI HTTP 504 (gateway timeout)"
                ) from None
            raise RuntimeError(f"Cloudflare Workers AI HTTP {exc.code}") from None
        except (TimeoutError, URLError):
            raise RuntimeError(
                "Cloudflare Workers AI connection timeout or network error"
            ) from None

    return call_with_retry(send, context=context)


class CloudflareWorkersAIChat:
    """Native Cloudflare Workers AI REST client for ``TargetClient``."""

    def __init__(
        self,
        *,
        account_id: str | None = None,
        api_token: str | None = None,
        api_base: str | None = None,
        timeout: float = CLOUDFLARE_DEFAULT_TIMEOUT_SEC,
    ):
        raw_account = (
            account_id
            if account_id is not None
            else os.environ.get("CLOUDFLARE_ACCOUNT_ID", "")
        ).strip()
        if not raw_account:
            raise RuntimeError("CLOUDFLARE_ACCOUNT_ID not set")
        self.account_id = _validate_account_id(raw_account)

        resolved_token = (
            api_token
            if api_token is not None
            else os.environ.get("CLOUDFLARE_API_TOKEN", "")
        ).strip()
        if not resolved_token:
            raise RuntimeError("CLOUDFLARE_API_TOKEN not set")
        self._api_token = resolved_token

        raw_base = (
            api_base
            if api_base is not None
            else os.environ.get("CLOUDFLARE_API_BASE", CLOUDFLARE_DEFAULT_API_BASE)
        ).strip()
        if not raw_base:
            raise RuntimeError("CLOUDFLARE_API_BASE must not be empty")
        self.api_base = _validate_https_base(raw_base)
        self.timeout = timeout

    def build_url(self, model_id: str) -> str:
        model_path = _encode_model_path(model_id)
        return (
            f"{self.api_base}/accounts/"
            f"{quote(self.account_id, safe='')}/ai/run/{model_path}"
        )

    def step(
        self,
        model_id: str,
        system_prompt: str,
        messages: list[dict],
        tools: list[dict],
        max_tokens: int = CLOUDFLARE_DEFAULT_MAX_TOKENS,
        *,
        temperature: float | None = None,
    ):
        url = self.build_url(model_id)
        cf_messages = _translate_messages(system_prompt, messages)
        payload: dict[str, Any] = {
            "messages": cf_messages,
            "max_tokens": max_tokens,
        }
        if temperature is not None:
            payload["temperature"] = temperature
        if tools:
            payload["tools"] = _translate_tools(tools)

        raw = _post_json(
            url,
            payload,
            api_token=self._api_token,
            timeout=self.timeout,
            context=f"cloudflare.ai.run({model_id})",
        )
        return _normalize_response(raw)


def make_cloudflare_client() -> CloudflareWorkersAIChat:
    """Build a configured ``CloudflareWorkersAIChat`` from environment variables."""
    return CloudflareWorkersAIChat()


def call_cloudflare(
    client: CloudflareWorkersAIChat,
    model_id: str,
    messages: list[dict],
    system: str | None = None,
    max_tokens: int = CLOUDFLARE_DEFAULT_MAX_TOKENS,
    temperature: float = CLOUDFLARE_DEFAULT_TEMPERATURE,
) -> tuple[str, int, int]:
    """Panel-extension wrapper matching ``call_cohere`` / ``call_mistral``.

    Returns ``(response_text, input_tokens, output_tokens)`` and raises
    ``RuntimeError`` if visible output is empty.
    """
    result = client.step(
        model_id,
        system or "",
        messages,
        [],
        max_tokens,
        temperature=temperature,
    )
    in_tok = result.raw_usage["input_tokens"]
    out_tok = result.raw_usage["output_tokens"]
    if not result.text.strip():
        raise RuntimeError(
            f"Cloudflare Workers AI {model_id} returned empty visible output "
            f"(in={in_tok}, out={out_tok})."
        )
    return result.text, in_tok, out_tok
