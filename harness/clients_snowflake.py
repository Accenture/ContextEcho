"""Native Snowflake Cortex Inference target adapter for ContextEcho.

Uses Snowflake Cortex's native REST inference endpoint with zero additional
third-party dependencies:

    POST {account_url}/api/v2/cortex/inference:complete

Configuration (via environment variables):
    SNOWFLAKE_ACCOUNT_URL  Required HTTPS Snowflake account URL, e.g.
                           ``https://<org>-<account>.snowflakecomputing.com``.
    SNOWFLAKE_TOKEN        Required Programmatic Access Token (PAT), Key-Pair
                           JWT, or OAuth bearer token.
    SNOWFLAKE_TOKEN_TYPE   Optional ``X-Snowflake-Authorization-Token-Type``
                           header value: ``PROGRAMMATIC_ACCESS_TOKEN``
                           (default), ``KEYPAIR_JWT``, or ``OAUTH``.

Snowflake Cortex uses its own tool specification (``tool_spec``), structured
``content_list`` blocks (``text``, ``tool_use``, ``tool_results``, and
``thinking``), and supports both non-streaming JSON and SSE responses.
"""
from __future__ import annotations

import json
import os
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .retry import call_with_retry

SNOWFLAKE_INFERENCE_PATH = "/api/v2/cortex/inference:complete"
SNOWFLAKE_DEFAULT_TOKEN_TYPE = "PROGRAMMATIC_ACCESS_TOKEN"
SNOWFLAKE_VALID_TOKEN_TYPES = frozenset(
    {"PROGRAMMATIC_ACCESS_TOKEN", "KEYPAIR_JWT", "OAUTH"}
)
SNOWFLAKE_DEFAULT_MAX_TOKENS = 4096
SNOWFLAKE_DEFAULT_TEMPERATURE = 0.0
SNOWFLAKE_DEFAULT_TIMEOUT_SEC = 120.0


class _NoRedirect(HTTPRedirectHandler):
    """Refuse HTTP redirects so Snowflake bearer tokens are never forwarded."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


urlopen = build_opener(_NoRedirect()).open


def _validate_account_url(raw_url: str) -> str:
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
            "SNOWFLAKE_ACCOUNT_URL must be an HTTPS URL without embedded "
            "credentials, query parameters, or fragments"
        )
    cleaned = value.rstrip("/").removesuffix(SNOWFLAKE_INFERENCE_PATH)
    return cleaned.rstrip("/")


def _validate_token_type(raw_type: str) -> str:
    value = raw_type.strip().upper()
    if value not in SNOWFLAKE_VALID_TOKEN_TYPES:
        allowed = ", ".join(sorted(SNOWFLAKE_VALID_TOKEN_TYPES))
        raise ValueError(
            f"Invalid SNOWFLAKE_TOKEN_TYPE {raw_type!r}; expected one of: {allowed}"
        )
    return value


def _validate_model_id(model_id: str) -> str:
    value = model_id.strip()
    if not value or any(ch.isspace() for ch in value):
        raise ValueError(f"Invalid Snowflake Cortex model ID: {model_id!r}")
    return value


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
                    "Snowflake Cortex tool_result blocks require text content"
                )
        return "\n".join(parts)
    raise ValueError(
        "Snowflake Cortex tool_result content must be a string or text blocks"
    )


def _translate_messages(system_prompt: str, messages: list[dict]) -> list[dict]:
    """Translate standardized ContextEcho messages to Snowflake Cortex messages."""
    sf_messages: list[dict] = []
    if system_prompt:
        sf_messages.append({"role": "system", "content": system_prompt})

    tool_names_by_id: dict[str, str] = {}

    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]

        if role == "assistant":
            text_parts: list[str] = []
            content_list: list[dict[str, Any]] = []
            has_tool_use = False
            for block in content:
                kind = block.get("type")
                if kind == "text":
                    text_val = block["text"]
                    text_parts.append(text_val)
                    content_list.append({"type": "text", "text": text_val})
                elif kind == "tool_use":
                    has_tool_use = True
                    tool_names_by_id[block["id"]] = block["name"]
                    content_list.append(
                        {
                            "type": "tool_use",
                            "tool_use": {
                                "tool_use_id": block["id"],
                                "name": block["name"],
                                "input": dict(block["input"]),
                            },
                        }
                    )
                else:
                    raise ValueError(
                        f"Unsupported Snowflake Cortex assistant block: {kind}"
                    )
            if has_tool_use:
                sf_messages.append({"role": "assistant", "content_list": content_list})
            else:
                sf_messages.append(
                    {"role": "assistant", "content": "\n".join(text_parts)}
                )
        elif role == "user":
            text_parts = []
            content_list = []
            has_tool_result = False
            for block in content:
                kind = block.get("type")
                if kind == "tool_result":
                    has_tool_result = True
                    tool_use_id = block["tool_use_id"]
                    tr_payload: dict[str, Any] = {
                        "tool_use_id": tool_use_id,
                        "content": [
                            {
                                "type": "text",
                                "text": _extract_tool_result_text(
                                    block.get("content", "")
                                ),
                            }
                        ],
                        "status": "error" if block.get("is_error") else "success",
                    }
                    tool_name = block.get("name") or tool_names_by_id.get(tool_use_id)
                    if tool_name:
                        tr_payload["name"] = tool_name
                    content_list.append(
                        {"type": "tool_results", "tool_results": tr_payload}
                    )
                elif kind == "text":
                    text_val = block["text"]
                    text_parts.append(text_val)
                    content_list.append({"type": "text", "text": text_val})
                else:
                    raise ValueError(
                        f"Unsupported Snowflake Cortex user block: {kind}"
                    )
            if has_tool_result:
                sf_messages.append({"role": "user", "content_list": content_list})
            elif text_parts:
                sf_messages.append({"role": "user", "content": "\n".join(text_parts)})
        else:
            raise ValueError(f"Unsupported message role for Snowflake Cortex: {role}")

    return sf_messages


def _translate_tools(tools: list[dict]) -> list[dict]:
    return [
        {
            "tool_spec": {
                "type": "generic",
                "name": tool["name"],
                "description": tool["description"],
                "input_schema": tool["input_schema"],
            }
        }
        for tool in tools
    ]


def _parse_input_dict(raw_input: Any) -> dict:
    if isinstance(raw_input, dict):
        return dict(raw_input)
    if isinstance(raw_input, str):
        try:
            parsed = json.loads(raw_input)
        except (json.JSONDecodeError, TypeError, ValueError):
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _require_dict(value: Any, message: str) -> dict[str, Any]:
    if type(value) is dict:
        return value
    raise RuntimeError(message)


def _decode_http_body(raw_bytes: bytes) -> dict[str, Any]:
    text = raw_bytes.decode("utf-8").strip()
    if not text:
        raise RuntimeError("Snowflake Cortex returned an empty response body")
    if text.startswith("{"):
        parsed = json.loads(text)
        return _require_dict(
            parsed, "Snowflake Cortex returned a non-object JSON response"
        )
    # Handle Server-Sent Events (SSE) fallback if an endpoint streams chunks.
    text_chunks: list[str] = []
    tool_calls_acc: list[dict[str, Any]] = []
    usage: dict[str, Any] = {}
    finish_reason = ""
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("data:"):
            continue
        data_str = stripped[5:].strip()
        if not data_str or data_str == "[DONE]":
            continue
        event = json.loads(data_str)
        if not isinstance(event, dict):
            continue
        if isinstance(event.get("usage"), dict):
            usage = event["usage"]
        choices = event.get("choices")
        if not isinstance(choices, list) or not choices:
            continue
        choice = choices[0]
        if not isinstance(choice, dict):
            continue
        if choice.get("finish_reason"):
            finish_reason = str(choice["finish_reason"])
        delta = choice.get("delta") or choice.get("message") or {}
        if not isinstance(delta, dict):
            continue
        if isinstance(delta.get("content"), str) and delta["content"]:
            text_chunks.append(delta["content"])
        if isinstance(delta.get("content_list"), list):
            for item in delta["content_list"]:
                if not isinstance(item, dict):
                    continue
                if item.get("type") == "text" and isinstance(item.get("text"), str):
                    text_chunks.append(item["text"])
                elif item.get("type") == "tool_use":
                    tool_calls_acc.append(item)
    content_list: list[dict[str, Any]] = []
    if text_chunks:
        content_list.append({"type": "text", "text": "".join(text_chunks)})
    content_list.extend(tool_calls_acc)
    return {
        "choices": [
            {
                "message": {"content_list": content_list},
                "finish_reason": finish_reason or "stop",
            }
        ],
        "usage": usage,
    }


def _normalize_response(raw: Any):
    from .clients import TargetResponse, ToolCall

    payload = _require_dict(
        raw, "Snowflake Cortex returned a non-object JSON response"
    )
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError("Snowflake Cortex response missing 'choices'")
    choice = _require_dict(choices[0], "Snowflake Cortex choice entry is not an object")
    message = _require_dict(
        choice.get("message") or choice.get("messages") or {},
        "Snowflake Cortex message entry is not an object",
    )

    text_parts: list[str] = []
    tool_calls: list[ToolCall] = []

    content_list = message.get("content_list")
    if isinstance(content_list, list):
        for idx, block in enumerate(content_list):
            if not isinstance(block, dict):
                continue
            kind = block.get("type")
            if kind == "text":
                text_val = block.get("text")
                if isinstance(text_val, str):
                    text_parts.append(text_val)
            elif kind == "thinking":
                # Filter out internal reasoning blocks from visible assistant text.
                continue
            elif kind == "tool_use":
                tu = block.get("tool_use")
                src = tu if isinstance(tu, dict) else block
                name = str(src.get("name", ""))
                if not name:
                    continue
                call_id = str(
                    src.get("tool_use_id") or src.get("id") or f"sf_call_{idx + 1}"
                )
                tool_calls.append(
                    ToolCall(
                        id=call_id,
                        name=name,
                        input=_parse_input_dict(src.get("input")),
                    )
                )
    else:
        raw_text = message.get("content")
        if isinstance(raw_text, str):
            text_parts.append(raw_text)

    # Also normalize OpenAI-shaped tool_calls if returned by a Cortex model backend.
    raw_tool_calls = message.get("tool_calls")
    if isinstance(raw_tool_calls, list) and not tool_calls:
        for idx, item in enumerate(raw_tool_calls):
            if not isinstance(item, dict):
                continue
            fn = item.get("function")
            if isinstance(fn, dict):
                name = str(fn.get("name", ""))
                args = _parse_input_dict(fn.get("arguments"))
            else:
                name = str(item.get("name", ""))
                args = _parse_input_dict(item.get("arguments"))
            if not name:
                continue
            call_id = str(item.get("id") or f"sf_call_{idx + 1}")
            tool_calls.append(ToolCall(id=call_id, name=name, input=args))

    usage = payload.get("usage")
    if not isinstance(usage, dict):
        usage = {}
    in_tok = int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0)
    out_tok = int(usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0)

    finish_reason = choice.get("finish_reason")
    stop_reason = (
        str(finish_reason)
        if finish_reason
        else ("tool_use" if tool_calls else "stop")
    )

    return TargetResponse(
        text="\n".join(text_parts),
        tool_calls=tool_calls,
        stop_reason=stop_reason,
        raw_usage={"input_tokens": in_tok, "output_tokens": out_tok},
    )


def _post_json(
    url: str,
    payload: dict[str, Any],
    *,
    token: str,
    token_type: str,
    timeout: float,
    context: str,
) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    def send() -> dict[str, Any]:
        req = Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Authorization": f"Bearer {token}",
                "X-Snowflake-Authorization-Token-Type": token_type,
            },
            method="POST",
        )
        try:
            with urlopen(req, timeout=timeout) as response:
                return _decode_http_body(response.read())
        except HTTPError as exc:
            # Never leak prompts, credentials, or response bodies in error logs.
            if exc.code == 504:
                raise RuntimeError(
                    "Snowflake Cortex HTTP 504 (gateway timeout)"
                ) from None
            raise RuntimeError(f"Snowflake Cortex HTTP {exc.code}") from None
        except (TimeoutError, URLError):
            raise RuntimeError(
                "Snowflake Cortex connection timeout or network error"
            ) from None

    return call_with_retry(send, context=context)


class SnowflakeCortexChat:
    """Native Snowflake Cortex REST Inference client for ``TargetClient``."""

    def __init__(
        self,
        *,
        account_url: str | None = None,
        token: str | None = None,
        token_type: str | None = None,
        timeout: float = SNOWFLAKE_DEFAULT_TIMEOUT_SEC,
    ):
        raw_url = (
            account_url
            if account_url is not None
            else os.environ.get("SNOWFLAKE_ACCOUNT_URL", "")
        ).strip()
        if not raw_url:
            raise RuntimeError("SNOWFLAKE_ACCOUNT_URL not set")
        self.account_url = _validate_account_url(raw_url)

        resolved_token = (
            token if token is not None else os.environ.get("SNOWFLAKE_TOKEN", "")
        ).strip()
        if not resolved_token:
            raise RuntimeError("SNOWFLAKE_TOKEN not set")
        self._token = resolved_token

        raw_type = (
            token_type
            if token_type is not None
            else os.environ.get("SNOWFLAKE_TOKEN_TYPE", SNOWFLAKE_DEFAULT_TOKEN_TYPE)
        ).strip()
        if not raw_type:
            raise RuntimeError("SNOWFLAKE_TOKEN_TYPE must not be empty")
        self.token_type = _validate_token_type(raw_type)
        self.timeout = timeout

    def build_url(self) -> str:
        return f"{self.account_url}{SNOWFLAKE_INFERENCE_PATH}"

    def step(
        self,
        model_id: str,
        system_prompt: str,
        messages: list[dict],
        tools: list[dict],
        max_tokens: int = SNOWFLAKE_DEFAULT_MAX_TOKENS,
        *,
        temperature: float | None = None,
    ):
        validated_model = _validate_model_id(model_id)
        url = self.build_url()
        sf_messages = _translate_messages(system_prompt, messages)
        payload: dict[str, Any] = {
            "model": validated_model,
            "messages": sf_messages,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if temperature is not None:
            payload["temperature"] = temperature
        if tools:
            payload["tools"] = _translate_tools(tools)

        raw = _post_json(
            url,
            payload,
            token=self._token,
            token_type=self.token_type,
            timeout=self.timeout,
            context=f"snowflake.cortex.complete({validated_model})",
        )
        return _normalize_response(raw)


def make_snowflake_client() -> SnowflakeCortexChat:
    """Build a configured ``SnowflakeCortexChat`` from environment variables."""
    return SnowflakeCortexChat()


def call_snowflake(
    client: SnowflakeCortexChat,
    model_id: str,
    messages: list[dict],
    system: str | None = None,
    max_tokens: int = SNOWFLAKE_DEFAULT_MAX_TOKENS,
    temperature: float = SNOWFLAKE_DEFAULT_TEMPERATURE,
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
            f"Snowflake Cortex {model_id} returned empty visible output "
            f"(in={in_tok}, out={out_tok})."
        )
    return result.text, in_tok, out_tok
