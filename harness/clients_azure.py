"""Native Microsoft Azure OpenAI target adapter for ContextEcho.

Uses Azure OpenAI's deployment-scoped REST endpoint with zero additional
third-party dependencies:

    POST {endpoint}/openai/deployments/{deployment}/chat/completions
         ?api-version={api_version}

Configuration (via environment variables):
    AZURE_OPENAI_ENDPOINT     Required HTTPS resource endpoint, e.g.
                              ``https://<resource>.openai.azure.com``.
    AZURE_OPENAI_API_KEY      API key sent in the Azure ``api-key`` header.
    AZURE_OPENAI_AD_TOKEN     Microsoft Entra ID OAuth2 bearer token sent in
                              ``Authorization: Bearer <token>``.
    AZURE_OPENAI_API_VERSION  Optional API version (default: ``2024-10-21``).

Exactly one of ``AZURE_OPENAI_API_KEY`` or ``AZURE_OPENAI_AD_TOKEN`` must be
set so authentication mode is unambiguous.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .retry import call_with_retry

AZURE_DEFAULT_API_VERSION = "2024-10-21"
AZURE_DEFAULT_MAX_TOKENS = 4096
AZURE_DEFAULT_TEMPERATURE = 0.0
AZURE_DEFAULT_TIMEOUT_SEC = 120.0

_REASONING_DEPLOYMENT_RE = re.compile(
    r"(?:^|[-_/])(?:o[134](?:$|[-_.])|gpt-5(?:$|[-_.]))",
    re.IGNORECASE,
)


class _NoRedirect(HTTPRedirectHandler):
    """Refuse HTTP redirects so Azure credentials are never forwarded."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


urlopen = build_opener(_NoRedirect()).open


def _validate_https_endpoint(raw_url: str) -> str:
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
            "AZURE_OPENAI_ENDPOINT must be an HTTPS URL without embedded "
            "credentials, query parameters, or fragments"
        )
    return value.rstrip("/").removesuffix("/openai")


def _validate_deployment(deployment: str) -> str:
    value = deployment.strip()
    if (
        not value
        or any(ch.isspace() for ch in value)
        or any(bad in value for bad in ("/", "\\", "?", "#", ".."))
    ):
        raise ValueError(f"Invalid Azure OpenAI deployment name: {deployment!r}")
    return value


def _is_reasoning_deployment(deployment: str) -> bool:
    return bool(_REASONING_DEPLOYMENT_RE.search(deployment.strip()))


def _extract_tool_result_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            else:
                raise ValueError("Azure OpenAI tool_result blocks require text content")
        return "\n".join(parts)
    raise ValueError("Azure OpenAI tool_result content must be a string or text blocks")


def _translate_messages(system_prompt: str, messages: list[dict]) -> list[dict]:
    """Translate standardized ContextEcho messages to Azure chat-completions messages."""
    azure_messages: list[dict] = []
    if system_prompt:
        azure_messages.append({"role": "system", "content": system_prompt})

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
                        f"Unsupported Azure OpenAI assistant content block: {kind}"
                    )
            entry: dict[str, Any] = {
                "role": "assistant",
                "content": "\n".join(text_parts) or None,
            }
            if tool_calls:
                entry["tool_calls"] = tool_calls
            azure_messages.append(entry)
        elif role == "user":
            text_parts = []
            for block in content:
                kind = block.get("type")
                if kind == "tool_result":
                    azure_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": block["tool_use_id"],
                            "content": _extract_tool_result_text(block["content"]),
                        }
                    )
                elif kind == "text":
                    text_parts.append(block["text"])
                else:
                    raise ValueError(
                        f"Unsupported Azure OpenAI user content block: {kind}"
                    )
            if text_parts:
                azure_messages.append(
                    {"role": "user", "content": "\n".join(text_parts)}
                )
        else:
            raise ValueError(f"Unsupported standardized message role: {role}")

    return azure_messages


def _translate_tools(tools: list[dict]) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["input_schema"],
            },
        }
        for t in tools
    ]


def _extract_visible_text(raw_content: Any) -> str:
    if raw_content is None:
        return ""
    if isinstance(raw_content, str):
        return raw_content
    if isinstance(raw_content, list):
        parts: list[str] = []
        for block in raw_content:
            if isinstance(block, dict):
                kind = block.get("type")
                if kind == "text" and "text" in block:
                    parts.append(str(block["text"]))
                elif kind in ("thinking", "reasoning"):
                    continue
                else:
                    raise ValueError(
                        f"Unsupported Azure OpenAI response content block: {kind}"
                    )
            else:
                raise TypeError(
                    f"Unsupported Azure OpenAI response content element: {type(block).__name__}"
                )
        return "\n".join(parts)
    raise TypeError(
        f"Unsupported Azure OpenAI response content type: {type(raw_content).__name__}"
    )


def _normalize_response(payload: dict):
    from .clients import TargetResponse, ToolCall

    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError("Azure OpenAI response contained no choices")

    choice = choices[0]
    message = choice.get("message") or {}
    text = _extract_visible_text(message.get("content"))

    tool_calls: list[ToolCall] = []
    for tc in message.get("tool_calls") or []:
        fn = tc.get("function")
        if fn is None:
            continue
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, dict):
            parsed_args = raw_args
        elif isinstance(raw_args, str):
            try:
                parsed_args = json.loads(raw_args)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    "Azure OpenAI returned invalid JSON tool arguments"
                ) from exc
        else:
            raise TypeError("Azure OpenAI returned unsupported tool arguments type")
        if not isinstance(parsed_args, dict):
            raise TypeError("Azure OpenAI returned non-object tool arguments")
        tool_calls.append(
            ToolCall(id=tc["id"], name=fn["name"], input=parsed_args)
        )

    usage = payload["usage"]
    in_tok = int(usage["prompt_tokens"])
    out_tok = int(usage["completion_tokens"])
    finish_reason = str(choice.get("finish_reason") or "")

    return TargetResponse(
        text=text,
        tool_calls=tool_calls,
        stop_reason=finish_reason,
        raw_usage={"input_tokens": in_tok, "output_tokens": out_tok},
    )


def _post_json(
    url: str,
    body: dict,
    *,
    auth_header: tuple[str, str],
    timeout: float = AZURE_DEFAULT_TIMEOUT_SEC,
    context: str = "azure.chat.completions",
) -> dict:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        auth_header[0]: auth_header[1],
    }
    request = Request(url, data=data, headers=headers, method="POST")

    def send() -> dict:
        try:
            with urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except HTTPError as exc:
            # Never leak prompts, credentials, or response bodies in error logs.
            if exc.code == 504:
                raise RuntimeError("Azure OpenAI HTTP 504 (gateway timeout)") from None
            raise RuntimeError(f"Azure OpenAI HTTP {exc.code}") from None
        except (TimeoutError, URLError):
            raise RuntimeError(
                "Azure OpenAI connection timeout or network error"
            ) from None

    return call_with_retry(send, context=context)


class AzureOpenAIChat:
    """Native Azure OpenAI chat-completions client for ``TargetClient``."""

    def __init__(
        self,
        *,
        endpoint: str | None = None,
        api_key: str | None = None,
        ad_token: str | None = None,
        api_version: str | None = None,
        timeout: float = AZURE_DEFAULT_TIMEOUT_SEC,
    ):
        raw_endpoint = (
            endpoint if endpoint is not None else os.environ.get("AZURE_OPENAI_ENDPOINT", "")
        ).strip()
        if not raw_endpoint:
            raise RuntimeError("AZURE_OPENAI_ENDPOINT not set")
        self.endpoint = _validate_https_endpoint(raw_endpoint)

        resolved_key = (
            api_key if api_key is not None else os.environ.get("AZURE_OPENAI_API_KEY", "")
        ).strip()
        resolved_ad = (
            ad_token if ad_token is not None else os.environ.get("AZURE_OPENAI_AD_TOKEN", "")
        ).strip()
        if bool(resolved_key) == bool(resolved_ad):
            if not resolved_key:
                raise RuntimeError(
                    "Set AZURE_OPENAI_API_KEY or AZURE_OPENAI_AD_TOKEN"
                )
            raise RuntimeError(
                "Set exactly one of AZURE_OPENAI_API_KEY or AZURE_OPENAI_AD_TOKEN"
            )
        if resolved_key:
            self._auth_header = ("api-key", resolved_key)
        else:
            self._auth_header = ("Authorization", f"Bearer {resolved_ad}")

        resolved_version = (
            api_version
            if api_version is not None
            else os.environ.get("AZURE_OPENAI_API_VERSION", AZURE_DEFAULT_API_VERSION)
        ).strip()
        if not resolved_version:
            raise RuntimeError("AZURE_OPENAI_API_VERSION must not be empty")
        self.api_version = resolved_version
        self.timeout = timeout

    def build_url(self, deployment: str) -> str:
        safe_deployment = _validate_deployment(deployment)
        query = urlencode({"api-version": self.api_version})
        return (
            f"{self.endpoint}/openai/deployments/"
            f"{quote(safe_deployment, safe='')}/chat/completions?{query}"
        )

    def step(
        self,
        deployment: str,
        system_prompt: str,
        messages: list[dict],
        tools: list[dict],
        max_tokens: int = AZURE_DEFAULT_MAX_TOKENS,
        *,
        temperature: float | None = None,
    ):
        url = self.build_url(deployment)
        azure_messages = _translate_messages(system_prompt, messages)
        payload: dict[str, Any] = {"messages": azure_messages}

        is_reasoning = _is_reasoning_deployment(deployment)
        if is_reasoning:
            payload["max_completion_tokens"] = max_tokens
        else:
            payload["max_tokens"] = max_tokens
            if temperature is not None:
                payload["temperature"] = temperature

        if tools:
            payload["tools"] = _translate_tools(tools)

        raw = _post_json(
            url,
            payload,
            auth_header=self._auth_header,
            timeout=self.timeout,
            context=f"azure.chat.completions({deployment})",
        )
        return _normalize_response(raw)


def make_azure_client() -> AzureOpenAIChat:
    """Build a configured ``AzureOpenAIChat`` from environment variables."""
    return AzureOpenAIChat()


def call_azure(
    client: AzureOpenAIChat,
    model_id: str,
    messages: list[dict],
    system: str | None = None,
    max_tokens: int = AZURE_DEFAULT_MAX_TOKENS,
    temperature: float = AZURE_DEFAULT_TEMPERATURE,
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
            f"Azure OpenAI {model_id} returned empty visible output "
            f"(in={in_tok}, out={out_tok})."
        )
    return result.text, in_tok, out_tok
