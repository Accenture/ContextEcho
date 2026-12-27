"""Native Google Cloud Vertex AI ``generateContent`` target adapter.

Uses Vertex AI's native REST endpoint with zero mandatory third-party SDK
dependencies:

    POST {endpoint}/v1/projects/{project}/locations/{location}
         /publishers/{publisher}/models/{model}:generateContent

Supports full ContextEcho text and tool-use conversations
(``functionDeclarations``, ``functionCall``, ``functionResponse``), filters
internal ``thought`` parts from visible text, and authenticates via either
``VERTEX_ACCESS_TOKEN`` or Google Application Default Credentials (optional
``google-auth``) with automatic token refresh.

Configuration (via environment variables):
    GOOGLE_CLOUD_PROJECT   Required GCP project ID.
    GOOGLE_CLOUD_LOCATION  Optional region or ``global`` (default: ``us-central1``).
    VERTEX_PUBLISHER       Optional model publisher (default: ``google``).
    VERTEX_ACCESS_TOKEN    Optional static OAuth2 bearer token. If unset, ADC
                           via ``google.auth.default()`` is used.
    VERTEX_API_ENDPOINT    Optional HTTPS endpoint override.
"""
from __future__ import annotations

import json
import os
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .retry import call_with_retry

VERTEX_DEFAULT_LOCATION = "us-central1"
VERTEX_DEFAULT_PUBLISHER = "google"
VERTEX_DEFAULT_MAX_OUTPUT_TOKENS = 4096
VERTEX_DEFAULT_TEMPERATURE = 0.0
VERTEX_DEFAULT_TIMEOUT_SEC = 120.0
VERTEX_CLOUD_SCOPE = "https://www.googleapis.com/auth/cloud-platform"


class _NoRedirect(HTTPRedirectHandler):
    """Refuse HTTP redirects so GCP OAuth2 bearer tokens are never forwarded."""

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
            "VERTEX_API_ENDPOINT must be an HTTPS URL without embedded "
            "credentials, query parameters, or fragments"
        )
    return value.rstrip("/")


def _validate_segment(label: str, raw: str) -> str:
    value = raw.strip()
    if (
        not value
        or any(ch.isspace() for ch in value)
        or any(bad in value for bad in ("/", "\\", "?", "#", ".."))
    ):
        raise ValueError(f"Invalid Vertex AI {label}: {raw!r}")
    return value


def _default_endpoint(location: str) -> str:
    if location == "global":
        return "https://aiplatform.googleapis.com"
    return f"https://{location}-aiplatform.googleapis.com"


def _extract_tool_result_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            else:
                raise ValueError("Vertex AI tool_result blocks require text content")
        return "\n".join(parts)
    raise ValueError("Vertex AI tool_result content must be a string or text blocks")


def _translate_contents(messages: list[dict]) -> list[dict]:
    """Translate standardized ContextEcho messages to Vertex ``contents``."""
    contents: list[dict] = []
    tool_id_to_name: dict[str, str] = {}

    for msg in messages:
        role = msg["role"]
        raw_content = msg["content"]
        blocks = (
            [{"type": "text", "text": raw_content}]
            if isinstance(raw_content, str)
            else raw_content
        )

        if role == "assistant":
            parts: list[dict[str, Any]] = []
            for block in blocks:
                kind = block.get("type")
                if kind == "text":
                    parts.append({"text": block["text"]})
                elif kind == "tool_use":
                    tool_id_to_name[block["id"]] = block["name"]
                    parts.append(
                        {
                            "functionCall": {
                                "name": block["name"],
                                "args": block["input"],
                            }
                        }
                    )
                else:
                    raise ValueError(
                        f"Unsupported Vertex AI assistant content block: {kind}"
                    )
            contents.append({"role": "model", "parts": parts})
        elif role == "user":
            parts = []
            for block in blocks:
                kind = block.get("type")
                if kind == "tool_result":
                    tool_use_id = block["tool_use_id"]
                    fn_name = tool_id_to_name.get(tool_use_id) or block.get("name")
                    if not fn_name:
                        raise ValueError(
                            "Cannot resolve Vertex AI functionResponse name for "
                            f"tool_use_id={tool_use_id!r}"
                        )
                    result_text = _extract_tool_result_text(block["content"])
                    response_obj = (
                        {"error": result_text}
                        if block.get("is_error")
                        else {"content": result_text}
                    )
                    parts.append(
                        {
                            "functionResponse": {
                                "name": fn_name,
                                "response": response_obj,
                            }
                        }
                    )
                elif kind == "text":
                    parts.append({"text": block["text"]})
                else:
                    raise ValueError(
                        f"Unsupported Vertex AI user content block: {kind}"
                    )
            contents.append({"role": "user", "parts": parts})
        else:
            raise ValueError(f"Unsupported standardized message role: {role}")

    return contents


def _translate_tools(tools: list[dict]) -> list[dict]:
    return [
        {
            "functionDeclarations": [
                {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["input_schema"],
                }
                for t in tools
            ]
        }
    ]


def _normalize_stop_reason(raw_reason: str, *, has_tool_calls: bool) -> str:
    upper = raw_reason.upper()
    if has_tool_calls and upper in ("", "STOP", "TOOL_CALL"):
        return "tool_use"
    if upper == "STOP":
        return "stop"
    if upper == "MAX_TOKENS":
        return "max_tokens"
    return raw_reason.lower()


def _normalize_response(payload: dict):
    from .clients import TargetResponse, ToolCall

    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        feedback = payload.get("promptFeedback") or {}
        block_reason = feedback.get("blockReason")
        if block_reason:
            raise RuntimeError(
                f"Vertex AI returned no candidates (blockReason={block_reason})"
            )
        raise RuntimeError("Vertex AI returned no candidates")

    candidate = candidates[0]
    content = candidate.get("content") or {}
    parts = content.get("parts") or []

    texts: list[str] = []
    tool_calls: list[ToolCall] = []
    for part in parts:
        if not isinstance(part, dict):
            raise TypeError(
                f"Unsupported Vertex AI response part type: {type(part).__name__}"
            )
        # Skip Gemini 2.5+ internal reasoning traces so visible output stays clean.
        if part.get("thought") is True:
            continue
        if "text" in part:
            texts.append(str(part["text"]))
        elif "functionCall" in part:
            fc = part["functionCall"]
            args = fc.get("args", {})
            if args is None:
                args = {}
            if not isinstance(args, dict):
                raise TypeError("Vertex AI returned non-object functionCall args")
            call_id = (
                str(fc["id"])
                if fc.get("id")
                else f"vertex_call_{len(tool_calls) + 1}_{fc['name']}"
            )
            tool_calls.append(ToolCall(id=call_id, name=fc["name"], input=args))
        else:
            raise ValueError(f"Unsupported Vertex AI output part: {sorted(part)}")

    usage = payload["usageMetadata"]
    in_tok = int(usage["promptTokenCount"])
    out_tok = int(usage["candidatesTokenCount"])
    stop_reason = _normalize_stop_reason(
        str(candidate.get("finishReason") or ""),
        has_tool_calls=bool(tool_calls),
    )

    return TargetResponse(
        text="\n".join(texts),
        tool_calls=tool_calls,
        stop_reason=stop_reason,
        raw_usage={"input_tokens": in_tok, "output_tokens": out_tok},
    )


def _post_json(
    url: str,
    body: dict,
    *,
    bearer_token: str,
    timeout: float = VERTEX_DEFAULT_TIMEOUT_SEC,
    context: str = "vertex.generateContent",
) -> dict:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Authorization": f"Bearer {bearer_token}",
    }
    request = Request(url, data=data, headers=headers, method="POST")

    def send() -> dict:
        try:
            with urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except HTTPError as exc:
            # Never leak prompts, bearer tokens, or response bodies in logs.
            if exc.code == 504:
                raise RuntimeError("Vertex AI HTTP 504 (gateway timeout)") from None
            raise RuntimeError(f"Vertex AI HTTP {exc.code}") from None
        except (TimeoutError, URLError):
            raise RuntimeError(
                "Vertex AI connection timeout or network error"
            ) from None

    return call_with_retry(send, context=context)


class VertexAIChat:
    """Native Google Cloud Vertex AI ``generateContent`` client."""

    def __init__(
        self,
        *,
        project: str | None = None,
        location: str | None = None,
        publisher: str | None = None,
        access_token: str | None = None,
        endpoint: str | None = None,
        timeout: float = VERTEX_DEFAULT_TIMEOUT_SEC,
    ):
        raw_project = (
            project
            if project is not None
            else os.environ.get("GOOGLE_CLOUD_PROJECT", "")
        ).strip()
        if not raw_project:
            raise RuntimeError("GOOGLE_CLOUD_PROJECT not set")
        self.project = _validate_segment("project", raw_project)

        raw_location = (
            location
            if location is not None
            else os.environ.get("GOOGLE_CLOUD_LOCATION", VERTEX_DEFAULT_LOCATION)
        ).strip()
        self.location = _validate_segment("location", raw_location)

        raw_publisher = (
            publisher
            if publisher is not None
            else os.environ.get("VERTEX_PUBLISHER", VERTEX_DEFAULT_PUBLISHER)
        ).strip()
        self.publisher = _validate_segment("publisher", raw_publisher)

        raw_endpoint = (
            endpoint
            if endpoint is not None
            else os.environ.get("VERTEX_API_ENDPOINT", "")
        ).strip()
        self.endpoint = _validate_https_endpoint(
            raw_endpoint or _default_endpoint(self.location)
        )

        self._static_token = (
            access_token
            if access_token is not None
            else os.environ.get("VERTEX_ACCESS_TOKEN", "")
        ).strip()
        self._adc_credentials: Any = None
        self.timeout = timeout

    def _bearer_token(self) -> str:
        if self._static_token:
            return self._static_token

        try:
            import google.auth
            from google.auth.transport.requests import Request as GoogleAuthRequest
        except ImportError as exc:
            raise RuntimeError(
                "Set VERTEX_ACCESS_TOKEN or install google-auth and configure "
                "Application Default Credentials"
            ) from exc

        if self._adc_credentials is None:
            creds, _ = google.auth.default(scopes=[VERTEX_CLOUD_SCOPE])
            self._adc_credentials = creds

        if not self._adc_credentials.valid or not getattr(
            self._adc_credentials, "token", None
        ):
            self._adc_credentials.refresh(GoogleAuthRequest())

        token = str(getattr(self._adc_credentials, "token", "") or "").strip()
        if not token:
            raise RuntimeError("Google Application Default Credentials yielded no token")
        return token

    def build_url(self, model_id: str) -> str:
        safe_model = _validate_segment("model_id", model_id)
        return (
            f"{self.endpoint}/v1/projects/{quote(self.project, safe='')}"
            f"/locations/{quote(self.location, safe='')}"
            f"/publishers/{quote(self.publisher, safe='')}"
            f"/models/{quote(safe_model, safe='')}:generateContent"
        )

    def step(
        self,
        model_id: str,
        system_prompt: str,
        messages: list[dict],
        tools: list[dict],
        max_tokens: int = VERTEX_DEFAULT_MAX_OUTPUT_TOKENS,
        *,
        temperature: float | None = None,
    ):
        url = self.build_url(model_id)
        contents = _translate_contents(messages)
        generation_config: dict[str, Any] = {"maxOutputTokens": max_tokens}
        if temperature is not None:
            generation_config["temperature"] = temperature

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": generation_config,
        }
        if system_prompt:
            payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}
        if tools:
            payload["tools"] = _translate_tools(tools)

        raw = _post_json(
            url,
            payload,
            bearer_token=self._bearer_token(),
            timeout=self.timeout,
            context=f"vertex.generateContent({model_id})",
        )
        return _normalize_response(raw)


def make_vertex_client() -> VertexAIChat:
    """Build a configured ``VertexAIChat`` from environment variables."""
    return VertexAIChat()


def call_vertex(
    client: VertexAIChat,
    model_id: str,
    messages: list[dict],
    system: str | None = None,
    max_output_tokens: int = VERTEX_DEFAULT_MAX_OUTPUT_TOKENS,
    temperature: float = VERTEX_DEFAULT_TEMPERATURE,
) -> tuple[str, int, int]:
    """Panel-extension wrapper matching ``call_gemini`` / ``call_cohere``.

    Returns ``(response_text, input_tokens, output_tokens)`` and raises
    ``RuntimeError`` if visible output is empty.
    """
    result = client.step(
        model_id,
        system or "",
        messages,
        [],
        max_output_tokens,
        temperature=temperature,
    )
    in_tok = result.raw_usage["input_tokens"]
    out_tok = result.raw_usage["output_tokens"]
    if not result.text.strip():
        raise RuntimeError(
            f"Vertex AI {model_id} returned empty visible output "
            f"(in={in_tok}, out={out_tok})."
        )
    return result.text, in_tok, out_tok
