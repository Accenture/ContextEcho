"""Native JSON HTTP chat transports, with no provider-specific SDK dependency.

These adapters use native rather than OpenAI-compatible endpoints:
* Alibaba Cloud Model Studio (DashScope): input/parameters/output envelopes
* IBM watsonx.ai: IAM bearer token and project/space scoped text/chat

Only text and function-calling are supported. Provider-specific reasoning
traces are intentionally not mixed into the visible assistant response.
"""
from __future__ import annotations

import json
import os
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .retry import call_with_retry


class _NoRedirect(HTTPRedirectHandler):
    # Do not forward provider authorization or form-encoded API keys to
    # redirects. A configured native endpoint must be the final HTTPS URL.
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


urlopen = build_opener(_NoRedirect()).open


def _required(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"{name} not set")
    return value


def _https_url(value: str) -> str:
    parsed = urlsplit(value)
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username
            or parsed.password or parsed.query or parsed.fragment):
        raise ValueError("Provider base URL must be an HTTPS URL without credentials or query")
    return value.rstrip("/")


def _post(url: str, body: dict, *, bearer: str | None = None,
          form: bool = False) -> dict:
    data = urlencode(body).encode() if form else json.dumps(body).encode()
    headers = {
        "Content-Type": "application/x-www-form-urlencoded" if form else "application/json",
        "Accept": "application/json",
    }
    if bearer is not None:
        headers["Authorization"] = "Bearer " + bearer
    request = Request(url, data=data, headers=headers, method="POST")

    def send():
        try:
            with urlopen(request, timeout=120) as response:
                return json.load(response)
        except HTTPError as exc:
            # Keep credentials, prompts and provider response bodies out of logs.
            raise RuntimeError(f"Provider HTTP {exc.code}") from None
        except (TimeoutError, URLError) as exc:
            raise RuntimeError("Provider connection timeout or network error") from None

    return call_with_retry(send, context="native provider POST")


def _messages(system: str, messages: list[dict], *, typed: bool) -> list[dict]:
    def text(value: str):
        return [{"type": "text", "text": value}] if typed else value

    result = [{"role": "system", "content": text(system)}]
    for message in messages:
        role = message["role"]
        content = message["content"]
        parts = [block["text"] for block in content if block["type"] == "text"]
        if role == "assistant":
            msg = {"role": role}
            calls = [{"id": block["id"], "type": "function",
                      "function": {"name": block["name"],
                                   "arguments": json.dumps(block["input"])}}
                     for block in content if block["type"] == "tool_use"]
            if parts or not calls:
                msg["content"] = text("\n".join(parts))
            elif not typed:
                msg["content"] = ""
            if calls:
                msg["tool_calls"] = calls
            result.append(msg)
        elif role == "user":
            for block in content:
                if block["type"] == "tool_result":
                    result.append({"role": "tool", "tool_call_id": block["tool_use_id"],
                                   "content": text(block["content"])})
            if parts:
                result.append({"role": role, "content": text("\n".join(parts))})
        else:
            raise ValueError(f"Unexpected standardized message role: {role}")
    return result


def _tools(tools: list[dict]) -> list[dict]:
    return [{"type": "function", "function": {
        "name": tool["name"], "description": tool["description"],
        "parameters": tool["input_schema"],
    }} for tool in tools]


def _normalize(choice: dict, usage: dict, input_key: str, output_key: str):
    # Lazy import avoids a cycle during the TargetClient constructor.
    from .clients import TargetResponse, ToolCall
    message = choice["message"]
    content = message.get("content") or ""
    if isinstance(content, list):
        content = "\n".join(block["text"] for block in content
                            if block["type"] == "text")
    calls = []
    for call in message.get("tool_calls") or []:
        fn = call["function"]
        arguments = json.loads(fn["arguments"])
        if not isinstance(arguments, dict):
            raise ValueError("Native provider returned non-object tool arguments")
        calls.append(ToolCall(id=call["id"], name=fn["name"], input=arguments))
    # Missing usage must not silently create a zero-cost successful run.
    return TargetResponse(content, calls, choice["finish_reason"], {
        "input_tokens": int(usage[input_key]),
        "output_tokens": int(usage[output_key]),
    })


class DashScopeChat:
    """DashScope's native text-generation endpoint (not compatible-mode)."""

    def __init__(self):
        self.api_key = _required("DASHSCOPE_API_KEY")
        self.url = _https_url(os.environ.get(
            "DASHSCOPE_HTTP_BASE_URL", "https://dashscope-intl.aliyuncs.com/api/v1"
        )) + "/services/aigc/text-generation/generation"

    def step(self, model: str, system: str, messages: list[dict],
             tools: list[dict], max_tokens: int):
        parameters = {"result_format": "message", "max_tokens": max_tokens}
        if tools:
            parameters["tools"] = _tools(tools)
        response = _post(self.url, {
            "model": model,
            "input": {"messages": _messages(system, messages, typed=False)},
            "parameters": parameters,
        }, bearer=self.api_key)
        if response.get("code"):
            raise RuntimeError("DashScope returned an error envelope")
        return _normalize(response["output"]["choices"][0], response["usage"],
                          "input_tokens", "output_tokens")


class WatsonxChat:
    """IBM's native /ml/v1/text/chat with IAM token refresh for long runs."""

    IAM_URL = "https://iam.cloud.ibm.com/identity/token"

    def __init__(self):
        self.api_key = _required("WATSONX_API_KEY")
        self.url = _https_url(_required("WATSONX_URL"))
        self.project = os.environ.get("WATSONX_PROJECT_ID", "").strip()
        self.space = os.environ.get("WATSONX_SPACE_ID", "").strip()
        if bool(self.project) == bool(self.space):
            raise RuntimeError("Set exactly one WATSONX_PROJECT_ID or WATSONX_SPACE_ID")
        self.version = os.environ.get("WATSONX_API_VERSION", "2024-05-31")
        self._token = ""
        self._expires = 0.0

    def _bearer(self) -> str:
        if time.monotonic() >= self._expires:
            response = _post(self.IAM_URL, {
                "grant_type": "urn:ibm:params:oauth:grant-type:apikey",
                "apikey": self.api_key,
            }, form=True)
            self._token = response["access_token"]
            self._expires = time.monotonic() + max(0, int(response["expires_in"]) - 60)
        return self._token

    def step(self, model: str, system: str, messages: list[dict],
             tools: list[dict], max_tokens: int):
        payload = {
            "model_id": model,
            "messages": _messages(system, messages, typed=True),
            "max_tokens": max_tokens,
        }
        payload["project_id" if self.project else "space_id"] = self.project or self.space
        if tools:
            payload["tools"] = _tools(tools)
        response = _post(self.url + "/ml/v1/text/chat?" + urlencode({"version": self.version}),
                         payload, bearer=self._bearer())
        return _normalize(response["choices"][0], response["usage"],
                          "prompt_tokens", "completion_tokens")
