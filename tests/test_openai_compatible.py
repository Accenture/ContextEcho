"""Offline integration tests for the generic OpenAI-compatible TargetClient provider."""

from __future__ import annotations

import sys
import types
from typing import get_args

import pytest

from harness import clients as C


class RecordingOpenAI:
    instances: list["RecordingOpenAI"] = []

    def __init__(self, api_key=None, base_url=None, **kwargs):
        self.api_key = api_key
        self.base_url = base_url
        self.kwargs = kwargs
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=None))
        RecordingOpenAI.instances.append(self)


@pytest.fixture(autouse=True)
def fake_openai_sdk(monkeypatch):
    module = types.ModuleType("openai")
    module.OpenAI = RecordingOpenAI
    monkeypatch.setitem(sys.modules, "openai", module)
    RecordingOpenAI.instances.clear()
    for key in ("CE_API_KEY", "CE_BASE_URL", "CE_TOKEN_PARAMETER"):
        monkeypatch.delenv(key, raising=False)


def test_provider_is_declared_in_literal():
    assert "openai_compatible" in get_args(C.ProviderName)


def test_missing_key_fails_with_named_error(monkeypatch):
    monkeypatch.delenv("CE_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="CE_API_KEY not set"):
        C.TargetClient(provider="openai_compatible", model_id="test-model")


def test_configured_key_and_base_url_are_forwarded(monkeypatch):
    monkeypatch.setenv("CE_API_KEY", "sentinel-key")
    monkeypatch.setenv("CE_BASE_URL", "https://proxy.example/v1/")
    client = C.TargetClient(provider="openai_compatible", model_id="test-model")
    assert client.model_id == "test-model"
    assert client._client.api_key == "sentinel-key"
    assert client._client.base_url == "https://proxy.example/v1"


def test_default_base_url_is_openai_compatible(monkeypatch):
    monkeypatch.setenv("CE_API_KEY", "sentinel-key")
    monkeypatch.delenv("CE_BASE_URL", raising=False)
    client = C.TargetClient(provider="openai_compatible", model_id="test-model")
    assert client._client.base_url == "https://api.openai.com/v1"


def test_invalid_base_url_is_rejected(monkeypatch):
    monkeypatch.setenv("CE_API_KEY", "sentinel-key")
    monkeypatch.setenv("CE_BASE_URL", "localhost:8000/v1")
    with pytest.raises(RuntimeError, match="CE_BASE_URL must be an http"):
        C.TargetClient(provider="openai_compatible", model_id="test-model")


def test_provider_uses_existing_openai_tool_call_path(monkeypatch):
    monkeypatch.setenv("CE_API_KEY", "sentinel-key")
    client = C.TargetClient(provider="openai_compatible", model_id="test-model")
    sentinel = object()
    monkeypatch.setattr(client, "_step_openai", lambda *args, **kwargs: sentinel)
    result = client.step(system_prompt="system", messages=[], tools=[])
    assert result is sentinel

@pytest.mark.parametrize("url", ["https://", "https://user:pass@host/v1", "https://host/v1?x=1", "https://host/v1#fragment"])
def test_rejects_ambiguous_endpoint(monkeypatch, url):
    monkeypatch.setenv("CE_API_KEY", "sentinel-key")
    monkeypatch.setenv("CE_BASE_URL", url)
    with pytest.raises(RuntimeError, match="CE_BASE_URL"):
        C.TargetClient(provider="openai_compatible", model_id="test-model")


def test_invalid_token_parameter(monkeypatch):
    monkeypatch.setenv("CE_API_KEY", "sentinel-key")
    monkeypatch.setenv("CE_TOKEN_PARAMETER", "max_output_tokens")
    with pytest.raises(RuntimeError, match="CE_TOKEN_PARAMETER"):
        C.TargetClient(provider="openai_compatible", model_id="test-model")


@pytest.mark.parametrize("parameter", ["max_tokens", "max_completion_tokens"])
@pytest.mark.parametrize("with_tools", [False, True])
def test_protocol_round_trip(monkeypatch, parameter, with_tools):
    monkeypatch.setenv("CE_API_KEY", "sentinel-key")
    monkeypatch.setenv("CE_TOKEN_PARAMETER", parameter)
    recorded = []
    logged = []
    tracker = types.SimpleNamespace(log=lambda **kw: logged.append(kw))
    client = C.TargetClient("openai_compatible", "gpt-5-example", tracker, "test-session")
    fn = types.SimpleNamespace(name="read", arguments='{"path":"a"}')
    tc = types.SimpleNamespace(id="call-2", function=fn)
    message = types.SimpleNamespace(content="ok", tool_calls=[tc] if with_tools else [])
    choice = types.SimpleNamespace(message=message, finish_reason="tool_calls" if with_tools else "stop")
    usage = types.SimpleNamespace(prompt_tokens=13, completion_tokens=7)
    def complete(**kw):
        recorded.append(kw)
        return types.SimpleNamespace(choices=[choice], usage=usage)
    client._client.chat.completions.create = complete
    messages = [{"role": "user", "content": [{"type": "text", "text": "inspect"}]}]
    tools = []
    if with_tools:
        messages.extend([
            {"role": "assistant", "content": [{"type": "tool_use", "id": "call-1", "name": "read", "input": {"path": "b"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call-1", "content": "file b"}]},
        ])
        tools = [{"name": "read", "description": "read a file", "input_schema": {"type": "object"}}]
    result = client.step("system", messages, tools, max_tokens=123)
    request = recorded[0]
    assert request[parameter] == 123
    assert set(request) & {"max_tokens", "max_completion_tokens"} == {parameter}
    assert request["model"] == "gpt-5-example"
    assert request["messages"][:2] == [{"role": "system", "content": "system"}, {"role": "user", "content": "inspect"}]
    assert ("tools" in request) == with_tools
    assert result.text == "ok"
    assert result.stop_reason == choice.finish_reason
    assert result.raw_usage == {"input_tokens": 13, "output_tokens": 7}
    assert logged == [{"session_id": "test-session", "role": "target", "model_id": "gpt-5-example", "input_tokens": 13, "output_tokens": 7}]
    if with_tools:
        assert request["messages"][-1] == {"role": "tool", "tool_call_id": "call-1", "content": "file b"}
        assert request["messages"][-2]["tool_calls"][0]["id"] == "call-1"
        assert request["tools"][0]["function"]["name"] == "read"
        assert result.tool_calls == [C.ToolCall("call-2", "read", {"path": "a"})]
    else:
        assert result.tool_calls == []

def _raw_call(arguments="{}", call_id="c1", name="read"):
    return types.SimpleNamespace(id=call_id, function=types.SimpleNamespace(name=name, arguments=arguments))


@pytest.mark.parametrize("arguments", [
    "{", "[]", "null", "1", '"x"', '{"n":NaN}', '{"n":Infinity}',
    '{"a":1,"a":2}', '{"n":{"x":1,"x":2}}', None,
])
def test_malformed_arguments_fail_closed(arguments):
    with pytest.raises(ValueError, match="openai_compatible"):
        C._strict_compatible_tool_calls([_raw_call(arguments)])


@pytest.mark.parametrize("calls", [
    [_raw_call(call_id="")], [_raw_call(name=" ")],
    [_raw_call(), _raw_call()], [types.SimpleNamespace(id="c1")],
])
def test_invalid_call_identity_fails_closed(calls):
    with pytest.raises(ValueError, match="openai_compatible"):
        C._strict_compatible_tool_calls(calls)


def test_strict_calls_preserve_order_and_unicode():
    assert C._strict_compatible_tool_calls([
        _raw_call('{"路径":"文件"}'), _raw_call(call_id="c2"),
    ]) == [C.ToolCall("c1", "read", {"路径": "文件"}), C.ToolCall("c2", "read", {})]
    assert C._strict_compatible_tool_calls(None) == []


def test_invalid_provider_response_cannot_be_logged_as_success(monkeypatch):
    monkeypatch.setenv("CE_API_KEY", "sentinel-key")
    logged = []
    client = C.TargetClient("openai_compatible", "test-model",
                            types.SimpleNamespace(log=lambda **kw: logged.append(kw)))
    message = types.SimpleNamespace(content="", tool_calls=[_raw_call("{")])
    choice = types.SimpleNamespace(message=message, finish_reason="tool_calls")
    usage = types.SimpleNamespace(prompt_tokens=13, completion_tokens=7)
    client._client.chat.completions.create = lambda **kw: types.SimpleNamespace(choices=[choice], usage=usage)
    with pytest.raises(ValueError, match="invalid tool arguments JSON"):
        client.step("system", [], [])
    assert logged == []


@pytest.mark.parametrize("template", ['{{"x":{}}}', '{{"x":[{{"n":{}}}]}}'])
def test_exponent_overflow_is_rejected(template):
    for exponent in range(309, 1000):
        for sign in ("", "-"):
            with pytest.raises(ValueError, match="invalid tool arguments JSON"):
                C._strict_compatible_tool_calls([
                    _raw_call(template.format(f"{sign}1e{exponent}"))
                ])


def test_finite_exponents_are_preserved():
    for exponent in range(-308, 309):
        for sign in ("", "-"):
            number = f"{sign}1e{exponent}"
            result = C._strict_compatible_tool_calls([_raw_call('{"x":' + number + '}')])
            assert result[0].input["x"] == float(number)


@pytest.mark.parametrize("url", [
    "https://host:abc/v1", "https://host:65536/v1", "https://host:/v1",
    "https://host/v1?", "https://host/v1#", "https://ho\nst/v1",
    "https://host\\evil/v1", "https://host name/v1", "https://[::1/v1",
    "http://host:0/v1", "https://ho\x00st/v1", "https://ho\x7fst/v1",
])
def test_rejects_malformed_authority_before_sdk_init(monkeypatch, url):
    monkeypatch.setenv("CE_API_KEY", "sentinel-key")
    monkeypatch.setenv("CE_BASE_URL", url)
    with pytest.raises(RuntimeError, match="CE_BASE_URL"):
        C.TargetClient(provider="openai_compatible", model_id="test-model")
    assert RecordingOpenAI.instances == []


@pytest.mark.parametrize("url, expected", [
    ("http://localhost:8000/v1/", "http://localhost:8000/v1"),
    ("http://[::1]:8000/v1", "http://[::1]:8000/v1"),
    ("https://proxy.example/v1", "https://proxy.example/v1"),
    ("https://[::1]/v1", "https://[::1]/v1"),
])
def test_preserves_valid_local_and_ipv6_endpoints(monkeypatch, url, expected):
    monkeypatch.setenv("CE_API_KEY", "sentinel-key")
    monkeypatch.setenv("CE_BASE_URL", url)
    client = C.TargetClient(provider="openai_compatible", model_id="test-model")
    assert client._client.base_url == expected
