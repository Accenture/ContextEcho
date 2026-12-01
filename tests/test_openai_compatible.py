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
