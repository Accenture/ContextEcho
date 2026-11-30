"""Parity checks for every provider wired into ``harness.clients``.

The point of these tests is drift: ``ProviderName`` is a ``Literal`` that the type
checker enforces, but ``TargetClient.__init__`` dispatches on plain strings, so a
provider can be added to the branch chain without being added to the literal (or
vice versa) and nothing fails until someone constructs it at run time. These
tests pin the two to each other, and pin each provider to the environment
variable it documents.

No network access: the vendor SDKs are replaced with recording stand-ins.
"""

from __future__ import annotations

import sys
import types
from typing import get_args

import pytest

from harness import clients as C

# provider -> the environment variable its branch reads first
PROVIDER_ENV = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "together": "TOGETHER_AI_KEY",
    "gemini": "GOOGLE_API_KEY",
    "openrouter": "OPEN_ROUTER__API_KEY",
    "cohere": "COHERE_API_KEY",
    "nvidia": "NVIDIA_API_KEY",
    "mistral": "MISTRAL_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
}

# every env var any branch may consult, so each test starts from a clean slate
ALL_ENV = sorted(
    set(PROVIDER_ENV.values())
    | {
        "TOGETHER_API_KEY",
        "OPENROUTER_API_KEY",
        "ANTHROPIC_API_KEY",
    }
)

OPENAI_COMPATIBLE_BASE_URL = {
    "together": "https://api.together.xyz/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "cohere": "https://api.cohere.com/compatibility/v1",
    "nvidia": "https://integrate.api.nvidia.com/v1",
    "mistral": "https://api.mistral.ai/v1",
    "deepseek": "https://api.deepseek.com/v1",
}


class RecordingOpenAI:
    """Stand-in for ``openai.OpenAI`` that records how it was constructed."""

    instances: list["RecordingOpenAI"] = []

    def __init__(self, api_key=None, base_url=None, **kwargs):
        self.api_key = api_key
        self.base_url = base_url
        self.kwargs = kwargs
        RecordingOpenAI.instances.append(self)


class RecordingAnthropic(RecordingOpenAI):
    instances: list["RecordingAnthropic"] = []

    def __init__(self, api_key=None, base_url=None, **kwargs):
        super().__init__(api_key=api_key, base_url=base_url, **kwargs)
        RecordingAnthropic.instances.append(self)


class RecordingGenaiClient(RecordingOpenAI):
    instances: list["RecordingGenaiClient"] = []

    def __init__(self, api_key=None, base_url=None, **kwargs):
        super().__init__(api_key=api_key, base_url=base_url, **kwargs)
        RecordingGenaiClient.instances.append(self)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ALL_ENV:
        monkeypatch.delenv(name, raising=False)
    RecordingOpenAI.instances.clear()
    RecordingAnthropic.instances.clear()
    RecordingGenaiClient.instances.clear()


@pytest.fixture(autouse=True)
def fake_sdks(monkeypatch):
    openai_mod = types.ModuleType("openai")
    openai_mod.OpenAI = RecordingOpenAI
    monkeypatch.setitem(sys.modules, "openai", openai_mod)

    anthropic_mod = types.ModuleType("anthropic")
    anthropic_mod.Anthropic = RecordingAnthropic
    monkeypatch.setitem(sys.modules, "anthropic", anthropic_mod)

    google_mod = types.ModuleType("google")
    genai_mod = types.ModuleType("google.genai")
    genai_mod.Client = RecordingGenaiClient
    google_mod.genai = genai_mod
    monkeypatch.setitem(sys.modules, "google", google_mod)
    monkeypatch.setitem(sys.modules, "google.genai", genai_mod)


def test_literal_and_branches_agree():
    """Every declared provider must have a branch, and no branch may be undeclared."""
    declared = set(get_args(C.ProviderName))
    assert declared == set(PROVIDER_ENV), (
        "ProviderName and the test's PROVIDER_ENV disagree: "
        f"literal-only={sorted(declared - set(PROVIDER_ENV))}, "
        f"table-only={sorted(set(PROVIDER_ENV) - declared)}"
    )


@pytest.mark.parametrize("provider", sorted(PROVIDER_ENV))
def test_missing_key_is_a_named_runtime_error(provider):
    """A missing credential must fail loudly and name the variable."""
    with pytest.raises(RuntimeError) as excinfo:
        C.TargetClient(provider=provider, model_id="test-model")
    message = str(excinfo.value)
    assert "not set" in message, f"{provider}: unhelpful message {message!r}"
    assert PROVIDER_ENV[provider] in message or "API_KEY" in message, (
        f"{provider}: the error should name the credential it wanted, got {message!r}"
    )


@pytest.mark.parametrize("provider", ["definitely-not-a-provider", "", "DeepSeek"])
def test_unknown_provider_is_rejected(provider):
    """A typo must not silently construct an OpenAI client against the wrong host."""
    with pytest.raises(ValueError):
        C.TargetClient(provider=provider, model_id="x")


@pytest.mark.parametrize("provider", sorted(PROVIDER_ENV))
def test_key_is_forwarded(monkeypatch, provider):
    monkeypatch.setenv(PROVIDER_ENV[provider], "sentinel-key")
    client = C.TargetClient(provider=provider, model_id="test-model")
    assert client._client.api_key == "sentinel-key"


@pytest.mark.parametrize("provider", sorted(OPENAI_COMPATIBLE_BASE_URL))
def test_openai_compatible_providers_point_at_their_own_endpoint(monkeypatch, provider):
    """A copy-pasted branch that forgets to change base_url would talk to the wrong vendor."""
    monkeypatch.setenv(PROVIDER_ENV[provider], "sentinel-key")
    client = C.TargetClient(provider=provider, model_id="test-model")
    assert client._client.base_url == OPENAI_COMPATIBLE_BASE_URL[provider]


@pytest.mark.parametrize("provider", sorted(OPENAI_COMPATIBLE_BASE_URL))
def test_openai_compatible_providers_route_through_the_openai_step(monkeypatch, provider):
    """``step`` must dispatch by provider, not by which SDK happens to be imported."""
    monkeypatch.setenv(PROVIDER_ENV[provider], "sentinel-key")
    client = C.TargetClient(provider=provider, model_id="test-model")

    calls = {}
    monkeypatch.setattr(client, "_step_openai", lambda *a, **k: calls.setdefault("openai", True))
    monkeypatch.setattr(client, "_step_anthropic", lambda *a, **k: calls.setdefault("anthropic", True))
    monkeypatch.setattr(client, "_step_gemini", lambda *a, **k: calls.setdefault("gemini", True))

    client.step(system_prompt="s", messages=[], tools=[])
    assert calls == {"openai": True}, f"{provider} routed to {calls}"
