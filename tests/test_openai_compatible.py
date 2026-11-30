import os
from src.providers.openai_compatible import Provider


def test_defaults(monkeypatch):
    monkeypatch.delenv("CE_MODEL", raising=False)
    assert Provider().name == "openai-compatible"
    assert os.environ.get("CE_BASE_URL", "https://api.openai.com/v1").startswith("http")
