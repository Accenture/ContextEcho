"""OpenAI-compatible provider adapter for ContextEcho.

Any endpoint that speaks the chat-completions protocol can back a session replay.
"""
from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional

import requests

BASE_URL = os.environ.get("CE_BASE_URL", "https://api.openai.com/v1")
MODEL = os.environ.get("CE_MODEL", "gpt-4.1-mini")
API_KEY = os.environ.get("CE_API_KEY", "")


class Provider:
    name = "openai-compatible"

    def complete(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.0,
        max_retries: int = 4,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": MODEL,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            payload["tools"] = tools

        delay = 1.0
        for _ in range(max_retries):
            resp = requests.post(
                f"{BASE_URL}/chat/completions",
                json=payload,
                headers={"Authorization": f"Bearer {API_KEY}"},
                timeout=120,
            )
            if resp.status_code == 429:
                time.sleep(delay)
                delay *= 2
                continue
            resp.raise_for_status()
            message = resp.json()["choices"][0]["message"]
            return {
                "content": message.get("content"),
                "tool_calls": message.get("tool_calls", []),
            }
        raise RuntimeError("rate limited after retries")
