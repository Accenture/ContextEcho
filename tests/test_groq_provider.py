"""Offline Groq parity checks at the OpenAI SDK boundary."""
import os
import sys
import unittest
from types import SimpleNamespace as NS
from typing import get_args
from unittest.mock import Mock, patch

from harness.clients import ProviderName, TargetClient, TargetResponse, ToolCall


class GroqProviderTest(unittest.TestCase):
    def setUp(self):
        self.sdk = Mock()
        self.create = self.sdk.OpenAI.return_value.chat.completions.create
        self.enterContext(patch.dict(sys.modules, {"openai": self.sdk}))
        self.enterContext(patch.dict(os.environ, {
            "GROQ_API_KEY": " groq-test ", "OPENAI_API_KEY": "openai-test",
        }))

    def test_endpoint(self):
        self.assertIn("groq", get_args(ProviderName))
        TargetClient("groq", "test-model")
        self.sdk.OpenAI.assert_called_once_with(
            api_key="groq-test", base_url="https://api.groq.com/openai/v1",
        )

    def test_no_key_fallback(self):
        for key in (None, "  "):
            with self.subTest(key=key):
                os.environ.pop("GROQ_API_KEY", None)
                if key is not None:
                    os.environ["GROQ_API_KEY"] = key
                with self.assertRaisesRegex(RuntimeError, "GROQ_API_KEY"):
                    TargetClient("groq", "test-model")
        self.sdk.OpenAI.assert_not_called()

    def reply(self, text, calls=None):
        choice = NS(message=NS(content=text, tool_calls=calls),
                    finish_reason="tool_calls" if calls else "stop")
        self.create.return_value = NS(
            choices=[choice], usage=NS(prompt_tokens=17, completion_tokens=5),
        )

    def test_text_only(self):
        self.reply("done")
        result = TargetClient("groq", "test-model").step("system", [], [], 512)
        self.create.assert_called_once_with(
            model="test-model", messages=[{"role": "system", "content": "system"}],
            max_completion_tokens=512,
        )
        self.assertEqual(result, TargetResponse(
            "done", [], "stop", {"input_tokens": 17, "output_tokens": 5},
        ))

    def test_tool_round_trip_matches_openai(self):
        tools = [{"name": "lookup", "description": "Lookup", "input_schema": {
            "type": "object", "properties": {"id": {"type": "integer"}},
        }}]
        messages = [
            {"role": "user", "content": [{"type": "text", "text": "Look up 1"}]},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "a", "name": "lookup", "input": {"id": 1}},
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "a", "content": "missing"},
            ]},
        ]
        self.reply(None, [NS(id="b", function=NS(name="lookup", arguments='{"id":2}'))])
        expected = TargetClient("openai", "test-model").step("system", messages, tools, 256)
        request = self.create.call_args.kwargs
        actual = TargetClient("groq", "test-model").step("system", messages, tools, 256)
        self.assertEqual(self.create.call_count, 2)
        self.assertEqual(self.create.call_args.kwargs, request)
        self.assertEqual(request["messages"][-1]["tool_call_id"], "a")
        self.assertEqual(actual, expected)
        self.assertEqual(actual.tool_calls, [ToolCall("b", "lookup", {"id": 2})])
