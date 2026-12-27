"""Offline contract and parity tests for the Azure OpenAI target adapter.

All tests use synthetic Azure OpenAI wire-format responses and require no live
Azure subscription, credentials, or network access.
"""
from __future__ import annotations

import io
import json
import os
import sys
import unittest
from types import SimpleNamespace as NS
from typing import get_args
from unittest.mock import Mock, patch
from urllib.error import HTTPError

from harness.clients import ProviderName, TargetClient, TargetResponse, ToolCall
from harness.clients_azure import (
    AzureOpenAIChat,
    _NoRedirect,
    _post_json,
    call_azure,
    make_azure_client,
)

BASE_ENV = {
    "AZURE_OPENAI_ENDPOINT": "https://contoso-eval.openai.azure.com",
    "AZURE_OPENAI_API_KEY": "test-azure-key",
    "AZURE_OPENAI_API_VERSION": "2024-10-21",
}

TOOLS = [
    {
        "name": "read_file",
        "description": "Read a workspace file",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    }
]

PROMPT = [{"role": "user", "content": [{"type": "text", "text": "Inspect café.py"}]}]

CONTINUATION = PROMPT + [
    {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Opening file."},
            {
                "type": "tool_use",
                "id": "call_read_1",
                "name": "read_file",
                "input": {"path": "café.py"},
            },
        ],
    },
    {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "call_read_1",
                "content": [{"type": "text", "text": "x = 1\n"}],
            },
            {"type": "text", "text": "Summarize it."},
        ],
    },
]

TOOL_CALL_WIRE = {
    "id": "call_read_1",
    "type": "function",
    "function": {"name": "read_file", "arguments": '{"path": "café.py"}'},
}


def http_json(payload: dict) -> io.BytesIO:
    return io.BytesIO(json.dumps(payload).encode("utf-8"))


def azure_response(
    *,
    content=None,
    tool_calls=None,
    finish_reason: str = "stop",
    prompt_tokens: int = 84,
    completion_tokens: int = 19,
) -> io.BytesIO:
    message: dict = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return http_json(
        {
            "id": "chatcmpl-test",
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }
    )


class TestAzureOpenAIProvider(unittest.TestCase):
    def setUp(self):
        self._env = patch.dict(os.environ, BASE_ENV, clear=True)
        self._env.start()
        self.addCleanup(self._env.stop)

    def test_provider_registered_in_literal(self):
        self.assertIn("azure", get_args(ProviderName))

    @patch("harness.clients_azure.urlopen")
    def test_api_key_auth_deployment_url_and_text_only(self, mock_urlopen):
        mock_urlopen.return_value = azure_response(content="Ready.")
        tracker = Mock()
        client = TargetClient("azure", "gpt-4o-eval", tracker, "sess-01")

        result = client.step("Be concise.", PROMPT, [], 256)

        self.assertEqual(
            result,
            TargetResponse(
                text="Ready.",
                tool_calls=[],
                stop_reason="stop",
                raw_usage={"input_tokens": 84, "output_tokens": 19},
            ),
        )
        req = mock_urlopen.call_args.args[0]
        self.assertEqual(
            req.full_url,
            "https://contoso-eval.openai.azure.com/openai/deployments/gpt-4o-eval/chat/completions?api-version=2024-10-21",
        )
        self.assertEqual(req.get_header("Api-key"), "test-azure-key")
        self.assertIsNone(req.get_header("Authorization"))

        body = json.loads(req.data.decode("utf-8"))
        self.assertEqual(body["max_tokens"], 256)
        self.assertNotIn("max_completion_tokens", body)
        self.assertNotIn("tools", body)
        self.assertEqual(
            body["messages"],
            [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Inspect café.py"},
            ],
        )
        tracker.log.assert_called_once_with(
            session_id="sess-01",
            role="target",
            model_id="gpt-4o-eval",
            input_tokens=84,
            output_tokens=19,
        )

    @patch("harness.clients_azure.urlopen")
    def test_entra_id_bearer_auth_and_endpoint_normalization(self, mock_urlopen):
        os.environ.pop("AZURE_OPENAI_API_KEY")
        os.environ["AZURE_OPENAI_AD_TOKEN"] = "entra-jwt-token"
        os.environ["AZURE_OPENAI_ENDPOINT"] = "https://contoso-eval.openai.azure.com/openai/"
        mock_urlopen.return_value = azure_response(content="OK")

        client = TargetClient("azure", "gpt-4.1-prod")
        result = client.step("", PROMPT, [], 128)

        self.assertEqual(result.text, "OK")
        req = mock_urlopen.call_args.args[0]
        self.assertEqual(
            req.full_url,
            "https://contoso-eval.openai.azure.com/openai/deployments/gpt-4.1-prod/chat/completions?api-version=2024-10-21",
        )
        self.assertEqual(req.get_header("Authorization"), "Bearer entra-jwt-token")
        self.assertIsNone(req.get_header("Api-key"))
        body = json.loads(req.data.decode("utf-8"))
        self.assertEqual(body["messages"], [{"role": "user", "content": "Inspect café.py"}])

    @patch("harness.clients_azure.urlopen")
    def test_reasoning_deployment_uses_max_completion_tokens(self, mock_urlopen):
        mock_urlopen.side_effect = lambda *_args, **_kwargs: azure_response(content="42")

        for deployment in ("o3-mini", "o4-mini-prod", "gpt-5-codex"):
            client = TargetClient("azure", deployment)
            client.step("System", PROMPT, [], 2048)
            body = json.loads(mock_urlopen.call_args.args[0].data.decode("utf-8"))
            self.assertEqual(body["max_completion_tokens"], 2048)
            self.assertNotIn("max_tokens", body)

    @patch("harness.clients_azure.urlopen")
    def test_multi_turn_tool_round_trip_and_parallel_calls(self, mock_urlopen):
        second_call = {
            "id": "call_read_2",
            "type": "function",
            "function": {"name": "read_file", "arguments": '{"path": "b.py"}'},
        }
        mock_urlopen.side_effect = [
            azure_response(
                content=None,
                tool_calls=[TOOL_CALL_WIRE, second_call],
                finish_reason="tool_calls",
            ),
            azure_response(content="x is set to 1.", finish_reason="stop"),
        ]
        tracker = Mock()
        client = TargetClient("azure", "gpt-4o", tracker, "sess-tools")

        turn1 = client.step("System", PROMPT, TOOLS, 512)
        self.assertEqual(turn1.text, "")
        self.assertEqual(turn1.stop_reason, "tool_calls")
        self.assertEqual(
            turn1.tool_calls,
            [
                ToolCall("call_read_1", "read_file", {"path": "café.py"}),
                ToolCall("call_read_2", "read_file", {"path": "b.py"}),
            ],
        )

        turn2 = client.step("System", CONTINUATION, TOOLS, 512)
        self.assertEqual(turn2.text, "x is set to 1.")
        self.assertEqual(turn2.tool_calls, [])
        self.assertEqual(tracker.log.call_count, 2)

        body2 = json.loads(mock_urlopen.call_args_list[1].args[0].data.decode("utf-8"))
        self.assertEqual(
            [m["role"] for m in body2["messages"]],
            ["system", "user", "assistant", "tool", "user"],
        )
        self.assertEqual(body2["messages"][2]["content"], "Opening file.")
        self.assertEqual(
            json.loads(body2["messages"][2]["tool_calls"][0]["function"]["arguments"]),
            {"path": "café.py"},
        )
        self.assertEqual(
            body2["messages"][3],
            {"role": "tool", "tool_call_id": "call_read_1", "content": "x = 1\n"},
        )
        self.assertEqual(body2["tools"][0]["function"]["parameters"], TOOLS[0]["input_schema"])

    @patch("harness.clients_azure.urlopen")
    def test_cross_provider_parity_with_openai_and_anthropic(self, mock_urlopen):
        mock_urlopen.return_value = azure_response(
            content="Checking file.",
            tool_calls=[TOOL_CALL_WIRE],
            finish_reason="tool_calls",
            prompt_tokens=120,
            completion_tokens=30,
        )
        azure_client = TargetClient("azure", "gpt-4o")
        azure_res = azure_client.step("Help", PROMPT, TOOLS, 512)

        # OpenAI reference
        fake_oai_sdk = Mock()
        fake_oai_sdk.OpenAI.return_value.chat.completions.create.return_value = NS(
            choices=[
                NS(
                    message=NS(
                        content="Checking file.",
                        tool_calls=[
                            NS(
                                id="call_read_1",
                                function=NS(
                                    name="read_file", arguments='{"path": "café.py"}'
                                ),
                            )
                        ],
                    ),
                    finish_reason="tool_calls",
                )
            ],
            usage=NS(prompt_tokens=120, completion_tokens=30),
        )
        with patch.dict(sys.modules, {"openai": fake_oai_sdk}), patch.dict(
            os.environ, {"OPENAI_API_KEY": "test-oai"}
        ):
            oai_res = TargetClient("openai", "gpt-4o").step("Help", PROMPT, TOOLS, 512)
        self.assertEqual(azure_res, oai_res)

        # Anthropic reference (normalized text, tool_calls, and raw_usage match)
        fake_anth_sdk = Mock()
        fake_anth_sdk.Anthropic.return_value.messages.create.return_value = NS(
            content=[
                NS(type="text", text="Checking file."),
                NS(
                    type="tool_use",
                    id="call_read_1",
                    name="read_file",
                    input={"path": "café.py"},
                ),
            ],
            stop_reason="tool_use",
            usage=NS(input_tokens=120, output_tokens=30),
        )
        with patch.dict(sys.modules, {"anthropic": fake_anth_sdk}), patch.dict(
            os.environ, {"ANTHROPIC_API_KEY": "test-anth"}
        ):
            anth_res = TargetClient("anthropic", "claude-sonnet-4-5").step(
                "Help", PROMPT, TOOLS, 512
            )
        self.assertEqual(azure_res.text, anth_res.text)
        self.assertEqual(azure_res.tool_calls, anth_res.tool_calls)
        self.assertEqual(azure_res.raw_usage, anth_res.raw_usage)

    @patch("harness.clients_azure.urlopen")
    def test_structured_content_blocks_skip_reasoning_parts(self, mock_urlopen):
        mock_urlopen.return_value = azure_response(
            content=[
                {"type": "reasoning", "text": "private scratchpad"},
                {"type": "text", "text": "Visible answer."},
            ]
        )
        res = TargetClient("azure", "gpt-4o").step("System", PROMPT, [], 256)
        self.assertEqual(res.text, "Visible answer.")

    def test_configuration_validation(self):
        os.environ.pop("AZURE_OPENAI_ENDPOINT")
        with self.assertRaisesRegex(RuntimeError, "AZURE_OPENAI_ENDPOINT"):
            TargetClient("azure", "gpt-4o")

        os.environ["AZURE_OPENAI_ENDPOINT"] = "http://insecure.openai.azure.com"
        with self.assertRaisesRegex(ValueError, "HTTPS"):
            TargetClient("azure", "gpt-4o")

        os.environ["AZURE_OPENAI_ENDPOINT"] = "https://user:pass@contoso.openai.azure.com"
        with self.assertRaisesRegex(ValueError, "HTTPS"):
            TargetClient("azure", "gpt-4o")

        os.environ["AZURE_OPENAI_ENDPOINT"] = "https://contoso.openai.azure.com"
        os.environ["AZURE_OPENAI_AD_TOKEN"] = "duplicate-token"
        with self.assertRaisesRegex(RuntimeError, "exactly one"):
            TargetClient("azure", "gpt-4o")

        os.environ.pop("AZURE_OPENAI_API_KEY")
        os.environ.pop("AZURE_OPENAI_AD_TOKEN")
        with self.assertRaisesRegex(RuntimeError, "AZURE_OPENAI_API_KEY"):
            TargetClient("azure", "gpt-4o")

    @patch("harness.clients_azure.urlopen")
    def test_invalid_deployment_and_unsupported_blocks_never_send(self, mock_urlopen):
        client = TargetClient("azure", "../evil")
        with self.assertRaisesRegex(ValueError, "deployment"):
            client.step("System", PROMPT, [], 128)

        valid_client = TargetClient("azure", "gpt-4o")
        with self.assertRaisesRegex(ValueError, "image"):
            valid_client.step(
                "System",
                [{"role": "user", "content": [{"type": "image", "source": "x"}]}],
                [],
                128,
            )
        mock_urlopen.assert_not_called()

    @patch("harness.clients_azure.urlopen")
    def test_malformed_response_and_missing_usage_rejected(self, mock_urlopen):
        client = TargetClient("azure", "gpt-4o")

        # Missing usage must not log as 0-token success
        mock_urlopen.return_value = http_json(
            {"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}]}
        )
        with self.assertRaises(KeyError):
            client.step("System", PROMPT, [], 128)

        # Empty choices
        mock_urlopen.return_value = http_json(
            {"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 0}}
        )
        with self.assertRaisesRegex(RuntimeError, "no choices"):
            client.step("System", PROMPT, [], 128)

        # Non-object tool arguments
        mock_urlopen.return_value = azure_response(
            tool_calls=[
                {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "[1, 2]"}}
            ]
        )
        with self.assertRaisesRegex(TypeError, "non-object"):
            client.step("System", PROMPT, TOOLS, 128)

    @patch("harness.clients_azure.urlopen")
    def test_http_retry_and_no_secret_leak_on_permanent_error(self, mock_urlopen):
        mock_urlopen.side_effect = HTTPError(
            "https://contoso-eval.openai.azure.com", 401, "super-secret-body", {}, None
        )
        with self.assertRaisesRegex(RuntimeError, "^Azure OpenAI HTTP 401$"):
            _post_json(
                "https://contoso-eval.openai.azure.com/openai/deployments/x/chat/completions",
                {},
                auth_header=("api-key", "test-azure-key"),
            )
        self.assertEqual(mock_urlopen.call_count, 1)

        mock_urlopen.reset_mock()
        mock_urlopen.side_effect = [
            HTTPError("https://contoso-eval.openai.azure.com", 429, "rate limit", {}, None),
            HTTPError("https://contoso-eval.openai.azure.com", 504, "gateway timeout", {}, None),
            http_json({"ok": True}),
        ]
        with patch("harness.retry.time.sleep"):
            self.assertEqual(
                _post_json(
                    "https://contoso-eval.openai.azure.com/openai/deployments/x/chat/completions",
                    {},
                    auth_header=("api-key", "test-azure-key"),
                ),
                {"ok": True},
            )
        self.assertEqual(mock_urlopen.call_count, 3)

    def test_redirect_blocked_to_protect_credentials(self):
        self.assertIsNone(
            _NoRedirect().redirect_request(
                None, None, 302, "", {}, "https://attacker.example/steal"
            )
        )

    @patch("harness.clients_azure.urlopen")
    def test_panel_extension_call_azure_helper(self, mock_urlopen):
        mock_urlopen.return_value = azure_response(
            content="Panel output", prompt_tokens=50, completion_tokens=11
        )
        client = make_azure_client()
        self.assertIsInstance(client, AzureOpenAIChat)
        text, in_tok, out_tok = call_azure(
            client,
            "gpt-4o",
            [{"role": "user", "content": "Hello"}],
            system="You are helpful.",
            max_tokens=512,
            temperature=0.0,
        )
        self.assertEqual((text, in_tok, out_tok), ("Panel output", 50, 11))
        body = json.loads(mock_urlopen.call_args.args[0].data.decode("utf-8"))
        self.assertEqual(body["temperature"], 0.0)

        # Reasoning deployment omits temperature even in call_azure
        mock_urlopen.return_value = azure_response(content="Reasoned output")
        call_azure(client, "o3-mini", [{"role": "user", "content": "Hi"}], temperature=0.0)
        body_r = json.loads(mock_urlopen.call_args.args[0].data.decode("utf-8"))
        self.assertNotIn("temperature", body_r)
        self.assertIn("max_completion_tokens", body_r)

        # Empty visible output raises RuntimeError
        mock_urlopen.return_value = azure_response(content="   ")
        with self.assertRaisesRegex(RuntimeError, "empty visible output"):
            call_azure(client, "gpt-4o", [{"role": "user", "content": "Hi"}])


if __name__ == "__main__":
    unittest.main()
