"""Offline contract and parity tests for the Cloudflare Workers AI target adapter.

All tests use synthetic Cloudflare Workers AI wire-format responses and require
no live Cloudflare account, credentials, or network access.
"""
from __future__ import annotations

import io
import json
import os
import unittest
from typing import get_args
from unittest.mock import Mock, patch
from urllib.error import HTTPError

from harness.clients import ProviderName, TargetClient, TargetResponse, ToolCall
from harness.clients_cloudflare import (
    CloudflareWorkersAIChat,
    _NoRedirect,
    _post_json,
    call_cloudflare,
    make_cloudflare_client,
)

BASE_ENV = {
    "CLOUDFLARE_ACCOUNT_ID": "0123456789abcdef0123456789abcdef",
    "CLOUDFLARE_API_TOKEN": "test-cf-secret-token",
}

MODEL_ID = "@cf/meta/llama-3.3-70b-instruct-fp8-fast"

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
                "id": "cf_call_1",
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
                "tool_use_id": "cf_call_1",
                "content": [{"type": "text", "text": "x = 1\n"}],
            },
            {"type": "text", "text": "Summarize it."},
        ],
    },
]


def http_json(payload: dict) -> io.BytesIO:
    return io.BytesIO(json.dumps(payload).encode("utf-8"))


def cf_native_response(
    *,
    response_text: object = "Ready.",
    tool_calls: list | None = None,
    prompt_tokens: int = 92,
    completion_tokens: int = 24,
    finish_reason: str | None = None,
) -> io.BytesIO:
    result: dict = {
        "response": response_text,
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }
    if tool_calls is not None:
        result["tool_calls"] = tool_calls
    if finish_reason is not None:
        result["finish_reason"] = finish_reason
    return http_json({"result": result, "success": True, "errors": [], "messages": []})


def cf_choices_response(
    *,
    content: object = "Done.",
    tool_calls: list | None = None,
    finish_reason: str = "stop",
    prompt_tokens: int = 110,
    completion_tokens: int = 31,
) -> io.BytesIO:
    message: dict = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return http_json(
        {
            "result": {
                "choices": [
                    {"index": 0, "message": message, "finish_reason": finish_reason}
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                },
            },
            "success": True,
            "errors": [],
            "messages": [],
        }
    )


class TestCloudflareWorkersAIProvider(unittest.TestCase):
    def setUp(self):
        self._env = patch.dict(os.environ, BASE_ENV, clear=True)
        self._env.start()
        self.addCleanup(self._env.stop)

    def test_provider_registered_in_literal(self):
        self.assertIn("cloudflare", get_args(ProviderName))

    @patch("harness.clients_cloudflare.urlopen")
    def test_native_text_only_request_and_cost_logging(self, mock_urlopen):
        mock_urlopen.return_value = cf_native_response(response_text="Ready.")
        tracker = Mock()
        client = TargetClient("cloudflare", MODEL_ID, tracker, "sess-cf-01")

        result = client.step("Be concise.", PROMPT, [], 512)

        self.assertEqual(
            result,
            TargetResponse(
                text="Ready.",
                tool_calls=[],
                stop_reason="stop",
                raw_usage={"input_tokens": 92, "output_tokens": 24},
            ),
        )
        req = mock_urlopen.call_args.args[0]
        self.assertEqual(
            req.full_url,
            "https://api.cloudflare.com/client/v4/accounts/"
            "0123456789abcdef0123456789abcdef/ai/run/"
            "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
        )
        self.assertEqual(req.get_header("Authorization"), "Bearer test-cf-secret-token")
        body = json.loads(req.data.decode("utf-8"))
        self.assertEqual(body["max_tokens"], 512)
        self.assertNotIn("tools", body)
        self.assertNotIn("temperature", body)
        self.assertEqual(
            body["messages"],
            [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Inspect café.py"},
            ],
        )
        tracker.log.assert_called_once_with(
            session_id="sess-cf-01",
            role="target",
            model_id=MODEL_ID,
            input_tokens=92,
            output_tokens=24,
        )

    @patch("harness.clients_cloudflare.urlopen")
    def test_native_flat_tool_calls_with_dict_arguments_and_synthetic_ids(
        self, mock_urlopen
    ):
        mock_urlopen.return_value = cf_native_response(
            response_text=None,
            tool_calls=[
                {"name": "read_file", "arguments": {"path": "café.py"}},
                {
                    "id": "explicit_id_2",
                    "name": "read_file",
                    "arguments": '{"path": "main.py"}',
                },
            ],
            prompt_tokens=140,
            completion_tokens=36,
        )
        client = TargetClient("cloudflare", MODEL_ID)
        result = client.step("Use tools.", PROMPT, TOOLS, 1024)

        self.assertEqual(result.text, "")
        self.assertEqual(result.stop_reason, "tool_calls")
        self.assertEqual(
            result.tool_calls,
            [
                ToolCall(id="cf_call_1", name="read_file", input={"path": "café.py"}),
                ToolCall(
                    id="explicit_id_2", name="read_file", input={"path": "main.py"}
                ),
            ],
        )
        self.assertEqual(result.raw_usage, {"input_tokens": 140, "output_tokens": 36})

        body = json.loads(mock_urlopen.call_args.args[0].data.decode("utf-8"))
        self.assertEqual(
            body["tools"],
            [
                {
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "description": "Read a workspace file",
                        "parameters": TOOLS[0]["input_schema"],
                    },
                }
            ],
        )

    @patch("harness.clients_cloudflare.urlopen")
    def test_choices_envelope_parity_with_tool_calls(self, mock_urlopen):
        mock_urlopen.return_value = cf_choices_response(
            content=[{"type": "text", "text": "Checking file."}],
            tool_calls=[
                {
                    "id": "call_abc",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": '{"path": "café.py"}',
                    },
                }
            ],
            finish_reason="tool_calls",
            prompt_tokens=105,
            completion_tokens=28,
        )
        client = TargetClient("cloudflare", MODEL_ID)
        result = client.step("Sys", PROMPT, TOOLS, 2048)

        self.assertEqual(result.text, "Checking file.")
        self.assertEqual(result.stop_reason, "tool_calls")
        self.assertEqual(
            result.tool_calls,
            [ToolCall(id="call_abc", name="read_file", input={"path": "café.py"})],
        )
        self.assertEqual(result.raw_usage, {"input_tokens": 105, "output_tokens": 28})

    @patch("harness.clients_cloudflare.urlopen")
    def test_multi_turn_tool_continuation_preserves_tool_name(self, mock_urlopen):
        mock_urlopen.return_value = cf_native_response(
            response_text="Sets x to 1.", prompt_tokens=180, completion_tokens=12
        )
        client = TargetClient("cloudflare", MODEL_ID)
        result = client.step("Be exact.", CONTINUATION, TOOLS, 1024)

        self.assertEqual(result.text, "Sets x to 1.")
        body = json.loads(mock_urlopen.call_args.args[0].data.decode("utf-8"))
        self.assertEqual(
            body["messages"],
            [
                {"role": "system", "content": "Be exact."},
                {"role": "user", "content": "Inspect café.py"},
                {
                    "role": "assistant",
                    "content": "Opening file.",
                    "tool_calls": [
                        {
                            "id": "cf_call_1",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"path": "café.py"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "cf_call_1",
                    "name": "read_file",
                    "content": "x = 1\n",
                },
                {"role": "user", "content": "Summarize it."},
            ],
        )

    @patch("harness.clients_cloudflare.urlopen")
    def test_structured_dict_response_serialized_cleanly(self, mock_urlopen):
        mock_urlopen.return_value = cf_native_response(
            response_text={"answer": 42}, prompt_tokens=50, completion_tokens=10
        )
        client = TargetClient("cloudflare", MODEL_ID)
        result = client.step("", PROMPT, [], 256)
        self.assertEqual(json.loads(result.text), {"answer": 42})

    @patch("harness.clients_cloudflare.urlopen")
    def test_panel_helper_make_and_call_cloudflare(self, mock_urlopen):
        mock_urlopen.return_value = cf_native_response(
            response_text="Panel answer.", prompt_tokens=60, completion_tokens=15
        )
        client = make_cloudflare_client()
        text, in_tok, out_tok = call_cloudflare(
            client,
            MODEL_ID,
            [{"role": "user", "content": "Hello"}],
            system="System note.",
            max_tokens=256,
            temperature=0.2,
        )
        self.assertEqual((text, in_tok, out_tok), ("Panel answer.", 60, 15))
        body = json.loads(mock_urlopen.call_args.args[0].data.decode("utf-8"))
        self.assertEqual(body["temperature"], 0.2)
        self.assertEqual(body["max_tokens"], 256)

    @patch("harness.clients_cloudflare.urlopen")
    def test_call_cloudflare_rejects_empty_output(self, mock_urlopen):
        mock_urlopen.return_value = cf_native_response(
            response_text="   ", prompt_tokens=40, completion_tokens=0
        )
        client = make_cloudflare_client()
        with self.assertRaises(RuntimeError) as ctx:
            call_cloudflare(client, MODEL_ID, [{"role": "user", "content": "Hi"}])
        self.assertIn("empty visible output", str(ctx.exception))

    @patch("harness.clients_cloudflare.urlopen")
    def test_unsuccessful_envelope_raises_without_leaking_body(self, mock_urlopen):
        mock_urlopen.return_value = http_json(
            {
                "result": None,
                "success": False,
                "errors": [{"code": 7000, "message": "PRIVATE_PROMPT_OR_SECRET"}],
                "messages": [],
            }
        )
        client = TargetClient("cloudflare", MODEL_ID)
        with self.assertRaises(RuntimeError) as ctx:
            client.step("Sys", PROMPT, [], 256)
        msg = str(ctx.exception)
        self.assertIn("7000", msg)
        self.assertNotIn("PRIVATE_PROMPT_OR_SECRET", msg)

    @patch("harness.clients_cloudflare.urlopen")
    def test_http_errors_and_retries_do_not_leak_secrets(self, mock_urlopen):
        err_429 = HTTPError(
            "https://api.cloudflare.com/client/v4/...",
            429,
            "Too Many Requests",
            hdrs={},  # type: ignore[arg-type]
            fp=io.BytesIO(b"rate limit test-cf-secret-token"),
        )
        mock_urlopen.side_effect = [err_429, cf_native_response(response_text="OK")]
        with patch("harness.retry.time.sleep"):
            raw = _post_json(
                "https://api.cloudflare.com/client/v4/accounts/0123456789abcdef0123456789abcdef/ai/run/@cf/meta/llama-3",
                {"messages": []},
                api_token="test-cf-secret-token",
                timeout=30.0,
                context="test",
            )
        self.assertTrue(raw["success"])
        self.assertEqual(mock_urlopen.call_count, 2)

    @patch("harness.clients_cloudflare.urlopen")
    def test_http_504_maps_to_gateway_timeout_error(self, mock_urlopen):
        err_504 = HTTPError(
            "https://api.cloudflare.com/client/v4/...",
            504,
            "Gateway Timeout",
            hdrs={},  # type: ignore[arg-type]
            fp=io.BytesIO(b"secret body"),
        )
        mock_urlopen.side_effect = err_504
        with patch("harness.retry.time.sleep"), self.assertRaises(RuntimeError) as ctx:
            _post_json(
                "https://api.cloudflare.com/client/v4/accounts/0123456789abcdef0123456789abcdef/ai/run/@cf/meta/llama-3",
                {"messages": []},
                api_token="test-cf-secret-token",
                timeout=30.0,
                context="test",
            )
        self.assertIn("504", str(ctx.exception))
        self.assertNotIn("secret body", str(ctx.exception))

    def test_no_redirect_refuses_forwarding_credentials(self):
        handler = _NoRedirect()
        self.assertIsNone(
            handler.redirect_request(None, None, 302, "Found", {}, "https://evil.test")
        )

    def test_validation_rejects_missing_or_malformed_config(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(RuntimeError):
            CloudflareWorkersAIChat()
        with (
            patch.dict(
                os.environ, {"CLOUDFLARE_ACCOUNT_ID": "0123456789abcdef"}, clear=True
            ),
            self.assertRaises(RuntimeError),
        ):
            CloudflareWorkersAIChat()
        with self.assertRaises(ValueError):
            CloudflareWorkersAIChat(
                account_id="../bad", api_token="tok"
            )
        with self.assertRaises(ValueError):
            CloudflareWorkersAIChat(
                account_id="0123456789abcdef",
                api_token="tok",
                api_base="http://api.cloudflare.com/client/v4",
            )
        with self.assertRaises(ValueError):
            CloudflareWorkersAIChat(
                account_id="0123456789abcdef",
                api_token="tok",
                api_base="https://user:pass@api.cloudflare.com/client/v4",
            )
        client = CloudflareWorkersAIChat()
        for bad_model in ("", "../etc/passwd", "@cf/meta/../x", "@cf/meta/model?q=1", "/leading"):
            with self.assertRaises(ValueError):
                client.build_url(bad_model)

    def test_custom_https_base_url_supported(self):
        client = CloudflareWorkersAIChat(
            api_base="https://gateway.ai.cloudflare.com/v1/custom/"
        )
        self.assertEqual(
            client.build_url("@cf/qwen/qwen2.5-coder-32b-instruct"),
            "https://gateway.ai.cloudflare.com/v1/custom/accounts/"
            "0123456789abcdef0123456789abcdef/ai/run/"
            "@cf/qwen/qwen2.5-coder-32b-instruct",
        )


if __name__ == "__main__":
    unittest.main()
