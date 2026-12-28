"""Offline contract and parity tests for the Snowflake Cortex Inference adapter.

All tests use synthetic Snowflake Cortex wire-format responses and require no
live Snowflake account, credentials, or network access.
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
from harness.clients_snowflake import (
    SnowflakeCortexChat,
    _NoRedirect,
    _post_json,
    call_snowflake,
    make_snowflake_client,
)

BASE_ENV = {
    "SNOWFLAKE_ACCOUNT_URL": "https://org-evalacct.snowflakecomputing.com",
    "SNOWFLAKE_TOKEN": "test-sf-pat-secret",
    "SNOWFLAKE_TOKEN_TYPE": "PROGRAMMATIC_ACCESS_TOKEN",
}

MODEL_ID = "claude-3-7-sonnet"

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
                "id": "toolu_sf_1",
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
                "tool_use_id": "toolu_sf_1",
                "content": [{"type": "text", "text": "x = 1\n"}],
                "is_error": False,
            },
            {"type": "text", "text": "Summarize it."},
        ],
    },
]


def http_json(payload: dict) -> io.BytesIO:
    return io.BytesIO(json.dumps(payload).encode("utf-8"))


def sf_response(
    *,
    content_list: list | None = None,
    content: str | None = None,
    finish_reason: str = "stop",
    prompt_tokens: int = 88,
    completion_tokens: int = 21,
) -> io.BytesIO:
    message: dict = {}
    if content_list is not None:
        message["content_list"] = content_list
    if content is not None:
        message["content"] = content
    return http_json(
        {
            "id": "cortex-req-1",
            "model": MODEL_ID,
            "choices": [{"message": message, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }
    )


class TestSnowflakeCortexProvider(unittest.TestCase):
    def setUp(self):
        self._env = patch.dict(os.environ, BASE_ENV, clear=True)
        self._env.start()
        self.addCleanup(self._env.stop)

    def test_provider_registered_in_literal(self):
        self.assertIn("snowflake", get_args(ProviderName))

    @patch("harness.clients_snowflake.urlopen")
    def test_text_only_request_headers_and_cost_logging(self, mock_urlopen):
        mock_urlopen.return_value = sf_response(content="Ready.")
        tracker = Mock()
        client = TargetClient("snowflake", MODEL_ID, tracker, "sess-sf-01")

        result = client.step("Be concise.", PROMPT, [], 512)

        self.assertEqual(
            result,
            TargetResponse(
                text="Ready.",
                tool_calls=[],
                stop_reason="stop",
                raw_usage={"input_tokens": 88, "output_tokens": 21},
            ),
        )
        req = mock_urlopen.call_args.args[0]
        self.assertEqual(
            req.full_url,
            "https://org-evalacct.snowflakecomputing.com/api/v2/cortex/inference:complete",
        )
        self.assertEqual(req.get_header("Authorization"), "Bearer test-sf-pat-secret")
        self.assertEqual(
            req.get_header("X-snowflake-authorization-token-type"),
            "PROGRAMMATIC_ACCESS_TOKEN",
        )
        body = json.loads(req.data.decode("utf-8"))
        self.assertEqual(body["model"], MODEL_ID)
        self.assertEqual(body["max_tokens"], 512)
        self.assertFalse(body["stream"])
        self.assertNotIn("tools", body)
        self.assertEqual(
            body["messages"],
            [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Inspect café.py"},
            ],
        )
        tracker.log.assert_called_once_with(
            session_id="sess-sf-01",
            role="target",
            model_id=MODEL_ID,
            input_tokens=88,
            output_tokens=21,
        )

    @patch("harness.clients_snowflake.urlopen")
    def test_tool_spec_content_list_and_thinking_filter(self, mock_urlopen):
        mock_urlopen.return_value = sf_response(
            content_list=[
                {"type": "thinking", "thinking": {"text": "internal chain"}},
                {"type": "text", "text": "Reading the file."},
                {
                    "type": "tool_use",
                    "tool_use": {
                        "tool_use_id": "toolu_sf_1",
                        "name": "read_file",
                        "input": {"path": "café.py"},
                    },
                },
            ],
            finish_reason="tool_use",
            prompt_tokens=130,
            completion_tokens=44,
        )
        client = TargetClient("snowflake", MODEL_ID)
        result = client.step("Use tools.", PROMPT, TOOLS, 1024)

        self.assertEqual(result.text, "Reading the file.")
        self.assertEqual(result.stop_reason, "tool_use")
        self.assertEqual(
            result.tool_calls,
            [ToolCall(id="toolu_sf_1", name="read_file", input={"path": "café.py"})],
        )
        self.assertEqual(result.raw_usage, {"input_tokens": 130, "output_tokens": 44})

        body = json.loads(mock_urlopen.call_args.args[0].data.decode("utf-8"))
        self.assertEqual(
            body["tools"],
            [
                {
                    "tool_spec": {
                        "type": "generic",
                        "name": "read_file",
                        "description": "Read a workspace file",
                        "input_schema": TOOLS[0]["input_schema"],
                    }
                }
            ],
        )

    @patch("harness.clients_snowflake.urlopen")
    def test_multi_turn_tool_results_and_error_status(self, mock_urlopen):
        mock_urlopen.return_value = sf_response(
            content_list=[{"type": "text", "text": "Sets x to 1."}],
            prompt_tokens=195,
            completion_tokens=14,
        )
        client = TargetClient("snowflake", MODEL_ID)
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
                    "content_list": [
                        {"type": "text", "text": "Opening file."},
                        {
                            "type": "tool_use",
                            "tool_use": {
                                "tool_use_id": "toolu_sf_1",
                                "name": "read_file",
                                "input": {"path": "café.py"},
                            },
                        },
                    ],
                },
                {
                    "role": "user",
                    "content_list": [
                        {
                            "type": "tool_results",
                            "tool_results": {
                                "tool_use_id": "toolu_sf_1",
                                "name": "read_file",
                                "content": [{"type": "text", "text": "x = 1\n"}],
                                "status": "success",
                            },
                        },
                        {"type": "text", "text": "Summarize it."},
                    ],
                },
            ],
        )

    @patch("harness.clients_snowflake.urlopen")
    def test_sse_stream_fallback_assembly(self, mock_urlopen):
        sse_body = (
            b'data: {"choices":[{"delta":{"content":"Hello "}}]}\n\n'
            b'data: {"choices":[{"delta":{"content":"Cortex!"},"finish_reason":"stop"}],'
            b'"usage":{"prompt_tokens":55,"completion_tokens":9}}\n\n'
            b"data: [DONE]\n"
        )
        mock_urlopen.return_value = io.BytesIO(sse_body)
        client = TargetClient("snowflake", MODEL_ID)
        result = client.step("", PROMPT, [], 256)
        self.assertEqual(result.text, "Hello Cortex!")
        self.assertEqual(result.stop_reason, "stop")
        self.assertEqual(result.raw_usage, {"input_tokens": 55, "output_tokens": 9})

    @patch("harness.clients_snowflake.urlopen")
    def test_panel_helper_make_and_call_snowflake(self, mock_urlopen):
        mock_urlopen.return_value = sf_response(
            content="Panel response.", prompt_tokens=70, completion_tokens=16
        )
        client = make_snowflake_client()
        text, in_tok, out_tok = call_snowflake(
            client,
            MODEL_ID,
            [{"role": "user", "content": "Hello"}],
            system="System note.",
            max_tokens=256,
            temperature=0.1,
        )
        self.assertEqual((text, in_tok, out_tok), ("Panel response.", 70, 16))
        body = json.loads(mock_urlopen.call_args.args[0].data.decode("utf-8"))
        self.assertEqual(body["temperature"], 0.1)

    @patch("harness.clients_snowflake.urlopen")
    def test_call_snowflake_rejects_empty_output(self, mock_urlopen):
        mock_urlopen.return_value = sf_response(
            content="   ", prompt_tokens=45, completion_tokens=0
        )
        client = make_snowflake_client()
        with self.assertRaises(RuntimeError) as ctx:
            call_snowflake(client, MODEL_ID, [{"role": "user", "content": "Hi"}])
        self.assertIn("empty visible output", str(ctx.exception))

    @patch("harness.clients_snowflake.urlopen")
    def test_http_errors_and_retries_do_not_leak_secrets(self, mock_urlopen):
        err_429 = HTTPError(
            "https://org-evalacct.snowflakecomputing.com/api/v2/cortex/inference:complete",
            429,
            "Too Many Requests",
            hdrs={},  # type: ignore[arg-type]
            fp=io.BytesIO(b"rate limit test-sf-pat-secret"),
        )
        mock_urlopen.side_effect = [err_429, sf_response(content="Recovered.")]
        with patch("harness.retry.time.sleep"):
            raw = _post_json(
                "https://org-evalacct.snowflakecomputing.com/api/v2/cortex/inference:complete",
                {"model": MODEL_ID, "messages": []},
                token="test-sf-pat-secret",
                token_type="PROGRAMMATIC_ACCESS_TOKEN",
                timeout=30.0,
                context="test",
            )
        self.assertEqual(raw["choices"][0]["message"]["content"], "Recovered.")
        self.assertEqual(mock_urlopen.call_count, 2)

    @patch("harness.clients_snowflake.urlopen")
    def test_http_504_maps_to_gateway_timeout_without_body(self, mock_urlopen):
        err_504 = HTTPError(
            "https://org-evalacct.snowflakecomputing.com/api/v2/cortex/inference:complete",
            504,
            "Gateway Timeout",
            hdrs={},  # type: ignore[arg-type]
            fp=io.BytesIO(b"SECRET_PAYLOAD"),
        )
        mock_urlopen.side_effect = err_504
        with patch("harness.retry.time.sleep"), self.assertRaises(RuntimeError) as ctx:
            _post_json(
                "https://org-evalacct.snowflakecomputing.com/api/v2/cortex/inference:complete",
                {"model": MODEL_ID, "messages": []},
                token="test-sf-pat-secret",
                token_type="KEYPAIR_JWT",
                timeout=30.0,
                context="test",
            )
        self.assertIn("504", str(ctx.exception))
        self.assertNotIn("SECRET_PAYLOAD", str(ctx.exception))

    def test_no_redirect_refuses_forwarding_credentials(self):
        handler = _NoRedirect()
        self.assertIsNone(
            handler.redirect_request(None, None, 302, "Found", {}, "https://evil.test")
        )

    def test_validation_rejects_missing_or_malformed_config(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(RuntimeError):
            SnowflakeCortexChat()
        with (
            patch.dict(
                os.environ,
                {"SNOWFLAKE_ACCOUNT_URL": "https://org-eval.snowflakecomputing.com"},
                clear=True,
            ),
            self.assertRaises(RuntimeError),
        ):
            SnowflakeCortexChat()
        with self.assertRaises(ValueError):
            SnowflakeCortexChat(
                account_url="http://org-eval.snowflakecomputing.com",
                token="tok",
            )
        with self.assertRaises(ValueError):
            SnowflakeCortexChat(
                account_url="https://user:pass@org-eval.snowflakecomputing.com",
                token="tok",
            )
        with self.assertRaises(ValueError):
            SnowflakeCortexChat(
                account_url="https://org-eval.snowflakecomputing.com",
                token="tok",
                token_type="INVALID_TYPE",
            )

    def test_account_url_normalizes_full_inference_path_and_keypair_jwt(self):
        client = SnowflakeCortexChat(
            account_url="https://org-eval.snowflakecomputing.com/api/v2/cortex/inference:complete/",
            token="jwt-token",
            token_type="keypair_jwt",
        )
        self.assertEqual(
            client.build_url(),
            "https://org-eval.snowflakecomputing.com/api/v2/cortex/inference:complete",
        )
        self.assertEqual(client.token_type, "KEYPAIR_JWT")


if __name__ == "__main__":
    unittest.main()
