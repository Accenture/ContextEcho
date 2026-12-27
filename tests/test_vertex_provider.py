"""Offline contract and parity tests for the Google Cloud Vertex AI adapter.

All tests use synthetic Vertex AI ``generateContent`` wire-format responses and
require no live GCP project, credentials, or network access.
"""
from __future__ import annotations

import io
import json
import os
import sys
import types
import unittest
from types import SimpleNamespace as NS
from typing import get_args
from unittest.mock import Mock, patch
from urllib.error import HTTPError

from harness.clients import ProviderName, TargetClient, TargetResponse, ToolCall
from harness.clients_vertex import (
    VertexAIChat,
    _NoRedirect,
    _post_json,
    call_vertex,
    make_vertex_client,
)

BASE_ENV = {
    "GOOGLE_CLOUD_PROJECT": "demo-gcp-project",
    "GOOGLE_CLOUD_LOCATION": "us-central1",
    "VERTEX_ACCESS_TOKEN": "test-gcp-token",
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
            {"type": "text", "text": "Checking file."},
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


def http_json(payload: dict) -> io.BytesIO:
    return io.BytesIO(json.dumps(payload).encode("utf-8"))


def vertex_response(
    parts: list[dict],
    *,
    finish_reason: str = "STOP",
    prompt_tokens: int = 92,
    candidates_tokens: int = 18,
) -> io.BytesIO:
    return http_json(
        {
            "candidates": [
                {
                    "content": {"role": "model", "parts": parts},
                    "finishReason": finish_reason,
                }
            ],
            "usageMetadata": {
                "promptTokenCount": prompt_tokens,
                "candidatesTokenCount": candidates_tokens,
                "totalTokenCount": prompt_tokens + candidates_tokens,
            },
        }
    )


class TestVertexAIProvider(unittest.TestCase):
    def setUp(self):
        self._env = patch.dict(os.environ, BASE_ENV, clear=True)
        self._env.start()
        self.addCleanup(self._env.stop)

    def test_provider_registered_in_literal(self):
        self.assertIn("vertex", get_args(ProviderName))

    @patch("harness.clients_vertex.urlopen")
    def test_regional_endpoint_text_only_and_cost_tracking(self, mock_urlopen):
        mock_urlopen.return_value = vertex_response([{"text": "All clear."}])
        tracker = Mock()
        client = TargetClient("vertex", "gemini-2.5-pro", tracker, "sess-v1")

        result = client.step("Be concise.", PROMPT, [], 512)

        self.assertEqual(
            result,
            TargetResponse(
                text="All clear.",
                tool_calls=[],
                stop_reason="stop",
                raw_usage={"input_tokens": 92, "output_tokens": 18},
            ),
        )
        req = mock_urlopen.call_args.args[0]
        self.assertEqual(
            req.full_url,
            "https://us-central1-aiplatform.googleapis.com/v1/projects/demo-gcp-project"
            "/locations/us-central1/publishers/google/models/gemini-2.5-pro:generateContent",
        )
        self.assertEqual(req.get_header("Authorization"), "Bearer test-gcp-token")
        body = json.loads(req.data.decode("utf-8"))
        self.assertEqual(body["systemInstruction"], {"parts": [{"text": "Be concise."}]})
        self.assertEqual(body["generationConfig"], {"maxOutputTokens": 512})
        self.assertNotIn("tools", body)
        self.assertEqual(
            body["contents"],
            [{"role": "user", "parts": [{"text": "Inspect café.py"}]}],
        )
        tracker.log.assert_called_once_with(
            session_id="sess-v1",
            role="target",
            model_id="gemini-2.5-pro",
            input_tokens=92,
            output_tokens=18,
        )

    @patch("harness.clients_vertex.urlopen")
    def test_global_location_and_custom_endpoint_override(self, mock_urlopen):
        os.environ["GOOGLE_CLOUD_LOCATION"] = "global"
        mock_urlopen.return_value = vertex_response([{"text": "Global OK"}])

        client = TargetClient("vertex", "gemini-2.5-flash")
        self.assertEqual(client.step("", PROMPT, [], 256).text, "Global OK")
        req = mock_urlopen.call_args.args[0]
        self.assertEqual(
            req.full_url,
            "https://aiplatform.googleapis.com/v1/projects/demo-gcp-project"
            "/locations/global/publishers/google/models/gemini-2.5-flash:generateContent",
        )
        body = json.loads(req.data.decode("utf-8"))
        self.assertNotIn("systemInstruction", body)

        os.environ["VERTEX_API_ENDPOINT"] = "https://custom-vertex.example.com/"
        mock_urlopen.return_value = vertex_response([{"text": "Custom OK"}])
        TargetClient("vertex", "gemini-2.5-flash").step("", PROMPT, [], 256)
        self.assertTrue(
            mock_urlopen.call_args.args[0].full_url.startswith(
                "https://custom-vertex.example.com/v1/projects/"
            )
        )

    @patch("harness.clients_vertex.urlopen")
    def test_adc_token_acquisition_and_refresh(self, mock_urlopen):
        os.environ.pop("VERTEX_ACCESS_TOKEN")
        mock_urlopen.side_effect = lambda *_a, **_kw: vertex_response([{"text": "ADC OK"}])

        class FakeCreds:
            def __init__(self):
                self.valid = False
                self.token = None
                self.refreshes = 0

            def refresh(self, _request):
                self.refreshes += 1
                self.token = f"adc-token-{self.refreshes}"
                self.valid = True

        creds = FakeCreds()
        google_mod = types.ModuleType("google")
        auth_mod = types.ModuleType("google.auth")
        transport_mod = types.ModuleType("google.auth.transport")
        requests_mod = types.ModuleType("google.auth.transport.requests")
        auth_mod.default = lambda scopes=None: (creds, "demo-gcp-project")  # type: ignore[attr-defined]
        requests_mod.Request = object  # type: ignore[attr-defined]
        google_mod.auth = auth_mod  # type: ignore[attr-defined]
        auth_mod.transport = transport_mod  # type: ignore[attr-defined]
        transport_mod.requests = requests_mod  # type: ignore[attr-defined]

        fake_modules = {
            "google": google_mod,
            "google.auth": auth_mod,
            "google.auth.transport": transport_mod,
            "google.auth.transport.requests": requests_mod,
        }
        with patch.dict(sys.modules, fake_modules):
            client = TargetClient("vertex", "gemini-2.5-pro")
            client.step("System", PROMPT, [], 256)
            # Reuse cached valid token on second call
            client.step("System", PROMPT, [], 256)
            # Expire token and verify refresh happens on third call
            creds.valid = False
            client.step("System", PROMPT, [], 256)

        auth_headers = [
            call.args[0].get_header("Authorization")
            for call in mock_urlopen.call_args_list
        ]
        self.assertEqual(
            auth_headers,
            ["Bearer adc-token-1", "Bearer adc-token-1", "Bearer adc-token-2"],
        )
        self.assertEqual(creds.refreshes, 2)

    @patch("harness.clients_vertex.urlopen")
    def test_missing_adc_and_token_raises_clear_error(self, mock_urlopen):
        os.environ.pop("VERTEX_ACCESS_TOKEN")
        with patch.dict(sys.modules, {"google": None, "google.auth": None}):
            client = TargetClient("vertex", "gemini-2.5-pro")
            with self.assertRaisesRegex(RuntimeError, "VERTEX_ACCESS_TOKEN"):
                client.step("System", PROMPT, [], 256)
        mock_urlopen.assert_not_called()

    @patch("harness.clients_vertex.urlopen")
    def test_multi_turn_tool_round_trip_parallel_calls_and_error_result(self, mock_urlopen):
        mock_urlopen.side_effect = [
            vertex_response(
                [
                    {"thought": True, "text": "Internal reasoning should stay hidden."},
                    {"text": "Checking files."},
                    {"functionCall": {"name": "read_file", "args": {"path": "café.py"}}},
                    {"functionCall": {"id": "explicit_id_2", "name": "read_file", "args": {"path": "b.py"}}},
                ],
                finish_reason="STOP",
            ),
            vertex_response([{"text": "x is 1; b.py was missing."}], finish_reason="STOP"),
        ]
        tracker = Mock()
        client = TargetClient("vertex", "gemini-2.5-pro", tracker, "sess-tools")

        turn1 = client.step("System", PROMPT, TOOLS, 512)
        self.assertEqual(turn1.text, "Checking files.")
        self.assertEqual(turn1.stop_reason, "tool_use")
        self.assertEqual(
            turn1.tool_calls,
            [
                ToolCall("vertex_call_1_read_file", "read_file", {"path": "café.py"}),
                ToolCall("explicit_id_2", "read_file", {"path": "b.py"}),
            ],
        )

        continuation_with_error = CONTINUATION[:-1] + [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "call_read_1",
                        "content": "permission denied",
                        "is_error": True,
                    },
                    {"type": "text", "text": "Handle the error."},
                ],
            }
        ]
        turn2 = client.step("System", continuation_with_error, TOOLS, 512)
        self.assertEqual(turn2.text, "x is 1; b.py was missing.")
        self.assertEqual(turn2.tool_calls, [])
        self.assertEqual(tracker.log.call_count, 2)

        body2 = json.loads(mock_urlopen.call_args_list[1].args[0].data.decode("utf-8"))
        self.assertEqual(
            [c["role"] for c in body2["contents"]],
            ["user", "model", "user"],
        )
        self.assertEqual(
            body2["contents"][1]["parts"],
            [
                {"text": "Checking file."},
                {"functionCall": {"name": "read_file", "args": {"path": "café.py"}}},
            ],
        )
        self.assertEqual(
            body2["contents"][2]["parts"],
            [
                {
                    "functionResponse": {
                        "name": "read_file",
                        "response": {"error": "permission denied"},
                    }
                },
                {"text": "Handle the error."},
            ],
        )
        self.assertEqual(
            body2["tools"],
            [
                {
                    "functionDeclarations": [
                        {
                            "name": "read_file",
                            "description": "Read a workspace file",
                            "parameters": TOOLS[0]["input_schema"],
                        }
                    ]
                }
            ],
        )

    @patch("harness.clients_vertex.urlopen")
    def test_cross_provider_parity_with_anthropic(self, mock_urlopen):
        mock_urlopen.return_value = vertex_response(
            [
                {"text": "Looking"},
                {
                    "functionCall": {
                        "id": "call_read_1",
                        "name": "read_file",
                        "args": {"path": "café.py"},
                    }
                },
            ],
            finish_reason="STOP",
            prompt_tokens=120,
            candidates_tokens=30,
        )
        vertex_res = TargetClient("vertex", "gemini-2.5-pro").step(
            "Help", PROMPT, TOOLS, 512
        )

        fake_anth_sdk = Mock()
        fake_anth_sdk.Anthropic.return_value.messages.create.return_value = NS(
            content=[
                NS(type="text", text="Looking"),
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

        self.assertEqual(vertex_res, anth_res)

    def test_configuration_validation(self):
        os.environ.pop("GOOGLE_CLOUD_PROJECT")
        with self.assertRaisesRegex(RuntimeError, "GOOGLE_CLOUD_PROJECT"):
            TargetClient("vertex", "gemini-2.5-pro")

        os.environ["GOOGLE_CLOUD_PROJECT"] = "../bad-project"
        with self.assertRaisesRegex(ValueError, "project"):
            TargetClient("vertex", "gemini-2.5-pro")

        os.environ["GOOGLE_CLOUD_PROJECT"] = "demo-gcp-project"
        os.environ["VERTEX_API_ENDPOINT"] = "http://insecure.googleapis.com"
        with self.assertRaisesRegex(ValueError, "HTTPS"):
            TargetClient("vertex", "gemini-2.5-pro")

        os.environ["VERTEX_API_ENDPOINT"] = "https://user:pass@aiplatform.googleapis.com"
        with self.assertRaisesRegex(ValueError, "HTTPS"):
            TargetClient("vertex", "gemini-2.5-pro")

    @patch("harness.clients_vertex.urlopen")
    def test_invalid_inputs_and_unresolved_tool_result_never_send(self, mock_urlopen):
        bad_model = TargetClient("vertex", "../evil-model")
        with self.assertRaisesRegex(ValueError, "model_id"):
            bad_model.step("System", PROMPT, [], 128)

        client = TargetClient("vertex", "gemini-2.5-pro")
        with self.assertRaisesRegex(ValueError, "image"):
            client.step(
                "System",
                [{"role": "user", "content": [{"type": "image", "source": "x"}]}],
                [],
                128,
            )

        with self.assertRaisesRegex(ValueError, "functionResponse name"):
            client.step(
                "System",
                [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "unknown_id",
                                "content": "ok",
                            }
                        ],
                    }
                ],
                TOOLS,
                128,
            )
        mock_urlopen.assert_not_called()

    @patch("harness.clients_vertex.urlopen")
    def test_malformed_response_blocked_prompt_and_missing_usage_rejected(self, mock_urlopen):
        client = TargetClient("vertex", "gemini-2.5-pro")

        # Prompt blocked / no candidates
        mock_urlopen.return_value = http_json(
            {"candidates": [], "promptFeedback": {"blockReason": "SAFETY"}}
        )
        with self.assertRaisesRegex(RuntimeError, "SAFETY"):
            client.step("System", PROMPT, [], 128)

        # Missing usageMetadata
        mock_urlopen.return_value = http_json(
            {"candidates": [{"content": {"parts": [{"text": "hi"}]}, "finishReason": "STOP"}]}
        )
        with self.assertRaises(KeyError):
            client.step("System", PROMPT, [], 128)

        # Unknown output part
        mock_urlopen.return_value = vertex_response([{"executableCode": {"code": "1+1"}}])
        with self.assertRaisesRegex(ValueError, "Unsupported Vertex AI output part"):
            client.step("System", PROMPT, [], 128)

        # Non-object functionCall args
        mock_urlopen.return_value = vertex_response(
            [{"functionCall": {"name": "read_file", "args": ["not-an-object"]}}]
        )
        with self.assertRaisesRegex(TypeError, "non-object"):
            client.step("System", PROMPT, TOOLS, 128)

    @patch("harness.clients_vertex.urlopen")
    def test_http_retry_and_no_secret_leak_on_permanent_error(self, mock_urlopen):
        mock_urlopen.side_effect = HTTPError(
            "https://us-central1-aiplatform.googleapis.com", 403, "secret-body", {}, None
        )
        with self.assertRaisesRegex(RuntimeError, "^Vertex AI HTTP 403$"):
            _post_json(
                "https://us-central1-aiplatform.googleapis.com/v1/test",
                {},
                bearer_token="test-gcp-token",
            )
        self.assertEqual(mock_urlopen.call_count, 1)

        mock_urlopen.reset_mock()
        mock_urlopen.side_effect = [
            HTTPError("https://us-central1-aiplatform.googleapis.com", 429, "quota", {}, None),
            HTTPError("https://us-central1-aiplatform.googleapis.com", 503, "unavailable", {}, None),
            http_json({"ok": True}),
        ]
        with patch("harness.retry.time.sleep"):
            self.assertEqual(
                _post_json(
                    "https://us-central1-aiplatform.googleapis.com/v1/test",
                    {},
                    bearer_token="test-gcp-token",
                ),
                {"ok": True},
            )
        self.assertEqual(mock_urlopen.call_count, 3)

    def test_redirect_blocked_to_protect_bearer_token(self):
        self.assertIsNone(
            _NoRedirect().redirect_request(
                None, None, 302, "", {}, "https://attacker.example/steal"
            )
        )

    @patch("harness.clients_vertex.urlopen")
    def test_panel_extension_call_vertex_helper(self, mock_urlopen):
        mock_urlopen.return_value = vertex_response(
            [{"thought": True, "text": "hidden"}, {"text": "Panel reply"}],
            prompt_tokens=60,
            candidates_tokens=14,
        )
        client = make_vertex_client()
        self.assertIsInstance(client, VertexAIChat)
        text, in_tok, out_tok = call_vertex(
            client,
            "gemini-2.5-pro",
            [{"role": "user", "content": "Hello"}],
            system="You are helpful.",
            max_output_tokens=1024,
            temperature=0.0,
        )
        self.assertEqual((text, in_tok, out_tok), ("Panel reply", 60, 14))
        body = json.loads(mock_urlopen.call_args.args[0].data.decode("utf-8"))
        self.assertEqual(
            body["generationConfig"], {"maxOutputTokens": 1024, "temperature": 0.0}
        )

        # Empty visible output (e.g., thoughts consumed budget) raises RuntimeError
        mock_urlopen.return_value = vertex_response(
            [{"thought": True, "text": "only thinking"}]
        )
        with self.assertRaisesRegex(RuntimeError, "empty visible output"):
            call_vertex(client, "gemini-2.5-pro", [{"role": "user", "content": "Hi"}])


if __name__ == "__main__":
    unittest.main()
