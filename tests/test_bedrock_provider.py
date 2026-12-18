"""Offline parity and optional AWS SDK request validation. No AWS account needed."""
import os
import sys
import unittest
from types import SimpleNamespace as NS
from typing import get_args
from unittest.mock import Mock, patch

from harness.clients import ProviderName, TargetClient, TargetResponse, ToolCall


MODEL = "anthropic.claude-3-haiku-20240307-v1:0"
PROMPT = [{"role": "user", "content": [{"type": "text", "text": "Find 7"}]}]
TOOL = {"name": "find", "description": "Find an item", "input_schema": {
    "type": "object", "properties": {"id": {"type": "integer"}},
}}
CALL = {"toolUseId": "c1", "name": "find", "input": {"id": 7}}


def response(content, reason="end_turn"):
    return {
        "output": {"message": {"role": "assistant", "content": content}},
        "usage": {"inputTokens": 15, "outputTokens": 4, "totalTokens": 19},
        "stopReason": reason, "metrics": {"latencyMs": 1},
    }


class BedrockTest(unittest.TestCase):
    def setUp(self):
        self.sdk = Mock()
        self.runtime = self.sdk.client.return_value
        with patch.dict(sys.modules, {"boto3": self.sdk}):
            self.target = TargetClient("bedrock", MODEL)

    def test_optional_dependency(self):
        self.assertIn("bedrock", get_args(ProviderName))
        self.sdk.client.assert_called_once_with("bedrock-runtime")
        with patch.dict(sys.modules, {"boto3": None}):
            with self.assertRaisesRegex(RuntimeError, "boto3"):
                TargetClient("bedrock", MODEL)

    def test_text_only_and_usage(self):
        tracker = Mock()
        self.target.cost_tracker = tracker
        self.target.session_id = "s"
        self.runtime.converse.return_value = response([{"text": "one"}, {"text": "two"}])
        result = self.target.step("", PROMPT, [], 128)
        self.runtime.converse.assert_called_once_with(
            modelId=MODEL, inferenceConfig={"maxTokens": 128},
            messages=[{"role": "user", "content": [{"text": "Find 7"}]}],
        )
        self.assertEqual(result, TargetResponse(
            "one\ntwo", [], "end_turn", {"input_tokens": 15, "output_tokens": 4},
        ))
        tracker.log.assert_called_once_with(
            session_id="s", role="target", model_id=MODEL, input_tokens=15, output_tokens=4,
        )

    def test_anthropic_parity(self):
        sdk = Mock()
        with patch.dict(sys.modules, {"anthropic": sdk}), patch.dict(
            os.environ, {"ANTHROPIC_API_KEY": "test-only"},
        ):
            reference = TargetClient("anthropic", "test")
        sdk.Anthropic.return_value.messages.create.return_value = NS(
            content=[NS(type="text", text="Looking"), NS(
                type="tool_use", id="c1", name="find", input={"id": 7},
            )],
            stop_reason="tool_use", usage=NS(input_tokens=15, output_tokens=4),
        )
        self.runtime.converse.return_value = response(
            [{"text": "Looking"}, {"toolUse": CALL}], "tool_use",
        )
        actual = self.target.step("Help", PROMPT, [TOOL], 256)
        self.assertEqual(actual, reference.step("Help", PROMPT, [TOOL], 256))
        self.assertEqual(actual.tool_calls, [ToolCall("c1", "find", {"id": 7})])

    def test_successful_tool_result_blocks(self):
        self.runtime.converse.return_value = response([{"text": "Found"}])
        history = PROMPT + [
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "c1", "name": "find", "input": {"id": 7}},
            ]},
            {"role": "user", "content": [{
                "type": "tool_result", "tool_use_id": "c1",
                "content": [{"type": "text", "text": "match"}],
            }]},
        ]
        self.target.step("", history, [TOOL])
        sent = self.runtime.converse.call_args.kwargs["messages"][-1]
        self.assertEqual(sent["content"], [
            {"toolResult": {"toolUseId": "c1", "content": [{"text": "match"}]}},
        ])

    def test_unsupported_history_never_sent(self):
        with self.assertRaisesRegex(ValueError, "image"):
            self.target.step("", [{"role": "user", "content": [{"type": "image"}]}], [])
        self.runtime.converse.assert_not_called()

    def test_unknown_response_not_silently_scored(self):
        self.runtime.converse.return_value = response([{"SDK_UNKNOWN_MEMBER": {}}])
        with self.assertRaisesRegex(ValueError, "Unsupported Bedrock output"):
            self.target.step("", PROMPT, [])

    def test_converse_contract_with_botocore(self):
        try:
            import boto3
            from botocore.stub import Stubber
        except ImportError:
            self.skipTest("Install boto3 to validate the Converse SDK contract")
        runtime = boto3.client(
            "bedrock-runtime", region_name="us-east-1",
            aws_access_key_id="dummy", aws_secret_access_key="dummy",
        )
        self.target._client = runtime
        history = PROMPT + [
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "c1", "name": "find", "input": {"id": 7}},
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "c1", "content": "missing",
                 "is_error": True},
            ]},
        ]
        expected = {
            "modelId": MODEL, "system": [{"text": "Help"}],
            "inferenceConfig": {"maxTokens": 256},
            "messages": [
                {"role": "user", "content": [{"text": "Find 7"}]},
                {"role": "assistant", "content": [{"toolUse": CALL}]},
                {"role": "user", "content": [{"toolResult": {
                    "toolUseId": "c1", "content": [{"text": "missing"}], "status": "error",
                }}]},
            ],
            "toolConfig": {"tools": [{"toolSpec": {
                "name": "find", "description": "Find an item",
                "inputSchema": {"json": TOOL["input_schema"]},
            }}]},
        }
        with Stubber(runtime) as stub:
            stub.add_response("converse", response([{"text": "No match"}]), expected)
            result = self.target.step("Help", history, [TOOL], 256)
            self.assertEqual(result.text, "No match")
            stub.assert_no_pending_responses()
