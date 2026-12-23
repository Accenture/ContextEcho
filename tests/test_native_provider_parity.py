"""Offline contract parity: synthetic HTTP responses, no API keys or live calls."""
import io
import json
import os
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.parse import parse_qs

from harness.clients import TargetClient, TargetResponse, ToolCall
from harness.clients_native import _NoRedirect, _post

ENV = {
    "DASHSCOPE_API_KEY": "test-dash-key",
    "WATSONX_API_KEY": "test-iam-key",
    "WATSONX_URL": "https://us-south.ml.cloud.ibm.com",
    "WATSONX_PROJECT_ID": "fictional-project",
}
TOOLS = [{"name": "read", "description": "Read a fixture",
          "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}}]
CALL = {"id": "read-123", "type": "function",
        "function": {"name": "read", "arguments": '{"path": "例.txt"}'}}
PROMPT = [{"role": "user", "content": [{"type": "text", "text": "Read 例.txt"}]}]
CONTINUATION = PROMPT + [
    {"role": "assistant", "content": [{"type": "tool_use", "id": "read-123",
                                       "name": "read", "input": {"path": "例.txt"}}]},
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "read-123",
                                 "content": "fixture result"}, {"type": "text", "text": "Report it."}]},
]
CHOICE1 = {"message": {"content": None, "tool_calls": [CALL]}, "finish_reason": "tool_calls"}
CHOICE2 = {"message": {"content": "fixture result"}, "finish_reason": "stop"}
USAGE = {"input_tokens": 90, "output_tokens": 12}
EXPECTED1 = TargetResponse("", [ToolCall("read-123", "read", {"path": "例.txt"})],
                           "tool_calls", USAGE)
EXPECTED2 = TargetResponse("fixture result", [], "stop", USAGE)


def http_json(value):
    return io.BytesIO(json.dumps(value).encode())


class TestNativeProviders(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, ENV, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)

    @patch("harness.clients_native.urlopen")
    def test_dashscope_round_trip(self, urlopen):
        def response(choice):
            return http_json({"output": {"choices": [choice]}, "usage": USAGE})
        urlopen.side_effect = [response(CHOICE1), response(CHOICE2)]
        tracker = Mock()
        client = TargetClient("dashscope", "qwen-plus", tracker, "synthetic")
        self.assertEqual(client.step("System", PROMPT, TOOLS, 512), EXPECTED1)
        self.assertEqual(client.step("System", CONTINUATION, TOOLS, 512), EXPECTED2)
        req1, req2 = [call.args[0] for call in urlopen.call_args_list]
        self.assertEqual(req1.full_url, "https://dashscope-intl.aliyuncs.com/api/v1/services/aigc/text-generation/generation")
        self.assertEqual(req1.get_header("Authorization"), "Bearer test-dash-key")
        body = json.loads(req2.data)
        self.assertEqual(body["model"], "qwen-plus")
        self.assertEqual(body["parameters"], {
            "result_format": "message", "max_tokens": 512,
            "tools": [{"type": "function", "function": {
                "name": "read", "description": "Read a fixture", "parameters": TOOLS[0]["input_schema"]}}]})
        history = body["input"]["messages"]
        self.assertEqual([m["role"] for m in history], ["system", "user", "assistant", "tool", "user"])
        self.assertEqual(history[0]["content"], "System")
        self.assertEqual(history[1]["content"], "Read 例.txt")
        self.assertEqual(json.loads(history[2]["tool_calls"][0]["function"]["arguments"]), {"path": "例.txt"})
        self.assertEqual(history[3], {"role": "tool", "content": "fixture result", "tool_call_id": "read-123"})
        self.assertEqual(tracker.log.call_count, 2)
        tracker.log.assert_called_with(session_id="synthetic", role="target", model_id="qwen-plus", **USAGE)

    @patch("harness.clients_native.urlopen")
    def test_watsonx_round_trip_caches_iam_token(self, urlopen):
        def response(choice):
            return http_json({"choices": [choice], "usage": {"prompt_tokens": 90, "completion_tokens": 12}})
        urlopen.side_effect = [http_json({"access_token": "test-token", "expires_in": 3600}),
                               response(CHOICE1), response(CHOICE2)]
        tracker = Mock()
        client = TargetClient("watsonx", "ibm/granite", tracker, "synthetic")
        self.assertEqual(client.step("System", PROMPT, TOOLS, 512), EXPECTED1)
        self.assertEqual(client.step("System", CONTINUATION, TOOLS, 512), EXPECTED2)
        iam, first, second = [call.args[0] for call in urlopen.call_args_list]
        self.assertEqual(iam.full_url, "https://iam.cloud.ibm.com/identity/token")
        self.assertEqual(parse_qs(iam.data.decode()), {
            "grant_type": ["urn:ibm:params:oauth:grant-type:apikey"], "apikey": ["test-iam-key"]})
        self.assertEqual(second.full_url, "https://us-south.ml.cloud.ibm.com/ml/v1/text/chat?version=2024-05-31")
        self.assertEqual(first.get_header("Authorization"), second.get_header("Authorization"))
        self.assertEqual(second.get_header("Authorization"), "Bearer test-token")
        body = json.loads(second.data)
        self.assertEqual(body["model_id"], "ibm/granite")
        self.assertEqual(body["project_id"], "fictional-project")
        self.assertEqual(body["max_tokens"], 512)
        self.assertEqual(body["tools"][0]["function"]["parameters"], TOOLS[0]["input_schema"])
        history = body["messages"]
        self.assertEqual([m["role"] for m in history], ["system", "user", "assistant", "tool", "user"])
        self.assertEqual(history[0]["content"], [{"type": "text", "text": "System"}])
        self.assertEqual(history[3], {"role": "tool", "tool_call_id": "read-123",
                                     "content": [{"type": "text", "text": "fixture result"}]})
        self.assertEqual(tracker.log.call_count, 2)
        tracker.log.assert_called_with(session_id="synthetic", role="target", model_id="ibm/granite", **USAGE)

    @patch("harness.clients_native.urlopen")
    def test_expired_iam_token_is_refreshed(self, urlopen):
        choice = {"choices": [CHOICE2], "usage": {"prompt_tokens": 90, "completion_tokens": 12}}
        urlopen.side_effect = [http_json({"access_token": "old", "expires_in": 1}), http_json(choice),
                              http_json({"access_token": "new", "expires_in": 3600}), http_json(choice)]
        client = TargetClient("watsonx", "ibm/granite")
        client.step("System", PROMPT, [], 512)
        client.step("System", PROMPT, [], 512)
        self.assertEqual(urlopen.call_args_list[1].args[0].get_header("Authorization"), "Bearer old")
        self.assertEqual(urlopen.call_args_list[3].args[0].get_header("Authorization"), "Bearer new")

    @patch("harness.clients_native.urlopen")
    def test_text_only_no_tools(self, urlopen):
        urlopen.return_value = http_json({"output": {"choices": [CHOICE2]}, "usage": USAGE})
        self.assertEqual(TargetClient("dashscope", "qwen-plus").step("System", PROMPT, [], 512), EXPECTED2)
        self.assertNotIn("tools", json.loads(urlopen.call_args.args[0].data)["parameters"])

    def test_configuration_rejects_missing_key_and_ambiguous_scope(self):
        os.environ.pop("DASHSCOPE_API_KEY")
        with self.assertRaisesRegex(RuntimeError, "DASHSCOPE_API_KEY"):
            TargetClient("dashscope", "qwen-plus")
        os.environ["WATSONX_SPACE_ID"] = "another-scope"
        with self.assertRaisesRegex(RuntimeError, "exactly one"):
            TargetClient("watsonx", "ibm/granite")

    @patch("harness.clients_native.urlopen")
    def test_permanent_http_error_no_retry_or_leaked_body(self, urlopen):
        urlopen.side_effect = HTTPError("https://api.example.org", 401, "secret", {}, None)
        with self.assertRaisesRegex(RuntimeError, "^Provider HTTP 401$"):
            _post("https://api.example.org", {}, bearer="test-key")
        self.assertEqual(urlopen.call_count, 1)

    @patch("harness.clients_native.urlopen")
    def test_transient_http_error_retried(self, urlopen):
        urlopen.side_effect = [HTTPError("https://api.example.org", 429, "rate limit", {}, None),
                               http_json({"ok": True})]
        with patch("harness.retry.time.sleep"):
            self.assertEqual(_post("https://api.example.org", {}), {"ok": True})
        self.assertEqual(urlopen.call_count, 2)

    def test_transport_does_not_forward_credentials_on_redirect(self):
        self.assertIsNone(_NoRedirect().redirect_request(
            None, None, 302, "", {}, "https://example.org/other"))

    @patch("harness.clients_native.urlopen")
    def test_missing_usage_is_not_success(self, urlopen):
        urlopen.return_value = http_json({"output": {"choices": [CHOICE2]}})
        with self.assertRaises(KeyError):
            TargetClient("dashscope", "qwen-plus").step("System", PROMPT, [], 512)


if __name__ == "__main__":
    unittest.main()
