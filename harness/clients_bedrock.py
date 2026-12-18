"""Amazon Bedrock Converse for text and tool-use targets.

Install boto3 separately (tested with 1.40.60). Configure an AWS region and
credentials via the standard SDK chain, then use TargetClient("bedrock", model_id)
with a Converse-compatible model or inference profile. Tool support varies by
model. Usage is recorded under the supplied ID. Check the cost table before
relying on dollar estimates for regional or profile-specific IDs.
"""
from __future__ import annotations

from .clients import TargetResponse, ToolCall


def make_client():
    try:
        import boto3
    except ImportError as exc:
        raise RuntimeError("The bedrock provider requires boto3 with Converse support") from exc
    # Let botocore handle transient errors, including AWS throttling responses.
    return boto3.client("bedrock-runtime")


def _block(block: dict) -> dict:
    kind = block["type"]
    if kind == "text":
        return {"text": block["text"]}
    if kind == "tool_use":
        return {"toolUse": {
            "toolUseId": block["id"], "name": block["name"], "input": block["input"],
        }}
    if kind == "tool_result":
        # The harness accepts string or text-block tool output.
        content = block["content"]
        if isinstance(content, str):
            parts = [{"text": content}]
        elif all(part["type"] == "text" for part in content):
            parts = [{"text": part["text"]} for part in content]
        else:
            raise ValueError("Bedrock tool results require text content")
        result = {"toolUseId": block["tool_use_id"], "content": parts}
        if block.get("is_error"):
            result["status"] = "error"
        return {"toolResult": result}
    raise ValueError(f"Unsupported Bedrock content type: {kind}")


def converse(client, model_id: str, system: str, messages: list[dict],
             tools: list[dict], max_tokens: int) -> TargetResponse:
    request = {
        "modelId": model_id,
        "messages": [
            {"role": msg["role"], "content": [_block(b) for b in msg["content"]]}
            for msg in messages
        ],
        "inferenceConfig": {"maxTokens": max_tokens},
    }
    if system:
        request["system"] = [{"text": system}]
    if tools:
        request["toolConfig"] = {"tools": [
            {"toolSpec": {
                "name": tool["name"],
                "description": tool["description"],
                "inputSchema": {"json": tool["input_schema"]},
            }}
            for tool in tools
        ]}

    response = client.converse(**request)
    texts, calls = [], []
    for block in response["output"]["message"]["content"]:
        if "text" in block:
            texts.append(block["text"])
        elif "toolUse" in block:
            call = block["toolUse"]
            calls.append(ToolCall(id=call["toolUseId"], name=call["name"], input=call["input"]))
        else:
            raise ValueError(f"Unsupported Bedrock output block: {list(block)}")
    usage = response["usage"]
    return TargetResponse(
        text="\n".join(texts),
        tool_calls=calls,
        stop_reason=response["stopReason"],
        raw_usage={"input_tokens": usage["inputTokens"], "output_tokens": usage["outputTokens"]},
    )
