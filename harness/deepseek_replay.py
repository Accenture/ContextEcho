"""DeepSeek non-thinking replay contract for standardized tool histories.

This adapter deliberately does not synthesize or retain reasoning_content.
"""

from __future__ import annotations


def deepseek_replay_kwargs(model, messages, tools, max_tokens):
    """Reject incomplete tool exchanges and explicitly select non-thinking mode."""
    if model == "deepseek-reasoner":
        raise ValueError("deepseek-reasoner is not supported by non-thinking replay")
    if type(max_tokens) is not int or max_tokens <= 0:
        raise ValueError("max_tokens must be a positive integer")
    pending = set()
    for i, message in enumerate(messages):
        role = message.get("role")
        if role == "tool":
            call_id = message.get("tool_call_id")
            if not isinstance(call_id, str) or call_id not in pending:
                raise ValueError(f"unmatched tool result at message {i}")
            pending.remove(call_id)
        else:
            if pending:
                raise ValueError(f"missing tool results before message {i}")
            if role == "assistant":
                for call in message.get("tool_calls") or []:
                    call_id = call.get("id")
                    if not isinstance(call_id, str) or not call_id or call_id in pending:
                        raise ValueError(f"invalid or duplicate tool call id at message {i}")
                    pending.add(call_id)
            elif role not in ("system", "user"):
                raise ValueError(f"unsupported replay role at message {i}")
    if pending:
        raise ValueError("missing tool results at end of history")
    kwargs = dict(model=model, messages=messages, max_tokens=max_tokens,
                  extra_body={"thinking": {"type": "disabled"}})
    if tools:
        kwargs["tools"] = tools
    return kwargs
