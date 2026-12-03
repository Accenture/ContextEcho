"""Offline replay contract tests; no vendor network, credentials or model claims."""
import copy
import itertools

import pytest

from harness.deepseek_replay import deepseek_replay_kwargs


def assistant(*ids):
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": i, "type": "function", "function": {"name": "read", "arguments": "{}"}}
        for i in ids]}


def result(i):
    return {"role": "tool", "tool_call_id": i, "content": "ok"}


USER = {"role": "user", "content": "test"}
SYSTEM = {"role": "system", "content": "replay"}
TOOLS = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}]


def kwargs(messages, tools=TOOLS, model="deepseek-chat", max_tokens=128):
    return deepseek_replay_kwargs(model, messages, tools, max_tokens)


@pytest.mark.parametrize("model", ["deepseek-chat", "deepseek-flash", "deepseek-v4-pro"])
def test_wire_contract(model):
    messages = [SYSTEM, USER, assistant("a"), result("a")]
    before = copy.deepcopy(messages)
    request = kwargs(messages, model=model)
    assert request == {"model": model, "messages": before, "max_tokens": 128,
                       "extra_body": {"thinking": {"type": "disabled"}}, "tools": TOOLS}
    assert messages == before
    assert "max_completion_tokens" not in request


def test_no_empty_tools():
    assert "tools" not in kwargs([SYSTEM, USER], tools=[])


@pytest.mark.parametrize("budget", [0, -1, True, 1.5, "128"])
def test_budget(budget):
    with pytest.raises(ValueError, match="max_tokens"):
        kwargs([USER], max_tokens=budget)


def test_reasoner_fails_closed():
    with pytest.raises(ValueError, match="non-thinking"):
        kwargs([USER], model="deepseek-reasoner")


@pytest.mark.parametrize("history", [
    [result("a")], [assistant("a")], [assistant("a"), result("b")],
    [assistant("a", "a"), result("a")], [assistant(""), result("")],
    [assistant(None), result(None)], [assistant("a"), USER, result("a")],
    [assistant("a"), result("a"), result("a")], [assistant("a"), assistant("b"), result("b")],
    [assistant("a", "b"), result("a")], [{"role": "unknown"}],
])
def test_invalid_history(history):
    with pytest.raises(ValueError):
        kwargs(history)


@pytest.mark.parametrize("order", list(itertools.permutations(("a", "b", "c", "d"))))
def test_parallel_tool_order(order):
    kwargs([SYSTEM, USER, assistant("a", "b", "c", "d"), *map(result, order), USER])


@pytest.mark.parametrize("order", list(itertools.product(("a", "b", "c"), repeat=3)))
def test_exhaustive_result_pairing(order):
    history = [assistant("a", "b", "c"), *map(result, order)]
    if set(order) == {"a", "b", "c"}:
        kwargs(history)
    else:
        with pytest.raises(ValueError):
            kwargs(history)


def test_multiple_tool_rounds():
    kwargs([SYSTEM, USER, assistant("a"), result("a"), assistant("b", "c"),
            result("c"), result("b"), {"role": "assistant", "content": "done"}, USER])
