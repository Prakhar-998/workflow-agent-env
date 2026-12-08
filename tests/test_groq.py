"""The real Groq SDK with a fake network. No internet and no key."""
import json

import groq
import httpx
import pytest

from workflow_env.agents import LLMAgent, Usage
from workflow_env.agents.providers import ModelReply, ProviderError, QuotaExhausted, RequestTooLarge, UserText
from workflow_env.agents.providers.groq import GroqProvider
from workflow_env.env import WorkflowEnv
from workflow_env.runner import run_episode


def provider(*answers):
    """Each answer is (status, body, headers) or an exception. Requests are collected in `sent`."""
    queue, sent = list(answers), []

    def handle(request):
        sent.append(json.loads(request.content))
        answer = queue.pop(0)
        if isinstance(answer, Exception):
            raise answer
        status, body, headers = answer
        return httpx.Response(status, json=body, headers=headers)

    client = groq.Groq(api_key="test-value", max_retries=0,
                       http_client=httpx.Client(transport=httpx.MockTransport(handle)))
    return GroqProvider("m", client), sent


def reply(content=None, calls=(), finish="stop", **extra):
    message = {"role": "assistant", "content": content, **extra}
    if calls:
        message["tool_calls"] = [{"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": a}}
                                 for i, (n, a) in enumerate(calls)]
    return 200, {"id": "x", "object": "chat.completion", "created": 1, "model": "m",
                 "choices": [{"index": 0, "finish_reason": finish, "message": message}],
                 "usage": {"prompt_tokens": 50, "completion_tokens": 12, "total_tokens": 62}}, {}


def error(status, message="", headers=None, **extra):
    return status, {"error": {"message": message, **extra}}, headers or {}


def test_a_whole_episode():
    p, sent = provider(reply("Reading.", [("sheet.read", '{"tab": "Refresh Log"}'), ("sheet.nope", "{}")],
                             reasoning="hidden"), reply(calls=[("submit", "")]))
    run = run_episode(WorkflowEnv(), LLMAgent(p), "log_refresh", 0)
    assert [s.action.tool for s in run.steps] == ["sheet.read", "sheet.nope", "submit"]
    assert run.steps[0].result["ok"] and run.steps[0].action.note == "Reading."
    assert run.steps[1].result["error"]["code"] == "unknown_tool"  # answered by the environment
    assert run.usage == Usage(100, 24, 2)

    first, second = sent
    assert first["disable_tool_validation"] and len(first["tools"]) == 7
    assert first["tools"][0]["function"]["parameters"]["required"] == ["start_date", "end_date"]
    system, user, model, result, other = second["messages"]
    assert [m["role"] for m in second["messages"]] == ["system", "user", "assistant", "tool", "tool"]
    assert model["reasoning"] == "hidden" and model["tool_calls"][0]["id"] == result["tool_call_id"] == "c0"
    assert json.loads(result["content"])["ok"] and other["tool_call_id"] == "c1"


def test_broken_calls_are_the_models_mistake():
    failed = error(400, "Failed to call a function", code="tool_use_failed", failed_generation="<sheet.read")
    p, sent = provider(failed, reply(calls=[("sheet.read", "{oops")]), reply(calls=[("submit", "{}")]))
    run = run_episode(WorkflowEnv(), LLMAgent(p), "log_refresh", 0)
    assert run.error is None and [s.action.tool for s in run.steps] == ["submit"]
    assert "<sheet.read" in run.steps[0].action.note and "{oops" in run.steps[0].action.note
    assert "tool_calls" not in sent[-1]["messages"][-2]


def test_empty_replies_and_no_tools():
    p, sent = provider(reply(reasoning="only thoughts"), reply("x"))
    empty = p.generate("", [UserText("hi")], [])
    assert not empty.calls and not empty.text and empty.raw is None
    p.generate("", [UserText("hi"), empty, ModelReply("ok"), UserText("again")], [])
    assert [m["content"] for m in sent[1]["messages"]] == ["hi", "(no answer)", "ok", "again"]
    assert "tools" not in sent[1]


DAY, MINUTE = "in organization `org_secret` on tokens per day (TPD)", "`org_secret` on tokens per minute (TPM)"


@pytest.mark.parametrize("answer, kind, retryable, wait", [
    (error(429, MINUTE, {"retry-after": "12.5"}), ProviderError, True, 12.5),
    (error(429, DAY, {"retry-after": "2000"}), QuotaExhausted, False, None),
    (error(429, DAY), QuotaExhausted, False, None),
    (error(429, DAY, {"retry-after": "30"}), ProviderError, True, 30),
    (error(413, f"{MINUTE}: Limit 8000, Requested 12956"), RequestTooLarge, False, None),
    (error(413), RequestTooLarge, False, None),
    (error(503, "org_secret"), ProviderError, True, None),
    (error(400, "org_secret", code="bad"), ProviderError, False, None),
    ((500, "not an object", {}), ProviderError, True, None),
    (httpx.ConnectError("x"), ProviderError, True, None),
    (httpx.ReadTimeout("x"), ProviderError, True, None),
])
def test_errors(answer, kind, retryable, wait):
    with pytest.raises(ProviderError) as caught:
        provider(answer)[0].generate("s", [UserText("hi")], [])
    assert type(caught.value) is kind and "org_secret" not in str(caught.value)
    assert (caught.value.retryable, caught.value.retry_after_s) == (retryable, wait)


def test_key_comes_from_the_environment(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ProviderError, match="GROQ_API_KEY is not set"):
        GroqProvider("m")
    monkeypatch.setenv("GROQ_API_KEY", "test-value")
    assert GroqProvider("m").model == "m"
