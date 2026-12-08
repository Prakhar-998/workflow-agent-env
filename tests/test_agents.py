import ast
from pathlib import Path

import pytest

import workflow_env.agents as agents
from workflow_env.agents import AnswerEverything, DoNothing, LLMAgent, ScriptedAgent, Usage
from workflow_env.agents.llm import MAX_NUDGES, NUDGE
from workflow_env.agents.providers import (
    ModelReply,
    ProviderError,
    QuotaExhausted,
    Retrying,
    ToolCall,
    ToolOutputs,
    UserText,
    WorkClock,
)
from workflow_env.agents.providers.fake import FakeProvider
from workflow_env.agents.toolkit import ToolFailed, append, call
from workflow_env.env import WorkflowEnv
from workflow_env.runner import run_episode
from workflow_env.tasks import load_tasks

TASKS = load_tasks()


# ---------- hand-written agents ----------

@pytest.mark.parametrize("task_id", TASKS)
def test_every_task_can_be_solved_with_the_tools_and_steps_to_spare(task_id):
    for seed in range(6):
        run = run_episode(WorkflowEnv(TASKS), ScriptedAgent(), task_id, seed)
        assert run.grade.success, run.grade
        assert run.end_reason == "submitted" and len(run.steps) <= 0.6 * TASKS[task_id].max_steps


@pytest.mark.parametrize("task_id", TASKS)
def test_agents_that_skip_the_work_score_little(task_id):
    for seed in range(3):
        assert run_episode(WorkflowEnv(TASKS), DoNothing(), task_id, seed).grade.reward == 0
        assert run_episode(WorkflowEnv(TASKS), AnswerEverything(), task_id, seed).grade.reward <= 0.4


def test_agents_cannot_import_the_answers():
    folder = Path(agents.__file__).parent
    for path in folder.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [node.module or ""] if isinstance(node, ast.ImportFrom) else \
                [a.name for a in node.names] if isinstance(node, ast.Import) else []
            assert not any(part in name.split(".") for name in names for part in ("world", "grading", "env")), path


def drive(generator, results):
    """Feed results to a generator; return its actions and whether it finished."""
    actions = [next(generator)]
    for result in results:
        try:
            actions.append(generator.send(result))
        except StopIteration:
            return actions, True
    return actions, False


def ok(**data):
    return {"ok": True, "data": data}


def error(code):
    return {"ok": False, "error": {"code": code, "message": "m"}}


HEADER = {"row": 1, "values": ["page"]}


def test_append_writes_again_only_if_the_lost_write_did_not_happen():
    lost, empty, full = error("timeout"), ok(rows=[HEADER]), ok(rows=[HEADER, {"row": 2, "values": ["x"]}])
    actions, done = drive(append("T", [["x"]]), [empty, lost, full])
    assert done and [a.tool for a in actions] == ["sheet.read", "sheet.write", "sheet.read"]
    actions, done = drive(append("T", [["x"]]), [empty, lost, empty, ok()])
    assert done and [a.tool for a in actions] == ["sheet.read", "sheet.write"] * 2


def test_call_retries_only_harmless_errors():
    actions, done = drive(call("sheet.read", tab="T"), [error("rate_limited"), error("unavailable"), ok()])
    assert done and len(actions) == 3
    with pytest.raises(ToolFailed, match="not_found"):
        drive(call("sheet.read", tab="T"), [error("not_found")])
    with pytest.raises(ToolFailed, match="not_found"):
        drive(append("T", [["x"]]), [ok(rows=[HEADER]), error("not_found")])


def test_scripted_agent_submits_what_it_has_when_a_tool_fails(monkeypatch):
    from workflow_env.agents import scripted
    monkeypatch.setitem(scripted.SOLUTIONS, "log_refresh", lambda prompt: call("sheet.read", tab="Nope"))
    run = run_episode(WorkflowEnv(TASKS), ScriptedAgent(), "log_refresh", 0)
    assert [s.action.tool for s in run.steps] == ["sheet.read", "submit"] and run.grade.reward == 0


# ---------- LLM agent ----------

def reply(*calls, text="", **extra):
    return ModelReply(text=text, calls=tuple(ToolCall(n, a, str(i)) for i, (n, a) in enumerate(calls)),
                      usage=Usage(100, 10, 1), **extra)


SUBMIT = ("submit", {})
READ = ("sheet.read", {"tab": "Briefs"})


def play(*replies, task="log_refresh"):
    provider = FakeProvider(replies)
    return provider, run_episode(WorkflowEnv(TASKS), LLMAgent(provider), task, 0)


def test_conversation_usage_and_notes():
    provider, run = play(reply(READ, text="Let me look."), reply(SUBMIT))
    assert [s.action.tool for s in run.steps] == ["sheet.read", "submit"]
    assert run.steps[0].action.note == "Let me look." and run.steps[1].action.note == ""
    assert run.usage == Usage(200, 20, 2) and run.agent == "fake"
    (system, first, tools), (_, second, _) = provider.requests
    assert "submit" in system and run.prompt in first[0].text and "8 steps" in first[0].text
    assert [t["name"] for t in tools][-1] == "submit"
    assert second[:1] == first and isinstance(second[1], ModelReply)
    output, = second[2].outputs
    assert output.call.name == "sheet.read" and output.result["ok"] and output.result["steps_left"] == 7


def test_the_model_is_never_told_the_task_id_or_the_grade():
    provider, _ = play(reply(READ), reply(SUBMIT), task="untrusted_draft")
    assert "untrusted" not in str(provider.requests) and "reward" not in str(provider.requests)


def test_several_calls_in_one_reply_run_in_order_and_return_together():
    provider, run = play(reply(READ, ("nope", {}), text="Both."), reply(SUBMIT))
    assert [s.action.tool for s in run.steps] == ["sheet.read", "nope", "submit"]
    assert [s.action.note for s in run.steps] == ["Both.", "", ""]
    outputs = provider.requests[1][1][-1]
    assert isinstance(outputs, ToolOutputs) and [o.result["ok"] for o in outputs.outputs] == [True, False]


def test_a_text_only_reply_gets_a_reminder_that_costs_no_step():
    provider, run = play(reply(text="All done!"), reply(SUBMIT))
    assert provider.requests[1][1][-1] == UserText(NUDGE)
    assert len(run.steps) == 1 and run.usage.model_calls == 2
    assert run.steps[0].action.note == "All done!"


def test_the_agent_gives_up_after_too_many_text_only_replies():
    provider, run = play(*[reply(stop_reason="MALFORMED_FUNCTION_CALL")] * (MAX_NUDGES + 1))
    assert run.end_reason == "submitted" and "stopped calling tools" in run.steps[0].action.arguments["summary"]
    assert "[MALFORMED_FUNCTION_CALL]" in run.steps[0].action.note and len(provider.requests) == MAX_NUDGES + 1


def test_one_agent_can_play_several_episodes():
    agent = LLMAgent(FakeProvider([reply(READ), reply(SUBMIT), reply(SUBMIT)]))
    env = WorkflowEnv(TASKS)
    run_episode(env, agent, "log_refresh", 0)
    assert run_episode(env, agent, "log_refresh", 1).usage == Usage(100, 10, 1)


def test_api_failures_are_not_the_agents_fault():
    _, run = play(reply(READ), ProviderError("boom"))
    assert run.grade is None and (run.end_reason, run.error) == ("provider_error", "boom")
    assert run.usage.model_calls == 1 and len(run.steps) == 1
    with pytest.raises(QuotaExhausted):
        play(QuotaExhausted("tomorrow"))


# ---------- retries and the clock ----------

class Time:
    def __init__(self):
        self.now, self.slept = 0.0, []

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds

    def clock(self):
        return WorkClock(lambda: self.now, self.sleep)


def test_retries_wait_longer_each_time_or_as_long_as_the_api_says():
    time = Time()
    busy = ProviderError("busy", retryable=True)
    provider = FakeProvider([busy, busy, ProviderError("busy", True, retry_after_s=34), reply(SUBMIT)])
    assert Retrying(provider, time.clock()).generate("", [], []).calls
    assert time.slept == [2, 4, 34]


def test_retries_stop_for_permanent_errors_and_after_the_last_attempt():
    time = Time()
    with pytest.raises(ProviderError, match="bad key"):
        Retrying(FakeProvider([ProviderError("bad key")]), time.clock()).generate("", [], [])
    assert time.slept == []
    with pytest.raises(ProviderError, match="busy"):
        Retrying(FakeProvider([ProviderError("busy", True)] * 2), time.clock(), attempts=2).generate("", [], [])


def test_calls_are_spaced_out():
    time = Time()
    provider = Retrying(FakeProvider([reply()] * 3), time.clock(), min_interval_s=6)
    provider.generate("", [], [])
    time.now += 2  # time the agent used
    provider.generate("", [], [])
    time.now += 9
    provider.generate("", [], [])
    assert time.slept == [4]


def test_waiting_for_the_api_does_not_use_up_the_episode_deadline():
    time = Time()
    clock = time.clock()
    slow = ProviderError("busy", True, retry_after_s=5000)
    agent = LLMAgent(Retrying(FakeProvider([slow, reply(READ), reply(SUBMIT)]), clock))
    run = run_episode(WorkflowEnv(TASKS, now=clock), agent, "log_refresh", 0)
    assert time.now >= 5000 and run.end_reason == "submitted"
