import inspect

import pytest
from trajectories import PASSING

from workflow_env.env import WorkflowEnv
from workflow_env.types import Action, Observation

READ = Action("sheet.read", {"tab": "Briefs"})


def test_reset_gives_the_prompt_and_step_gives_results():
    env = WorkflowEnv()
    first = env.reset("weekly_slack_summary", 0)
    assert "#seo-weekly" in first.prompt and "{" not in first.prompt and first.result is None
    obs, reward, done, info = env.step(READ)
    assert obs.result["ok"] and obs.prompt is None and obs.steps_left == first.steps_left - 1
    assert (reward, done, info) == (0, False, {})


def test_reward_only_comes_at_the_end():
    env = WorkflowEnv()
    env.reset("log_refresh", 0)
    assert env.step(PASSING["log_refresh"](env.state.world)[0]).reward == 0
    last = env.step(Action("submit", {"summary": "done"}))
    assert (last.reward, last.done, last.info["end_reason"]) == (1, True, "submitted")


def test_step_limit_ends_the_episode_and_finished_work_still_counts():
    env = WorkflowEnv()
    obs = env.reset("log_refresh", 0)
    env.step(PASSING["log_refresh"](env.state.world)[0])
    for _ in range(obs.steps_left - 1):
        last = env.step(READ)
    assert last.done and last.info["end_reason"] == "step_limit" and last.reward == 1
    assert last.observation.steps_left == 0 and last.observation.result["ok"]


def test_deadline_ends_the_episode_without_running_the_action():
    time = [0.0]
    env = WorkflowEnv(now=lambda: time[0])
    env.reset("log_refresh", 0)
    time[0] = 901
    last = env.step(PASSING["log_refresh"](env.state.world)[0])
    assert last.done and last.info["end_reason"] == "deadline" and last.reward == 0
    assert not env.state.writes


def test_agent_mistakes_use_a_step_and_harness_mistakes_raise():
    env = WorkflowEnv()
    with pytest.raises(RuntimeError, match="reset"):
        env.step(READ)
    steps = env.reset("log_refresh", 0).steps_left
    for bad in (Action("nope"), Action(None, None), Action("sheet.read", "Briefs")):
        steps -= 1
        obs = env.step(bad).observation
        assert not obs.result["ok"] and obs.steps_left == steps
    env.step(Action("submit"))
    with pytest.raises(RuntimeError):
        env.step(READ)
    with pytest.raises(KeyError):
        env.reset("no such task", 0)


def test_reset_starts_clean_and_repeats_exactly():
    env = WorkflowEnv()
    first = env.reset("fix_one_link", 3)
    start = env.state.world.fingerprint()
    env.step(Action("cms.update_draft", {"post_id": 501, "title": "changed"}))
    assert env.reset("fix_one_link", 3) == first
    assert env.state.world.fingerprint() == start and not env.state.writes
    assert env.state.posts[501].title != "changed"


def test_tool_specs_cover_every_action():
    specs = WorkflowEnv().tool_specs
    assert len(specs) == 7 and specs[-1]["name"] == "submit"
    assert all(set(s) == {"name", "description", "parameters"} for s in specs)


def test_observations_cannot_carry_grades():
    assert set(inspect.signature(Observation).parameters) == {"steps_left", "prompt", "result"}
