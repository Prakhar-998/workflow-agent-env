"""Run many episodes, save each one as it finishes, and continue where an earlier run stopped."""
from __future__ import annotations

import datetime as dt
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ..agents.base import Agent
from ..agents.providers.base import Provider, ProviderError, QuotaExhausted, UserText
from ..env import WorkflowEnv
from ..grading import JudgeResult, judge
from ..tasks import Task
from .episode import run_episode
from .records import append_record, drop_partial_line, key_of, load_records, to_record


@dataclass
class RunReport:
    finished: int = 0
    skipped: int = 0   # already in the file
    api_errors: int = 0
    stopped: dict[str, str] = field(default_factory=dict)  # agent -> why it can't continue now


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _judge(env: WorkflowEnv, rubric: str, provider: Provider) -> JudgeResult:
    try:
        return judge(env.state, rubric, lambda prompt: provider.generate("", [UserText(prompt)], []).text)
    except ProviderError as e:  # the episode is done and paid for, so keep it without a verdict
        return JudgeResult({}, error=str(e))


def run_many(agents: Sequence[Agent], tasks: Mapping[str, Task], task_ids: Sequence[str], seeds: Sequence[int],
             out: Path, env: WorkflowEnv, judge_provider: Provider | None = None,
             log: Callable[[str], None] = print, now: Callable[[], str] = _utc_now) -> RunReport:
    """Play every agent on every task and seed.

    The seed loop is outermost and the agent loop innermost. If the run stops early, all agents have played
    almost the same episodes, so they can still be compared."""
    out.parent.mkdir(parents=True, exist_ok=True)
    existing = []
    if out.exists():
        drop_partial_line(out)
        existing = load_records([out])
    # API failures are tried again, except when the conversation got too long: that would waste the quota every time.
    done = {key_of(r): r["world"] for r in existing if r["error"] is None or r.get("too_long")}
    report = RunReport()
    for seed in seeds:
        for task_id in task_ids:
            for agent in agents:
                if agent.name in report.stopped:
                    continue
                key = (agent.name, task_id, seed)
                if key in done:
                    if done[key] != tasks[task_id].world(seed).fingerprint():
                        raise ValueError(f"{out} has results for an older version of {task_id}; use a new file")
                    report.skipped += 1
                    continue
                started = now()
                try:
                    run = run_episode(env, agent, task_id, seed)
                except QuotaExhausted as e:
                    report.stopped[agent.name] = str(e)
                    log(f"{agent.name}: stopped, {e}")
                    continue
                rubric = tasks[task_id].judge
                judged = _judge(env, rubric, judge_provider) if judge_provider and rubric and run.grade else None
                append_record(out, to_record(run, tasks[task_id].tier, started, judged))
                if run.grade is None:
                    report.api_errors += 1
                    log(f"{agent.name} {task_id} seed {seed}: API error, not graded: {run.error}")
                else:
                    report.finished += 1
                    log(f"{agent.name} {task_id} seed {seed}: reward {run.grade.reward:.2f}, {len(run.steps)} steps")
    return report
