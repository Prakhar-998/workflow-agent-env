"""One JSON object per episode, one per line.

A record holds every action, so an episode can be replayed and graded again later without calling a model."""
from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from ..env import WorkflowEnv
from ..grading import Grade, JudgeResult, grade
from ..tasks import Task
from ..types import Action
from ..world import EpisodeState
from .episode import Trajectory

VERSION = 1
Record = dict[str, Any]
Key = tuple[str, str, int]  # agent, task, seed


class ReplayError(ValueError):
    """The record doesn't match the current tasks."""


def key_of(record: Mapping[str, Any]) -> Key:
    return record["agent"], record["task"], record["seed"]


def grade_fields(result: Grade | None) -> Record:
    if result is None:
        return {"reward": None, "score": None, "success": None, "subgoals": [], "violations": []}
    return {"reward": result.reward, "score": result.score, "success": result.success,
            "subgoals": [{"check": r.check, "weight": r.weight, "score": r.score, "detail": r.detail}
                         for r in result.subgoals],
            "violations": [{"check": r.check, "detail": r.detail} for r in result.violations]}


def to_record(run: Trajectory, tier: int, started_at: str, judged: JudgeResult | None = None) -> Record:
    return {
        "version": VERSION, "agent": run.agent, "task": run.task_id, "tier": tier, "seed": run.seed,
        "started_at": started_at, "world": run.world, "prompt": run.prompt,
        "steps": [{"tool": s.action.tool, "arguments": s.action.arguments, "note": s.action.note, "result": s.result}
                  for s in run.steps],
        "end_reason": run.end_reason, "error": run.error, "too_long": run.too_long,
        **grade_fields(run.grade),
        "judge": None if judged is None else {"verdicts": dict(judged.verdicts), "error": judged.error},
        "input_tokens": run.usage.input_tokens, "output_tokens": run.usage.output_tokens,
        "model_calls": run.usage.model_calls}


def append_record(path: Path, record: Record) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def drop_partial_line(path: Path) -> None:
    """Remove a last line that was cut off when a run was killed."""
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        path.write_bytes(data[:data.rfind(b"\n") + 1])


def load_records(paths: Iterable[Path]) -> list[Record]:
    """The latest record of each episode. An API failure never replaces a graded result."""
    latest: dict[Key, Record] = {}
    for path in paths:
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                raise ValueError(f"{path}, line {number}: not valid JSON") from None
            if record.get("version") != VERSION:
                raise ValueError(f"{path}, line {number}: unknown record version {record.get('version')}")
            old = latest.get(key_of(record))
            if old is None or record["error"] is None or old["error"] is not None:
                latest[key_of(record)] = record
    return list(latest.values())


def replay(record: Record, tasks: Mapping[str, Task]) -> tuple[EpisodeState, Grade]:
    """Run the recorded actions again. The tools are deterministic, so this rebuilds the exact final state."""
    env = WorkflowEnv(tasks, now=lambda: 0.0)
    if record["task"] not in tasks:
        raise ReplayError(f"there is no task {record['task']!r} any more")
    env.reset(record["task"], record["seed"])
    if env.state.world.fingerprint() != record["world"]:
        raise ReplayError(f"{record['task']} seed {record['seed']}: the generated data has changed since this run")
    # When the deadline ended the episode, the last action was never carried out.
    steps = record["steps"][:-1] if record["end_reason"] == "deadline" else record["steps"]
    for step in steps:
        result = env.step(Action(step["tool"], step["arguments"])).observation.result
        if result != step["result"]:
            raise ReplayError(f"{record['task']} seed {record['seed']}: {step['tool']} now gives a different result")
    task = tasks[record["task"]]
    return env.state, grade(env.state, task.subgoals, task.constraints)
