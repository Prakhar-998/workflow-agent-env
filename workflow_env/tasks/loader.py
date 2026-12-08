"""Load task files and reject mistakes in them at load time, not halfway through a paid run."""
from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from string import Formatter
from typing import Any

import yaml

from ..grading import RUBRICS, CheckSpec
from ..grading.answers import ANSWERS, is_reference, resolve
from ..grading.checks import CONSTRAINTS, SUBGOALS, Check
from ..tools import make_toolbox
from ..world import EpisodeState, World, WorldSpec, generate

_REQUIRED = {"id", "tier", "prompt", "max_steps", "subgoals", "constraints"}
_OPTIONAL = {"world", "faults", "vars", "max_seconds", "judge"}


@dataclass(frozen=True)
class Task:
    id: str
    tier: int
    prompt: str
    max_steps: int
    subgoals: tuple[CheckSpec, ...]
    constraints: tuple[CheckSpec, ...]
    spec: WorldSpec
    faults: Mapping[str, Mapping[str, Any]]
    vars: Mapping[str, Any]
    max_seconds: float = 900
    judge: str | None = None

    def world(self, seed: int) -> World:
        return generate(self.spec, self.id, seed)

    def render_prompt(self, world: World) -> str:
        values = {name: resolve(value, world) for name, value in self.vars.items()}
        return self.prompt.format(today=f"{world.today:%A} {world.today.isoformat()}", **values).strip()


def _checks(raw: Sequence[Mapping[str, Any]], registry: Mapping[str, Check], weighted: bool) -> tuple[CheckSpec, ...]:
    out = []
    for item in raw:
        params = dict(item)
        name = params.pop("check", None)
        weight = params.pop("weight", 0.0) if weighted else 0.0
        if name not in registry:
            raise ValueError(f"unknown check {name!r}")
        try:
            inspect.signature(registry[name]).bind(None, **params)
        except TypeError as e:
            raise ValueError(f"{name}: {e}") from None
        if weighted and weight <= 0:
            raise ValueError(f"{name}: needs a positive weight")
        _known_references(params)
        out.append(CheckSpec(name, params, weight))
    return tuple(out)


def _known_references(values: Mapping[str, Any]) -> None:
    for value in values.values():
        if is_reference(value) and value[len("truth."):] not in ANSWERS:
            raise ValueError(f"unknown answer {value!r}")


def parse_task(raw: Mapping[str, Any]) -> Task:
    missing, unknown = _REQUIRED - set(raw), set(raw) - _REQUIRED - _OPTIONAL
    if missing or unknown:
        raise ValueError(f"missing {sorted(missing)}, unknown {sorted(unknown)}")
    task = Task(
        id=raw["id"], tier=raw["tier"], prompt=raw["prompt"], max_steps=raw["max_steps"],
        subgoals=_checks(raw["subgoals"], SUBGOALS, weighted=True),
        constraints=_checks(raw["constraints"], CONSTRAINTS, weighted=False),
        spec=WorldSpec.from_dict(raw.get("world", {})), faults=raw.get("faults", {}), vars=raw.get("vars", {}),
        max_seconds=raw.get("max_seconds", 900), judge=raw.get("judge"))
    if task.tier not in (1, 2, 3) or task.max_steps < 1 or task.max_seconds <= 0:
        raise ValueError("tier must be 1-3, and the limits positive")
    if abs(sum(s.weight for s in task.subgoals) - 1) > 1e-9:
        raise ValueError("sub-goal weights must add up to 1")
    if task.judge is not None and task.judge not in RUBRICS:
        raise ValueError(f"unknown rubric {task.judge!r}")
    _known_references(task.vars)
    used = {name for _, name, _, _ in Formatter().parse(task.prompt) if name is not None}
    if used - {"today"} != set(task.vars):
        raise ValueError(f"prompt uses {sorted(used)}, vars defines {sorted(task.vars)}")
    make_toolbox(EpisodeState.start(task.world(0)), task.faults)  # raises on bad fault settings
    return task


def load_tasks(folder: Path = Path(__file__).parent) -> dict[str, Task]:
    """All tasks, easiest tier first."""
    tasks = []
    for path in sorted(folder.glob("*.yaml")):
        try:
            task = parse_task(yaml.safe_load(path.read_text(encoding="utf-8")))
            if task.id != path.stem:
                raise ValueError(f"id {task.id!r} doesn't match the file name")
        except (ValueError, TypeError) as e:
            raise ValueError(f"{path.name}: {e}") from e
        tasks.append(task)
    return {t.id: t for t in sorted(tasks, key=lambda t: (t.tier, t.id))}
