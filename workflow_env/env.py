"""The environment: reset(task_id, seed) and step(action)."""
from __future__ import annotations

import time
from collections.abc import Callable, Mapping

from .grading import grade
from .tasks import Task, load_tasks
from .tools import ALL_TOOLS, Toolbox, make_toolbox
from .tools.base import JSON, schema
from .types import Action, Observation, StepResult
from .world import EpisodeState

SUBMIT = "submit"


class WorkflowEnv:
    """Runs one episode at a time. For parallel episodes, use one instance each; they share nothing mutable."""

    def __init__(self, tasks: Mapping[str, Task] | None = None, now: Callable[[], float] = time.monotonic):
        self.tasks = dict(load_tasks() if tasks is None else tasks)
        self._now = now
        self._task: Task | None = None
        self._done = True

    @property
    def tool_specs(self) -> list[JSON]:
        """Name, description and JSON Schema of every action, in the form model APIs expect."""
        specs = [{"name": t.name, "description": t.description, "parameters": t.parameters} for t in ALL_TOOLS]
        return [*specs, {"name": SUBMIT, "description": "Finish the task. Call this once everything is done.",
                         "parameters": schema(summary={"type": "string", "description": "optional, not graded"})}]

    def reset(self, task_id: str, seed: int) -> Observation:
        task = self.tasks[task_id]
        world = task.world(seed)
        self.state = EpisodeState.start(world)
        self._tools: Toolbox = make_toolbox(self.state, task.faults)
        self._task, self._done = task, False
        self._steps_left = task.max_steps
        self._deadline = self._now() + task.max_seconds
        return Observation(self._steps_left, prompt=task.render_prompt(world))

    def step(self, action: Action) -> StepResult:
        if self._task is None or self._done:
            raise RuntimeError("call reset() first: there is no running episode")  # a harness bug, not an agent's
        if self._now() > self._deadline:
            return self._finish("deadline", {"ok": False, "error": {"code": "deadline", "message": "out of time"}})
        self._steps_left -= 1
        if action.tool == SUBMIT:
            return self._finish("submitted", {"ok": True, "data": {}})
        result = self._tools.call(action.tool, action.arguments).to_dict()
        if self._steps_left == 0:
            return self._finish("step_limit", result)
        return StepResult(Observation(self._steps_left, result=result), 0.0, False, {})

    def _finish(self, reason: str, result: JSON) -> StepResult:
        """Grade whatever state the episode ended in, however it ended."""
        assert self._task is not None
        self._done = True
        outcome = grade(self.state, self._task.subgoals, self._task.constraints)
        return StepResult(Observation(self._steps_left, result=result), outcome.reward, True,
                          {"end_reason": reason, "grade": outcome})
