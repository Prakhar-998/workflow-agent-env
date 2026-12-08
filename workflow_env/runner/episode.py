"""Play one episode and record everything that happened."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from ..agents.base import Agent, Usage
from ..agents.providers.base import ProviderError, QuotaExhausted, RequestTooLarge
from ..env import WorkflowEnv
from ..grading import Grade
from ..types import Action


@dataclass(frozen=True)
class TrajectoryStep:
    action: Action
    result: Mapping[str, Any]


@dataclass
class Trajectory:
    task_id: str
    seed: int
    agent: str
    world: str  # fingerprint of the generated data
    prompt: str
    steps: list[TrajectoryStep] = field(default_factory=list)
    end_reason: str = ""
    grade: Grade | None = None  # None if the episode couldn't be finished
    usage: Usage = Usage()
    error: str | None = None  # the API failed, so this episode says nothing about the agent
    too_long: bool = False  # the API failed because the conversation got too long for it


def run_episode(env: WorkflowEnv, agent: Agent, task_id: str, seed: int) -> Trajectory:
    observation = env.reset(task_id, seed)
    record = Trajectory(task_id, seed, agent.name, env.state.world.fingerprint(), observation.prompt or "")
    agent.start(task_id, observation, env.tool_specs)
    done = False
    try:
        while not done:
            action = agent.act(observation)
            observation, _, done, info = env.step(action)
            record.steps.append(TrajectoryStep(action, observation.result or {}))
            if done:
                record.end_reason, record.grade = info["end_reason"], info["grade"]
    except QuotaExhausted:
        raise  # no later episode would work either
    except ProviderError as e:
        record.end_reason, record.error = "provider_error", str(e)
        record.too_long = isinstance(e, RequestTooLarge)
    record.usage = agent.usage
    return record
