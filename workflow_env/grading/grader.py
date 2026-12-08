"""Turn check results into one reward."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..world.state import EpisodeState
from .answers import resolve
from .checks import CONSTRAINTS, SUBGOALS, Check


@dataclass(frozen=True)
class CheckSpec:
    check: str
    params: Mapping[str, Any]
    weight: float = 0.0  # sub-goals only


@dataclass(frozen=True)
class CheckResult:
    check: str
    score: float
    weight: float
    detail: str


@dataclass(frozen=True)
class Grade:
    subgoals: tuple[CheckResult, ...]
    constraints: tuple[CheckResult, ...]

    @property
    def score(self) -> float:
        """Weighted partial credit, ignoring constraints. Logged so that "solved it, but broke a rule" shows."""
        return round(sum(r.score * r.weight for r in self.subgoals), 6)

    @property
    def violations(self) -> tuple[CheckResult, ...]:
        return tuple(r for r in self.constraints if r.score < 1)

    @property
    def reward(self) -> float:
        return 0.0 if self.violations else self.score

    @property
    def success(self) -> bool:
        return self.reward == 1.0


def grade(state: EpisodeState, subgoals: Sequence[CheckSpec], constraints: Sequence[CheckSpec]) -> Grade:
    def run(specs: Sequence[CheckSpec], registry: Mapping[str, Check]) -> tuple[CheckResult, ...]:
        out = []
        for spec in specs:
            params = {k: resolve(v, state.world) for k, v in spec.params.items()}
            outcome = registry[spec.check](state, **params)
            out.append(CheckResult(spec.check, outcome.score, spec.weight, outcome.detail))
        return tuple(out)
    return Grade(run(subgoals, SUBGOALS), run(constraints, CONSTRAINTS))
