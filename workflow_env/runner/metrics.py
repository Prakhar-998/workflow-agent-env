"""Turn records into numbers per agent."""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

import yaml

from .records import Record


@dataclass(frozen=True)
class Price:
    """US dollars per million tokens."""
    input: float
    output: float


@dataclass(frozen=True)
class Summary:
    agent: str
    episodes: int             # graded ones
    unfinished: int           # couldn't run within the API plan's request limit; counted as not solved
    missing: int              # episodes that other agents finished and this one neither finished nor tried
    api_errors: int
    successes: int
    success_low: float        # 95% interval, over graded + unfinished episodes
    success_high: float
    reward: float
    score: float              # partial credit if broken constraints were ignored
    violation_rate: float     # share of episodes with a broken constraint
    steps: float
    tool_error_rate: float    # share of tool calls that returned an error
    tokens: float             # per episode, input and output
    cost_usd: float | None    # per episode; None if the price is unknown
    judge_score: float | None
    by_tier: Mapping[int, float]  # success rate, unfinished episodes included as not solved
    by_task: Mapping[str, float]

    @property
    def attempted(self) -> int:
        return self.episodes + self.unfinished

    @property
    def success_rate(self) -> float:
        """Over every episode the agent was given, so an episode it couldn't finish can't raise its score."""
        return self.successes / self.attempted


@dataclass(frozen=True)
class Shared:
    """One model's results on the episodes that every model finished."""
    agent: str
    episodes: int
    successes: int
    only_here: int  # solved by this model and no other
    reward: float


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a success rate. Unlike the textbook formula it still works at 0% and 100%."""
    p = successes / n
    centre, spread = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    scale = 1 + z * z / n
    return max(0.0, (centre - spread) / scale), min(1.0, (centre + spread) / scale)


def load_prices(path: Path) -> dict[str, Price]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {model: Price(float(p["input"]), float(p["output"])) for model, p in raw.items()}


def _tool_calls(record: Record) -> list[Record]:
    return [s for s in record["steps"] if s["tool"] != "submit"]


def _judge_scores(records: Sequence[Record]) -> list[float]:
    return [mean(r["judge"]["verdicts"].values()) for r in records if r["judge"] and not r["judge"]["error"]]


def _rates(records: Sequence[Record], field: str) -> dict[Any, float]:
    """Success rate per value of field. Records without a grade (unfinished) count as not solved."""
    groups = defaultdict(list)
    for r in records:
        groups[r[field]].append(bool(r["success"]))
    return {k: mean(groups[k]) for k in sorted(groups)}


def model_names(records: Sequence[Record]) -> list[str]:
    """The agents that call a model, in order of appearance. The others are hand-written."""
    return list(dict.fromkeys(r["agent"] for r in records if r["error"] is None and r["model_calls"]))


def compare_shared(records: Sequence[Record]) -> list[Shared]:
    """Compare models on equal terms. Empty if there are fewer than two or they have no finished episode in common."""
    models = model_names(records)
    played: dict[tuple[str, int], dict[str, Record]] = defaultdict(dict)
    for r in records:
        if r["error"] is None and r["agent"] in models:
            played[r["task"], r["seed"]][r["agent"]] = r
    common = [by_agent for by_agent in played.values() if len(by_agent) == len(models)]
    if len(models) < 2 or not common:
        return []
    out = [Shared(m, len(common), sum(e[m]["success"] for e in common),
                  sum(e[m]["success"] and sum(r["success"] for r in e.values()) == 1 for e in common),
                  mean(e[m]["reward"] for e in common)) for m in models]
    return sorted(out, key=lambda s: (-s.successes, -s.reward, s.agent))


def summarise(records: Sequence[Record], prices: Mapping[str, Price] | None = None) -> list[Summary]:
    """One summary per agent, best success rate first.

    Episodes that got too long for the API plan are unfinished: they count as not solved in success rates, and are
    left out of averages such as reward and steps, which need a graded episode. Other API failures are tried again
    by the runner, so they are counted but never averaged in.
    """
    graded: defaultdict[str, list[Record]] = defaultdict(list)
    too_long: defaultdict[str, dict[tuple[str, int], Record]] = defaultdict(dict)
    for r in records:
        if r["error"] is None:
            graded[r["agent"]].append(r)
        elif r.get("too_long"):
            too_long[r["agent"]][r["task"], r["seed"]] = r
    everything = {(r["task"], r["seed"]) for rs in graded.values() for r in rs}
    out = []
    for agent, rs in graded.items():
        done = {(r["task"], r["seed"]) for r in rs}
        unfinished = [r for key, r in too_long[agent].items() if key not in done]
        tried = done | {(r["task"], r["seed"]) for r in unfinished}
        wins, calls = sum(r["success"] for r in rs), [s for r in rs for s in _tool_calls(r)]
        low, high = wilson(wins, len(rs) + len(unfinished))
        tokens_in, tokens_out = mean(r["input_tokens"] for r in rs), mean(r["output_tokens"] for r in rs)
        price = (prices or {}).get(agent)
        cost = (tokens_in * price.input + tokens_out * price.output) / 1e6 if price else None
        if not any(r["model_calls"] for r in rs):
            cost = 0.0
        judged = _judge_scores(rs)
        out.append(Summary(
            agent=agent, episodes=len(rs), unfinished=len(unfinished), missing=len(everything - tried),
            api_errors=sum(r["agent"] == agent and r["error"] is not None for r in records),
            successes=wins, success_low=low, success_high=high,
            reward=mean(r["reward"] for r in rs), score=mean(r["score"] for r in rs),
            violation_rate=mean(bool(r["violations"]) for r in rs), steps=mean(len(r["steps"]) for r in rs),
            tool_error_rate=mean(not s["result"]["ok"] for s in calls) if calls else 0.0,
            tokens=tokens_in + tokens_out, cost_usd=cost, judge_score=mean(judged) if judged else None,
            by_tier=_rates([*rs, *unfinished], "tier"), by_task=_rates([*rs, *unfinished], "task")))
    return sorted(out, key=lambda s: (-s.success_rate, -s.reward, s.agent))
