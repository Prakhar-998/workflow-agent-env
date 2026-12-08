"""Play one episode and print it:

    python -m workflow_env decay_refresh_briefs --seed 1 --agent scripted
    python -m workflow_env weekly_slack_summary --agent gemini:MODEL_NAME"""
from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from .agents import Agent, AnswerEverything, DoNothing, LLMAgent, ScriptedAgent
from .agents.providers import ProviderError, Retrying, WorkClock
from .env import WorkflowEnv
from .runner import run_episode
from .tasks import load_tasks

HAND_WRITTEN = {"scripted": ScriptedAgent, "do-nothing": DoNothing, "answer-everything": AnswerEverything}


def make_agent(name: str, clock: WorkClock, min_interval_s: float = 0) -> Agent:
    """`scripted`, `do-nothing`, `answer-everything` or `gemini:<model>`."""
    if name in HAND_WRITTEN:
        return HAND_WRITTEN[name]()
    provider, _, model = name.partition(":")
    if provider == "gemini" and model:
        from .agents.providers.gemini import GeminiProvider  # only needs the SDK when it's used
        return LLMAgent(Retrying(GeminiProvider(model), clock, min_interval_s=min_interval_s))
    raise ValueError(f"unknown agent {name!r}; use {', '.join(HAND_WRITTEN)} or gemini:<model>")


def _short(value: object, limit: int = 300) -> str:
    text = json.dumps(value, ensure_ascii=False)
    return text if len(text) <= limit else text[:limit] + "…"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m workflow_env", description="Play one episode and print it.")
    parser.add_argument("task", choices=list(load_tasks()))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--agent", default="scripted")
    parser.add_argument("--min-interval", type=float, default=0, help="seconds between model calls")
    args = parser.parse_args(argv)
    clock = WorkClock()
    try:
        agent = make_agent(args.agent, clock, args.min_interval)
        run = run_episode(WorkflowEnv(now=clock), agent, args.task, args.seed)
    except (ValueError, ProviderError) as e:
        print(f"error: {e}")
        return 2
    print(run.prompt)
    for i, step in enumerate(run.steps, 1):
        if step.action.note:
            print(f"\n   {step.action.note}")
        print(f"\n{i}. {step.action.tool} {_short(step.action.arguments)}\n   -> {_short(step.result)}")
    if run.grade is None:
        print(f"\nnot graded: {run.error}")
        return 2
    print(f"\nreward {run.grade.reward:.2f} ({run.end_reason}), {run.usage.model_calls} model calls, "
          f"{run.usage.input_tokens} tokens in, {run.usage.output_tokens} out")
    for check in (*run.grade.subgoals, *run.grade.violations):
        print(f"  {check.score:.2f}  {check.check}: {check.detail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
