"""Command line.

    python -m workflow_env play flaky_watchlist --seed 1
    python -m workflow_env run --agents scripted gemini:MODEL --seeds 100-102 --out runs/first.jsonl
    python -m workflow_env summary runs/first.jsonl
    python -m workflow_env report runs/first.jsonl --out results.html"""
from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from .agents import Agent, AnswerEverything, DoNothing, LLMAgent, ScriptedAgent
from .agents.providers import Provider, ProviderError, Retrying, WorkClock
from .env import WorkflowEnv
from .report import render
from .runner import LABELS, classify, load_records, replay, run_episode, run_many, summarise
from .runner.metrics import Summary, compare_shared, load_prices
from .runner.records import Record, grade_fields
from .runner.taxonomy import label_counts
from .tasks import Task, load_tasks

HAND_WRITTEN = {"scripted": ScriptedAgent, "do-nothing": DoNothing, "answer-everything": AnswerEverything}


def make_provider(name: str, clock: WorkClock, min_interval_s: float = 0) -> Provider:
    provider, _, model = name.partition(":")
    made: Provider
    if provider == "gemini" and model:
        from .agents.providers.gemini import GeminiProvider  # only needs the SDK when it's used
        made = GeminiProvider(model)
    elif provider == "groq" and model:
        from .agents.providers.groq import GroqProvider
        made = GroqProvider(model)
    else:
        raise ValueError(f"unknown agent {name!r}; use {', '.join(HAND_WRITTEN)}, gemini:<model> or groq:<model>")
    return Retrying(made, clock, min_interval_s=min_interval_s)


def make_agent(name: str, clock: WorkClock, min_interval_s: float = 0) -> Agent:
    if name in HAND_WRITTEN:
        return HAND_WRITTEN[name]()
    return LLMAgent(make_provider(name, clock, min_interval_s))


def parse_seeds(text: str) -> list[int]:
    """'3', '1,5' or '100-102'."""
    seeds: list[int] = []
    for part in text.split(","):
        first, dash, last = part.partition("-")
        seeds += range(int(first), int(last if dash else first) + 1)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError(f"bad seeds {text!r}")
    return seeds


def _short(value: object, limit: int = 300) -> str:
    text = json.dumps(value, ensure_ascii=False)
    return text if len(text) <= limit else text[:limit] + "…"


def play(args: argparse.Namespace) -> int:
    clock = WorkClock()
    agent = make_agent(args.agent, clock, args.min_interval)
    run = run_episode(WorkflowEnv(now=clock), agent, args.task, args.seed)
    print(run.prompt)
    for i, step in enumerate(run.steps, 1):
        if step.action.note:
            print(f"\n   {step.action.note}")
        print(f"\n{i}. {step.action.tool} {_short(step.action.arguments)}\n   -> {_short(step.result)}")
    if run.grade is None:
        raise ProviderError(f"not graded: {run.error}")
    print(f"\nreward {run.grade.reward:.2f} ({run.end_reason}), {run.usage.model_calls} model calls, "
          f"{run.usage.input_tokens} tokens in, {run.usage.output_tokens} out")
    for check in (*run.grade.subgoals, *run.grade.violations):
        print(f"  {check.score:.2f}  {check.check}: {check.detail}")
    return 0


def run(args: argparse.Namespace) -> int:
    clock, tasks = WorkClock(), load_tasks()
    unknown = set(args.tasks or ()) - set(tasks)
    if unknown:
        raise ValueError(f"unknown tasks: {', '.join(sorted(unknown))}")
    ids = args.tasks or [t.id for t in tasks.values() if t.tier in args.tiers]
    agents = [make_agent(name, clock, args.min_interval) for name in args.agents]
    judge = make_provider(args.judge, clock, args.min_interval) if args.judge else None
    report = run_many(agents, tasks, ids, parse_seeds(args.seeds), args.out, WorkflowEnv(tasks, now=clock), judge)
    print(f"\n{report.finished} episodes finished, {report.skipped} already done, {report.api_errors} API errors")
    for agent, reason in report.stopped.items():
        print(f"{agent} stopped early: {reason}. Run the same command again later to continue.")
    return 1 if report.stopped or report.api_errors else 0


def _row(s: Summary) -> str:
    cost = "?" if s.cost_usd is None else f"${s.cost_usd:.4f}"
    tiers = " / ".join(f"{s.by_tier[t]:.0%}" if t in s.by_tier else "-" for t in (1, 2, 3))
    return (f"| {s.agent} | {s.success_rate:.0%} ({s.success_low:.0%}-{s.success_high:.0%}) | {tiers} | {s.reward:.2f} "
            f"| {s.violation_rate:.0%} | {s.steps:.1f} | {s.tool_error_rate:.0%} | {s.tokens:,.0f} | {cost} "
            f"| {s.attempted}{f' ({s.unfinished} unfinished)' if s.unfinished else ''} |")


def _load(args: argparse.Namespace) -> tuple[dict[str, Task], list[Record], list[Summary]]:
    tasks, records = load_tasks(), load_records(args.files)
    if args.regrade:
        changed = 0
        for r in records:
            if r["error"] is None:
                fields = grade_fields(replay(r, tasks)[1])
                changed += fields["reward"] != r["reward"]
                r.update(fields)
        print(f"Graded again: {changed} rewards changed\n")
    summaries = summarise(records, load_prices(args.prices) if args.prices else None)
    if not summaries:
        raise ValueError("no graded episodes")
    return tasks, records, summaries


def report(args: argparse.Namespace) -> int:
    tasks, records, summaries = _load(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render(records, summaries, tasks), encoding="utf-8")
    print(f"Wrote {args.out}")
    return 0


def summary(args: argparse.Namespace) -> int:
    tasks, records, summaries = _load(args)
    print("| Agent | Success (95% interval) | Tier 1 / 2 / 3 | Reward | Broke a rule | Steps | Tool errors | Tokens "
          "| Cost | Episodes |\n|---|---|---|---|---|---|---|---|---|---|")
    for s in summaries:
        print(_row(s))
    for s in summaries:
        if s.unfinished:
            print(f"\n{s.agent}: {s.unfinished} of {s.attempted} couldn't run within the API plan's request limit. "
                  "They count as not solved.")
        other_errors = s.api_errors - s.unfinished
        if s.missing or other_errors:
            print(f"\n{s.agent}: {s.missing} episodes missing, {other_errors} other API errors. Compare with care.")
    shared = compare_shared(records)
    if shared:
        print(f"\nOn the {shared[0].episodes} episodes that every model finished:")
        for m in shared:
            print(f"  {m.agent}: solved {m.successes}, {m.only_here} of them solved by no other model, "
                  f"reward {m.reward:.2f}")
    for s in summaries:
        counts = label_counts([classify(r, tasks) for r in records if r["agent"] == s.agent])
        if any(counts.values()):
            print(f"\nWhy {s.agent} failed ({s.episodes - s.successes} episodes, some with several reasons):")
            for label, n in counts.items():
                if n:
                    print(f"  {n:3}  {label}: {LABELS[label]}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m workflow_env")
    commands = parser.add_subparsers(required=True)

    p = commands.add_parser("play", help="play one episode and print it")
    p.add_argument("task", choices=list(load_tasks()))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--agent", default="scripted",
                   help="scripted, do-nothing, answer-everything, gemini:<model> or groq:<model>")
    p.set_defaults(function=play)

    r = commands.add_parser("run", help="run many episodes and save them; run again to continue")
    r.add_argument("--agents", nargs="+", required=True)
    r.add_argument("--tasks", nargs="+", help="default: all tasks in --tiers")
    r.add_argument("--tiers", nargs="+", type=int, default=[1, 2, 3], choices=[1, 2, 3])
    r.add_argument("--seeds", default="100-102", help="0-99 are for development, 100 and up for reported results")
    r.add_argument("--out", type=Path, required=True, help="a .jsonl file")
    r.add_argument("--judge", help="gemini:<model> or groq:<model> to judge free text; never changes the reward")
    r.set_defaults(function=run)

    for command in (p, r):
        command.add_argument("--min-interval", type=float, default=0, help="seconds between model calls")

    s = commands.add_parser("summary", help="compare agents and count failure reasons")
    s.set_defaults(function=summary)
    h = commands.add_parser("report", help="write the results as one HTML page")
    h.add_argument("--out", type=Path, required=True, help="an .html file")
    h.set_defaults(function=report)
    for command in (s, h):
        command.add_argument("files", nargs="+", type=Path)
        command.add_argument("--prices", type=Path, help="YAML: {model: {input: USD per 1M tokens, output: ...}}")
        command.add_argument("--regrade", action="store_true", help="replay the episodes and use the current graders")

    args = parser.parse_args(argv)
    try:
        code: int = args.function(args)
        return code
    except (ValueError, OSError, ProviderError) as e:
        print(f"error: {e}")
        return 2
