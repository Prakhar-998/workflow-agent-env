"""One self-contained HTML page with the results: no scripts, no external files.

Everything that comes from a record may have been written by a model, so it's all escaped."""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from html import escape

from .runner import LABELS, Finding, Summary, classify
from .runner.metrics import compare_shared, model_names
from .runner.records import Record, key_of
from .runner.taxonomy import label_counts
from .tasks import Task

REPO = "https://github.com/Prakhar-998/workflow-agent-env"
_LIMIT = 600  # characters shown per tool call or result

_CSS = """
:root { color-scheme: light dark; --bg: #fafaf9; --surface: #fff; --text: #1c1917; --muted: #57534e; --line: #e7e5e4;
  --accent: #1d4ed8; --track: #e7e5e4; }
@media (prefers-color-scheme: dark) { :root { --bg: #0c0a09; --surface: #1c1917; --text: #f5f5f4; --muted: #a8a29e;
  --line: #35302d; --accent: #60a5fa; --track: #35302d; } }
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--text); font: 16px/1.55 system-ui, sans-serif; }
main { max-width: 1160px; margin: 0 auto; padding: 40px 20px 64px; }
h1 { font-size: 30px; line-height: 1.2; margin: 0 0 8px; } h2 { font-size: 21px; margin: 44px 0 6px; }
h3 { font-size: 16px; margin: 20px 0 4px; } p { max-width: 70ch; margin: 6px 0 12px; } a { color: var(--accent); }
.muted, caption { color: var(--muted); font-size: 14px; }
.notice { border: 1px solid var(--accent); border-radius: 8px; padding: 10px 14px; }
.scroll { overflow-x: auto; background: var(--surface); border: 1px solid var(--line); border-radius: 10px; }
table { border-collapse: collapse; width: 100%; font-size: 14px; font-variant-numeric: tabular-nums; }
th, td { padding: 9px 10px; text-align: right; border-top: 1px solid var(--line); white-space: nowrap; }
thead th { border-top: 0; color: var(--muted); font-weight: 500; white-space: normal; vertical-align: bottom; }
th:first-child, td.text, .reasons th:last-child { text-align: left; }
tbody th { font-weight: 600; } small { display: block; font-weight: 400; color: var(--muted); }
td.text { white-space: normal; min-width: 260px; }
.bar { position: relative; width: 150px; height: 8px; margin: 5px 0 0 auto; background: var(--track);
  border-radius: 4px; }
.bar i { position: absolute; inset: 0 auto 0 0; background: var(--accent); border-radius: 4px; }
.bar b { position: absolute; top: 3px; height: 2px; background: var(--text); outline: 1px solid var(--surface); }
details { background: var(--surface); border: 1px solid var(--line); border-radius: 10px; margin: 8px 0;
  padding: 10px 14px; }
details details { background: none; } summary { cursor: pointer; font-weight: 600; overflow-wrap: anywhere; }
summary span { font-weight: 400; color: var(--muted); } ul, ol { padding-left: 22px; } li { margin: 4px 0; }
pre { white-space: pre-wrap; overflow-wrap: anywhere; font: 12.5px/1.5 ui-monospace, monospace; margin: 4px 0 10px; }
li, dd { overflow-wrap: anywhere; }
"""


def _percent(x: float) -> str:
    return f"{x:.0%}"


def _short(value: object) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return escape(text if len(text) <= _LIMIT else text[:_LIMIT] + " … (shortened)")


def _table(head: Sequence[str], rows: Sequence[str]) -> str:
    cells = "".join(f'<th scope="col">{h}</th>' for h in head)
    return (f'<div class="scroll" tabindex="0"><table><thead><tr>{cells}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def _leaderboard(summaries: Sequence[Summary], models: Sequence[str]) -> str:
    rows = []
    for s in summaries:
        low, high = 100 * s.success_low, 100 * s.success_high
        interval = f"{s.success_low:.0%} to {s.success_high:.0%}"
        bar = (f'<div class="bar" title="95% interval: {interval}"><i style="width:{100 * s.success_rate:.1f}%"></i>'
               f'<b style="left:{low:.1f}%;width:{high - low:.1f}%"></b></div>')
        cost = "?" if s.cost_usd is None else f"${s.cost_usd:.4f}" if s.cost_usd else "$0"
        tiers = "".join(f"<td>{_percent(s.by_tier[t]) if t in s.by_tier else '–'}</td>" for t in (1, 2, 3))
        gaps = f"<small>{s.missing} missing</small>" if s.missing else ""
        gaps += f"<small>{s.unfinished} unfinished</small>" if s.unfinished else ""
        kind = "model" if s.agent in models else "hand-written"
        rows.append(
            f'<tr><th scope="row">{escape(s.agent)}<small>{kind}</small></th>'
            f'<td><strong>{_percent(s.success_rate)}</strong> <span class="muted">({interval})</span>{bar}</td>{tiers}'
            f"<td>{s.reward:.2f}</td><td>{_percent(s.violation_rate)}</td><td>{s.steps:.1f}</td>"
            f"<td>{_percent(s.tool_error_rate)}</td><td>{s.tokens:,.0f}</td><td>{cost}</td>"
            f"<td>{s.attempted}{gaps}</td></tr>")
    return _table(("Agent", "Success (95% interval)", "Tier 1", "Tier 2", "Tier 3", "Reward", "Broke a rule", "Steps",
                   "Tool errors", "Tokens", "Cost", "Episodes"), rows)


def _unfinished_note(summaries: Sequence[Summary]) -> str:
    lines = [f"<li><strong>{escape(s.agent)}</strong>: {s.unfinished} of {s.attempted} couldn't run within its API "
             "plan's request limit.</li>" for s in summaries if s.unfinished]
    return f'<ul class="notice">{"".join(lines)}</ul>' if lines else ""


def _shared(records: Sequence[Record]) -> str:
    rows = [f'<tr><th scope="row">{escape(s.agent)}</th><td>{s.successes} of {s.episodes}</td><td>{s.only_here}</td>'
            f"<td>{s.reward:.2f}</td></tr>" for s in compare_shared(records)]
    if not rows:
        return ""
    return ("<h2>Models on the same episodes</h2><p>Only episodes that every model finished. This is the fair way to "
            "compare them, but it still leaves out episodes that got too long for one of them.</p>"
            + _table(("Model", "Solved", "Solved by no other model", "Reward"), rows))


def _by_task(records: Sequence[Record], agents: Sequence[str], tasks: Mapping[str, Task]) -> str:
    """records: graded and unfinished episodes. Unfinished ones count as not solved and are named in the cell."""
    rows = []
    for task in tasks.values():
        cells = ""
        for agent in agents:
            mine = [r for r in records if (r["agent"], r["task"]) == (agent, task.id)]
            wins, unfinished = [bool(r["success"]) for r in mine], sum(r["error"] is not None for r in mine)
            shade = round(40 * sum(wins) / len(wins)) if wins else 0
            text = f"{sum(wins)} of {len(wins)}" if wins else "–"
            text += f"<small>{unfinished} unfinished</small>" if unfinished else ""
            cells += f'<td style="background:color-mix(in srgb, var(--accent) {shade}%, transparent)">{text}</td>'
        rows.append(f'<tr><th scope="row">{task.id}<small>tier {task.tier}</small></th>{cells}</tr>')
    return _table(("Task", *map(escape, agents)), rows)


def _reasons(found: Mapping[str, Sequence[Sequence[Finding]]]) -> str:
    counts = {agent: label_counts(findings) for agent, findings in found.items()}
    rows = [f'<tr><th scope="row">{label}</th>{"".join(f"<td>{c[label]}</td>" for c in counts.values())}'
            f'<td class="text">{escape(meaning)}</td></tr>'
            for label, meaning in LABELS.items() if any(c[label] for c in counts.values())]
    return f'<div class="reasons">{_table(("Reason", *map(escape, counts), "Meaning"), rows)}</div>' if rows else \
        "<p>No failed episodes.</p>"


def _example(record: Record, findings: Sequence[Finding]) -> str:
    why = "".join(f"<li><strong>{f.label}</strong>: {_short(f.evidence)}</li>" for f in findings)
    checks = "".join(f"<li>{g['score']:.2f} {escape(g['check'])}: {_short(g['detail'])}</li>"
                     for g in record["subgoals"])
    steps = "".join(
        "<li>" + (f"<p>{_short(s['note'])}</p>" if s["note"] else "") + f"<strong>{_short(s['tool'])}</strong>"
        f"<pre>{_short(s['arguments'])}\n→ {_short(s['result'])}</pre></li>" for s in record["steps"])
    return (f"<h3>{escape(record['agent'])}, seed {record['seed']}: reward {record['reward']:.2f}</h3>"
            f"<ul>{why}</ul><details><summary>Task, checks and all {len(record['steps'])} steps</summary>"
            f"<pre>{escape(record['prompt'])}</pre><ul>{checks}</ul><ol>{steps}</ol></details>")


def _examples(records: Sequence[Record], agents: Sequence[str], tasks: Mapping[str, Task],
              labels: Mapping[tuple[str, str, int], Sequence[Finding]]) -> str:
    out = []
    for task in tasks.values():
        shown = []
        for agent in agents:
            failed = [r for r in records if (r["agent"], r["task"]) == (agent, task.id) and not r["success"]]
            if failed:
                first = min(failed, key=lambda r: int(r["seed"]))
                shown.append(_example(first, labels[key_of(first)]))
        if shown:
            out.append(f"<details><summary>{task.id} <span>tier {task.tier}, failures from {len(shown)} of "
                       f"{len(agents)} agents</span></summary>{''.join(shown)}</details>")
    return "".join(out) or "<p>No failed episodes.</p>"


def render(records: Sequence[Record], summaries: Sequence[Summary], tasks: Mapping[str, Task]) -> str:
    graded = [r for r in records if r["error"] is None]
    agents = [s.agent for s in summaries]
    done = {key_of(r) for r in graded}
    unfinished = [r for r in records if r["error"] is not None and r.get("too_long") and key_of(r) not in done]
    models = [a for a in agents if a in model_names(graded)]
    explained = models or agents  # failures of the hand-written agents are only interesting without models
    labels = {key_of(r): classify(r, tasks) for r in graded if r["agent"] in explained}
    found = {a: [f for key, f in labels.items() if key[0] == a] for a in explained}
    played = {t: task for t, task in tasks.items() if any(r["task"] == t for r in graded)}
    seeds, dates = sorted({r["seed"] for r in graded}), sorted(r["started_at"][:10] for r in graded)
    when = dates[0] if dates[0] == dates[-1] else f"{dates[0]} to {dates[-1]}"
    size = f"{len(graded)} episode{'s'[:len(graded) - 1]}, {len(played)} task{'s'[:len(played) - 1]}"
    notices = "" if models else ('<p class="notice"><strong>No model results yet.</strong> These agents are '
                                 "hand-written and only test the environment.</p>")
    if seeds[0] < 100:
        notices += ('<p class="notice"><strong>Includes development seeds (0 to 99).</strong> '
                    "Don't quote these numbers as results.</p>")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>workflow-agent-env results</title><style>{_CSS}</style></head><body><main>
<h1>Can LLM agents do multi-step content work?</h1>
<p>Agents read search data, update a sheet, fix drafts and post to Slack in a simulated workspace. They are graded on
what changed, not on what they say they did. <a href="{REPO}">Code, tasks and design decisions</a></p>
<p class="muted">{size}, seeds {", ".join(map(str, seeds))}, run {when}.</p>
{notices}
<h2>Leaderboard</h2>
<p>Success means everything was right and no rule was broken. The thin line on each bar is the 95% interval. It covers
luck on these tasks and says nothing about other tasks. Steps, tokens and cost are averages per episode.
An episode that got too long for the agent's API plan is <strong>unfinished</strong>: it counts as not solved,
so it can't make an agent look better, and it has no reward or step count.</p>
{_unfinished_note(summaries)}
{_leaderboard(summaries, models)}
{_shared(graded)}
<h2>Success by task</h2>
{_by_task(graded + unfinished, agents, played)}
<h2>Why episodes failed</h2>
<p>Simple rules assign these labels, and an episode can have several. They are approximate:
<a href="{REPO}/blob/main/docs/decisions.md#failure-taxonomy">known blind spots</a>.</p>
{_reasons(found)}
<h2>Failure examples</h2>
<p>For each task and agent, this is the failed episode with the lowest seed, so the examples aren't hand-picked.</p>
{_examples(graded, explained, played, labels)}
</main></body></html>
"""
