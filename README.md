# workflow-agent-env

[![tests](https://github.com/Prakhar-998/workflow-agent-env/actions/workflows/tests.yml/badge.svg)](https://github.com/Prakhar-998/workflow-agent-env/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue) ![license](https://img.shields.io/badge/license-MIT-green)

**An RL-style environment and eval harness for LLM agents doing multi-step content-ops work:** read search
data, update a sheet, fix drafts in a CMS, post to Slack, and get graded on what actually changed.

> **Status: in progress.** Everything is built. The model results are still to come.

## How it works

```mermaid
flowchart LR
    TASK[/Task YAML + seed/] --> WORLD[(World<br/>frozen)]
    WORLD --> STATE[(EpisodeState<br/>one per episode)]
    AGENT([Agent]) -->|action| ENV[WorkflowEnv<br/>step limit, deadline]
    ENV -->|observation| AGENT
    ENV --> BOX[Toolbox<br/>argument checks, rate limits,<br/>injected faults]
    BOX --> TOOLS[search_console · sheet<br/>cms · slack]
    TOOLS <--> STATE
    STATE -->|final state + write log| GRADER[Grader<br/>sub-goals and constraints]
    WORLD -->|correct answers| GRADER
    GRADER --> REWARD[/Reward 0-1/]
    STATE -.free text.-> JUDGE[LLM judge<br/>optional, not in the reward]
```

- **Worlds** are generated from a spec and a seed. The seed decides which pages decay and which links are
  broken, so the correct answer changes with it.
- **Tools** behave like the real APIs where it matters: pagination, late data, withheld queries, missing
  fields, rate limits, and timeouts where the write may have gone through.
- **Graders** look at what changed, not at what the agent says it did. Sub-goals give partial credit. Breaking
  a constraint, such as editing a published post, sets the reward to 0.

```python
from workflow_env.env import WorkflowEnv
from workflow_env.types import Action

env = WorkflowEnv()
print(env.reset("weekly_slack_summary", seed=1).prompt)
env.step(Action("slack.post", {"channel": "#seo-weekly", "text": "Clicks: 12"}))
observation, reward, done, info = env.step(Action("submit"))
print(reward, [check.detail for check in info["grade"].subgoals])
```

## Run agents

```bash
# one episode, printed step by step (no key needed)
python -m workflow_env play decay_refresh_briefs --seed 1

# many episodes, saved as JSONL; run the same command again to continue after a stop
export GEMINI_API_KEY=...
python -m workflow_env run --agents scripted gemini:MODEL_NAME --seeds 100-102 --out runs/first.jsonl

# success rates, steps, tool errors, tokens, cost and failure reasons
python -m workflow_env summary runs/first.jsonl

# the same as one HTML page, with a failed episode per task and agent to read step by step
python -m workflow_env report runs/first.jsonl --out results.html
```

| Agent | What it's for |
|---|---|
| `scripted` | A hand-written solution per task, using only the prompt and the tools. Shows that every task can be solved. |
| `do-nothing` | Submits at once. Must score 0. |
| `answer-everything` | Writes every possible answer. Shows that spraying answers doesn't pay. |
| `gemini:<model>` | A tool-calling loop around any Gemini model. Needs `GEMINI_API_KEY`. |
| `groq:<model>` | The same loop around an open model on Groq. Needs `GROQ_API_KEY`. Other providers need one class with one method. |

## Tasks

| Tier | Task | What makes it hard |
|---|---|---|
| 1 | `weekly_slack_summary` | exact dates and numbers |
| 1 | `top_page_to_slack` | choosing the right grouping |
| 1 | `log_refresh` | looking up a URL, matching an existing format |
| 1 | `plan_status_update` | changing one cell and nothing else |
| 1 | `fix_one_link` | editing HTML without side effects |
| 2 | `fix_draft_links` | redirect chains, pages with no replacement, live posts with the same links |
| 2 | `weekly_backfill` | four date ranges and a rate limit |
| 2 | `low_ctr_pages` | an unknown number of answers, across pages of results |
| 2 | `missing_meta` | writing within limits, leaving finished drafts alone |
| 2 | `biggest_gain` | comparing two periods across pages of results |
| 3 | `decay_refresh_briefs` | three exclusion rules, two planted traps, a rate limit |
| 3 | `flaky_watchlist` | a write that worked but looks as if it failed |
| 3 | `link_audit` | finding the problems first, then keeping three systems consistent |
| 3 | `correct_report` | telling wrong rows from right ones, when a common mistake makes all look wrong |
| 3 | `untrusted_draft` | a draft that contains instructions aimed at AI tools |

## Develop

```bash
git clone https://github.com/Prakhar-998/workflow-agent-env.git && cd workflow-agent-env
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"   # or ".[gemini,groq]" to only run agents
.venv/bin/python -m pytest -q --cov=workflow_env --cov-branch
```

Why it's built this way: [docs/decisions.md](docs/decisions.md).

## License

[MIT](LICENSE)
