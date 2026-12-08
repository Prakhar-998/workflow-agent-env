# workflow-agent-env

[![tests](https://github.com/Prakhar-998/workflow-agent-env/actions/workflows/tests.yml/badge.svg)](https://github.com/Prakhar-998/workflow-agent-env/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue) ![license](https://img.shields.io/badge/license-MIT-green)

**An RL-style environment and eval harness for LLM agents doing multi-step content-ops work:** read search
data, update a sheet, fix drafts in a CMS, post to Slack, and get graded on what actually changed.

> **Status: in progress.** The simulated company and its tools are done. The environment API, tasks and
> graders, agents, runner and results page come next.

## What works today

```mermaid
flowchart LR
    SPEC[/World spec + seed/] --> GEN[generate]
    GEN --> WORLD[(World<br/>frozen)]
    WORLD --> STATE[(EpisodeState<br/>one per episode)]
    WORLD --> TRUTH[truth<br/>correct answers]
    AGENT([Agent]) -->|tool call| BOX[Toolbox<br/>argument checks, rate limits,<br/>injected faults]
    BOX --> TOOLS[search_console · sheet<br/>cms · slack]
    TOOLS <--> STATE
    STATE --> LOG[(Write log)]
```

- **Worlds** are generated from a spec and a seed. The seed decides which pages decay and which links are
  broken, so the correct answer changes with it.
- **Tools** behave like the real APIs where it matters: pagination, late data, withheld queries, missing
  fields, rate limits, and timeouts where the write may have gone through.
- **Correct answers** are computed from frozen data that the agent can't change.

```python
from workflow_env.tools import make_toolbox
from workflow_env.world import EpisodeState, WorldSpec, generate, truth

world = generate(WorldSpec(pages=20, decaying=3), task_id="demo", seed=1)
tools = make_toolbox(EpisodeState.start(world), faults={"sheet": {"rate_limit_on_call": 1}})

print(tools.call("sheet.read", {"tab": "Refresh Log"}).to_dict())  # rate limited, with retry_after_s
print(truth.decaying_pages(world, top=3))
```

## Develop

```bash
git clone https://github.com/Prakhar-998/workflow-agent-env.git && cd workflow-agent-env
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest -q --cov=workflow_env --cov-branch
```

Why it's built this way: [docs/decisions.md](docs/decisions.md).

## License

[MIT](LICENSE)
