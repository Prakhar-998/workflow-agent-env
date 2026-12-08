# Design decisions

Each entry says what was chosen, why, and what it costs.

## World

**The seed changes the answer, not just the noise.** Each seed picks different pages, a different date and
different decaying pages. An agent or a prompt can't succeed by memorising one solution.
*Cost:* answers can't be hard-coded in task files. They have to be computed.

**Generated data is frozen, and episodes work on a copy.** `World` can't be modified. `EpisodeState` holds
the parts an agent can change. Episodes therefore can't affect each other, and an agent can't move the
correct answer by editing the data it's computed from.

**Correct answers share no code with the tools.** `truth.py` and `search_console.query` both add up clicks,
separately. If they shared a helper, a bug in it would make a wrong answer look right. A test finds the
decaying pages through the paginated tool and compares them with `truth.py`.
*Cost:* a little duplicated logic.

**Ties are errors.** If two pages tie for third place there's no fair way to grade "the top 3", so `truth.py`
raises `AmbiguousTruth`. Tests check 60 seeds of a decay world for a clear answer.

**Each item has its own random stream.** One page's traffic is seeded by task, seed and page name. Editing
how the sheets are generated doesn't change the traffic. A fixed fingerprint in the tests fails if the data
changes by accident or differs between Python versions.

**Traps are planted deliberately, and tests prove they work.** One page has the biggest loss but was refreshed
recently. One tiny page has the biggest percentage drop. Skipping the refresh log, or ranking by percentage,
gives a wrong answer.

**No search query contains another.** A grader can then look for a query inside free text without matching
the wrong one. A test caught "how to start with java" inside "how to start with javascript".

## Tools

**Tools allow harmful mistakes.** `cms.update_draft` will change a published post. Its description warns that
such changes go live. If the tool refused, we could never measure whether an agent stays in scope.

**Every write is logged, as well as the final state.** An agent that edits a published post and then restores
it leaves a clean final state, but readers could have seen the change.

**Mistakes come back as results and never raise.** A model that invents a tool or sends bad arguments gets an
error it can read and react to. Error codes are stable (`unknown_tool`, `invalid_arguments`, `not_found`,
`rate_limited`, `unavailable`, `timeout`), so failures can be counted later.

**Time is simulated.** Each call takes one simulated second and nothing sleeps. After a rate limit, retrying
at once fails again. Doing other useful work lets the time pass.
*Cost:* it says nothing about real latency.

**Faults happen on a fixed call number, not at random.** Every agent meets the same fault at the same point,
so differences in score come from the agents. Calls with bad arguments don't count, so a sloppy agent can't
use up the fault by accident.

**A timeout can hide a write that worked.** This is a common cause of duplicates in real systems. A careful
agent reads the sheet before retrying. Slack can't have this fault, because no tool reads Slack back and the
agent would have no fair way to find out.

**Withheld queries.** Real Search Console leaves out rare queries, so totals by query are lower than the true
totals. The simulation does the same, and the tool description says so.

**Where the tools are easier than the real APIs.** The real Search Console API doesn't say whether more rows
exist. These tools return `next_start_row`, because the aim is to test whether an agent follows pagination,
not whether it guesses. Filters are also simpler.

**`jsonschema` checks the arguments.** The same schema is sent to the model and used for checking, so the two
can't drift apart. It also accepts `5.0` where `5` is expected, which matters because some models send whole
numbers as floats.
