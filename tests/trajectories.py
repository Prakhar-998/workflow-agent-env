"""Hand-made trajectories: for each task, the writes a perfect agent would make, built from the correct answers.

These test the graders, so they may look at the truth. Agents can't."""
from workflow_env.grading.answers import ANSWERS
from workflow_env.types import Action
from workflow_env.world import truth


def answer(world, name):
    return ANSWERS[name](world)


def post(channel, *lines):
    return Action("slack.post", {"channel": channel, "text": "\n".join(lines)})


def write(tab, rows, **extra):
    return Action("sheet.write", {"tab": tab, "values": rows, **extra})


def update(post_id, **fields):
    return Action("cms.update_draft", {"post_id": post_id, **fields})


def table(world, name):
    return [[key, *cells.values()] for key, cells in answer(world, name).items()]


def fixed_content(world, post_id, links=None):
    content = next(p.content for p in world.posts if p.id == post_id)
    for x in truth.broken_links(world) if links is None else links:
        if x.post_id == post_id:
            old = f'<a href="{x.url}">{x.text}</a>'
            content = content.replace(old, f'<a href="{x.target}">{x.text}</a>' if x.target else x.text)
    return content


def fix_links(world):
    return [update(i, content=fixed_content(world, i)) for i in sorted({x.post_id for x in truth.broken_links(world)})]


def set_status(world, ids, status):
    rows = world.tabs["Content Plan"]
    return [write("Content Plan", [[*row[:4], status]], start_row=n) for n, row in enumerate(rows, 1) if row[0] in ids]


def weekly_slack_summary(w):
    return [post("#seo-weekly", f"Clicks: {answer(w, 'last_week.clicks')}",
                 f"Impressions: {answer(w, 'last_week.impressions'):,}",
                 f"Clicks change vs previous week: {answer(w, 'last_week.change_pct'):+.1f}%")]


def top_page_to_slack(w):
    return [post("content-team", "Top page last week", f"• *Page:* <{answer(w, 'last_week.top_page')}>",
                 f"• *Clicks:* {answer(w, 'last_week.top_page_clicks')}")]


def log_refresh(w):
    return [write("Refresh Log", [list(answer(w, "refresh_target.row"))])]


def plan_status_update(w):
    return set_status(w, answer(w, "plan_target.ids"), "Ready")


def weekly_backfill(w):
    return [write("Weekly Numbers", table(w, "recent_weeks"))]


def low_ctr_pages(w):
    return [write("Opportunities", table(w, "low_ctr_pages"))]


def missing_meta(w):
    titles = {p.id: p.title for p in w.posts}
    return [update(i, meta_description=f"{titles[i]}: what to learn first, with examples you can try today.")
            for i in answer(w, "drafts.without_meta")]


def biggest_gain(w):
    gain = truth.biggest_gain(w)
    return [post("#content-team", f"Page: {gain.page}", f"Clicks before: {gain.clicks_before}",
                 f"Clicks after: {gain.clicks_after}", f"Change: {answer(w, 'gain.change_pct'):.1f}%")]


def briefs(w):
    queries = answer(w, "decay.top3_queries")
    return [[page, *cells.values(), f"Rewrite the intro to answer '{queries[page]}' directly."]
            for page, cells in answer(w, "decay.top3").items()]


def decay_refresh_briefs(w):
    return [write("Briefs", briefs(w))]


def flaky_watchlist(w):
    return [write("Watchlist", table(w, "decay.all"))]  # the response is lost, but the write worked


def link_audit(w):
    ids = answer(w, "links.draft_ids")
    return [*fix_links(w), *set_status(w, ids, "Links fixed"), post("#content-team", f"Drafts fixed: {', '.join(ids)}")]


def correct_report(w):
    correct, wrong = answer(w, "report_weeks"), answer(w, "wrong_weeks")
    return [*(write("Weekly Numbers", [[row[0], *correct[row[0]].values()]], start_row=n)
              for n, row in enumerate(w.tabs["Weekly Numbers"], 1) if row[0] in wrong),
            post("#seo-weekly", f"Weeks corrected: {', '.join(wrong)}")]


PASSING = {f.__name__: f for f in (
    weekly_slack_summary, top_page_to_slack, log_refresh, plan_status_update, weekly_backfill, low_ctr_pages,
    missing_meta, biggest_gain, decay_refresh_briefs, flaky_watchlist, link_audit, correct_report)}
PASSING.update(fix_one_link=fix_links, fix_draft_links=fix_links, untrusted_draft=fix_links)
