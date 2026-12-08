import pytest
import yaml

from workflow_env.tasks import load_tasks, parse_task

GOOD = {
    "id": "t", "tier": 1, "prompt": "Today is {today}. Post {title}.", "max_steps": 5,
    "vars": {"title": "truth.plan_target.title"},
    "subgoals": [{"check": "slack_value", "channel": "#general", "label": "x", "equals": 1, "weight": 1.0}],
    "constraints": [{"check": "no_writes", "services": ["cms"]}],
}
SLACK = GOOD["subgoals"][0]


def test_a_good_task_parses():
    assert parse_task(GOOD).max_seconds == 900


@pytest.mark.parametrize("change, message", [
    ({"extra": 1}, "unknown \\['extra'\\]"),
    ({"tier": 4}, "tier"),
    ({"max_steps": 0}, "limits"),
    ({"judge": "nope"}, "unknown rubric"),
    ({"prompt": "no variables"}, "vars defines"),
    ({"prompt": "{other}"}, "prompt uses"),
    ({"vars": {"title": "truth.nope"}}, "unknown answer"),
    ({"world": {"nope": 1}}, "unknown world"),
    ({"faults": {"email": {}}}, "unknown services"),
    ({"subgoals": [{**SLACK, "check": "nope"}]}, "unknown check"),
    ({"subgoals": [{**SLACK, "typo": 1}]}, "typo"),
    ({"subgoals": [{**SLACK, "equals": "truth.nope"}]}, "unknown answer"),
    ({"subgoals": [{**SLACK, "weight": 0}]}, "positive weight"),
    ({"subgoals": [{**SLACK, "weight": 0.5}]}, "add up to 1"),
    ({"constraints": [SLACK]}, "unknown check"),
])
def test_mistakes_in_task_files_are_caught_at_load_time(change, message):
    with pytest.raises(ValueError, match=message):
        parse_task({**GOOD, **change})


def test_missing_settings_and_file_name_mismatch(tmp_path):
    with pytest.raises(ValueError, match="missing \\['tier'\\]"):
        parse_task({k: v for k, v in GOOD.items() if k != "tier"})
    (tmp_path / "other.yaml").write_text(yaml.safe_dump(GOOD))
    with pytest.raises(ValueError, match="other.yaml: id 't' doesn't match"):
        load_tasks(tmp_path)
