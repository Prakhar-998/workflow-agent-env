import json

import pytest

from workflow_env import cli
from workflow_env.agents import LLMAgent
from workflow_env.agents.providers import ModelReply, ProviderError, QuotaExhausted, ToolCall
from workflow_env.agents.providers.fake import FakeProvider


def test_play_prints_a_scripted_episode(capsys):
    assert cli.main(["play", "flaky_watchlist", "--seed", "2"]) == 0
    out = capsys.readouterr().out
    assert "reward 1.00 (submitted)" in out and "sheet.write" in out and "…" in out


@pytest.mark.parametrize("replies, code, message", [
    ([ModelReply("Thinking aloud", (ToolCall("submit", {}),))], 0, "Thinking aloud"),
    ([ProviderError("boom")], 2, "not graded: boom"),
    ([QuotaExhausted("tomorrow")], 2, "error: tomorrow"),
])
def test_play_prints_model_text_and_failures(capsys, monkeypatch, replies, code, message):
    monkeypatch.setattr(cli, "make_agent", lambda *a: LLMAgent(FakeProvider(replies)))
    assert cli.main(["play", "log_refresh"]) == code
    assert message in capsys.readouterr().out


def test_bad_input_gives_a_message_not_a_traceback(capsys, monkeypatch, tmp_path):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    out = ["--out", str(tmp_path / "x.jsonl")]
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    for command, message in (
            (["play", "log_refresh", "--agent", "gpt"], "unknown agent"),
            (["play", "log_refresh", "--agent", "gemini:"], "unknown agent"),
            (["play", "log_refresh", "--agent", "gemini:x"], "GEMINI_API_KEY"),
            (["run", "--agents", "scripted", "--tasks", "nope", *out], "unknown tasks: nope"),
            (["run", "--agents", "scripted", "--seeds", "5-1", *out], "bad seeds"),
            (["run", "--agents", "scripted", "--seeds", "1,1", *out], "bad seeds"),
            (["summary", str(tmp_path / "missing.jsonl")], "missing.jsonl"),
            (["summary", str(empty)], "no graded episodes")):
        assert cli.main(command) == 2
        assert message in capsys.readouterr().out


def test_model_agents_are_built_from_their_names(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-value")
    assert cli.make_agent("gemini:some-model", cli.WorkClock()).name == "some-model"
    monkeypatch.setenv("GROQ_API_KEY", "test-value")
    assert cli.make_agent("groq:maker/some-model", cli.WorkClock()).name == "maker/some-model"


def test_parse_seeds():
    assert cli.parse_seeds("3") == [3] and cli.parse_seeds("1,5,100-102") == [1, 5, 100, 101, 102]


def test_run_then_summary(capsys, tmp_path):
    out, prices = tmp_path / "runs" / "a.jsonl", tmp_path / "prices.yaml"
    prices.write_text("some-model: {input: 1, output: 2}")
    command = ["run", "--agents", "scripted", "answer-everything", "--tiers", "1", "--seeds", "100", "--out", str(out)]
    assert cli.main(command) == 0
    assert "10 episodes finished" in capsys.readouterr().out
    assert cli.main(command) == 0
    assert "0 episodes finished, 10 already done" in capsys.readouterr().out
    assert cli.main(["summary", str(out), "--regrade", "--prices", str(prices)]) == 0
    text = capsys.readouterr().out
    assert "0 rewards changed" in text and "| scripted | 100%" in text and "possible_reward_hacking" in text
    assert "missing" not in text


def test_run_reports_a_stopped_agent_and_summary_warns_about_gaps(capsys, monkeypatch, tmp_path):
    out = tmp_path / "a.jsonl"
    fake = LLMAgent(FakeProvider([ModelReply(calls=(ToolCall("submit", {}),)), ProviderError("boom"),
                                  QuotaExhausted("tomorrow")]))
    monkeypatch.setattr(cli, "make_agent", lambda name, *a: fake if name == "fake" else cli.HAND_WRITTEN[name]())
    monkeypatch.setattr(cli, "make_provider", lambda *a: FakeProvider([]))
    assert cli.main(["run", "--agents", "fake", "scripted", "--tasks", "log_refresh", "fix_one_link", "--judge", "x",
                     "--seeds", "100-101", "--out", str(out)]) == 1
    assert "fake stopped early: tomorrow" in capsys.readouterr().out
    assert [json.loads(line)["agent"] for line in out.read_text().splitlines()].count("fake") == 2
    assert cli.main(["summary", str(out)]) == 0
    text = capsys.readouterr().out
    assert "fake: 3 episodes missing, 1 other API errors" in text and "| ? |" in text


def test_summary_compares_models_on_shared_episodes(capsys, tmp_path, monkeypatch):
    out = tmp_path / "a.jsonl"
    agents = {name: LLMAgent(FakeProvider([ModelReply(calls=(ToolCall("submit", {}),))])) for name in ("a", "b")}
    for name, agent in agents.items():
        agent.name = name
    monkeypatch.setattr(cli, "make_agent", lambda name, *a: agents[name])
    assert cli.main(["run", "--agents", "a", "b", "--tasks", "log_refresh", "--seeds", "100", "--out", str(out)]) == 0
    assert cli.main(["summary", str(out)]) == 0
    assert "On the 1 episodes that every model finished:\n  a: solved 0" in capsys.readouterr().out
