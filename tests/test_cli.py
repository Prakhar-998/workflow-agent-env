import pytest

from workflow_env import __main__ as cli
from workflow_env.agents import LLMAgent
from workflow_env.agents.providers import ModelReply, ProviderError, ToolCall
from workflow_env.agents.providers.fake import FakeProvider


def test_prints_a_scripted_episode(capsys):
    assert cli.main(["flaky_watchlist", "--seed", "2"]) == 0
    out = capsys.readouterr().out
    assert "reward 1.00 (submitted)" in out and "sheet.write" in out and "…" in out


def test_unknown_agent_and_missing_key(capsys, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    for name, message in (("gpt", "unknown agent"), ("gemini:", "unknown agent"), ("gemini:x", "GEMINI_API_KEY")):
        assert cli.main(["log_refresh", "--agent", name]) == 2
        assert message in capsys.readouterr().out


def test_gemini_agent_is_built_with_retries(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-value")
    assert cli.make_agent("gemini:some-model", cli.WorkClock()).name == "some-model"


@pytest.mark.parametrize("replies, code, message", [
    ([ModelReply("Thinking aloud", (ToolCall("submit", {}),))], 0, "Thinking aloud"),
    ([ProviderError("boom")], 2, "not graded: boom"),
])
def test_prints_model_text_and_failures(capsys, monkeypatch, replies, code, message):
    monkeypatch.setattr(cli, "make_agent", lambda *a: LLMAgent(FakeProvider(replies)))
    assert cli.main(["log_refresh"]) == code
    assert message in capsys.readouterr().out
