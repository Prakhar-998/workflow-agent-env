"""The Gemini adapter against a fake client. No network and no key."""
from types import SimpleNamespace

import httpx
import pytest
from google.genai import errors, types

from workflow_env.agents import LLMAgent, Usage
from workflow_env.agents.providers import ModelReply, ProviderError, QuotaExhausted, UserText
from workflow_env.agents.providers.gemini import GeminiProvider
from workflow_env.env import WorkflowEnv
from workflow_env.runner import run_episode


class Client:
    def __init__(self, *responses):
        self.responses, self.requests = list(responses), []
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, **request):
        self.requests.append(request)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def response(*parts, finish="STOP"):
    content = types.Content(role="model", parts=list(parts)) if parts else None
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=content, finish_reason=finish)],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=50, candidates_token_count=5, thoughts_token_count=7))


def tool(name, **args):
    return types.Part(function_call=types.FunctionCall(id="c1", name=name, args=args), thought_signature=b"sig")


def test_a_whole_episode():
    client = Client(response(types.Part(text="hidden", thought=True), types.Part(text="Reading."),
                             tool("sheet.read", tab="Refresh Log")), response(tool("submit")))
    run = run_episode(WorkflowEnv(), LLMAgent(GeminiProvider("m", client)), "log_refresh", 0)
    assert [s.action.tool for s in run.steps] == ["sheet.read", "submit"] and run.steps[0].result["ok"]
    assert run.steps[0].action.note == "Reading."  # the thinking text isn't included
    assert run.usage == Usage(100, 24, 2)  # thinking tokens count as output

    first, second = client.requests
    declared = first["config"].tools[0].function_declarations
    assert [d.name for d in declared][0] == "search_console.query" and len(declared) == 7
    assert declared[0].parameters_json_schema["required"] == ["start_date", "end_date"]
    assert first["config"].automatic_function_calling.disable
    user, model, result = second["contents"]
    assert (user.role, model.role, result.role) == ("user", "model", "user")
    assert model.parts[2].thought_signature == b"sig"  # sent back unchanged
    answer = result.parts[0].function_response
    assert (answer.id, answer.name, answer.response["ok"]) == ("c1", "sheet.read", True)


def test_empty_replies():
    provider = GeminiProvider("m", Client(response(finish="MALFORMED_FUNCTION_CALL"),
                                          types.GenerateContentResponse(candidates=[]), response(types.Part(text="x"))))
    bad = provider.generate("s", [UserText("hi")], [])
    assert bad.stop_reason == "MALFORMED_FUNCTION_CALL" and not bad.calls and not bad.text
    assert provider.generate("s", [UserText("hi")], []).stop_reason == "NO_CANDIDATE"
    provider.generate("s", [UserText("hi"), ModelReply(), UserText("again")], [])
    request = provider._client.requests[-1]
    assert request["contents"][1].parts[0].text == "(no answer)"  # the API rejects empty messages
    assert request["config"].tools is None


def api_error(code, *details):
    return errors.APIError(code, {"error": {"code": code, "message": "m", "status": "S", "details": list(details)}})


@pytest.mark.parametrize("raised, kind, retryable, wait", [
    (api_error(429, {"retryDelay": "34.5s"}), ProviderError, True, 34.5),
    (api_error(429, {"violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}),
     QuotaExhausted, False, None),
    (api_error(503), ProviderError, True, None),
    (api_error(400), ProviderError, False, None),
    (httpx.ReadTimeout("slow"), ProviderError, True, None),
])
def test_errors(raised, kind, retryable, wait):
    with pytest.raises(ProviderError) as caught:
        GeminiProvider("m", Client(raised)).generate("s", [UserText("hi")], [])
    assert type(caught.value) is kind
    assert (caught.value.retryable, caught.value.retry_after_s) == (retryable, wait)


def test_key_comes_from_the_environment(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ProviderError, match="GEMINI_API_KEY is not set"):
        GeminiProvider("m")
    monkeypatch.setenv("GEMINI_API_KEY", "test-value")
    assert GeminiProvider("m").model == "m"
