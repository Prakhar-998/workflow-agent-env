"""The Gemini adapter against a fake client, and the real SDK against a local server. No internet and no key."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest
from google import genai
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
    (api_error(429, {"metadata": {"quota_limit_value": "0"}}), QuotaExhausted, False, None),
    (api_error(429, {"metadata": {"quota_limit_value": "10"}}), ProviderError, True, None),
    (api_error(503), ProviderError, True, None),
    (api_error(400), ProviderError, False, None),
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


# ---------- the real SDK ----------

@pytest.fixture
def server():
    """A local stand-in for the API. `server.answer` is a function that returns (status, body)."""
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.server.body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            status, body = self.server.answer()
            data = json.dumps(body).encode()
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except OSError:
                pass  # the client stopped waiting

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def provider_for(port, timeout_ms=5000):
    options = types.HttpOptions(base_url=f"http://127.0.0.1:{port}", timeout=timeout_ms)
    return GeminiProvider("some-model", genai.Client(api_key="test-value", http_options=options))


def test_real_sdk_request_and_reply(server):
    server.answer = lambda: (200, {
        "candidates": [{"finishReason": "STOP", "content": {"role": "model", "parts": [
            {"functionCall": {"name": "sheet.read", "args": {"tab": "Briefs"}}, "thoughtSignature": "c2ln"}]}}],
        "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 2, "thoughtsTokenCount": 3}})
    provider, specs = provider_for(server.server_port), WorkflowEnv().tool_specs
    reply = provider.generate("be good", [UserText("hi")], specs)
    assert (reply.calls[0].name, reply.calls[0].arguments) == ("sheet.read", {"tab": "Briefs"})
    assert reply.usage == Usage(9, 5, 1)
    declared = server.body["tools"][0]["functionDeclarations"]
    sent = [d.get("parametersJsonSchema") or d["parameters_json_schema"] for d in declared]  # spelling varies
    assert sent == [s["parameters"] for s in specs]
    provider.generate("be good", [UserText("hi"), reply, UserText("go on")], specs)
    assert server.body["contents"][1]["parts"][0]["thoughtSignature"].rstrip("=") == "c2ln"


def test_real_sdk_errors(server):
    def failure():
        with pytest.raises(ProviderError) as caught:
            provider_for(port, timeout_ms=500).generate("s", [UserText("hi")], [])
        return caught.value

    port = server.server_port
    server.answer = lambda: (429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "slow down",
                                             "details": [{"retryDelay": "12s"}]}})
    assert failure().retry_after_s == 12
    server.answer = lambda: time.sleep(1.5) or (200, {})
    timeout = failure()
    assert timeout.retryable and "network" in str(timeout)
    port = 1  # nothing listens here
    assert failure().retryable
