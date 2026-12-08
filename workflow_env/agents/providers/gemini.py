"""Gemini through the google-genai SDK. Install with: pip install "workflow-agent-env[gemini]"."""
from __future__ import annotations

import importlib
import importlib.util
import os
import re
from collections.abc import Sequence
from typing import Any

from google import genai
from google.genai import errors, types

from ..base import JSON, Usage
from .base import ModelReply, ProviderError, QuotaExhausted, ToolCall, ToolOutputs, Turn, UserText

# The SDK used httpx up to some version and httpx2 after it. Either may be installed.
_NETWORK_ERRORS: tuple[type[Exception], ...] = tuple(
    importlib.import_module(name).TransportError for name in ("httpx", "httpx2") if importlib.util.find_spec(name))


class GeminiProvider:
    def __init__(self, model: str, client: Any = None, timeout_s: float = 120, temperature: float | None = None):
        self.model = model
        self._temperature = temperature  # None keeps the model's own default
        if client is None:
            key = os.environ.get("GEMINI_API_KEY")
            if not key:
                raise ProviderError("GEMINI_API_KEY is not set")
            client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=int(timeout_s * 1000)))
        self._client = client

    def generate(self, system: str, turns: Sequence[Turn], tools: Sequence[JSON]) -> ModelReply:
        declarations = [types.FunctionDeclaration(name=t["name"], description=t["description"],
                                                  parameters_json_schema=t["parameters"]) for t in tools]
        config = types.GenerateContentConfig(
            system_instruction=system, temperature=self._temperature,
            tools=[types.Tool(function_declarations=declarations)] if declarations else None,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))
        try:
            response = self._client.models.generate_content(
                model=self.model, contents=[_content(t) for t in turns], config=config)
        except errors.APIError as e:
            raise _api_error(e) from e
        except _NETWORK_ERRORS as e:  # includes timeouts
            raise ProviderError(f"network: {type(e).__name__}", retryable=True) from e
        return _reply(response)


def _content(turn: Turn) -> types.Content:
    if isinstance(turn, UserText):
        return types.Content(role="user", parts=[types.Part(text=turn.text)])
    if isinstance(turn, ToolOutputs):
        return types.Content(role="user", parts=[
            types.Part(function_response=types.FunctionResponse(id=o.call.id, name=o.call.name,
                                                               response=dict(o.result)))
            for o in turn.outputs])
    if isinstance(turn.raw, types.Content) and turn.raw.parts:
        return turn.raw
    return types.Content(role="model", parts=[types.Part(text=turn.text or "(no answer)")])


def _reply(response: types.GenerateContentResponse) -> ModelReply:
    candidate = response.candidates[0] if response.candidates else None
    content = candidate.content if candidate else None
    parts = (content.parts if content else None) or []
    meta = response.usage_metadata
    usage = Usage((meta.prompt_token_count or 0) if meta else 0,
                  ((meta.candidates_token_count or 0) + (meta.thoughts_token_count or 0)) if meta else 0, 1)
    return ModelReply(
        text="".join(p.text for p in parts if p.text and not p.thought),
        calls=tuple(ToolCall(p.function_call.name or "", dict(p.function_call.args or {}), p.function_call.id)
                    for p in parts if p.function_call),
        usage=usage, raw=content,
        stop_reason=candidate.finish_reason.name if candidate and candidate.finish_reason else "NO_CANDIDATE")


def _api_error(e: errors.APIError) -> ProviderError:
    details = str(e.details)
    if e.code == 429 and "PerDay" in details:
        return QuotaExhausted("daily quota used up")
    if e.code == 429 and re.search(r"quota_limit_value\W+0\b|limit: 0\b", details):
        return QuotaExhausted("this API key's project has a quota of 0 for this model, so waiting won't help")
    delay = re.search(r"retryDelay\W+(\d+(?:\.\d+)?)s", details)
    return ProviderError(f"{e.code} {e.status}: {e.message}", retryable=e.code in (408, 429, 500, 502, 503, 504),
                         retry_after_s=float(delay[1]) if delay else None)
