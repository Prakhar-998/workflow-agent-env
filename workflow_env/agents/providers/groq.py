"""Open models on Groq, through its SDK. Install with: pip install "workflow-agent-env[groq]".

Errors get our own text, because Groq's messages contain the account's organisation id and records may be published."""
from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence
from typing import Any

import groq

from ..base import JSON, Usage
from .base import ModelReply, ProviderError, QuotaExhausted, RequestTooLarge, ToolCall, ToolOutputs, Turn, UserText

_LONGEST_WAIT_S = 120  # the daily limit refills slowly; for longer waits it's better to stop and continue later


class GroqProvider:
    def __init__(self, model: str, client: Any = None, timeout_s: float = 120):
        self.model = model
        if client is None:
            key = os.environ.get("GROQ_API_KEY")
            if not key:
                raise ProviderError("GROQ_API_KEY is not set")
            client = groq.Groq(api_key=key, timeout=timeout_s, max_retries=0)  # Retrying does the retries
        self._client = client

    def generate(self, system: str, turns: Sequence[Turn], tools: Sequence[JSON]) -> ModelReply:
        messages = [{"role": "system", "content": system}] if system else []
        for turn in turns:
            messages += _messages(turn)
        request: dict[str, Any] = {"model": self.model, "messages": messages}
        if tools:
            request["tools"] = [{"type": "function", "function": dict(t)} for t in tools]
            # Let calls to unknown tools through, so that the environment answers them as for other models.
            request["extra_body"] = {"disable_tool_validation": True}
        try:
            response = self._client.chat.completions.create(**request)
        except groq.APIStatusError as e:
            error = _error_body(e)
            if error.get("code") == "tool_use_failed":  # the model's mistake, not the API's
                return _invalid_call(str(error.get("failed_generation") or ""), Usage(model_calls=1))
            raise _api_error(e, error) from e
        except groq.APIConnectionError as e:  # includes timeouts
            raise ProviderError(f"network: {type(e).__name__}", retryable=True) from e
        return _reply(response)


def _messages(turn: Turn) -> list[dict[str, Any]]:
    if isinstance(turn, UserText):
        return [{"role": "user", "content": turn.text}]
    if isinstance(turn, ToolOutputs):
        return [{"role": "tool", "tool_call_id": o.call.id, "content": json.dumps(o.result, ensure_ascii=False)}
                for o in turn.outputs]
    return [turn.raw or {"role": "assistant", "content": turn.text or "(no answer)"}]


def _invalid_call(text: str, usage: Usage) -> ModelReply:
    return ModelReply(text=f"(invalid tool call) {text}".strip(), usage=usage, stop_reason="tool_use_failed")


def _reply(response: Any) -> ModelReply:
    choice, meta = response.choices[0], response.usage
    message = choice.message
    usage = Usage(meta.prompt_tokens, meta.completion_tokens, 1) if meta else Usage(model_calls=1)
    calls = []
    for call in message.tool_calls or ():
        try:
            calls.append(ToolCall(call.function.name, json.loads(call.function.arguments or "{}"), call.id))
        except json.JSONDecodeError:
            return _invalid_call(f"{call.function.name} {call.function.arguments}", usage)
    raw: dict[str, Any] = {"role": "assistant", "content": message.content or ""}
    if message.tool_calls:
        raw["tool_calls"] = [{"id": c.id, "type": "function", "function": {
            "name": c.function.name, "arguments": c.function.arguments or "{}"}} for c in message.tool_calls]
    if getattr(message, "reasoning", None):
        raw["reasoning"] = message.reasoning  # reasoning models expect it back between tool calls
    return ModelReply(text=message.content or "", calls=tuple(calls), usage=usage,
                      stop_reason=choice.finish_reason or "", raw=raw if message.content or calls else None)


def _error_body(e: groq.APIStatusError) -> dict[str, Any]:
    error = e.body.get("error") if isinstance(e.body, dict) else None
    return error if isinstance(error, dict) else {}


def _api_error(e: groq.APIStatusError, error: dict[str, Any]) -> ProviderError:
    code, message = e.status_code, str(error.get("message", ""))
    if code == 413:
        size = re.search(r"Limit (\d+), Requested (\d+)", message)
        detail = f" ({size[2]} tokens, the limit is {size[1]})" if size else ""
        return RequestTooLarge(f"the conversation got too long for this API plan{detail}")
    try:
        wait = float(e.response.headers["retry-after"])
    except (KeyError, ValueError):
        wait = None
    if code == 429 and "per day" in message and (wait is None or wait > _LONGEST_WAIT_S):
        return QuotaExhausted("daily quota used up")
    return ProviderError(f"HTTP {code} {error.get('code') or error.get('type') or ''}".strip(),
                         retryable=code in (408, 429, 498, 500, 502, 503, 504), retry_after_s=wait)
