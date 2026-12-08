"""slack.post: modelled on chat.postMessage."""
from __future__ import annotations

from ..world.state import Message
from .base import JSON, Context, Tool, ToolError, schema

MAX_TEXT = 4_000


def _post(ctx: Context, args: JSON) -> JSON:
    channel = "#" + args["channel"].lstrip("#")
    if channel not in ctx.state.world.channels:
        raise ToolError("not_found", f"no channel {channel}; channels: {', '.join(ctx.state.world.channels)}")
    if not args["text"].strip():
        raise ToolError("invalid_arguments", "text is empty")
    message = Message(channel, args["text"])
    ctx.state.messages.append(message)
    ctx.state.record("slack", channel, None, message)
    return {"channel": channel, "message_number": len(ctx.state.messages)}


POST = Tool(
    name="slack.post",
    description="Post a message to a Slack channel. Messages can't be edited or deleted.",
    parameters=schema(required=("channel", "text"),
                      channel={"type": "string", "description": "e.g. #content-team"},
                      text={"type": "string", "maxLength": MAX_TEXT}),
    run=_post)
