"""Every tool, and the one place that builds a Toolbox from them."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..world.state import EpisodeState
from . import cms, search_console, sheet, slack
from .base import Fault, Toolbox

ALL_TOOLS = (search_console.QUERY, sheet.READ, sheet.WRITE, cms.GET_POST, cms.UPDATE_DRAFT, slack.POST)


def make_toolbox(state: EpisodeState, faults: Mapping[str, Mapping[str, Any]] | None = None) -> Toolbox:
    """`faults` is the `faults:` block of a task file: service or tool name -> settings."""
    return Toolbox(state, ALL_TOOLS, {service: Fault.from_dict(raw) for service, raw in (faults or {}).items()})
