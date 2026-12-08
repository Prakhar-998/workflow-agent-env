"""Agents: a scripted reference, two that attack the graders, and an LLM."""
from .base import Agent, Usage
from .degenerate import AnswerEverything, DoNothing
from .llm import LLMAgent
from .scripted import ScriptedAgent

__all__ = ["Agent", "AnswerEverything", "DoNothing", "LLMAgent", "ScriptedAgent", "Usage"]
