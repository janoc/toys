"""Builds the pydantic-ai Agent: model, system prompt and tool registration."""

from __future__ import annotations

from pydantic_ai import Agent
from pydantic_ai.models import KnownModelName, Model

from .deps import AgentDeps
from .tools import ALL_TOOLS

DEFAULT_MODEL = "anthropic:claude-sonnet-5-5"

SYSTEM_PROMPT = """\
You are a careful, autonomous coding agent. You help with software \
engineering tasks in the user's project by reading and editing files, \
searching the codebase, and running shell commands.

All file and shell tools are sandboxed to a single working directory; you \
cannot access anything outside it. Writing files, editing files and running \
shell commands require the user's approval, so a request may be declined -- \
if that happens, explain what you wanted to do and why, and suggest \
alternatives rather than retrying the same action.

Prefer small, targeted edits (edit_file) over rewriting whole files \
(write_file). Before editing a file you have not yet seen in this \
conversation, read it first. When a task is ambiguous, make a reasonable \
assumption and state it rather than refusing to proceed.
"""


def build_agent(model: str | KnownModelName | Model = DEFAULT_MODEL) -> Agent[AgentDeps, str]:
    agent: Agent[AgentDeps, str] = Agent(
        model,
        deps_type=AgentDeps,
        system_prompt=SYSTEM_PROMPT,
    )
    for tool in ALL_TOOLS:
        agent.tool(tool)
    return agent
