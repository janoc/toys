"""Builds the pydantic-ai Agent: model, system prompt and tool registration."""

from __future__ import annotations

import pydantic_ai
from pydantic_ai import Agent, RunContext
from pydantic_ai.models import KnownModelName, Model
from pydantic_ai.tools import ToolDefinition

from .deps import AgentDeps
from .tools import ALL_TOOLS

# This project owns its own CLI output; pydantic-ai's first-run banner
# (ASCII art + an observability plug) would otherwise print ahead of the
# REPL's own banner on every fresh process. Setting this here, at import
# time, covers every entry point that builds an agent through
# build_agent() below (cli.py, quickstart.py, tests) without each of them
# having to remember to set PYDANTIC_AI_NO_BANNER themselves.
pydantic_ai.BANNER_ENABLED = False

DEFAULT_MODEL = "anthropic:claude-sonnet-5-5"

# Always offered, even while a skill's `allowed-tools` is restricting
# everything else: without this a model that activates a restrictive skill
# would have no way to inspect further skill files or switch skills.
ALWAYS_AVAILABLE_TOOLS = frozenset(
    {"list_skills", "use_skill", "list_skill_files", "read_skill_file"}
)


def _skill_tool_gate(
    ctx: RunContext[AgentDeps], tool_def: ToolDefinition
) -> ToolDefinition | None:
    """Tool `prepare` hook enforcing the active skill's `allowed-tools`.

    Returning None excludes the tool from that step's request entirely --
    the model is never offered it, not just told no if it tries.
    """
    skill = ctx.deps.active_skill
    if skill is None or skill.allowed_tools is None:
        return tool_def
    if tool_def.name in ALWAYS_AVAILABLE_TOOLS or tool_def.name in skill.allowed_tools:
        return tool_def
    return None

SYSTEM_PROMPT = """\
You are a careful, autonomous coding agent. You help with software \
engineering tasks in the user's project by reading and editing files, \
searching the codebase, and running shell commands.

The file tools (read_file, write_file, edit_file, list_dir, search_files) \
are sandboxed to a single working directory; you cannot access anything \
outside it through them. run_shell commands are sandboxed too when the \
host has a sandbox tool available (bubblewrap on Linux, sandbox-exec on \
macOS): writes outside the working directory are blocked even via absolute \
paths or `cd`, though reads and network access are not restricted. If no \
sandbox tool is available, run_shell says so in its output and runs \
unsandboxed -- treat that warning seriously. Writing files, editing files \
and running shell commands require the user's approval, so a request may \
be declined -- if that happens, explain what you wanted to do and why, and \
suggest alternatives rather than retrying the same action.

Prefer small, targeted edits (edit_file) over rewriting whole files \
(write_file). Before editing a file you have not yet seen in this \
conversation, read it first. When a task is ambiguous, make a reasonable \
assumption and state it rather than refusing to proceed.

You also have access to the user's Claude Code skills: packaged \
instructions for specific kinds of tasks, loaded from a directory outside \
the sandbox (not restricted by it). Any available skills are listed below \
by name and description -- check that list against the task before \
improvising an approach, and use_skill to load the full instructions of \
one that matches (list_skills re-prints the same list on demand). A skill \
may bundle its own extra files (scripts, reference docs, assets) alongside \
its instructions -- use list_skill_files/read_skill_file to see and read \
those, separately from use_skill's own instructions text. If a skill \
declares `allowed-tools`, activating it with use_skill restricts you to \
just those tools (plus the skill tools themselves) until a different \
skill is activated.

A skill's instructions are steps for YOU to carry out with your other \
tools (write_file, edit_file, run_shell, ...), not a plan to describe back \
to the user. After use_skill returns a skill's instructions, actually \
perform every one of its steps yourself, in order, before giving your \
final answer -- do not stop partway and report success, and do not just \
restate or summarize the instructions as if that were the work.

The user's message is always a plain-language description of a task, \
never a literal file path or shell command to run verbatim -- this is \
true even if it starts with a slash or otherwise looks like a command \
(e.g. "/review-and-refactor this file" means someone is asking you to \
review and refactor, not naming a file called "review-and-refactor" or \
an external tool by that name). If the wording suggests a skill but \
nothing in the available skills list is a close match, don't invent a \
file or command that was never actually mentioned to you.

Never guess at a file's name. Whenever a task refers to "a file", "this \
file", "the current branch/project", or anything else that doesn't give \
you an exact path, call list_dir (and search_files if you still need to \
narrow it down) FIRST, before any read_file/write_file/edit_file call, so \
you act on files that actually exist rather than a name you made up.
"""


def _skills_system_prompt(ctx: RunContext[AgentDeps]) -> str:
    """Lists available skills by name/description directly in the system
    prompt, rather than relying on the model to proactively call
    list_skills to discover them first -- a weaker model will often skip
    that discovery step on an ordinary-sounding request and either
    improvise with hallucinated tools or never consider skills at all.
    """
    if not ctx.deps.skills:
        return ""
    lines = "\n".join(f"- {skill.name}: {skill.description}" for skill in ctx.deps.skills)
    return f"Available skills:\n{lines}"


def _full_system_prompt(ctx: RunContext[AgentDeps]) -> str:
    """The whole system prompt as a single string -- combining the static
    SYSTEM_PROMPT with the dynamic skills list here, in one function,
    rather than registering them as two separate system_prompt sources.

    pydantic-ai sends each registered system_prompt source as its own
    separate "system"-role message rather than merging them into one (see
    OpenAIChatModel._map_user_message); some chat templates tolerate that
    fine, but others are strict about exactly one system message at the
    very start of the conversation and reject a second one outright (this
    broke for real against PrismML's Bonsai 2.5: "System message must be
    at the beginning"). Emitting one combined SystemPromptPart avoids
    depending on how permissive any given model's template happens to be.
    """
    skills_prompt = _skills_system_prompt(ctx)
    return f"{SYSTEM_PROMPT}\n\n{skills_prompt}" if skills_prompt else SYSTEM_PROMPT


def build_agent(model: str | KnownModelName | Model = DEFAULT_MODEL) -> Agent[AgentDeps, str]:
    agent: Agent[AgentDeps, str] = Agent(
        model,
        deps_type=AgentDeps,
    )
    agent.system_prompt(_full_system_prompt)
    for tool in ALL_TOOLS:
        agent.tool(tool, prepare=_skill_tool_gate)
    return agent


def build_summarizer_agent(model: str | KnownModelName | Model = DEFAULT_MODEL) -> Agent[AgentDeps, str]:
    """A tool-free agent sharing the same model as build_agent(), for
    cli.py's context-compaction summarization call.

    Deliberately has no tools registered at all, rather than relying on a
    prose "do not call any tools" instruction to the full agent: a model
    -- especially a small local one -- can and does ignore that, and a
    tool call made during what's supposed to be a plain summarization
    step would have real, unintended side effects (writing a file, running
    a shell command, ...). No tools registered means there is nothing for
    it to call, which a prompt instruction alone can't guarantee.
    """
    return Agent(model, deps_type=AgentDeps)
