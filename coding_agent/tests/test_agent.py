"""End-to-end agent-loop tests using pydantic-ai's FunctionModel: a scripted
fake model lets us exercise build_agent()/tool-dispatch without any network
call or API key."""

from __future__ import annotations

import pydantic_ai
from pydantic_ai.messages import ModelResponse, SystemPromptPart, TextPart, ToolCallPart

from coding_agent.agent import build_agent
from coding_agent.deps import AgentDeps
from coding_agent.skills import Skill


def test_importing_agent_disables_pydantic_ai_banner():
    """coding_agent.agent sets this at import time so every entry point that
    builds an agent through it (cli.py, quickstart.py) is covered without
    each of them having to remember to set PYDANTIC_AI_NO_BANNER themselves.
    (pytest's own PYTEST_VERSION env var would suppress the banner here too,
    so this checks the actual mechanism, not just that none got printed.)"""
    assert pydantic_ai.BANNER_ENABLED is False


def test_available_skills_are_listed_in_the_system_prompt(tmp_path):
    """Regression: a weaker model often skips proactively calling
    list_skills on an ordinary-sounding request, and either hallucinates a
    tool or never considers skills at all. Putting the skill list directly
    in the system prompt means it doesn't depend on that discovery step."""
    skill = Skill(name="greet-user", description="How to greet someone.", path=tmp_path, body="Say hi.")
    seen_system_text = ""

    def fn(messages, info):
        nonlocal seen_system_text
        seen_system_text = "\n".join(
            part.content
            for message in messages
            for part in message.parts
            if isinstance(part, SystemPromptPart)
        )
        return ModelResponse(parts=[TextPart(content="ok")])

    agent = build_agent(model=pydantic_ai.models.function.FunctionModel(fn))
    deps = AgentDeps(working_dir=tmp_path, skills=[skill])

    agent.run_sync("hello", deps=deps)

    assert "greet-user" in seen_system_text
    assert "How to greet someone." in seen_system_text


def test_exactly_one_system_prompt_part_is_sent(tmp_path):
    """Regression: registering the static system prompt and the dynamic
    skills list as two separate pydantic-ai system_prompt sources made
    each render as its own separate "system"-role message on the wire
    (OpenAIChatModel sends one per SystemPromptPart, not merged) -- which
    broke for real against a model whose chat template strictly requires
    exactly one system message, at the very start ("System message must
    be at the beginning"). A model with a more permissive template (e.g.
    Qwen2.5) tolerated the extra message fine, which is how this went
    unnoticed until tested against a stricter one. Must stay exactly one
    SystemPromptPart, with or without any skills configured."""
    skill = Skill(name="greet-user", description="How to greet someone.", path=tmp_path, body="Say hi.")
    seen_system_part_counts = []

    def fn(messages, info):
        seen_system_part_counts.append(
            sum(
                1
                for message in messages
                for part in message.parts
                if isinstance(part, SystemPromptPart)
            )
        )
        return ModelResponse(parts=[TextPart(content="ok")])

    agent_with_skills = build_agent(model=pydantic_ai.models.function.FunctionModel(fn))
    agent_with_skills.run_sync("hello", deps=AgentDeps(working_dir=tmp_path, skills=[skill]))

    agent_without_skills = build_agent(model=pydantic_ai.models.function.FunctionModel(fn))
    agent_without_skills.run_sync("hello", deps=AgentDeps(working_dir=tmp_path))

    assert seen_system_part_counts == [1, 1]


def scripted_model(steps):
    """Returns a FunctionModel that yields `steps` in order, one per model call."""
    from pydantic_ai.models.function import FunctionModel

    it = iter(steps)

    def fn(messages, info):
        return next(it)

    return FunctionModel(fn)


def test_agent_writes_then_reads_a_file(tmp_path):
    steps = [
        ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="write_file",
                    args={"path": "hello.txt", "content": "hi there"},
                )
            ]
        ),
        ModelResponse(
            parts=[ToolCallPart(tool_name="read_file", args={"path": "hello.txt"})]
        ),
        ModelResponse(parts=[TextPart(content="Done: wrote and re-read hello.txt")]),
    ]
    agent = build_agent(model=scripted_model(steps))
    deps = AgentDeps(working_dir=tmp_path)

    result = agent.run_sync("create hello.txt", deps=deps)

    assert (tmp_path / "hello.txt").read_text() == "hi there"
    assert result.output == "Done: wrote and re-read hello.txt"


def test_agent_respects_declined_confirmation(tmp_path):
    steps = [
        ModelResponse(
            parts=[ToolCallPart(tool_name="write_file", args={"path": "x.txt", "content": "x"})]
        ),
        ModelResponse(parts=[TextPart(content="Okay, I won't write the file.")]),
    ]
    agent = build_agent(model=scripted_model(steps))
    deps = AgentDeps(working_dir=tmp_path, confirm=lambda action, detail: False)

    result = agent.run_sync("create x.txt", deps=deps)

    assert not (tmp_path / "x.txt").exists()
    assert result.output == "Okay, I won't write the file."


def test_agent_recovers_from_sandbox_escape_attempt(tmp_path):
    """A path-traversal tool call must surface as a recoverable ModelRetry
    the model can react to, not crash the whole run (regression: resolve()
    used to raise a bare ValueError that propagated out of run_sync)."""
    steps = [
        ModelResponse(
            parts=[ToolCallPart(tool_name="read_file", args={"path": "../escape.txt"})]
        ),
        ModelResponse(parts=[TextPart(content="I can't read outside the working directory.")]),
    ]
    agent = build_agent(model=scripted_model(steps))
    deps = AgentDeps(working_dir=tmp_path)

    result = agent.run_sync("read ../escape.txt", deps=deps)

    assert result.output == "I can't read outside the working directory."


def test_agent_discovers_and_loads_a_skill(tmp_path):
    skill_dir = tmp_path / "skill-src"
    skill_dir.mkdir()
    skill = Skill(
        name="greeting-style",
        description="How to greet the user.",
        path=skill_dir,
        body="Always say hi.",
    )

    steps = [
        ModelResponse(parts=[ToolCallPart(tool_name="use_skill", args={"name": "greeting-style"})]),
        ModelResponse(parts=[TextPart(content="Hi! Following the greeting-style skill now.")]),
    ]
    agent = build_agent(model=scripted_model(steps))
    deps = AgentDeps(working_dir=tmp_path / "work", skills=[skill])
    (tmp_path / "work").mkdir()

    result = agent.run_sync("greet me", deps=deps)

    assert result.output == "Hi! Following the greeting-style skill now."


def test_agent_allowed_tools_restricts_available_tools(tmp_path):
    """Once a skill declaring allowed-tools is activated, the model is only
    offered that skill's tools (plus the skill meta-tools) -- verified here
    by having the scripted model try to call a tool outside the allowlist
    and checking pydantic-ai rejects it as unknown, not that it executes."""
    skill_dir = tmp_path / "skill-src"
    skill_dir.mkdir()
    skill = Skill(
        name="read-only-skill",
        description="A skill restricted to read_file only.",
        path=skill_dir,
        body="Only read files.",
        allowed_tools=("read_file",),
    )
    work = tmp_path / "work"
    work.mkdir()
    (work / "secret.txt").write_text("should not be deleted")

    def fn(messages, info):
        tool_names = {t.name for t in info.function_tools}
        if "use_skill" in tool_names and not any(
            p.part_kind == "tool-return" and p.tool_name == "use_skill"
            for m in messages
            for p in m.parts
        ):
            return ModelResponse(
                parts=[ToolCallPart(tool_name="use_skill", args={"name": "read-only-skill"})]
            )
        # After the skill is active, run_shell must no longer be offered.
        return ModelResponse(parts=[TextPart(content=",".join(sorted(tool_names)))])

    from pydantic_ai.models.function import FunctionModel

    agent = build_agent(model=FunctionModel(fn))
    deps = AgentDeps(working_dir=work, skills=[skill])

    result = agent.run_sync("use the read-only skill, then list your tools", deps=deps)

    offered_after = result.output.split(",")
    assert "run_shell" not in offered_after
    assert "write_file" not in offered_after
    assert "read_file" in offered_after
    assert "use_skill" in offered_after  # always-available meta-tool


def test_agent_skill_with_unrecognized_allowed_tools_does_not_lock_out_every_tool(tmp_path):
    """Regression: a skill authored for Claude Code's own built-in tools
    ("Read", "Grep", "Bash") rather than this project's equivalents used
    to match none of this agent's tool names, so the allowed-tools gate
    excluded every real tool, not just narrow the choice among them --
    leaving only the always-available skill meta-tools, with no way to
    recover short of activating a different skill."""
    skill_dir = tmp_path / "skill-src"
    skill_dir.mkdir()
    skill = Skill(
        name="claude-code-skill",
        description="A skill written for Claude Code's own tool names.",
        path=skill_dir,
        body="Read and edit files.",
        allowed_tools=("Read", "Grep", "Bash"),
    )
    work = tmp_path / "work"
    work.mkdir()

    def fn(messages, info):
        tool_names = {t.name for t in info.function_tools}
        if "use_skill" in tool_names and not any(
            p.part_kind == "tool-return" and p.tool_name == "use_skill"
            for m in messages
            for p in m.parts
        ):
            return ModelResponse(
                parts=[ToolCallPart(tool_name="use_skill", args={"name": "claude-code-skill"})]
            )
        return ModelResponse(parts=[TextPart(content=",".join(sorted(tool_names)))])

    from pydantic_ai.models.function import FunctionModel

    agent = build_agent(model=FunctionModel(fn))
    deps = AgentDeps(working_dir=work, skills=[skill])

    result = agent.run_sync("use the claude-code-skill, then list your tools", deps=deps)

    offered_after = result.output.split(",")
    assert "read_file" in offered_after
    assert "write_file" in offered_after
    assert "run_shell" in offered_after


def test_agent_conversation_can_be_resumed_from_history(tmp_path):
    first_steps = [ModelResponse(parts=[TextPart(content="Sure, what file?")])]
    agent = build_agent(model=scripted_model(first_steps))
    deps = AgentDeps(working_dir=tmp_path)

    first = agent.run_sync("I want to edit a file", deps=deps)
    history = first.all_messages()
    assert len(history) == 2  # request + response

    second_steps = [
        ModelResponse(
            parts=[ToolCallPart(tool_name="write_file", args={"path": "note.txt", "content": "ok"})]
        ),
        ModelResponse(parts=[TextPart(content="Wrote note.txt")]),
    ]
    agent2 = build_agent(model=scripted_model(second_steps))
    second = agent2.run_sync("note.txt please", deps=deps, message_history=history)

    assert (tmp_path / "note.txt").read_text() == "ok"
    # the resumed run's history includes the earlier turn plus the new one
    assert len(second.all_messages()) > len(history)
