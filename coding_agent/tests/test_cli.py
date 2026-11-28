from __future__ import annotations

import builtins
import json

import pytest
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import DeltaToolCall, FunctionModel
from pydantic_ai.usage import RequestUsage

import coding_agent.cli as cli
from coding_agent.agent import build_agent, build_summarizer_agent
from coding_agent.cli import _expand_slash_command, _run_and_save, make_confirm, parse_args
from coding_agent.deps import AgentDeps
from coding_agent.skills import Skill


def test_make_confirm_auto_approve_always_true():
    confirm = make_confirm(auto_approve=True)
    assert confirm("write_file", "anything") is True


def test_make_confirm_interactive_yes(monkeypatch):
    monkeypatch.setattr(builtins, "input", lambda prompt: "y")
    confirm = make_confirm(auto_approve=False)
    assert confirm("write_file", "detail") is True


def test_make_confirm_interactive_no(monkeypatch):
    monkeypatch.setattr(builtins, "input", lambda prompt: "n")
    confirm = make_confirm(auto_approve=False)
    assert confirm("write_file", "detail") is False


def test_make_confirm_treats_eof_as_declined(monkeypatch):
    """Regression: no attached stdin (a script/CI running one-shot without
    --yes) used to crash the whole process with an uncaught EOFError."""

    def _raise_eof(prompt):
        raise EOFError

    monkeypatch.setattr(builtins, "input", _raise_eof)
    confirm = make_confirm(auto_approve=False)

    assert confirm("write_file", "detail") is False


def test_parse_args_defaults():
    args = parse_args([])
    assert args.prompt is None
    assert args.no_sandbox is False
    assert args.yes is False


def test_parse_args_no_sandbox_and_skills_dir():
    args = parse_args(["--no-sandbox", "--skills-dir", "/tmp/skills", "do the thing"])
    assert args.no_sandbox is True
    assert args.skills_dir == "/tmp/skills"
    assert args.prompt == "do the thing"


def test_parse_args_rejects_compact_trigger_fraction_above_one():
    with pytest.raises(SystemExit):
        parse_args(["--compact-trigger-fraction", "1.5"])


def test_parse_args_rejects_compact_trigger_fraction_zero_or_negative():
    with pytest.raises(SystemExit):
        parse_args(["--compact-trigger-fraction", "0"])
    with pytest.raises(SystemExit):
        parse_args(["--compact-trigger-fraction", "-0.5"])


def test_parse_args_accepts_compact_trigger_fraction_at_the_boundaries():
    assert parse_args(["--compact-trigger-fraction", "1.0"]).compact_trigger_fraction == 1.0
    assert parse_args(["--compact-trigger-fraction", "0.01"]).compact_trigger_fraction == 0.01


def test_repl_history_round_trips_across_load_save(tmp_path, monkeypatch):
    """Command-line editing/recall (readline) history persists across REPL
    runs, like an ordinary shell's -- regression coverage for the feature
    itself, not just that importing readline doesn't crash anything."""
    if cli.readline is None:
        pytest.skip("readline not available on this platform")

    history_file = tmp_path / "repl_history"
    monkeypatch.setattr(cli, "REPL_HISTORY_FILE", history_file)

    cli.readline.clear_history()
    cli._load_repl_history()  # no file yet: must not raise
    cli.readline.add_history("list the files")
    cli.readline.add_history("run the tests")
    cli._save_repl_history()

    assert history_file.exists()

    cli.readline.clear_history()
    cli._load_repl_history()

    length = cli.readline.get_current_history_length()
    entries = [cli.readline.get_history_item(i) for i in range(1, length + 1)]
    assert entries == ["list the files", "run the tests"]


def test_repl_history_functions_are_noop_without_readline(monkeypatch):
    monkeypatch.setattr(cli, "readline", None)

    cli._load_repl_history()  # must not raise
    cli._save_repl_history()  # must not raise


def _skill(name: str, tmp_path) -> Skill:
    return Skill(name=name, description="d", path=tmp_path, body="Do the thing.")


def test_expand_slash_command_matches_skill_by_exact_name(tmp_path):
    """Regression: a bare "/review-and-refactor" with no other words gave a
    small local model nothing to connect to the same-named skill, so it
    invented an unrelated shell command instead of calling use_skill. The
    CLI now rewrites this deterministically rather than relying on the
    model to make that connection."""
    skills = [_skill("review-and-refactor", tmp_path)]

    out = _expand_slash_command("/review-and-refactor", skills)

    assert "review-and-refactor" in out
    assert "use_skill" in out


def test_expand_slash_command_keeps_remainder_as_extra_instructions(tmp_path):
    skills = [_skill("review-and-refactor", tmp_path)]

    out = _expand_slash_command("/review-and-refactor focus on error handling", skills)

    assert "review-and-refactor" in out
    assert "focus on error handling" in out


def test_expand_slash_command_is_case_insensitive(tmp_path):
    skills = [_skill("review-and-refactor", tmp_path)]

    out = _expand_slash_command("/Review-And-Refactor", skills)

    assert "review-and-refactor" in out


def test_expand_slash_command_leaves_unmatched_input_unchanged(tmp_path):
    skills = [_skill("review-and-refactor", tmp_path)]

    assert _expand_slash_command("/no-such-skill", skills) == "/no-such-skill"
    assert _expand_slash_command("not a slash command", skills) == "not a slash command"


def test_expand_slash_command_with_no_skills_leaves_input_unchanged():
    assert _expand_slash_command("/review-and-refactor", []) == "/review-and-refactor"


def test_local_slash_response_bare_slash_lists_skills(tmp_path):
    skills = [_skill("review-and-refactor", tmp_path)]

    out = cli._local_slash_response("/", skills)

    assert out is not None
    assert "/review-and-refactor" in out


def test_local_slash_response_help_lists_skills(tmp_path):
    skills = [_skill("review-and-refactor", tmp_path)]

    out = cli._local_slash_response("/help", skills)

    assert out is not None
    assert "/review-and-refactor" in out


def test_local_slash_response_no_skills_says_so(tmp_path):
    assert cli._local_slash_response("/help", []) == "(no skills found)"


def test_local_slash_response_unmatched_name_lists_available_skills(tmp_path):
    skills = [_skill("review-and-refactor", tmp_path)]

    out = cli._local_slash_response("/no-such-skill", skills)

    assert out is not None
    assert "no-such-skill" in out
    assert "/review-and-refactor" in out


def test_local_slash_response_matched_skill_returns_none_for_model_to_handle(tmp_path):
    """A real skill match is left to _expand_slash_command (sent to the
    model), not answered locally."""
    skills = [_skill("review-and-refactor", tmp_path)]

    assert cli._local_slash_response("/review-and-refactor", skills) is None


def test_local_slash_response_non_slash_input_returns_none(tmp_path):
    skills = [_skill("review-and-refactor", tmp_path)]

    assert cli._local_slash_response("just a normal prompt", skills) is None


def test_run_and_save_handles_unmatched_slash_locally_without_calling_the_model(tmp_path, capsys):
    """Regression target: there's nothing for the model to act on here, so
    this must not cost a model turn at all (seconds to minutes for a local
    model) -- just an instant local answer."""

    def fn(messages, info):
        raise AssertionError("the model should never be called for an unmatched slash command")

    agent = build_agent(model=FunctionModel(fn))
    deps = AgentDeps(working_dir=tmp_path, skills=[_skill("review-and-refactor", tmp_path)])

    history = _run_and_save(agent, deps, "/no-such-skill", [], "default")

    assert history == []
    out = capsys.readouterr().out
    assert "no-such-skill" in out
    assert "/review-and-refactor" in out


def test_tab_completion_completer_matches_skill_names_by_prefix(tmp_path, monkeypatch):
    skills = [_skill("review-and-refactor", tmp_path), _skill("greet-user", tmp_path)]
    captured = {}

    class FakeReadline:
        def set_completer(self, fn):
            captured["completer"] = fn

        def parse_and_bind(self, spec):
            captured["bound"] = spec

    monkeypatch.setattr(cli, "readline", FakeReadline())

    cli._setup_tab_completion(skills)

    completer = captured["completer"]
    assert completer("/re", 0) == "/review-and-refactor"
    assert completer("/re", 1) is None
    assert completer("/g", 0) == "/greet-user"
    assert captured["bound"] == "tab: complete"


def test_tab_completion_is_noop_without_readline(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "readline", None)

    cli._setup_tab_completion([_skill("review-and-refactor", tmp_path)])  # must not raise


def test_run_and_save_reports_progress_without_redundant_reprints(tmp_path, capsys, monkeypatch):
    """event_stream_handler feedback (regression): the handler is invoked
    fresh for each model-request step within a turn, not once per turn, so a
    naive implementation that unconditionally prints "thinking..." on every
    invocation produces redundant back-to-back reprints instead of a clean
    thinking -> running tool -> thinking -> done transition."""
    monkeypatch.setattr(cli, "save_history", lambda session, history: None)

    steps = iter(
        [
            {0: DeltaToolCall(name="write_file", json_args=json.dumps({"path": "x.txt", "content": "hi"}))},
            "Done.",
        ]
    )

    async def stream_fn(messages, info):
        yield next(steps)

    agent = build_agent(model=FunctionModel(stream_function=stream_fn))
    deps = AgentDeps(working_dir=tmp_path)

    _run_and_save(agent, deps, "write a file", [], "default")

    out = capsys.readouterr().out
    assert out.count("thinking...") == 2  # once before the tool call, once after
    assert "-> running write_file..." in out
    assert out.rstrip("\n").endswith("Done.")


def test_run_and_save_expands_slash_command_before_sending_to_the_model(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "save_history", lambda session, history: None)
    skill = _skill("review-and-refactor", tmp_path)
    seen_prompts = []

    async def stream_fn(messages, info):
        seen_prompts.append(messages[-1].parts[-1].content)
        yield "ok"

    agent = build_agent(model=FunctionModel(stream_function=stream_fn))
    deps = AgentDeps(working_dir=tmp_path, skills=[skill])

    _run_and_save(agent, deps, "/review-and-refactor", [], "default")

    assert any("use_skill" in p and "review-and-refactor" in p for p in seen_prompts)


def test_main_one_shot_reports_tool_retry_exhaustion_without_a_traceback(tmp_path, monkeypatch, capsys):
    """Regression: the one-shot ("coding-agent 'prompt'") path had no error
    handling around run_sync, unlike the REPL loop below it in main() -- a
    tool that exceeds its retry limit (e.g. a model repeatedly getting
    edit_file's old_string wrong, as happened for real against a small
    local model) crashed the whole process with a raw traceback instead of
    a clean error message."""
    (tmp_path / "x.txt").write_text("something else")

    async def stream_fn(messages, info):
        yield {
            0: DeltaToolCall(
                name="edit_file",
                json_args=json.dumps({"path": "x.txt", "old_string": "nope", "new_string": "y"}),
            )
        }

    agent = build_agent(model=FunctionModel(stream_function=stream_fn))
    monkeypatch.setattr(cli, "build_agent", lambda model: agent)
    monkeypatch.setattr(cli, "build_summarizer_agent", lambda model: agent)
    monkeypatch.setattr(cli, "save_history", lambda session, history: None)

    exit_code = cli.main(
        [
            "--dir", str(tmp_path),
            "--skills-dir", str(tmp_path / "no-skills"),
            "--yes",
            "--new",
            "fix the file",
        ]
    )

    assert exit_code == 1
    err = capsys.readouterr().err
    assert "error:" in err
    assert "Traceback" not in err


def _turn(user_text: str, answer_text: str) -> list:
    """A minimal no-tool-calls turn: one ModelRequest + one ModelResponse."""
    return [
        ModelRequest(parts=[UserPromptPart(content=user_text)]),
        ModelResponse(parts=[TextPart(content=answer_text)]),
    ]


def test_turn_start_indices_identifies_user_initiated_turns():
    history = [
        ModelRequest(parts=[UserPromptPart(content="first")]),
        ModelResponse(parts=[TextPart(content="a1")]),
        ModelRequest(parts=[UserPromptPart(content="second")]),
        ModelResponse(parts=[TextPart(content="calling a tool")]),
        ModelRequest(parts=[ToolReturnPart(tool_name="x", content="result", tool_call_id="1")]),
        ModelResponse(parts=[TextPart(content="a2")]),
        ModelRequest(parts=[UserPromptPart(content="third")]),
        ModelResponse(parts=[TextPart(content="a3")]),
    ]

    assert cli._turn_start_indices(history) == [0, 2, 6]


def test_latest_input_tokens_returns_most_recent_nonzero_usage():
    history = (
        _turn("a", "b")
        + [ModelResponse(parts=[TextPart(content="x")], usage=RequestUsage(input_tokens=1000))]
        + _turn("c", "d")
    )
    # overwrite the second turn's response usage explicitly
    history[-1] = ModelResponse(parts=[TextPart(content="d")], usage=RequestUsage(input_tokens=4000))

    assert cli._latest_input_tokens(history) == 4000


def test_latest_input_tokens_defaults_to_zero_with_no_usage_recorded():
    assert cli._latest_input_tokens(_turn("a", "b")) == 0


def test_compact_history_returns_none_when_not_enough_turns(tmp_path):
    history = _turn("a", "b") + _turn("c", "d")
    agent = build_agent(model=FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart(content="summary")])))
    deps = AgentDeps(working_dir=tmp_path)

    assert cli._compact_history(agent, deps, history, keep_turns=2) is None


def test_compact_history_summarizes_older_turns_and_keeps_recent_verbatim(tmp_path):
    history = _turn("one", "a1") + _turn("two", "a2") + _turn("three", "a3")
    seen_message_history = []

    def fn(messages, info):
        seen_message_history.append(list(messages))
        return ModelResponse(parts=[TextPart(content="SUMMARY TEXT")])

    summarizer_agent = build_summarizer_agent(model=FunctionModel(fn))
    deps = AgentDeps(working_dir=tmp_path)

    result = cli._compact_history(summarizer_agent, deps, history, keep_turns=1)

    assert result is not None
    new_history, summary = result
    assert summary == "SUMMARY TEXT"
    # the compaction call only saw the turns being summarized away, not the kept ones
    compaction_prompt_messages = seen_message_history[-1]
    # everything before the new compaction-request message is exactly the
    # turns being summarized away -- the kept turn was never sent here
    assert compaction_prompt_messages[:-1] == history[:4]
    assert compaction_prompt_messages[-1].parts[0].content == cli.COMPACTION_PROMPT
    # the result keeps the last turn verbatim, with a synthetic summary pair ahead of it
    assert new_history[-2:] == history[-2:]
    assert len(new_history) == len(history[-2:]) + 2
    assert "SUMMARY TEXT" in new_history[0].parts[0].content


def test_compact_history_offers_the_summarizer_no_tools_at_all(tmp_path):
    """Regression: the compaction summarization call used to run through
    the same tool-enabled agent as the real conversation, relying only on
    COMPACTION_PROMPT's prose "do not call any tools" -- a model, especially
    a small local one, can and does ignore that. build_summarizer_agent()
    has no tools registered, so this checks there is actually nothing to
    call, a structural guarantee rather than a prompt-level one."""
    history = _turn("one", "a1") + _turn("two", "a2") + _turn("three", "a3")
    seen_tool_names = []

    def fn(messages, info):
        seen_tool_names.append({t.name for t in info.function_tools})
        return ModelResponse(parts=[TextPart(content="SUMMARY TEXT")])

    summarizer_agent = build_summarizer_agent(model=FunctionModel(fn))
    deps = AgentDeps(working_dir=tmp_path)

    cli._compact_history(summarizer_agent, deps, history, keep_turns=1)

    assert seen_tool_names == [set()]


def test_run_and_save_keeps_the_completed_turn_when_compaction_fails(tmp_path, monkeypatch):
    """Regression: save_history() used to run only after the compaction
    block, so an exception raised by the (purely optional) compaction
    step -- a model error, a network issue, anything -- propagated out of
    _run_and_save and discarded this turn's own already-completed,
    successful result instead of just skipping compaction for this turn."""
    async def stream_fn(messages, info):
        yield "the real answer"

    agent = build_agent(model=FunctionModel(stream_function=stream_fn))
    deps = AgentDeps(working_dir=tmp_path)
    saved = {}

    monkeypatch.setattr(cli, "save_history", lambda session, history: saved.setdefault("history", history))
    monkeypatch.setattr(cli, "_latest_input_tokens", lambda history: 9999)

    def _boom(*args, **kwargs):
        raise RuntimeError("summarizer model unreachable")

    monkeypatch.setattr(cli, "_compact_history", _boom)

    result_history = _run_and_save(agent, deps, "hi", [], "default", compact_at_tokens=100)

    assert result_history[-1].parts[0].content == "the real answer"
    assert saved["history"] == result_history


def test_run_and_save_triggers_compaction_once_threshold_crossed(tmp_path, monkeypatch):
    async def stream_fn(messages, info):
        yield "ok"

    agent = build_agent(model=FunctionModel(stream_function=stream_fn))
    deps = AgentDeps(working_dir=tmp_path)
    saved = {}

    monkeypatch.setattr(cli, "save_history", lambda session, history: saved.setdefault("history", history))
    monkeypatch.setattr(cli, "_latest_input_tokens", lambda history: 9999)
    monkeypatch.setattr(cli, "_compact_history", lambda agent, deps, history, keep_turns: (["sentinel"], "s"))

    result_history = _run_and_save(agent, deps, "hi", [], "default", compact_at_tokens=100)

    assert result_history == ["sentinel"]
    assert saved["history"] == ["sentinel"]


def test_run_and_save_does_not_compact_below_threshold(tmp_path, monkeypatch):
    async def stream_fn(messages, info):
        yield "ok"

    agent = build_agent(model=FunctionModel(stream_function=stream_fn))
    deps = AgentDeps(working_dir=tmp_path)

    monkeypatch.setattr(cli, "save_history", lambda session, history: None)
    monkeypatch.setattr(cli, "_latest_input_tokens", lambda history: 10)

    def _must_not_be_called(*args, **kwargs):
        raise AssertionError("compaction should not run below the threshold")

    monkeypatch.setattr(cli, "_compact_history", _must_not_be_called)

    result_history = _run_and_save(agent, deps, "hi", [], "default", compact_at_tokens=100)

    assert result_history != ["sentinel"]


def test_run_and_save_never_compacts_when_disabled(tmp_path, monkeypatch):
    async def stream_fn(messages, info):
        yield "ok"

    agent = build_agent(model=FunctionModel(stream_function=stream_fn))
    deps = AgentDeps(working_dir=tmp_path)

    monkeypatch.setattr(cli, "save_history", lambda session, history: None)
    monkeypatch.setattr(cli, "_latest_input_tokens", lambda history: 999_999)

    def _must_not_be_called(*args, **kwargs):
        raise AssertionError("compaction should not run when compact_at_tokens is None")

    monkeypatch.setattr(cli, "_compact_history", _must_not_be_called)

    _run_and_save(agent, deps, "hi", [], "default", compact_at_tokens=None)
