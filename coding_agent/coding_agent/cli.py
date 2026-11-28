"""Command-line entry point: a one-shot runner or an interactive REPL."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    import readline
except ImportError:  # pragma: no cover - stdlib readline isn't available on stock Windows Python
    readline = None

from pydantic_ai.messages import (
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
)

from .agent import DEFAULT_MODEL, build_agent, build_summarizer_agent
from .deps import AgentDeps
from .models import resolve_model
from .persistence import list_sessions, load_history, save_history
from .skills import Skill, discover_skills

DEFAULT_SKILLS_DIR = Path.home() / ".claude" / "skills"

# Defaults assume a 131072-token (128k) local context window
# (coding-agent-quickstart's own default --ctx-size, which it passes through
# as --max-context-tokens so the two stay in sync); override
# --max-context-tokens to match your own server if it's set to something
# else (a bare coding-agent run against an already-running server has no
# way to know its actual --ctx-size).
DEFAULT_MAX_CONTEXT_TOKENS = 131072
DEFAULT_COMPACT_TRIGGER_FRACTION = 0.75
DEFAULT_COMPACT_KEEP_TURNS = 2

COMPACTION_PROMPT = """\
Summarize the conversation above concisely, for your own future reference \
-- not for the user. Capture key facts, decisions made, files created or \
edited and their current state, and anything still pending. Be thorough \
but compact: this summary will replace the raw conversation above to free \
up context space, so anything you leave out is effectively forgotten. Do \
not call any tools -- just reply with the summary text itself.
"""

# REPL input (command-line editing/recall) history -- distinct from the
# conversation history in persistence.py. One shared file across sessions,
# like an ordinary shell's history, not scoped per --session.
REPL_HISTORY_FILE = Path.home() / ".coding_agent" / "repl_history"
REPL_HISTORY_MAX_ENTRIES = 1000


def _load_repl_history() -> None:
    """Enable readline-backed line editing (arrow keys, Ctrl-A/E, etc.) and
    load the persisted REPL input history, if any. A no-op where readline
    isn't available (input() still works, just without editing/history)."""
    if readline is None:
        return
    readline.set_history_length(REPL_HISTORY_MAX_ENTRIES)
    try:
        readline.read_history_file(REPL_HISTORY_FILE)
    except FileNotFoundError:
        pass
    except OSError as exc:
        print(f"warning: couldn't load REPL history: {exc}", file=sys.stderr)


def _save_repl_history() -> None:
    if readline is None:
        return
    try:
        REPL_HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
        readline.write_history_file(REPL_HISTORY_FILE)
    except OSError as exc:
        print(f"warning: couldn't save REPL history: {exc}", file=sys.stderr)


def make_confirm(auto_approve: bool):
    if auto_approve:
        return lambda action, detail: True

    def confirm(action: str, detail: str) -> bool:
        try:
            reply = input(f"\n[{action}] {detail}\nAllow? [y/N] ").strip().lower()
        except EOFError:
            # No TTY/stdin to ask (e.g. a script or CI running one-shot
            # without --yes): treat as declined rather than crash the run.
            print()
            return False
        return reply in ("y", "yes")

    return confirm


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="coding-agent", description=__doc__)
    parser.add_argument("prompt", nargs="?", help="Run a single prompt and exit (omit for a REPL).")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=(
            f"pydantic-ai model string (default: {DEFAULT_MODEL}). For a local model via Ollama, "
            "use 'ollama:<name>' (e.g. ollama:llama3.2); for any other local OpenAI-compatible "
            "server (llama.cpp, LM Studio, vLLM, ...), pass the bare model name together with --base-url."
        ),
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Base URL of a local OpenAI-compatible server (e.g. http://localhost:8080/v1). "
        "When set, --model is treated as a plain model name served by that endpoint.",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="API key for --base-url, if the local server requires one (most don't).",
    )
    parser.add_argument("--dir", default=".", help="Working directory the agent is sandboxed to (default: cwd)")
    parser.add_argument(
        "--no-sandbox",
        action="store_true",
        help="Don't OS-sandbox run_shell (bubblewrap/sandbox-exec). The file tools are "
        "always confined to --dir regardless of this flag.",
    )
    parser.add_argument(
        "--skills-dir",
        default=str(DEFAULT_SKILLS_DIR),
        help=f"Directory of Claude Code skills to make available (default: {DEFAULT_SKILLS_DIR}). "
        "Each subdirectory with a SKILL.md is loaded as one skill; a subdirectory with no "
        "SKILL.md of its own is treated as a namespace and searched one level deeper "
        "(skills found there are addressed as namespace:name).",
    )
    parser.add_argument("--session", default="default", help="Session id to persist/resume conversation history")
    parser.add_argument("--new", action="store_true", help="Start a fresh conversation, discarding any saved session history")
    parser.add_argument("--yes", action="store_true", help="Auto-approve file writes/edits and shell commands")
    parser.add_argument("--list-sessions", action="store_true", help="List saved session ids and exit")
    parser.add_argument(
        "--max-context-tokens",
        type=int,
        default=DEFAULT_MAX_CONTEXT_TOKENS,
        help=f"The model/server's context window, used to decide when to auto-compact "
        f"conversation history (default: {DEFAULT_MAX_CONTEXT_TOKENS}; coding-agent-quickstart "
        "passes its own --ctx-size through here automatically).",
    )
    parser.add_argument(
        "--compact-trigger-fraction",
        type=float,
        default=DEFAULT_COMPACT_TRIGGER_FRACTION,
        help="Auto-compact once input tokens reach this fraction of --max-context-tokens "
        f"(default: {DEFAULT_COMPACT_TRIGGER_FRACTION}).",
    )
    parser.add_argument(
        "--compact-keep-turns",
        type=int,
        default=DEFAULT_COMPACT_KEEP_TURNS,
        help="Number of most recent turns to keep verbatim when auto-compacting; everything "
        f"older is replaced by one summary (default: {DEFAULT_COMPACT_KEEP_TURNS}).",
    )
    parser.add_argument(
        "--no-compact",
        action="store_true",
        help="Disable automatic conversation-history compaction.",
    )
    args = parser.parse_args(argv)
    if not (0.0 < args.compact_trigger_fraction <= 1.0):
        parser.error("--compact-trigger-fraction must be between 0.0 (exclusive) and 1.0 (inclusive)")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.list_sessions:
        sessions = list_sessions()
        print("\n".join(sessions) if sessions else "(no saved sessions)")
        return 0

    working_dir = Path(args.dir).resolve()
    if not working_dir.is_dir():
        print(f"error: --dir '{args.dir}' is not a directory", file=sys.stderr)
        return 1

    skills = discover_skills(Path(args.skills_dir).expanduser())

    model = resolve_model(args.model, args.base_url, args.api_key)
    agent = build_agent(model)
    summarizer_agent = build_summarizer_agent(model)
    deps = AgentDeps(
        working_dir=working_dir,
        confirm=make_confirm(args.yes),
        sandbox=not args.no_sandbox,
        skills=skills,
    )
    history = [] if args.new else load_history(args.session)
    compact_at_tokens = (
        None if args.no_compact else int(args.max_context_tokens * args.compact_trigger_fraction)
    )

    if args.prompt:
        try:
            _run_and_save(
                agent, deps, args.prompt, history, args.session,
                summarizer_agent=summarizer_agent,
                compact_at_tokens=compact_at_tokens, compact_keep_turns=args.compact_keep_turns,
            )
        except Exception as exc:  # noqa: BLE001 -- a bug in a tool, the model
            # exceeding a retry limit, etc. should produce a clean error
            # message, not a raw traceback (the REPL loop below already
            # does this; a one-shot run was missing the same handling).
            print(f"error: {exc}", file=sys.stderr)
            return 1
        return 0

    model_label = f"{args.model} @ {args.base_url}" if args.base_url else args.model
    print(
        f"coding-agent | model={model_label} dir={working_dir} "
        f"session={args.session} skills={len(skills)}"
    )
    if skills:
        print(_skills_help_text(skills))
    print("Type 'exit' or Ctrl-D to quit. /help lists skills again; /<name> runs one (tab-completes).\n")
    _load_repl_history()
    _setup_tab_completion(skills)
    while True:
        try:
            user_input = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_input:
            continue
        if user_input in ("exit", "quit"):
            break
        try:
            history = _run_and_save(
                agent, deps, user_input, history, args.session,
                summarizer_agent=summarizer_agent,
                compact_at_tokens=compact_at_tokens, compact_keep_turns=args.compact_keep_turns,
            )
        except Exception as exc:  # noqa: BLE001 -- last-resort REPL safety net
            # A bug in a tool, the model API, etc. shouldn't kill the whole
            # interactive session; that turn's history is simply not saved.
            print(f"error: {exc}", file=sys.stderr)

    _save_repl_history()
    return 0


_CLEAR_LINE = "\r" + " " * 60 + "\r"


async def _report_progress(ctx, events) -> None:
    """Printed live while a turn runs, so a slow model (a big local model
    on CPU, a slow API, a long-running tool call) doesn't look hung -- the
    only feedback without this is the final answer, however long that takes.

    pydantic-ai calls this fresh for each model request within a turn (one
    tool-calling round trip can involve several), not once for the whole
    turn -- so it only reacts to the specific events that actually change
    what's happening, rather than unconditionally re-printing "thinking..."
    on every invocation regardless of whether anything changed.
    """
    async for event in events:
        if isinstance(event, FunctionToolCallEvent):
            print(f"{_CLEAR_LINE}  -> running {event.part.tool_name}...", end="", flush=True)
        elif isinstance(event, FunctionToolResultEvent):
            print(f"{_CLEAR_LINE}  thinking...", end="", flush=True)


def _skills_help_text(skills: list[Skill]) -> str:
    if not skills:
        return "(no skills found)"
    lines = "\n".join(f"  /{skill.name}: {skill.description}" for skill in skills)
    return f"Available skills:\n{lines}"


def _local_slash_response(prompt: str, skills: list[Skill]) -> str | None:
    """Handle slash input that should never reach the model: a bare "/" or
    "/help" (show what's available) and an unmatched "/<name>" -- there's
    nothing for the model to act on, so say so immediately rather than
    spending a slow turn (seconds to minutes, for a local model) on input
    that was never going to resolve to anything.

    Returns the text to print directly, or None if `prompt` isn't a slash
    command, or is one that matches a real skill (left to
    _expand_slash_command, which sends it on to the model as usual).
    """
    if not prompt.startswith("/"):
        return None
    name, _, _ = prompt[1:].partition(" ")
    if name in ("", "help"):
        return _skills_help_text(skills)
    if any(skill.name.lower() == name.lower() for skill in skills):
        return None
    return f"No skill named '{name}'.\n\n{_skills_help_text(skills)}"


def _setup_tab_completion(skills: list[Skill]) -> None:
    """Tab-completes "/<skill-name>" in the REPL, so discovering what's
    available doesn't depend on remembering to type /help first."""
    if readline is None:
        return
    names = sorted(f"/{skill.name}" for skill in skills)

    def completer(text: str, state: int) -> str | None:
        matches = [name for name in names if name.startswith(text)]
        return matches[state] if state < len(matches) else None

    readline.set_completer(completer)
    readline.parse_and_bind("tab: complete")


def _expand_slash_command(prompt: str, skills: list[Skill]) -> str:
    """Rewrite "/<skill-name> ..." into an explicit instruction to load and
    run that skill.

    Claude Code's own convention is that "/<name>" invokes a skill/command
    directly; users naturally reach for the same syntax here. But a bare
    "/review-and-refactor" with no other words gives a model -- especially a
    small local one -- very little to work with, and it reliably fails to
    connect that input to a same-named entry in the skills list on its own,
    inventing an unrelated shell command instead. Expanding it to an
    explicit sentence here means this doesn't depend on the model making
    that connection at all.
    """
    if not prompt.startswith("/"):
        return prompt
    name, _, remainder = prompt[1:].partition(" ")
    for skill in skills:
        if skill.name.lower() == name.lower():
            remainder = remainder.strip()
            suffix = f" {remainder}" if remainder else ""
            return f"Use the '{skill.name}' skill (use_skill) and carry out its instructions.{suffix}"
    return prompt


def _turn_start_indices(history: list) -> list[int]:
    """Indices in `history` where a new user-initiated turn begins: a
    ModelRequest carrying a UserPromptPart, as opposed to one carrying only
    a ToolReturnPart/RetryPromptPart, which is a continuation within the
    same turn's tool-calling round trip, not a new one.

    This is derived from the messages' own content rather than tracked
    separately as the REPL loop runs, so it gives the same answer whether
    `history` was just built up in this process or loaded fresh from a
    persisted session.
    """
    return [
        i
        for i, message in enumerate(history)
        if isinstance(message, ModelRequest)
        and any(isinstance(part, UserPromptPart) for part in message.parts)
    ]


def _latest_input_tokens(history: list) -> int:
    """The most recent model response's reported input-token count -- the
    closest available estimate of how much context space the *next* turn
    would start from, since each request within a turn resends the
    whole growing history and that response's usage reflects the largest
    request made while producing it."""
    for message in reversed(history):
        if isinstance(message, ModelResponse) and message.usage.input_tokens:
            return message.usage.input_tokens
    return 0


def _compact_history(
    summarizer_agent, deps: AgentDeps, history: list, keep_turns: int
) -> tuple[list, str] | None:
    """Summarize everything except the most recent `keep_turns` user turns,
    replacing it with one synthetic summary exchange. Returns None if
    there aren't more than `keep_turns` turns yet (nothing usefully
    compactable).

    `summarizer_agent` must be a tool-free agent (build_summarizer_agent())
    sharing the main agent's model -- not the main, tool-enabled agent.
    Relying on COMPACTION_PROMPT's prose "do not call any tools" alone
    isn't a real guarantee: a model, especially a small local one, can
    and does ignore that, and a tool call made during what's supposed to
    be a plain summarization step would have real, unintended side
    effects. No tools registered means there's nothing for it to call.
    """
    turn_starts = _turn_start_indices(history)
    if len(turn_starts) <= keep_turns:
        return None
    cutoff = turn_starts[-keep_turns]
    older, recent = history[:cutoff], history[cutoff:]

    summary_result = summarizer_agent.run_sync(COMPACTION_PROMPT, deps=deps, message_history=older)
    summary = summary_result.output

    compacted = [
        ModelRequest(
            parts=[
                UserPromptPart(
                    content=f"(Summary of earlier conversation, replacing it to save context space)\n\n{summary}"
                )
            ]
        ),
        ModelResponse(parts=[TextPart(content="Understood -- continuing from that summary.")]),
    ]
    return compacted + recent, summary


def _run_and_save(
    agent,
    deps: AgentDeps,
    prompt: str,
    history: list,
    session: str,
    summarizer_agent=None,
    compact_at_tokens: int | None = None,
    compact_keep_turns: int = DEFAULT_COMPACT_KEEP_TURNS,
) -> list:
    local_response = _local_slash_response(prompt, deps.skills)
    if local_response is not None:
        print(local_response)
        return history

    prompt = _expand_slash_command(prompt, deps.skills)
    print("  thinking...", end="", flush=True)
    result = agent.run_sync(
        prompt, deps=deps, message_history=history, event_stream_handler=_report_progress
    )
    print(_CLEAR_LINE, end="")
    print(result.output)
    history = result.all_messages()

    # This turn is already complete and successful at this point -- a
    # failure in the compaction step below (itself just optional upkeep)
    # must not discard it, so save_history() for the turn's own history
    # happens either way, not only on the success path through compaction.
    if compact_at_tokens and _latest_input_tokens(history) >= compact_at_tokens:
        print("  (compacting conversation history to free up context...)", end="", flush=True)
        try:
            compacted = _compact_history(summarizer_agent, deps, history, compact_keep_turns)
        except Exception as exc:  # noqa: BLE001 -- compaction is optional upkeep;
            # a failure in it (model error, network issue, ...) must not
            # discard this turn's own already-completed, successful result.
            print(_CLEAR_LINE, end="")
            print(f"  (conversation history compaction failed, skipped: {exc})")
        else:
            print(_CLEAR_LINE, end="")
            if compacted is not None:
                history, _summary = compacted
                print("  (conversation history compacted)")

    save_history(session, history)
    return history


if __name__ == "__main__":
    raise SystemExit(main())
