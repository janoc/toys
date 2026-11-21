"""Command-line entry point: a one-shot runner or an interactive REPL."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .agent import DEFAULT_MODEL, build_agent
from .deps import AgentDeps
from .models import resolve_model
from .persistence import list_sessions, load_history, save_history
from .skills import discover_skills

DEFAULT_SKILLS_DIR = Path.home() / ".claude" / "skills"


def make_confirm(auto_approve: bool):
    if auto_approve:
        return lambda action, detail: True

    def confirm(action: str, detail: str) -> bool:
        reply = input(f"\n[{action}] {detail}\nAllow? [y/N] ").strip().lower()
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
        "Each immediate subdirectory with a SKILL.md is loaded as one skill.",
    )
    parser.add_argument("--session", default="default", help="Session id to persist/resume conversation history")
    parser.add_argument("--new", action="store_true", help="Start a fresh conversation, discarding any saved session history")
    parser.add_argument("--yes", action="store_true", help="Auto-approve file writes/edits and shell commands")
    parser.add_argument("--list-sessions", action="store_true", help="List saved session ids and exit")
    return parser.parse_args(argv)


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

    agent = build_agent(resolve_model(args.model, args.base_url, args.api_key))
    deps = AgentDeps(
        working_dir=working_dir,
        confirm=make_confirm(args.yes),
        sandbox=not args.no_sandbox,
        skills=skills,
    )
    history = [] if args.new else load_history(args.session)

    if args.prompt:
        history = _run_turn(agent, deps, args.prompt, history)
        save_history(args.session, history)
        return 0

    model_label = f"{args.model} @ {args.base_url}" if args.base_url else args.model
    print(
        f"coding-agent | model={model_label} dir={working_dir} "
        f"session={args.session} skills={len(skills)}"
    )
    print("Type 'exit' or Ctrl-D to quit.\n")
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
        history = _run_turn(agent, deps, user_input, history)
        save_history(args.session, history)

    return 0


def _run_turn(agent, deps: AgentDeps, prompt: str, history) -> list:
    result = agent.run_sync(prompt, deps=deps, message_history=history)
    print(result.output)
    return result.all_messages()


if __name__ == "__main__":
    raise SystemExit(main())
