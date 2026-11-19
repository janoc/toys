"""Command-line entry point: a one-shot runner or an interactive REPL."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .agent import DEFAULT_MODEL, build_agent
from .deps import AgentDeps
from .persistence import list_sessions, load_history, save_history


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
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"pydantic-ai model string (default: {DEFAULT_MODEL})")
    parser.add_argument("--dir", default=".", help="Working directory the agent is sandboxed to (default: cwd)")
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

    agent = build_agent(args.model)
    deps = AgentDeps(working_dir=working_dir, confirm=make_confirm(args.yes))
    history = [] if args.new else load_history(args.session)

    if args.prompt:
        history = _run_turn(agent, deps, args.prompt, history)
        save_history(args.session, history)
        return 0

    print(f"coding-agent | model={args.model} dir={working_dir} session={args.session}")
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
