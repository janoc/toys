from __future__ import annotations

import builtins

import pytest

import coding_agent.cli as cli
from coding_agent.cli import make_confirm, parse_args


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
