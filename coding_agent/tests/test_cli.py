from __future__ import annotations

import builtins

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
