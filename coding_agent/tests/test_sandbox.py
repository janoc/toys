from __future__ import annotations

import stat
from pathlib import Path

from coding_agent import sandbox


def _make_fake_bwrap(tmp_path: Path, *, exit_code: int) -> str:
    """A fake `bwrap` binary that always exits with `exit_code`, regardless
    of its arguments -- stands in for a real bwrap that's installed but
    can't actually create namespaces (e.g. in a plain `docker run`)."""
    fake = tmp_path / "bwrap"
    fake.write_text(f"#!/bin/sh\nexit {exit_code}\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    return str(fake)


def test_bubblewrap_works_true_for_a_working_binary(tmp_path):
    fake = _make_fake_bwrap(tmp_path, exit_code=0)
    assert sandbox._bubblewrap_works(fake) is True


def test_bubblewrap_works_false_for_a_present_but_broken_binary(tmp_path):
    """Regression: a bwrap that exists on PATH but can't create namespaces
    (e.g. inside a container with no extra capabilities/seccomp allowances)
    used to be treated as available, wrapping the command in a doomed
    invocation that failed outright instead of falling back gracefully."""
    fake = _make_fake_bwrap(tmp_path, exit_code=1)
    assert sandbox._bubblewrap_works(fake) is False


def test_wrap_command_falls_back_to_none_when_bwrap_is_present_but_broken(monkeypatch, tmp_path):
    fake = _make_fake_bwrap(tmp_path, exit_code=1)
    monkeypatch.setattr(sandbox.shutil, "which", lambda name: fake)
    sandbox._bubblewrap_works.cache_clear()

    assert sandbox._bubblewrap_argv("echo hi", tmp_path) is None
