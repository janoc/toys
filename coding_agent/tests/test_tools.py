from __future__ import annotations

import os
import time
from pathlib import Path

import pytest
from pydantic_ai import ModelRetry

from coding_agent import sandbox, tools
from coding_agent.skills import Skill


def test_write_then_read_round_trip(make_ctx, tmp_path):
    ctx = make_ctx()
    tools.write_file(ctx, "greeting.txt", "hello world")
    assert (tmp_path / "greeting.txt").read_text() == "hello world"
    assert tools.read_file(ctx, "greeting.txt") == "1\thello world"


def test_write_file_creates_parent_dirs(make_ctx, tmp_path):
    ctx = make_ctx()
    tools.write_file(ctx, "nested/dir/file.txt", "x")
    assert (tmp_path / "nested" / "dir" / "file.txt").read_text() == "x"


def test_write_file_on_existing_directory_raises_retry(make_ctx, tmp_path):
    ctx = make_ctx()
    (tmp_path / "adir").mkdir()
    with pytest.raises(ModelRetry):
        tools.write_file(ctx, "adir", "hi")


def test_read_file_missing_raises_retry(make_ctx):
    ctx = make_ctx()
    with pytest.raises(ModelRetry):
        tools.read_file(ctx, "nope.txt")


def test_read_file_offset_and_limit(make_ctx, tmp_path):
    ctx = make_ctx()
    tools.write_file(ctx, "f.txt", "\n".join(f"line{i}" for i in range(1, 6)))
    out = tools.read_file(ctx, "f.txt", offset=2, limit=2)
    assert out == "2\tline2\n3\tline3"


def test_edit_file_exact_replace(make_ctx, tmp_path):
    ctx = make_ctx()
    tools.write_file(ctx, "f.txt", "foo bar foo")
    tools.edit_file(ctx, "f.txt", "bar", "baz")
    assert (tmp_path / "f.txt").read_text() == "foo baz foo"


def test_edit_file_ambiguous_without_replace_all_raises(make_ctx):
    ctx = make_ctx()
    tools.write_file(ctx, "f.txt", "foo foo")
    with pytest.raises(ModelRetry):
        tools.edit_file(ctx, "f.txt", "foo", "bar")


def test_edit_file_replace_all(make_ctx, tmp_path):
    ctx = make_ctx()
    tools.write_file(ctx, "f.txt", "foo foo foo")
    tools.edit_file(ctx, "f.txt", "foo", "bar", replace_all=True)
    assert (tmp_path / "f.txt").read_text() == "bar bar bar"


def test_edit_file_not_found_string_raises(make_ctx):
    ctx = make_ctx()
    tools.write_file(ctx, "f.txt", "foo")
    with pytest.raises(ModelRetry):
        tools.edit_file(ctx, "f.txt", "missing", "x")


def test_edit_file_on_non_utf8_file_raises_retry(make_ctx, tmp_path):
    ctx = make_ctx()
    (tmp_path / "bin.dat").write_bytes(b"\xff\xfe\x00bad")
    with pytest.raises(ModelRetry):
        tools.edit_file(ctx, "bin.dat", "a", "b")


def test_edit_file_on_existing_directory_raises_retry(make_ctx, tmp_path):
    ctx = make_ctx()
    (tmp_path / "adir").mkdir()
    with pytest.raises(ModelRetry):
        tools.edit_file(ctx, "adir", "x", "y")


def test_write_declined_raises_retry(make_ctx):
    ctx = make_ctx(confirm=lambda action, detail: False)
    with pytest.raises(ModelRetry):
        tools.write_file(ctx, "f.txt", "x")


def test_write_file_asks_for_confirmation_before_checking_target_is_a_directory(make_ctx, tmp_path):
    """Regression: confirm() used to run after the is_dir() check, so a
    write targeting an existing directory revealed that fact (via the
    error message) before the user had any chance to approve or decline
    the action at all."""
    (tmp_path / "adir").mkdir()
    calls = []

    def confirm(action, detail):
        calls.append((action, detail))
        return False  # decline, so a bug that skips confirm entirely would still raise

    ctx = make_ctx(confirm=confirm)

    with pytest.raises(ModelRetry):
        tools.write_file(ctx, "adir", "hi")

    assert calls == [("write_file", "write 2 chars to adir")]


def test_write_file_raises_retry_when_ancestor_is_a_file(make_ctx, tmp_path):
    ctx = make_ctx()
    (tmp_path / "foo").write_text("I'm a file, not a directory")
    with pytest.raises(ModelRetry):
        tools.write_file(ctx, "foo/bar.txt", "x")


def test_list_dir(make_ctx, tmp_path):
    ctx = make_ctx()
    tools.write_file(ctx, "a.txt", "")
    (tmp_path / "sub").mkdir()
    out = tools.list_dir(ctx, ".")
    assert "f  a.txt" in out
    assert "d  sub" in out


def test_list_dir_hides_symlink_pointing_outside_sandbox(make_ctx, tmp_path, tmp_path_factory):
    ctx = make_ctx()
    outside = tmp_path_factory.mktemp("outside")
    (tmp_path / "escape-link").symlink_to(outside)

    out = tools.list_dir(ctx, ".")

    assert "escape-link" not in out


def test_search_files_finds_match(make_ctx):
    ctx = make_ctx()
    tools.write_file(ctx, "a.py", "def foo():\n    return 42\n")
    tools.write_file(ctx, "b.py", "x = 1\n")
    out = tools.search_files(ctx, r"def foo")
    assert "a.py:1:def foo():" in out
    assert "b.py" not in out


def test_search_files_multiple_matches_have_correct_line_numbers_and_no_trailing_newline(make_ctx):
    """Regression target for switching from text.splitlines() (loads the
    whole file into memory at once) to streaming line-by-line from the
    open file object -- line numbering and the lack of a trailing
    newline on each match must stay exactly the same."""
    ctx = make_ctx()
    tools.write_file(ctx, "a.py", "one\nfoo here\nthree\nfoo again\n")
    out = tools.search_files(ctx, "foo")
    assert out == "a.py:2:foo here\na.py:4:foo again"


def test_search_files_no_matches(make_ctx):
    ctx = make_ctx()
    tools.write_file(ctx, "a.py", "x = 1\n")
    assert tools.search_files(ctx, "nope") == "(no matches)"


def test_search_files_glob_cannot_escape_sandbox(make_ctx, tmp_path):
    ctx = make_ctx()
    outside = tmp_path.parent / f"{tmp_path.name}-outside-secret.txt"
    outside.write_text("TOP_SECRET_VALUE")
    try:
        out = tools.search_files(ctx, "TOP_SECRET_VALUE", path=".", glob="../*")
        assert out == "(no matches)"
    finally:
        outside.unlink()


def test_search_files_absolute_glob_raises_retry(make_ctx):
    ctx = make_ctx()
    with pytest.raises(ModelRetry):
        tools.search_files(ctx, "x", path=".", glob="/etc/*")


def test_run_shell_captures_stdout_and_exit_code(make_ctx):
    ctx = make_ctx()
    out = tools.run_shell(ctx, "echo hi")
    assert "hi" in out
    assert "[exit code: 0]" in out


def test_run_shell_declined_raises_retry(make_ctx):
    ctx = make_ctx(confirm=lambda action, detail: False)
    with pytest.raises(ModelRetry):
        tools.run_shell(ctx, "echo hi")


@pytest.mark.skipif(not hasattr(os, "killpg"), reason="process groups are POSIX-only")
def test_run_shell_timeout_kills_backgrounded_grandchildren_too(make_ctx, tmp_path):
    """Regression: the original subprocess.run(..., timeout=...) handling
    (and a naive single-process .kill()) only killed the immediate shell
    process. A command that backgrounds a job survives that -- the
    grandchild keeps running after the timeout fires. This only exercises
    the unsandboxed path (sandbox=False): bubblewrap's own --unshare-pid +
    --die-with-parent already makes this moot on the sandboxed path."""
    ctx = make_ctx(sandbox=False)
    marker = tmp_path / "grandchild-ran"
    # Backgrounds a job that would create `marker` *after* our timeout
    # fires, then the foreground command itself hangs well past it too.
    command = f"(sleep 2 && touch {marker}) & sleep 10"

    out = tools.run_shell(ctx, command, timeout=0.5)

    assert "timed out" in out
    time.sleep(3)  # generously past when the backgrounded job would have run
    assert not marker.exists()


def test_run_shell_exec_failure_raises_retry(make_ctx, monkeypatch):
    ctx = make_ctx()

    def _boom(*args, **kwargs):
        raise OSError("exec failed")

    monkeypatch.setattr(tools.subprocess, "Popen", _boom)

    with pytest.raises(ModelRetry):
        tools.run_shell(ctx, "echo hi")


requires_shell_sandbox = pytest.mark.skipif(
    sandbox.wrap_command("true", Path(".")) is None,
    reason="no sandbox tool (bubblewrap/sandbox-exec) available on this host",
)


@requires_shell_sandbox
def test_run_shell_blocks_writes_outside_sandbox(make_ctx, tmp_path_factory):
    outside_dir = tmp_path_factory.mktemp("outside")
    ctx = make_ctx()

    out = tools.run_shell(ctx, f"echo bad > {outside_dir / 'escaped.txt'}")

    assert not (outside_dir / "escaped.txt").exists()
    assert "[exit code: 0]" not in out


@requires_shell_sandbox
def test_run_shell_allows_writes_inside_sandbox(make_ctx, tmp_path):
    ctx = make_ctx()

    out = tools.run_shell(ctx, "echo hi > written.txt")

    assert "[exit code: 0]" in out
    assert (tmp_path / "written.txt").read_text().strip() == "hi"


@requires_shell_sandbox
def test_run_shell_still_allows_reads_outside_sandbox(make_ctx):
    """The sandbox only blocks writes outside working_dir, not reads -- this
    is documented (not silently assumed) behavior. See tools.py/run_shell's
    docstrings and the README.

    Deliberately reads a file outside /tmp: the sandbox gives the command a
    private, empty /tmp (standard bubblewrap practice, so it can scratch-write
    without touching the host's shared /tmp), which would make a file placed
    under /tmp by e.g. tmp_path_factory invisible too, not just unwritable --
    that's a real but separate property from "reads outside working_dir work"."""
    readme = Path(__file__).resolve().parent.parent / "README.md"
    ctx = make_ctx()

    out = tools.run_shell(ctx, f"cat {readme}")

    assert "# coding-agent" in out


def test_run_shell_falls_back_unsandboxed_with_warning(make_ctx, monkeypatch):
    monkeypatch.setattr(sandbox, "wrap_command", lambda command, working_dir: None)
    ctx = make_ctx()

    out = tools.run_shell(ctx, "echo hi")

    assert "warning" in out.lower()
    assert "hi" in out
    assert "[exit code: 0]" in out


def test_run_shell_no_sandbox_flag_skips_sandboxing_without_warning(make_ctx):
    ctx = make_ctx(sandbox=False)

    out = tools.run_shell(ctx, "echo hi")

    assert "warning" not in out.lower()
    assert "hi" in out


@pytest.mark.parametrize(
    "path",
    ["../escape.txt", "../../etc/passwd", "a/../../escape.txt"],
)
def test_path_escape_is_blocked(make_ctx, path):
    ctx = make_ctx()
    with pytest.raises(ModelRetry):
        tools.read_file(ctx, path)


def test_list_skills_empty(make_ctx):
    ctx = make_ctx()
    assert tools.list_skills(ctx) == "(no skills found)"


def test_list_skills_formats_name_and_description(make_ctx, tmp_path):
    skill = Skill(name="my-skill", description="Does a thing.", path=tmp_path, body="Body.")
    ctx = make_ctx(skills=[skill])

    assert tools.list_skills(ctx) == "my-skill: Does a thing."


def test_use_skill_returns_body_and_sets_active_skill(make_ctx, tmp_path):
    skill = Skill(name="my-skill", description="d", path=tmp_path, body="Do the thing.")
    ctx = make_ctx(skills=[skill])

    out = tools.use_skill(ctx, "my-skill")

    assert "my-skill" in out
    assert "Do the thing." in out
    assert ctx.deps.active_skill is skill


def test_use_skill_notes_allowed_tools_restriction(make_ctx, tmp_path):
    skill = Skill(
        name="restricted", description="d", path=tmp_path, body="Body.",
        allowed_tools=("read_file", "list_dir"),
    )
    ctx = make_ctx(skills=[skill])

    out = tools.use_skill(ctx, "restricted")

    assert "read_file" in out
    assert "list_dir" in out
    assert ctx.deps.active_skill.allowed_tools == ("read_file", "list_dir")


def test_use_skill_falls_back_to_unrestricted_when_allowed_tools_match_nothing(make_ctx, tmp_path):
    """Regression: a real Claude Code skill declaring allowed-tools in its
    own tool names ("Read", "Grep", "Bash") matches none of this agent's
    tool names, so enforcing it as written would exclude every working
    tool, not just narrow the choice among them -- a full lockout with no
    way to recover short of activating a different skill. This must fall
    back to unrestricted instead."""
    skill = Skill(
        name="claude-code-skill", description="d", path=tmp_path, body="Body.",
        allowed_tools=("Read", "Grep", "Bash"),
    )
    ctx = make_ctx(skills=[skill])

    out = tools.use_skill(ctx, "claude-code-skill")

    assert ctx.deps.active_skill.allowed_tools is None
    assert "Read" in out and "Grep" in out and "Bash" in out  # named in the note, for visibility


def test_use_skill_keeps_restriction_when_at_least_one_allowed_tool_matches(make_ctx, tmp_path):
    """A partial match (some real tool names, some not) is a deliberate
    narrowing, not a lockout -- the restriction should still apply."""
    skill = Skill(
        name="mixed", description="d", path=tmp_path, body="Body.",
        allowed_tools=("read_file", "Bash"),
    )
    ctx = make_ctx(skills=[skill])

    tools.use_skill(ctx, "mixed")

    assert ctx.deps.active_skill.allowed_tools == ("read_file", "Bash")


def test_use_skill_unknown_name_raises_retry_listing_available(make_ctx, tmp_path):
    skill = Skill(name="known-skill", description="d", path=tmp_path, body="Body.")
    ctx = make_ctx(skills=[skill])

    with pytest.raises(ModelRetry, match="known-skill"):
        tools.use_skill(ctx, "nonexistent")


def test_list_skill_files_lists_bundled_resources(make_ctx, tmp_path):
    skill_dir = tmp_path / "skill-src"
    skill_dir.mkdir()
    (skill_dir / "reference.md").write_text("docs")
    (skill_dir / "scripts").mkdir()
    skill = Skill(name="my-skill", description="d", path=skill_dir, body="Body.")
    ctx = make_ctx(skills=[skill])

    out = tools.list_skill_files(ctx, "my-skill")

    assert "f  reference.md" in out
    assert "d  scripts" in out


def test_list_skill_files_cannot_escape_skill_directory(make_ctx, tmp_path):
    skill_dir = tmp_path / "skill-src"
    skill_dir.mkdir()
    (tmp_path / "outside-secret.txt").write_text("secret")
    skill = Skill(name="my-skill", description="d", path=skill_dir, body="Body.")
    ctx = make_ctx(skills=[skill])

    with pytest.raises(ModelRetry):
        tools.list_skill_files(ctx, "my-skill", path="..")


def test_read_skill_file_reads_bundled_resource(make_ctx, tmp_path):
    skill_dir = tmp_path / "skill-src"
    skill_dir.mkdir()
    (skill_dir / "reference.md").write_text("line one\nline two\n")
    skill = Skill(name="my-skill", description="d", path=skill_dir, body="Body.")
    ctx = make_ctx(skills=[skill])

    out = tools.read_skill_file(ctx, "my-skill", "reference.md")

    assert "line one" in out
    assert "line two" in out


def test_read_skill_file_cannot_escape_skill_directory(make_ctx, tmp_path):
    skill_dir = tmp_path / "skill-src"
    skill_dir.mkdir()
    (tmp_path / "outside-secret.txt").write_text("secret")
    skill = Skill(name="my-skill", description="d", path=skill_dir, body="Body.")
    ctx = make_ctx(skills=[skill])

    with pytest.raises(ModelRetry):
        tools.read_skill_file(ctx, "my-skill", "../outside-secret.txt")
