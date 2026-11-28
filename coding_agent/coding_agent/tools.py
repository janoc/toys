"""Filesystem, search and shell tools the agent can call.

The file tools (read_file, write_file, edit_file, list_dir, search_files) are
sandboxed to ``ctx.deps.working_dir`` (see deps.py): they refuse any path that
resolves outside it, and every path they report (including listing/glob
results, which don't come from resolve() itself) is filtered through the same
``path_is_within``/``contains`` check, so a symlink inside working_dir that
points elsewhere is neither followed nor disclosed. run_shell is sandboxed
differently: when an OS sandbox tool is available (bubblewrap on Linux,
sandbox-exec on macOS; see sandbox.py) it runs the command inside that
sandbox, which blocks *writes* outside working_dir at the kernel/OS level --
immune to the `cd`/absolute-path/symlink tricks that would defeat a plain
path check. It does not restrict reads or network access, and if no sandbox
tool is available on the host it falls back to unsandboxed execution with a
warning in the tool's output (shown to the human at approval time too).
Either way, the per-call confirmation is still required and still matters --
a human (or test) must read the command text and approve it.

A tool-level error that the model could plausibly act on (bad path, bad
argument, file busy, permission denied, binary file, ...) raises ModelRetry
rather than letting the underlying exception escape: pydantic-ai's tool
dispatch only catches ModelRetry, so anything else crashes the whole agent
run instead of giving the model a chance to recover or explain.

list_skills/use_skill/list_skill_files/read_skill_file are unrelated to the
working-directory sandbox: they read Claude Code skill files from a
separate, user-configured directory (see skills.py and deps.py's `skills`
field) and are read-only. use_skill may also narrow which *other* tools are
offered to the model for the rest of the run, per the active skill's
`allowed-tools` frontmatter (see agent.py's tool-gating); these four
meta-tools are always available regardless.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from pydantic_ai import ModelRetry, RunContext

from . import sandbox
from .deps import AgentDeps, path_is_within
from .skills import Skill

MAX_OUTPUT_CHARS = 20_000
DEFAULT_SHELL_TIMEOUT = 60


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated {len(text) - limit} characters]"


def _read_numbered(target: Path, offset: int, limit: int) -> str:
    """Read target as text (lossy on bad encoding) and number lines [offset, offset+limit)."""
    try:
        lines = target.read_text(errors="replace").splitlines()
    except OSError as exc:
        raise ModelRetry(f"Couldn't read '{target}': {exc}") from exc

    start = max(offset - 1, 0)
    chunk = lines[start : start + limit]
    numbered = "\n".join(f"{start + i + 1}\t{line}" for i, line in enumerate(chunk))
    return _truncate(numbered) if numbered else "(empty file or offset past end of file)"


def read_file(
    ctx: RunContext[AgentDeps],
    path: str,
    offset: int = 1,
    limit: int = 2000,
) -> str:
    """Read a text file, optionally starting at a given 1-based line number.

    Args:
        path: File path, relative to the agent's working directory.
        offset: 1-based line number to start reading from.
        limit: Maximum number of lines to return.
    """
    target = ctx.deps.resolve(path)
    if not target.exists():
        raise ModelRetry(f"No such file: {path}")
    if target.is_dir():
        raise ModelRetry(f"'{path}' is a directory, not a file")

    return _read_numbered(target, offset, limit)


def write_file(ctx: RunContext[AgentDeps], path: str, content: str) -> str:
    """Create or overwrite a file with the given content.

    Args:
        path: File path, relative to the agent's working directory.
        content: Full text content to write.
    """
    target = ctx.deps.resolve(path)
    if not ctx.deps.confirm("write_file", f"write {len(content)} chars to {path}"):
        raise ModelRetry(f"User declined permission to write '{path}'.")
    if target.is_dir():
        raise ModelRetry(f"'{path}' is a directory, not a file")

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        existed = target.exists()
        target.write_text(content)
    except OSError as exc:
        raise ModelRetry(f"Couldn't write '{path}': {exc}") from exc
    return f"{'Overwrote' if existed else 'Created'} {path} ({len(content)} chars)"


def edit_file(
    ctx: RunContext[AgentDeps],
    path: str,
    old_string: str,
    new_string: str,
    replace_all: bool = False,
) -> str:
    """Replace an exact substring in a file (like a surgical find-and-replace).

    Args:
        path: File path, relative to the agent's working directory.
        old_string: Exact text to find. Must be unique in the file unless replace_all is set.
        new_string: Text to replace it with.
        replace_all: Replace every occurrence instead of requiring exactly one.
    """
    target = ctx.deps.resolve(path)
    if not target.exists():
        raise ModelRetry(f"No such file: {path}")
    if target.is_dir():
        raise ModelRetry(f"'{path}' is a directory, not a file")

    try:
        text = target.read_text()
    except UnicodeDecodeError as exc:
        raise ModelRetry(
            f"'{path}' isn't valid UTF-8 text (looks binary); edit_file can't safely modify it: {exc}"
        ) from exc
    except OSError as exc:
        raise ModelRetry(f"Couldn't read '{path}': {exc}") from exc

    count = text.count(old_string)
    if count == 0:
        raise ModelRetry(f"old_string not found in {path}")
    if count > 1 and not replace_all:
        raise ModelRetry(
            f"old_string occurs {count} times in {path}; "
            "make it unique or pass replace_all=True"
        )

    if not ctx.deps.confirm("edit_file", f"edit {path} ({count} occurrence(s))"):
        raise ModelRetry(f"User declined permission to edit '{path}'.")

    new_text = text.replace(old_string, new_string) if replace_all else text.replace(
        old_string, new_string, 1
    )
    try:
        target.write_text(new_text)
    except OSError as exc:
        raise ModelRetry(f"Couldn't write '{path}': {exc}") from exc
    return f"Edited {path} ({count if replace_all else 1} replacement(s))"


def list_dir(ctx: RunContext[AgentDeps], path: str = ".") -> str:
    """List the entries of a directory (one level, not recursive).

    Args:
        path: Directory path, relative to the agent's working directory.
    """
    target = ctx.deps.resolve(path)
    if not target.exists():
        raise ModelRetry(f"No such directory: {path}")
    if not target.is_dir():
        raise ModelRetry(f"'{path}' is not a directory")

    try:
        raw_entries = list(target.iterdir())
    except OSError as exc:
        raise ModelRetry(f"Couldn't list '{path}': {exc}") from exc

    # A symlink inside the sandbox can point outside it; exclude those rather
    # than listing/typing them, the same way search_files filters glob results.
    entries = sorted(
        (e for e in raw_entries if ctx.deps.contains(e)), key=lambda p: (p.is_file(), p.name)
    )
    lines = [f"{'d' if e.is_dir() else 'f'}  {e.name}" for e in entries]
    return "\n".join(lines) if lines else "(empty directory)"


def search_files(
    ctx: RunContext[AgentDeps],
    pattern: str,
    path: str = ".",
    glob: str = "**/*",
) -> str:
    """Search file contents for a regular expression.

    Args:
        pattern: Python regular expression to search for.
        path: Directory to search under, relative to the working directory.
        glob: Relative glob pattern (relative to path) used to select which files to search.
    """
    root = ctx.deps.resolve(path)
    try:
        regex = re.compile(pattern)
    except re.error as exc:
        raise ModelRetry(f"Invalid regular expression: {exc}") from exc

    try:
        candidates = sorted(root.glob(glob))
    except (NotImplementedError, ValueError) as exc:
        raise ModelRetry(f"Invalid glob pattern '{glob}' (must be relative): {exc}") from exc

    working_dir_resolved = ctx.deps.working_dir.resolve()
    matches: list[str] = []
    for candidate in candidates:
        # glob() results can carry unresolved '..' segments (e.g. a glob of
        # "../*"), which would otherwise let the pattern escape the sandbox
        # that `root = ctx.deps.resolve(path)` just enforced on `path` itself.
        file_path = candidate.resolve()
        if not ctx.deps.contains(file_path) or not file_path.is_file():
            continue
        try:
            with file_path.open(errors="replace") as f:
                for lineno, line in enumerate(f, start=1):
                    if regex.search(line):
                        rel = file_path.relative_to(working_dir_resolved)
                        matches.append(f"{rel}:{lineno}:{line.rstrip()}")
                        if len(matches) >= 500:
                            break
        except OSError:
            continue
        if len(matches) >= 500:
            break

    return _truncate("\n".join(matches)) if matches else "(no matches)"


def run_shell(
    ctx: RunContext[AgentDeps], command: str, timeout: int = DEFAULT_SHELL_TIMEOUT
) -> str:
    """Run a shell command with the working directory as its cwd, and return its output.

    When an OS sandbox tool is available (bubblewrap on Linux, sandbox-exec
    on macOS), writes outside the working directory are blocked at the OS
    level regardless of absolute paths, ``cd``, or symlinks. Reads and
    network access are not restricted. If no sandbox tool is available, the
    command runs unsandboxed and the output says so.

    Args:
        command: Shell command to execute.
        timeout: Maximum seconds to let it run before it is killed.
    """
    warning = None
    argv: list[str] | str = command
    shell = True
    if ctx.deps.sandbox:
        sandboxed_argv = sandbox.wrap_command(command, ctx.deps.working_dir)
        if sandboxed_argv is not None:
            argv, shell = sandboxed_argv, False
        else:
            warning = (
                "[warning: no sandbox tool available on this host (install bubblewrap on "
                "Linux, or run on macOS for sandbox-exec) -- this command ran without "
                "filesystem isolation]\n"
            )

    # Decided before confirm() so the human sees, at approval time, whether
    # this particular invocation will actually be OS-sandboxed or not.
    detail = f"{command}\n(NOT OS-sandboxed)" if warning else command
    if not ctx.deps.confirm("run_shell", detail):
        raise ModelRetry("User declined permission to run this command.")

    try:
        result = subprocess.run(
            argv,
            shell=shell,
            cwd=ctx.deps.working_dir,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return f"Command timed out after {timeout}s"
    except OSError as exc:
        raise ModelRetry(f"Couldn't run command: {exc}") from exc

    output = result.stdout
    if result.stderr:
        output += ("\n" if output else "") + "[stderr]\n" + result.stderr
    output += f"\n[exit code: {result.returncode}]"
    if warning:
        output = warning + output
    return _truncate(output)


def _find_skill(ctx: RunContext[AgentDeps], name: str) -> Skill:
    for skill in ctx.deps.skills:
        if skill.name == name:
            return skill
    available = ", ".join(skill.name for skill in ctx.deps.skills) or "(none)"
    raise ModelRetry(f"No skill named '{name}'. Available: {available}")


def list_skills(ctx: RunContext[AgentDeps]) -> str:
    """List available Claude Code skills: reusable instructions for specific
    kinds of tasks (e.g. a project's own conventions for a recurring job).
    Check this when a task might match one before improvising an approach.
    Use use_skill to load a skill's full instructions by name.
    """
    if not ctx.deps.skills:
        return "(no skills found)"
    return "\n".join(f"{skill.name}: {skill.description}" for skill in ctx.deps.skills)


def use_skill(ctx: RunContext[AgentDeps], name: str) -> str:
    """Load a skill's full instructions by the exact name list_skills gave,
    and make it the active skill for the rest of this conversation.

    If the skill's frontmatter declares `allowed-tools`, only those tools
    (plus list_skills/use_skill/list_skill_files/read_skill_file) remain
    available until a different skill is activated.

    Args:
        name: The skill's name, exactly as list_skills printed it.
    """
    skill = _find_skill(ctx, name)
    ctx.deps.active_skill = skill

    note = ""
    if skill.allowed_tools is not None:
        note = (
            f"\n\n(This skill restricts you to these tools: {', '.join(skill.allowed_tools)} "
            "-- plus list_skills/use_skill/list_skill_files/read_skill_file. Other tools are "
            "unavailable until a different skill is activated.)"
        )
    return (
        f"Skill '{name}' loaded. These are steps for you to carry out now, using your "
        f"other tools, not a description to relay back to the user -- perform every step "
        f"yourself, in order, before replying:\n\n{skill.body}{note}"
    )


def list_skill_files(ctx: RunContext[AgentDeps], name: str, path: str = ".") -> str:
    """List files bundled alongside a skill's SKILL.md (its own scripts/,
    references/ or assets/), one level, not recursive. This is for a
    skill's *other* files -- use use_skill for its own instructions.

    Args:
        name: The skill's name, exactly as list_skills printed it.
        path: Directory path relative to the skill's own directory.
    """
    skill = _find_skill(ctx, name)
    target = ctx.deps.resolve_in(skill.path, path, label=f"skill '{name}'")
    if not target.exists():
        raise ModelRetry(f"No such path in skill '{name}': {path}")
    if not target.is_dir():
        raise ModelRetry(f"'{path}' is not a directory in skill '{name}'")

    try:
        raw_entries = list(target.iterdir())
    except OSError as exc:
        raise ModelRetry(f"Couldn't list '{path}' in skill '{name}': {exc}") from exc

    entries = sorted(
        (e for e in raw_entries if path_is_within(skill.path, e)),
        key=lambda p: (p.is_file(), p.name),
    )
    lines = [f"{'d' if e.is_dir() else 'f'}  {e.name}" for e in entries]
    return "\n".join(lines) if lines else "(empty directory)"


def read_skill_file(
    ctx: RunContext[AgentDeps],
    name: str,
    path: str,
    offset: int = 1,
    limit: int = 2000,
) -> str:
    """Read a file bundled alongside a skill's SKILL.md (e.g. a reference
    doc), by path relative to the skill's own directory. Use use_skill to
    read SKILL.md's own instructions, not this.

    Args:
        name: The skill's name, exactly as list_skills printed it.
        path: File path relative to the skill's own directory.
        offset: 1-based line number to start reading from.
        limit: Maximum number of lines to return.
    """
    skill = _find_skill(ctx, name)
    target = ctx.deps.resolve_in(skill.path, path, label=f"skill '{name}'")
    if not target.exists():
        raise ModelRetry(f"No such file in skill '{name}': {path}")
    if target.is_dir():
        raise ModelRetry(f"'{path}' is a directory, not a file, in skill '{name}'")

    return _read_numbered(target, offset, limit)


ALL_TOOLS = (
    read_file,
    write_file,
    edit_file,
    list_dir,
    search_files,
    run_shell,
    list_skills,
    use_skill,
    list_skill_files,
    read_skill_file,
)
