"""Filesystem, search and shell tools the agent can call.

The file tools (read_file, write_file, edit_file, list_dir, search_files) are
sandboxed to ``ctx.deps.working_dir`` (see deps.py): they refuse any path that
resolves outside it. run_shell is sandboxed differently: when an OS sandbox
tool is available (bubblewrap on Linux, sandbox-exec on macOS; see
sandbox.py) it runs the command inside that sandbox, which blocks *writes*
outside working_dir at the kernel/OS level -- immune to the `cd`/absolute-path/
symlink tricks that would defeat a plain path check. It does not restrict
reads or network access, and if no sandbox tool is available on the host it
falls back to unsandboxed execution with a warning in the tool's output.
Either way, the per-call confirmation is still required and still matters --
a human (or test) must read the command text and approve it.

Every tool that changes state or runs a command goes through
``ctx.deps.confirm`` first, so a human (or test) can approve/deny it.

list_skills/use_skill are unrelated to the working-directory sandbox: they
read Claude Code skill files from a separate, user-configured directory
(see skills.py and deps.py's `skills` field) and are read-only.
"""

from __future__ import annotations

import re
import subprocess

from pydantic_ai import ModelRetry, RunContext

from . import sandbox
from .deps import AgentDeps

MAX_OUTPUT_CHARS = 20_000
DEFAULT_SHELL_TIMEOUT = 60


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated {len(text) - limit} characters]"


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

    lines = target.read_text(errors="replace").splitlines()
    start = max(offset - 1, 0)
    chunk = lines[start : start + limit]
    numbered = "\n".join(f"{start + i + 1}\t{line}" for i, line in enumerate(chunk))
    return _truncate(numbered) if numbered else "(empty file or offset past end of file)"


def write_file(ctx: RunContext[AgentDeps], path: str, content: str) -> str:
    """Create or overwrite a file with the given content.

    Args:
        path: File path, relative to the agent's working directory.
        content: Full text content to write.
    """
    target = ctx.deps.resolve(path)
    if target.is_dir():
        raise ModelRetry(f"'{path}' is a directory, not a file")
    if not ctx.deps.confirm("write_file", f"write {len(content)} chars to {path}"):
        raise ModelRetry(f"User declined permission to write '{path}'.")

    target.parent.mkdir(parents=True, exist_ok=True)
    existed = target.exists()
    target.write_text(content)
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

    text = target.read_text()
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
    target.write_text(new_text)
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

    entries = sorted(target.iterdir(), key=lambda p: (p.is_file(), p.name))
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
        glob: Glob pattern (relative to path) used to select which files to search.
    """
    root = ctx.deps.resolve(path)
    try:
        regex = re.compile(pattern)
    except re.error as exc:
        raise ModelRetry(f"Invalid regular expression: {exc}") from exc

    matches: list[str] = []
    for candidate in sorted(root.glob(glob)):
        # glob() results can carry unresolved '..' segments (e.g. a glob of
        # "../*"), which would otherwise let the pattern escape the sandbox
        # that `root = ctx.deps.resolve(path)` just enforced on `path` itself.
        file_path = candidate.resolve()
        if not ctx.deps.contains(file_path) or not file_path.is_file():
            continue
        try:
            text = file_path.read_text(errors="replace")
        except OSError:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            if regex.search(line):
                rel = file_path.relative_to(ctx.deps.working_dir.resolve())
                matches.append(f"{rel}:{lineno}:{line}")
                if len(matches) >= 500:
                    break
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
    if not ctx.deps.confirm("run_shell", command):
        raise ModelRetry("User declined permission to run this command.")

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

    output = result.stdout
    if result.stderr:
        output += ("\n" if output else "") + "[stderr]\n" + result.stderr
    output += f"\n[exit code: {result.returncode}]"
    if warning:
        output = warning + output
    return _truncate(output)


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
    """Load a skill's full instructions by the exact name list_skills gave.

    Args:
        name: The skill's name, exactly as list_skills printed it.
    """
    for skill in ctx.deps.skills:
        if skill.name == name:
            return f"Skill '{name}' loaded. Follow these instructions:\n\n{skill.body()}"

    available = ", ".join(skill.name for skill in ctx.deps.skills) or "(none)"
    raise ModelRetry(f"No skill named '{name}'. Available: {available}")


ALL_TOOLS = (
    read_file,
    write_file,
    edit_file,
    list_dir,
    search_files,
    run_shell,
    list_skills,
    use_skill,
)
