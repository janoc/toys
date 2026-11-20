"""OS-level sandboxing for run_shell.

Confines a shell command's filesystem *writes* to one directory using an
actual OS mechanism (a Linux mount namespace via bubblewrap, or a macOS
Seatbelt profile via sandbox-exec) rather than inspecting the command text,
so it can't be defeated by `cd`, absolute paths, or symlinks the way a
string-based check could.

This only blocks writes outside the working directory. It does not restrict
reads (most shell commands need to read system libraries/binaries to run at
all) and does not restrict network access.

One exception: the sandboxed command gets a private, empty /tmp instead of
the host's (standard bubblewrap practice, so it can use scratch space
without touching other processes' temp files or leaking state between
runs). That means a path under /tmp other than working_dir is invisible
inside the sandbox, not merely unwritable -- this matters if working_dir
itself happens to live under /tmp (e.g. inside a CI job's tmp checkout):
other /tmp paths won't be readable even though they're "outside" in the
read-is-fine sense everything else outside working_dir gets.

The Linux path (bubblewrap) is exercised by tests. The macOS path
(sandbox-exec) is implemented from documented Seatbelt syntax but has not
been run against a real macOS sandbox-exec in development of this project;
treat it as best-effort.
"""

from __future__ import annotations

import platform
import shutil
from pathlib import Path


def wrap_command(command: str, working_dir: Path) -> list[str] | None:
    """Return argv that runs `command` (via `sh -c`) sandboxed to working_dir,
    or None if no sandboxing tool is available on this platform."""
    system = platform.system()
    if system == "Linux":
        return _bubblewrap_argv(command, working_dir)
    if system == "Darwin":
        return _sandbox_exec_argv(command, working_dir)
    return None


def _bubblewrap_argv(command: str, working_dir: Path) -> list[str] | None:
    bwrap = shutil.which("bwrap")
    if bwrap is None:
        return None

    work = str(working_dir.resolve())
    return [
        bwrap,
        "--ro-bind", "/", "/",
        "--dev", "/dev",
        "--proc", "/proc",
        "--tmpfs", "/tmp",
        "--bind", work, work,
        "--chdir", work,
        "--unshare-pid",
        "--die-with-parent",
        "sh", "-c", command,
    ]


def _sandbox_exec_argv(command: str, working_dir: Path) -> list[str] | None:
    sandbox_exec = shutil.which("sandbox-exec")
    if sandbox_exec is None:
        return None

    work = str(working_dir.resolve())
    profile = (
        "(version 1)\n"
        "(allow default)\n"
        '(deny file-write* (subpath "/"))\n'
        f'(allow file-write* (subpath "{work}"))\n'
        '(allow file-write* (subpath "/private/tmp"))\n'
        '(allow file-write* (subpath "/private/var/folders"))\n'
    )
    return [sandbox_exec, "-p", profile, "sh", "-c", command]
