"""Dependencies injected into every tool call: the sandbox root, the
confirmation hook used before risky (file-writing/shell) actions, and
discovered skills."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from pydantic_ai import ModelRetry

from .skills import Skill


class Confirm(Protocol):
    def __call__(self, action: str, detail: str) -> bool: ...


def always_approve(action: str, detail: str) -> bool:
    return True


def path_is_within(root: Path, candidate: Path) -> bool:
    """Whether `candidate` (resolved) is `root` (resolved) or inside it.

    The one containment check every path-producing tool must use before
    reporting or touching a path that didn't come from resolve()/resolve_in()
    themselves -- e.g. glob() or iterdir() results, which can carry
    unresolved '..' segments, or be symlinks, that a naive prefix/relative_to
    check on the unresolved path would miss.
    """
    root = root.resolve()
    resolved = candidate.resolve()
    return resolved == root or root in resolved.parents


@dataclass
class AgentDeps:
    working_dir: Path
    confirm: Confirm = always_approve
    sandbox: bool = True
    """Whether run_shell should use an OS-level sandbox (see sandbox.py) to
    confine command *writes* to working_dir. Has no effect on the other
    tools, which are always confined to working_dir via resolve() below."""
    skills: list[Skill] = field(default_factory=list)
    """Skills discovered at startup (see skills.py); not sandboxed to
    working_dir -- they live in a separate, user-configured directory
    (default ~/.claude/skills) and are read-only from the agent's side."""
    active_skill: Skill | None = None
    """Set by use_skill(); if that skill declares `allowed-tools`, agent.py's
    tool-gating uses this to restrict which tools are offered to the model."""

    def resolve(self, path: str) -> Path:
        """Resolve a tool-supplied path against working_dir, refusing escapes."""
        return self.resolve_in(self.working_dir, path, label="the sandboxed working directory")

    def contains(self, candidate: Path) -> bool:
        """Whether an already-resolved-or-not absolute path is working_dir or inside it."""
        return path_is_within(self.working_dir, candidate)

    def resolve_in(self, root: Path, path: str, *, label: str) -> Path:
        """Resolve a tool-supplied path against an arbitrary root (e.g. a
        skill's own directory), refusing escapes the same way resolve() does
        for working_dir."""
        root = root.resolve()
        candidate = (root / path).resolve()
        if not path_is_within(root, candidate):
            raise ModelRetry(f"Path '{path}' resolves outside {label} ({root})")
        return candidate
