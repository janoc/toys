"""Dependencies injected into every tool call: the sandbox root and the
confirmation hook used before risky (file-writing/shell) actions."""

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

    def resolve(self, path: str) -> Path:
        """Resolve a tool-supplied path against working_dir, refusing escapes."""
        candidate = (self.working_dir / path).resolve()
        if not self.contains(candidate):
            raise ModelRetry(
                f"Path '{path}' resolves outside the sandboxed working directory "
                f"{self.working_dir.resolve()}"
            )
        return candidate

    def contains(self, candidate: Path) -> bool:
        """Whether an already-resolved absolute path is working_dir or inside it.

        Use this to filter paths that weren't produced by `resolve()` itself --
        e.g. glob() results, which can carry unresolved '..' segments that a
        naive prefix/relative_to check would miss.
        """
        root = self.working_dir.resolve()
        resolved = candidate.resolve()
        return resolved == root or root in resolved.parents
