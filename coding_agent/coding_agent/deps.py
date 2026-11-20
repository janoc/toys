"""Dependencies injected into every tool call: the sandbox root and the
confirmation hook used before risky (file-writing/shell) actions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol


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

    def resolve(self, path: str) -> Path:
        """Resolve a tool-supplied path against working_dir, refusing escapes."""
        candidate = (self.working_dir / path).resolve()
        root = self.working_dir.resolve()
        if candidate != root and root not in candidate.parents:
            raise ValueError(
                f"Path '{path}' resolves outside the sandboxed working directory {root}"
            )
        return candidate
