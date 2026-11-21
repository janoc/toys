from __future__ import annotations

import pytest
from pydantic_ai import RunContext
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage

from coding_agent.deps import AgentDeps


@pytest.fixture
def make_ctx(tmp_path):
    """Build a RunContext[AgentDeps] sandboxed to a fresh tmp_path, for unit-testing tools directly."""

    def _make(confirm=None, sandbox=True, skills=None):
        kwargs = {"sandbox": sandbox, "skills": skills or []}
        if confirm:
            kwargs["confirm"] = confirm
        deps = AgentDeps(working_dir=tmp_path, **kwargs)
        return RunContext(deps=deps, model=TestModel(), usage=RunUsage())

    return _make
