from __future__ import annotations

import pytest
from pydantic_ai.models.openai import OpenAIChatModel

from coding_agent.models import DEFAULT_OLLAMA_BASE_URL, resolve_model


@pytest.fixture(autouse=True)
def _clear_ollama_env(monkeypatch):
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)


def test_passthrough_model_string_unchanged():
    assert resolve_model("anthropic:claude-sonnet-5-5") == "anthropic:claude-sonnet-5-5"
    assert resolve_model("openai:gpt-5") == "openai:gpt-5"


def test_ollama_model_defaults_base_url_when_unset(monkeypatch):
    result = resolve_model("ollama:llama3.2")
    assert result == "ollama:llama3.2"
    assert __import__("os").environ["OLLAMA_BASE_URL"] == DEFAULT_OLLAMA_BASE_URL


def test_ollama_model_respects_existing_base_url(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://my-ollama-box:11434/v1")
    resolve_model("ollama:llama3.2")
    assert __import__("os").environ["OLLAMA_BASE_URL"] == "http://my-ollama-box:11434/v1"


def test_base_url_builds_openai_compatible_model():
    model = resolve_model("qwen2.5-coder-7b-instruct", base_url="http://localhost:8080/v1")
    assert isinstance(model, OpenAIChatModel)
    assert model.model_name == "qwen2.5-coder-7b-instruct"
    assert model.provider.base_url == "http://localhost:8080/v1/"
