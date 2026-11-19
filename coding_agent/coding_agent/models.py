"""Resolves the --model/--base-url/--api-key CLI flags into whatever
pydantic-ai's Agent expects: either a plain model string (for providers
pydantic-ai already knows, e.g. "anthropic:...", "openai:...", "ollama:...")
or a constructed Model instance (for an arbitrary local OpenAI-compatible
server that has no provider of its own, e.g. llama.cpp, LM Studio, vLLM,
text-generation-webui).
"""

from __future__ import annotations

import os

from pydantic_ai.models import KnownModelName, Model

# Ollama's default local install listens here; pydantic-ai's OllamaProvider
# otherwise requires OLLAMA_BASE_URL to be set explicitly.
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434/v1"


def resolve_model(
    model: str, base_url: str | None = None, api_key: str | None = None
) -> str | KnownModelName | Model:
    """Build the model argument for `Agent`/`build_agent`.

    - `--base-url` given: treat `model` as a bare model name served by a local
      OpenAI-compatible endpoint (llama.cpp, LM Studio, vLLM, ...).
    - `model` is `"ollama:<name>"` and `OLLAMA_BASE_URL` isn't set: default it
      to Ollama's standard local address so `--model ollama:llama3.2` works
      with no extra setup.
    - otherwise: pass the string straight through to pydantic-ai.
    """
    if base_url:
        from pydantic_ai.models.openai import OpenAIChatModel
        from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider

        provider = OpenAICompatibleProvider("local", base_url=base_url, api_key=api_key)
        return OpenAIChatModel(model, provider=provider)

    if model.startswith("ollama:") and not os.environ.get("OLLAMA_BASE_URL"):
        os.environ["OLLAMA_BASE_URL"] = DEFAULT_OLLAMA_BASE_URL

    return model
