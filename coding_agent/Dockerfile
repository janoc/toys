# syntax=docker/dockerfile:1

# Ubuntu 24.04 ships Python 3.12 as its system `python3` (matching this
# project's requires-python), so `uv sync` below uses it directly with no
# separate Python download.
FROM ubuntu:24.04

# python3/python3-pip: the interpreter + pip (to install uv).
# bubblewrap: real OS-level sandboxing for run_shell (see sandbox.py and the
#   README's "Shell sandboxing" section) -- without it, run_shell still
#   works but falls back to unsandboxed execution with a warning.
# git: so the agent can run ordinary git commands via run_shell on whatever
#   you mount at /workspace.
# ca-certificates: TLS for the Anthropic/OpenAI/Hugging Face APIs.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        bubblewrap \
        git \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --break-system-packages uv==0.11.32

WORKDIR /app

# Install dependencies before copying the source, so an edit to coding_agent/
# itself doesn't invalidate this (slow) layer.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project --no-dev

COPY . .
RUN uv sync --locked --no-dev

ENV PATH="/app/.venv/bin:${PATH}"

# The sandbox root (see deps.py/README): mount your project here, e.g.
# `docker run -v "$PWD":/workspace ...`. Session history (--session) lives
# under $HOME/.coding_agent -- mount that too if you want it to survive
# `docker run --rm`.
RUN mkdir /workspace
WORKDIR /workspace

ENTRYPOINT ["coding-agent", "--dir", "/workspace"]
