"""Clones and builds llama.cpp's own `llama-server`, so a local model
server is one `uv run` away from `uv sync` -- no manual git/cmake steps.

Usage:
    uv run coding-agent-setup-llama-cpp
    uv run coding-agent-setup-llama-cpp --tag main   # untested, at your own risk

See coding-agent-quickstart for a single command that also downloads a
model, starts the server and launches the agent against it.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/ggml-org/llama.cpp.git"

# llama.cpp moves fast; `main` had a regression (as of the date this was
# last checked) where it stopped recognizing Qwen2.5's <tool_call> chat
# template for tool-call extraction, silently falling back to plain-text
# "Content-only" mode -- see README's "Running against llama.cpp" section
# for how to tell. b6500 (~Sept 2025) is the last tag this project verified
# end-to-end (real tool calls, via a scripted agent run) against.
DEFAULT_TAG = "b6500"

VENDOR_DIR = Path("vendor") / "llama.cpp"
LLAMA_SERVER_BINARY = VENDOR_DIR / "build" / "bin" / "llama-server"


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)


def ensure_llama_server(tag: str = DEFAULT_TAG, jobs: int | None = None) -> Path:
    """Build llama-server if it isn't already, and return its path.

    A no-op (just returns the existing path) if LLAMA_SERVER_BINARY already
    exists -- remove VENDOR_DIR first to rebuild against a different `tag`.
    Raises RuntimeError, with a message meant to be shown to a human as-is,
    on a missing tool or a clone/build failure.
    """
    if LLAMA_SERVER_BINARY.exists():
        return LLAMA_SERVER_BINARY

    for tool in ("git", "cmake"):
        if shutil.which(tool) is None:
            raise RuntimeError(f"'{tool}' not found on PATH; install it and re-run.")

    if VENDOR_DIR.exists():
        print(f"{VENDOR_DIR} already exists; building from its current checkout (not re-cloning).")
    else:
        VENDOR_DIR.parent.mkdir(parents=True, exist_ok=True)
        try:
            run(["git", "clone", "--depth", "1", "--branch", tag, REPO_URL, str(VENDOR_DIR)])
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"clone failed (bad --tag '{tag}'?)") from exc

    build_dir = VENDOR_DIR / "build"
    jobs = jobs or os.cpu_count() or 1
    try:
        run(
            [
                "cmake", "-B", str(build_dir), "-S", str(VENDOR_DIR),
                "-DCMAKE_BUILD_TYPE=Release",
                "-DLLAMA_CURL=OFF",  # avoids a libcurl-dev dependency most systems don't have
            ]
        )
        run(["cmake", "--build", str(build_dir), "--target", "llama-server", "-j", str(jobs)])
    except subprocess.CalledProcessError as exc:
        raise RuntimeError("build failed; see output above") from exc

    if not LLAMA_SERVER_BINARY.exists():
        raise RuntimeError("build finished but llama-server wasn't produced where expected")
    return LLAMA_SERVER_BINARY


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--tag",
        default=DEFAULT_TAG,
        help=f"llama.cpp git tag/branch to build (default: {DEFAULT_TAG}, the last one "
        "this project verified to tool-call correctly with Qwen2.5-Coder GGUFs; "
        "'main' or another tag is untested here).",
    )
    parser.add_argument("--jobs", "-j", type=int, default=None, help="Parallel build jobs (default: all CPUs)")
    args = parser.parse_args(argv)

    already_built = LLAMA_SERVER_BINARY.exists()
    try:
        binary = ensure_llama_server(tag=args.tag, jobs=args.jobs)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if already_built:
        print(f"Already built: {binary}")
        print(f"For a different --tag, remove {VENDOR_DIR} first and re-run.")
        return 0

    print(
        f"\nBuilt: {binary}\n\n"
        "Next steps:\n"
        "  uv run coding-agent-download-model qwen2.5-coder-3b   # if you haven't already\n"
        f"  {binary} --model models/<file>.gguf --jinja --ctx-size 8192 "
        "--host 127.0.0.1 --port 8081\n"
        "  uv run coding-agent --model models/<file>.gguf --base-url http://127.0.0.1:8081/v1\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
