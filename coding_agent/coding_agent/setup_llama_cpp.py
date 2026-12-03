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


def ensure_llama_server(
    tag: str = DEFAULT_TAG,
    jobs: int | None = None,
    *,
    repo_url: str = REPO_URL,
    vendor_dir: Path = VENDOR_DIR,
    extra_cmake_args: tuple[str, ...] = (),
) -> Path:
    """Build llama-server if it isn't already, and return its path.

    `repo_url`/`vendor_dir` default to the official project/location this
    module otherwise always uses; pass both together to build a different
    fork (e.g. one a specific model needs -- see download_model.py's
    ModelSpec) into its own separate directory, never the default one, so
    it can't be confused with or clobber the official build.

    `extra_cmake_args` are appended to the configure step, for a fork that
    needs flags the official build doesn't -- e.g. the PrismML fork's
    `-DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF`, verified needed
    because its default (downloading and verifying a prebuilt web UI
    bundle this project never uses anyway) failed here with an asset
    hash/manifest mismatch unrelated to anything this project controls.

    A no-op (just returns the existing path) if that vendor_dir's
    llama-server already exists -- remove vendor_dir first to rebuild
    against a different `tag`. Raises RuntimeError, with a message meant
    to be shown to a human as-is, on a missing tool or a clone/build
    failure.
    """
    binary = vendor_dir / "build" / "bin" / "llama-server"
    if binary.exists():
        return binary

    for tool in ("git", "cmake"):
        if shutil.which(tool) is None:
            raise RuntimeError(f"'{tool}' not found on PATH; install it and re-run.")

    if vendor_dir.exists():
        print(f"{vendor_dir} already exists; building from its current checkout (not re-cloning).")
    else:
        vendor_dir.parent.mkdir(parents=True, exist_ok=True)
        try:
            run(["git", "clone", "--depth", "1", "--branch", tag, repo_url, str(vendor_dir)])
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"clone failed (bad --tag '{tag}'?)") from exc

    build_dir = vendor_dir / "build"
    jobs = jobs or os.cpu_count() or 1
    try:
        run(
            [
                "cmake", "-B", str(build_dir), "-S", str(vendor_dir),
                "-DCMAKE_BUILD_TYPE=Release",
                "-DLLAMA_CURL=OFF",  # avoids a libcurl-dev dependency most systems don't have
                *extra_cmake_args,
            ]
        )
        run(["cmake", "--build", str(build_dir), "--target", "llama-server", "-j", str(jobs)])
    except subprocess.CalledProcessError as exc:
        raise RuntimeError("build failed; see output above") from exc

    if not binary.exists():
        raise RuntimeError("build finished but llama-server wasn't produced where expected")
    return binary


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
    parser.add_argument(
        "--repo-url",
        default=REPO_URL,
        help=f"git repo to build (default: {REPO_URL}). A model needing a different "
        "fork (see download_model.py's ModelSpec) names its own repo/tag -- pass "
        "both here together with --vendor-dir, never just one.",
    )
    parser.add_argument(
        "--vendor-dir",
        default=None,
        help=f"Where to clone/build it (default: {VENDOR_DIR} for the default --repo-url; "
        "required, and should be a fork-specific directory, when --repo-url is not "
        "the default -- building a different fork into the same directory as the "
        "official one corrupts that checkout).",
    )
    parser.add_argument(
        "--cmake-arg",
        action="append",
        default=[],
        dest="cmake_args",
        help="Extra -D flag for the configure step (repeatable) -- a fork may need one "
        "the official build doesn't (see download_model.py's ModelSpec).",
    )
    parser.add_argument("--jobs", "-j", type=int, default=None, help="Parallel build jobs (default: all CPUs)")
    args = parser.parse_args(argv)
    vendor_dir = Path(args.vendor_dir) if args.vendor_dir else VENDOR_DIR
    if args.repo_url != REPO_URL and args.vendor_dir is None:
        parser.error("--repo-url requires --vendor-dir too (a fork needs its own build directory)")

    already_built = (vendor_dir / "build" / "bin" / "llama-server").exists()
    try:
        binary = ensure_llama_server(
            tag=args.tag, jobs=args.jobs, repo_url=args.repo_url, vendor_dir=vendor_dir,
            extra_cmake_args=tuple(args.cmake_args),
        )
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if already_built:
        print(f"Already built: {binary}")
        print(f"For a different --tag, remove {vendor_dir} first and re-run.")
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
