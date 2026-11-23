"""One command from a fresh clone to chatting with the agent against a
real local model: builds llama.cpp, downloads a model (skipping either
step if already done), starts the server, waits for it to be ready, and
launches the agent's REPL against it -- no other commands needed.

Usage:
    uv run coding-agent-quickstart
    uv run coding-agent-quickstart --model-alias qwen2.5-coder-7b
    uv run coding-agent-quickstart -- --dir ../some-project --yes "list the files"

Everything after the first unrecognized flag (or after `--`) is passed
through to `coding-agent` itself (--dir, --yes, --session, a prompt, ...).
"""

from __future__ import annotations

import argparse
import atexit
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request

from . import cli
from .download_model import KNOWN_MODELS, download
from .setup_llama_cpp import DEFAULT_TAG, ensure_llama_server

DEFAULT_MODEL_ALIAS = "qwen2.5-coder-3b"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8081
DEFAULT_CTX_SIZE = 8192
SERVER_READY_TIMEOUT = 300  # building+loading a model can take a while the first time


def _wait_until_ready(host: str, port: int, timeout: float) -> bool:
    """Poll until the server can actually serve a completion.

    `/health` alone isn't enough: it can report ready slightly before the
    server can actually serve a completion request, which surfaced as the
    agent's very first request intermittently failing right after startup.
    So this sends a real, trivial chat-completion request as the actual
    readiness probe, not just a health check.
    """
    base = f"http://{host}:{port}"
    probe_body = json.dumps(
        {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}
    ).encode()
    start = time.monotonic()
    deadline = start + timeout
    while time.monotonic() < deadline:
        try:
            request = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=probe_body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=10) as response:
                if response.status == 200:
                    print(f"\r  model loaded ({time.monotonic() - start:.0f}s)" + " " * 20)
                    return True
        except (urllib.error.URLError, OSError):
            pass
        # Loading a multi-GB model into RAM genuinely takes a while with no
        # other sign of progress from the server itself; without this, a
        # long wait here looks indistinguishable from a hang.
        print(f"\r  waiting for the model to finish loading... ({time.monotonic() - start:.0f}s)", end="", flush=True)
        time.sleep(1)
    print()
    return False


def _stop(server: subprocess.Popen) -> None:
    if server.poll() is not None:
        return
    server.terminate()
    try:
        server.wait(timeout=5)
    except subprocess.TimeoutExpired:
        server.kill()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--model-alias",
        default=DEFAULT_MODEL_ALIAS,
        choices=sorted(KNOWN_MODELS),
        help=f"Which known model to download if needed (default: {DEFAULT_MODEL_ALIAS}).",
    )
    parser.add_argument("--tag", default=DEFAULT_TAG, help="llama.cpp tag to build (see coding-agent-setup-llama-cpp).")
    parser.add_argument("--jobs", "-j", type=int, default=None, help="Parallel build jobs (default: all CPUs).")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Host for the local llama-server (default: %(default)s).")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Port for the local llama-server (default: %(default)s).")
    parser.add_argument("--ctx-size", type=int, default=DEFAULT_CTX_SIZE, help="llama-server --ctx-size (default: %(default)s).")
    args, passthrough = parser.parse_known_args(argv)
    if passthrough and passthrough[0] == "--":
        passthrough = passthrough[1:]

    try:
        print("==> Building llama.cpp's llama-server (skipped if already built)...")
        binary = ensure_llama_server(tag=args.tag, jobs=args.jobs)

        print(f"\n==> Downloading {args.model_alias} (skipped if already downloaded)...")
        repo, filename = KNOWN_MODELS[args.model_alias]
        model_path = download(repo, filename)
    except (RuntimeError, urllib.error.URLError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130

    print(f"\n==> Starting llama-server on {args.host}:{args.port}...")
    server = subprocess.Popen(
        [
            str(binary), "--model", str(model_path), "--jinja",
            "--ctx-size", str(args.ctx_size), "--host", args.host, "--port", str(args.port),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    atexit.register(_stop, server)

    if not _wait_until_ready(args.host, args.port, SERVER_READY_TIMEOUT):
        print(
            f"error: llama-server didn't become ready within {SERVER_READY_TIMEOUT}s",
            file=sys.stderr,
        )
        return 1

    print("==> Server ready. Starting coding-agent...\n")
    base_url = f"http://{args.host}:{args.port}/v1"
    cli_argv = [
        "--model", str(model_path), "--base-url", base_url,
        "--max-context-tokens", str(args.ctx_size), *passthrough,
    ]
    try:
        return cli.main(cli_argv)
    except KeyboardInterrupt:
        print()
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
