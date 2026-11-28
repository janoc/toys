"""Downloads a GGUF model file into models/, so a local server (llama.cpp's
llama-server, or anything else that just needs a .gguf on disk) can be
started directly afterward with no extra setup.

Usage:
    uv run coding-agent-download-model qwen2.5-coder-3b
    uv run coding-agent-download-model --list
    uv run coding-agent-download-model --repo Qwen/Qwen2.5-Coder-7B-Instruct-GGUF \\
        --file qwen2.5-coder-7b-instruct-q4_k_m.gguf
"""

from __future__ import annotations

import argparse
import sys
import urllib.error
import urllib.request
from pathlib import Path

from coding_agent.setup_llama_cpp import LLAMA_SERVER_BINARY

MODELS_DIR = Path("models")

# Small/medium Qwen2.5-Coder GGUF quantizations: a good fit for this agent's
# tool-calling needs on CPU. See README's "Running against llama.cpp".
#
# Each size has both a q4_k_m alias (smaller/faster, but 4-bit quantization
# measurably hurts instruction-following and tool-calling reliability --
# see README) and a "-q8" alias at q8_0 (roughly double the download/RAM,
# much closer to full fp16 quality). coding-agent-quickstart defaults to
# the q8 one for exactly that reason.
KNOWN_MODELS: dict[str, tuple[str, str]] = {
    "qwen2.5-coder-0.5b": (
        "Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF",
        "qwen2.5-coder-0.5b-instruct-q4_k_m.gguf",
    ),
    "qwen2.5-coder-0.5b-q8": (
        "Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF",
        "qwen2.5-coder-0.5b-instruct-q8_0.gguf",
    ),
    "qwen2.5-coder-1.5b": (
        "Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF",
        "qwen2.5-coder-1.5b-instruct-q4_k_m.gguf",
    ),
    "qwen2.5-coder-1.5b-q8": (
        "Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF",
        "qwen2.5-coder-1.5b-instruct-q8_0.gguf",
    ),
    "qwen2.5-coder-3b": (
        "Qwen/Qwen2.5-Coder-3B-Instruct-GGUF",
        "qwen2.5-coder-3b-instruct-q4_k_m.gguf",
    ),
    "qwen2.5-coder-3b-q8": (
        "Qwen/Qwen2.5-Coder-3B-Instruct-GGUF",
        "qwen2.5-coder-3b-instruct-q8_0.gguf",
    ),
    "qwen2.5-coder-7b": (
        "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
        "qwen2.5-coder-7b-instruct-q4_k_m.gguf",
    ),
    "qwen2.5-coder-7b-q8": (
        "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
        "qwen2.5-coder-7b-instruct-q8_0.gguf",
    ),
}


def _format_size(num_bytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if num_bytes < 1024:
            return f"{num_bytes:.1f}{unit}"
        num_bytes /= 1024
    return f"{num_bytes:.1f}TB"


def download(repo: str, filename: str, *, force: bool = False) -> Path:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    dest = MODELS_DIR / filename

    if dest.exists() and not force:
        print(
            f"Already downloaded: {dest} ({_format_size(dest.stat().st_size)}). "
            "Pass --force to re-download."
        )
        return dest

    url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    print(f"Downloading {url}\n  -> {dest}")
    tmp = dest.with_name(dest.name + ".part")
    try:
        with urllib.request.urlopen(url) as response, open(tmp, "wb") as out:
            total = int(response.headers.get("Content-Length", 0))
            downloaded = 0
            while chunk := response.read(1024 * 1024):
                out.write(chunk)
                downloaded += len(chunk)
                progress = f"{_format_size(downloaded)}"
                if total:
                    progress += f" / {_format_size(total)} ({downloaded * 100 // total}%)"
                print(f"\r  {progress}", end="", flush=True)
        print()
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    tmp.rename(dest)
    print(f"Saved {dest} ({_format_size(dest.stat().st_size)})")
    return dest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "alias", nargs="?", choices=sorted(KNOWN_MODELS), help="A known model alias (see --list)."
    )
    parser.add_argument("--repo", help="Hugging Face repo, e.g. Qwen/Qwen2.5-Coder-3B-Instruct-GGUF")
    parser.add_argument("--file", help="Exact filename within --repo to download")
    parser.add_argument("--force", action="store_true", help="Re-download even if already present")
    parser.add_argument("--list", action="store_true", help="List known aliases and exit")
    args = parser.parse_args(argv)

    if args.list:
        for alias, (repo, filename) in sorted(KNOWN_MODELS.items()):
            print(f"{alias}: {repo}/{filename}")
        return 0

    if args.alias:
        repo, filename = KNOWN_MODELS[args.alias]
    elif args.repo and args.file:
        repo, filename = args.repo, args.file
    else:
        parser.error("pass a known alias, or both --repo and --file (see --list)")

    try:
        dest = download(repo, filename, force=args.force)
    except urllib.error.URLError as exc:
        # HTTPError (bad repo/filename -> 404, etc.) is a URLError subclass;
        # catching the base class also covers connection/DNS/SSL failures
        # (no internet, typo'd host, ...), which otherwise crashed with a
        # raw traceback instead of this clean message.
        print(f"error: download failed: {exc}", file=sys.stderr)
        return 1

    print(
        "\nNext steps:\n"
        "  uv run coding-agent-setup-llama-cpp   # once, if you haven't already\n"
        f"  {LLAMA_SERVER_BINARY} --model {dest} --jinja "
        "--ctx-size 8192 --host 127.0.0.1 --port 8081\n"
        f"  uv run coding-agent --model {dest} --base-url http://127.0.0.1:8081/v1\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
