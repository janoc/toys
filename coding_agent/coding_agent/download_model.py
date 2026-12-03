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
from dataclasses import dataclass, field
from pathlib import Path

from coding_agent.setup_llama_cpp import DEFAULT_TAG, REPO_URL, VENDOR_DIR

MODELS_DIR = Path("models")


@dataclass(frozen=True)
class ModelSpec:
    """Everything needed to download and correctly serve one model.

    Most entries only set `repo`/`filename` and rely on the defaults: the
    official ggml-org/llama.cpp build this project otherwise always uses,
    and generic sampling/context-size handling (see quickstart.py). A model
    needing a different llama.cpp fork/tag, extra required llama-server
    flags (e.g. non-default sampling), or a different default context size
    sets those fields explicitly instead -- see "bonsai-2.5-27b" below.
    """

    repo: str
    filename: str
    llama_cpp_repo_url: str = REPO_URL
    llama_cpp_tag: str = DEFAULT_TAG
    llama_cpp_vendor_dir: Path = VENDOR_DIR
    llama_cpp_cmake_args: tuple[str, ...] = field(default_factory=tuple)
    extra_server_args: tuple[str, ...] = field(default_factory=tuple)
    default_ctx_size: int | None = None  # None -> quickstart's own default


# Small/medium Qwen2.5-Coder GGUF quantizations: a good fit for this agent's
# tool-calling needs on CPU. See README's "Running against llama.cpp".
#
# Each size has both a q4_k_m alias (smaller/faster, but 4-bit quantization
# measurably hurts instruction-following and tool-calling reliability --
# see README) and a "-q8" alias at q8_0 (roughly double the download/RAM,
# much closer to full fp16 quality). coding-agent-quickstart defaults to
# the q8 one for exactly that reason.
KNOWN_MODELS: dict[str, ModelSpec] = {
    "qwen2.5-coder-0.5b": ModelSpec(
        "Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF",
        "qwen2.5-coder-0.5b-instruct-q4_k_m.gguf",
    ),
    "qwen2.5-coder-0.5b-q8": ModelSpec(
        "Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF",
        "qwen2.5-coder-0.5b-instruct-q8_0.gguf",
    ),
    "qwen2.5-coder-1.5b": ModelSpec(
        "Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF",
        "qwen2.5-coder-1.5b-instruct-q4_k_m.gguf",
    ),
    "qwen2.5-coder-1.5b-q8": ModelSpec(
        "Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF",
        "qwen2.5-coder-1.5b-instruct-q8_0.gguf",
    ),
    "qwen2.5-coder-3b": ModelSpec(
        "Qwen/Qwen2.5-Coder-3B-Instruct-GGUF",
        "qwen2.5-coder-3b-instruct-q4_k_m.gguf",
    ),
    "qwen2.5-coder-3b-q8": ModelSpec(
        "Qwen/Qwen2.5-Coder-3B-Instruct-GGUF",
        "qwen2.5-coder-3b-instruct-q8_0.gguf",
    ),
    "qwen2.5-coder-7b": ModelSpec(
        "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
        "qwen2.5-coder-7b-instruct-q4_k_m.gguf",
    ),
    "qwen2.5-coder-7b-q8": ModelSpec(
        "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
        "qwen2.5-coder-7b-instruct-q8_0.gguf",
    ),
    # Ternary (1.76-bit) 27B model from PrismML: far smaller than its FP16
    # size would suggest (~5.9GB), but a genuinely different weight format
    # ("PTQ1_0"/"PQ2_0", not a standard GGUF k-quant). Stock llama.cpp
    # "rejects [PTQ1_0/PQ2_0] as unknown types" (the model card's own
    # words) -- it needs PrismML's own ternary-kernel fork, pinned here to
    # the exact release this project verified end-to-end against (not
    # "latest": see setup_llama_cpp.py's own reasoning for pinning the
    # official repo too). Sampling params and a conservative default
    # context size come from the model card / the fork's own reference
    # launch script (PrismML-Eng/bonsai-demo), not guessed.
    "bonsai-2.5-27b": ModelSpec(
        "prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
        "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf",
        llama_cpp_repo_url="https://github.com/PrismML-Eng/llama.cpp.git",
        llama_cpp_tag="prism-b12220-41c86f7",
        llama_cpp_vendor_dir=Path("vendor") / "llama.cpp-prismml",
        # Verified needed: the fork's default (LLAMA_USE_PREBUILT_UI=ON)
        # downloads and hash-verifies a prebuilt web UI bundle this
        # project never uses anyway; at the pinned tag that verification
        # failed with a manifest/asset mismatch unrelated to anything
        # this project controls, and that alone made the llama-server
        # build fail outright.
        llama_cpp_cmake_args=("-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_UI=OFF"),
        extra_server_args=("-ngl", "0", "-fa", "on", "--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0"),
        default_ctx_size=16384,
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
        for alias, spec in sorted(KNOWN_MODELS.items()):
            print(f"{alias}: {spec.repo}/{spec.filename}")
        return 0

    if args.alias:
        spec = KNOWN_MODELS[args.alias]
    elif args.repo and args.file:
        spec = ModelSpec(args.repo, args.file)
    else:
        parser.error("pass a known alias, or both --repo and --file (see --list)")

    try:
        dest = download(spec.repo, spec.filename, force=args.force)
    except urllib.error.URLError as exc:
        # HTTPError (bad repo/filename -> 404, etc.) is a URLError subclass;
        # catching the base class also covers connection/DNS/SSL failures
        # (no internet, typo'd host, ...), which otherwise crashed with a
        # raw traceback instead of this clean message.
        print(f"error: download failed: {exc}", file=sys.stderr)
        return 1

    extra = f" {' '.join(spec.extra_server_args)}" if spec.extra_server_args else ""
    ctx_size = spec.default_ctx_size or 8192
    build_note = (
        f"  (needs a build from {spec.llama_cpp_repo_url} at tag {spec.llama_cpp_tag}, "
        f"not the default -- see coding-agent-setup-llama-cpp --repo-url/--tag)\n"
        if spec.llama_cpp_repo_url != REPO_URL
        else "  uv run coding-agent-setup-llama-cpp   # once, if you haven't already\n"
    )
    binary = spec.llama_cpp_vendor_dir / "build" / "bin" / "llama-server"
    print(
        "\nNext steps:\n"
        f"{build_note}"
        f"  {binary} --model {dest} --jinja "
        f"--ctx-size {ctx_size} --host 127.0.0.1 --port 8081{extra}\n"
        f"  uv run coding-agent --model {dest} --base-url http://127.0.0.1:8081/v1\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
