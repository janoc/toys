from __future__ import annotations

import subprocess
import urllib.error

import pytest

from coding_agent import quickstart


class _FakeResponse:
    def __init__(self, status):
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


def test_wait_until_ready_true_once_probe_succeeds(monkeypatch):
    monkeypatch.setattr(quickstart.urllib.request, "urlopen", lambda *a, **k: _FakeResponse(200))
    assert quickstart._wait_until_ready("127.0.0.1", 8081, timeout=5) is True


def test_wait_until_ready_false_when_connection_always_refused(monkeypatch):
    def _refuse(*args, **kwargs):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(quickstart.urllib.request, "urlopen", _refuse)
    monkeypatch.setattr(quickstart.time, "sleep", lambda _seconds: None)

    assert quickstart._wait_until_ready("127.0.0.1", 8081, timeout=0.01) is False


def test_wait_until_ready_treats_a_non_200_as_not_ready_yet(monkeypatch):
    """Regression: this project hit a real race where /health alone reported
    ready before the server could actually serve a completion -- the probe
    must check the real response, not just that a connection succeeded."""
    calls = iter([_FakeResponse(503), _FakeResponse(200)])
    monkeypatch.setattr(quickstart.urllib.request, "urlopen", lambda *a, **k: next(calls))
    monkeypatch.setattr(quickstart.time, "sleep", lambda _seconds: None)

    assert quickstart._wait_until_ready("127.0.0.1", 8081, timeout=5) is True


def test_stop_terminates_a_running_process():
    proc = subprocess.Popen(["sleep", "30"])
    assert proc.poll() is None

    quickstart._stop(proc)

    assert proc.poll() is not None


def test_stop_is_a_noop_for_an_already_exited_process():
    proc = subprocess.Popen(["true"])
    proc.wait()

    quickstart._stop(proc)  # must not raise


def test_main_strips_leading_double_dash_from_passthrough(monkeypatch):
    captured = {}

    def fake_ensure_llama_server(**kwargs):
        return "/fake/llama-server"

    def fake_download(repo, filename, **kwargs):
        return "/fake/model.gguf"

    def fake_popen(*args, **kwargs):
        class _Proc:
            def poll(self):
                return 0

        return _Proc()

    def fake_cli_main(argv):
        captured["argv"] = argv
        return 0

    monkeypatch.setattr(quickstart, "ensure_llama_server", fake_ensure_llama_server)
    monkeypatch.setattr(quickstart, "download", fake_download)
    monkeypatch.setattr(quickstart.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(quickstart, "_wait_until_ready", lambda *a, **k: True)
    monkeypatch.setattr(quickstart.cli, "main", fake_cli_main)

    exit_code = quickstart.main(["--", "--dir", "../some-project", "--yes", "do the thing"])

    assert exit_code == 0
    assert captured["argv"] == [
        "--model", "/fake/model.gguf",
        "--base-url", "http://127.0.0.1:8081/v1",
        "--max-context-tokens", str(quickstart.DEFAULT_CTX_SIZE),
        "--dir", "../some-project", "--yes", "do the thing",
    ]


def test_main_reports_runtime_error_from_build_step(monkeypatch, capsys):
    def fake_ensure_llama_server(**kwargs):
        raise RuntimeError("'cmake' not found on PATH; install it and re-run.")

    monkeypatch.setattr(quickstart, "ensure_llama_server", fake_ensure_llama_server)

    exit_code = quickstart.main([])

    assert exit_code == 1
    assert "cmake" in capsys.readouterr().err


def test_main_uses_the_model_specs_own_llama_cpp_build_and_defaults(monkeypatch):
    """Regression target: a model needing a different llama.cpp fork/tag
    and its own default context size/extra server flags (e.g. bonsai-2.5-27b)
    must actually get them, not the generic Qwen-oriented defaults."""
    from coding_agent.download_model import ModelSpec

    fake_spec = ModelSpec(
        repo="fake/repo",
        filename="fake-model.gguf",
        llama_cpp_repo_url="https://example.invalid/fork.git",
        llama_cpp_tag="fork-tag-1",
        llama_cpp_vendor_dir="/fake/vendor/fork",
        extra_server_args=("--temp", "1.0", "--min-p", "0"),
        default_ctx_size=16384,
    )
    monkeypatch.setitem(quickstart.KNOWN_MODELS, "fake-model", fake_spec)

    build_calls = {}
    popen_calls = {}

    def fake_ensure_llama_server(**kwargs):
        build_calls.update(kwargs)
        return "/fake/llama-server"

    def fake_download(repo, filename, **kwargs):
        return "/fake/model.gguf"

    def fake_popen(argv, **kwargs):
        popen_calls["argv"] = argv

        class _Proc:
            def poll(self):
                return 0

        return _Proc()

    monkeypatch.setattr(quickstart, "ensure_llama_server", fake_ensure_llama_server)
    monkeypatch.setattr(quickstart, "download", fake_download)
    monkeypatch.setattr(quickstart.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(quickstart, "_wait_until_ready", lambda *a, **k: True)
    monkeypatch.setattr(quickstart, "read_gguf_context_length", lambda path: None)
    monkeypatch.setattr(quickstart.cli, "main", lambda argv: 0)

    exit_code = quickstart.main(["--model-alias", "fake-model"])

    assert exit_code == 0
    assert build_calls["repo_url"] == "https://example.invalid/fork.git"
    assert build_calls["tag"] == "fork-tag-1"
    assert build_calls["vendor_dir"] == "/fake/vendor/fork"
    assert "--ctx-size" in popen_calls["argv"]
    assert popen_calls["argv"][popen_calls["argv"].index("--ctx-size") + 1] == "16384"
    assert "--temp" in popen_calls["argv"] and "--min-p" in popen_calls["argv"]


def test_main_explicit_tag_and_ctx_size_override_the_models_own_defaults(monkeypatch):
    from coding_agent.download_model import ModelSpec

    fake_spec = ModelSpec(
        repo="fake/repo", filename="fake-model.gguf", default_ctx_size=16384,
    )
    monkeypatch.setitem(quickstart.KNOWN_MODELS, "fake-model", fake_spec)

    build_calls = {}
    popen_calls = {}

    monkeypatch.setattr(
        quickstart, "ensure_llama_server",
        lambda **kwargs: build_calls.update(kwargs) or "/fake/llama-server",
    )
    monkeypatch.setattr(quickstart, "download", lambda repo, filename, **kwargs: "/fake/model.gguf")

    def fake_popen(argv, **kwargs):
        popen_calls["argv"] = argv

        class _Proc:
            def poll(self):
                return 0

        return _Proc()

    monkeypatch.setattr(quickstart.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(quickstart, "_wait_until_ready", lambda *a, **k: True)
    monkeypatch.setattr(quickstart, "read_gguf_context_length", lambda path: None)
    monkeypatch.setattr(quickstart.cli, "main", lambda argv: 0)

    exit_code = quickstart.main(
        ["--model-alias", "fake-model", "--tag", "explicit-tag", "--ctx-size", "4096"]
    )

    assert exit_code == 0
    assert build_calls["tag"] == "explicit-tag"
    assert popen_calls["argv"][popen_calls["argv"].index("--ctx-size") + 1] == "4096"


def test_rope_scaling_args_empty_when_model_already_covers_ctx_size(monkeypatch):
    monkeypatch.setattr(quickstart, "read_gguf_context_length", lambda path: 131072)

    assert quickstart._rope_scaling_args("/fake/model.gguf", 131072) == []


def test_rope_scaling_args_empty_when_native_context_cannot_be_determined(monkeypatch):
    monkeypatch.setattr(quickstart, "read_gguf_context_length", lambda path: None)

    assert quickstart._rope_scaling_args("/fake/model.gguf", 131072) == []


def test_rope_scaling_args_extends_a_smaller_native_context_with_yarn(monkeypatch):
    monkeypatch.setattr(quickstart, "read_gguf_context_length", lambda path: 32768)

    args = quickstart._rope_scaling_args("/fake/model.gguf", 131072)

    assert args == ["--rope-scaling", "yarn", "--rope-scale", "4.0", "--yarn-orig-ctx", "32768"]
