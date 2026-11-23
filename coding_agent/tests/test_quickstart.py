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
