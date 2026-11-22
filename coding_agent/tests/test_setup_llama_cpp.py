from __future__ import annotations

from pathlib import Path

from coding_agent.setup_llama_cpp import DEFAULT_TAG, main


def test_default_tag_is_pinned_not_main():
    """Regression: this project found that llama.cpp's `main` branch has a
    real tool-calling regression for Qwen2.5's chat template (see README) --
    the default here must stay pinned to a verified tag, not float to HEAD."""
    assert DEFAULT_TAG != "main"
    assert DEFAULT_TAG


def test_skips_build_when_binary_already_exists(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    binary = tmp_path / "vendor" / "llama.cpp" / "build" / "bin" / "llama-server"
    binary.parent.mkdir(parents=True)
    binary.write_text("fake binary")

    assert main([]) == 0
    assert "Already built" in capsys.readouterr().out


def test_missing_required_tool_reported(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("shutil.which", lambda name: None)

    exit_code = main([])

    assert exit_code == 1
    assert "not found" in capsys.readouterr().err
