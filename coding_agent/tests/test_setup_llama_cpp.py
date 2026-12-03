from __future__ import annotations

from pathlib import Path

import pytest

from coding_agent.setup_llama_cpp import DEFAULT_TAG, ensure_llama_server, main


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


def test_ensure_llama_server_with_a_custom_repo_and_vendor_dir_is_independent(tmp_path, monkeypatch):
    """A model needing a different llama.cpp fork must never touch the
    official build's directory -- this is the one thing a custom
    repo_url/vendor_dir absolutely must get right."""
    monkeypatch.chdir(tmp_path)
    official_binary = tmp_path / "vendor" / "llama.cpp" / "build" / "bin" / "llama-server"
    custom_vendor_dir = tmp_path / "vendor" / "llama.cpp-fork"
    custom_binary = custom_vendor_dir / "build" / "bin" / "llama-server"
    custom_binary.parent.mkdir(parents=True)
    custom_binary.write_text("fake fork binary")

    result = ensure_llama_server(
        repo_url="https://example.invalid/some/fork.git", vendor_dir=custom_vendor_dir
    )

    assert result == custom_binary
    assert not official_binary.exists()  # untouched -- never cloned/built into


def test_ensure_llama_server_passes_through_extra_cmake_args(tmp_path, monkeypatch):
    """Regression target: the PrismML fork needed -DLLAMA_USE_PREBUILT_UI=OFF
    -DLLAMA_BUILD_UI=OFF to build at all (its default tries to download and
    hash-verify a prebuilt web UI bundle this project never uses, which
    failed here with an asset mismatch unrelated to this project) --
    verified by actually building it for real, then minimally here too."""
    monkeypatch.setattr("shutil.which", lambda name: f"/usr/bin/{name}")
    vendor_dir = tmp_path / "vendor" / "llama.cpp-fork"
    vendor_dir.mkdir(parents=True)  # already "cloned" -- the clone step is skipped

    captured_cmds = []

    def fake_run(cmd):
        captured_cmds.append(cmd)
        if cmd[:2] == ["cmake", "--build"]:
            binary = vendor_dir / "build" / "bin" / "llama-server"
            binary.parent.mkdir(parents=True, exist_ok=True)
            binary.write_text("fake built binary")

    import coding_agent.setup_llama_cpp as setup_llama_cpp

    monkeypatch.setattr(setup_llama_cpp, "run", fake_run)

    result = ensure_llama_server(
        vendor_dir=vendor_dir,
        extra_cmake_args=("-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_UI=OFF"),
    )

    configure_cmd = next(c for c in captured_cmds if c[0] == "cmake" and "-B" in c)
    assert "-DLLAMA_USE_PREBUILT_UI=OFF" in configure_cmd
    assert "-DLLAMA_BUILD_UI=OFF" in configure_cmd
    assert result == vendor_dir / "build" / "bin" / "llama-server"


def test_main_requires_vendor_dir_with_a_custom_repo_url(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    with pytest.raises(SystemExit):
        main(["--repo-url", "https://example.invalid/some/fork.git"])

    assert "--vendor-dir" in capsys.readouterr().err


def test_main_with_matching_repo_url_and_vendor_dir_skips_build_when_already_built(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    binary = tmp_path / "vendor" / "llama.cpp-fork" / "build" / "bin" / "llama-server"
    binary.parent.mkdir(parents=True)
    binary.write_text("fake fork binary")

    exit_code = main(
        [
            "--repo-url", "https://example.invalid/some/fork.git",
            "--vendor-dir", str(binary.parent.parent.parent),
        ]
    )

    assert exit_code == 0
    assert "Already built" in capsys.readouterr().out
