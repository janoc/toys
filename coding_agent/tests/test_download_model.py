from __future__ import annotations

import pytest

from coding_agent.download_model import KNOWN_MODELS, _format_size, main


def test_format_size_bytes():
    assert _format_size(512) == "512.0B"


def test_format_size_megabytes():
    assert _format_size(5 * 1024 * 1024) == "5.0MB"


def test_known_models_are_repo_filename_pairs():
    assert len(KNOWN_MODELS) >= 1
    for alias, (repo, filename) in KNOWN_MODELS.items():
        assert "/" in repo
        assert filename.endswith(".gguf")
        assert alias  # non-empty


def test_list_prints_known_aliases(capsys):
    assert main(["--list"]) == 0
    out = capsys.readouterr().out
    for alias in KNOWN_MODELS:
        assert alias in out


def test_requires_alias_or_repo_and_file(capsys):
    with pytest.raises(SystemExit):
        main([])


def test_unknown_alias_rejected_by_argparse(capsys):
    with pytest.raises(SystemExit):
        main(["not-a-real-alias"])
