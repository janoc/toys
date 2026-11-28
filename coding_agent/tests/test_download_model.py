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


def test_known_models_has_a_q8_alias_for_every_plain_alias():
    """q4_k_m's 4-bit quantization measurably hurts reliability (see
    README) -- every size should offer a "-q8" alternative at q8_0."""
    plain_aliases = [alias for alias in KNOWN_MODELS if not alias.endswith("-q8")]
    assert plain_aliases  # sanity: there are some plain aliases to check

    for alias in plain_aliases:
        q8_alias = f"{alias}-q8"
        assert q8_alias in KNOWN_MODELS, f"no {q8_alias} alias for {alias}"
        plain_repo, plain_filename = KNOWN_MODELS[alias]
        q8_repo, q8_filename = KNOWN_MODELS[q8_alias]
        assert q8_repo == plain_repo  # same model, different quantization
        assert "q4_k_m" in plain_filename
        assert "q8_0" in q8_filename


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
