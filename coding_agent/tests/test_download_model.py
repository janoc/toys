from __future__ import annotations

import pytest

from coding_agent.download_model import KNOWN_MODELS, _format_size, main


def test_format_size_bytes():
    assert _format_size(512) == "512.0B"


def test_format_size_megabytes():
    assert _format_size(5 * 1024 * 1024) == "5.0MB"


def test_known_models_are_repo_filename_pairs():
    assert len(KNOWN_MODELS) >= 1
    for alias, spec in KNOWN_MODELS.items():
        assert "/" in spec.repo
        assert spec.filename.endswith(".gguf")
        assert alias  # non-empty


def test_known_models_has_a_q8_alias_for_every_plain_qwen_alias():
    """q4_k_m's 4-bit quantization measurably hurts reliability (see
    README) -- every Qwen size should offer a "-q8" alternative at q8_0.
    (Not every model follows this convention -- e.g. bonsai-2.5-27b is a
    ternary quantization, not a Qwen q4_k_m/q8_0 pair.)"""
    qwen_aliases = [alias for alias in KNOWN_MODELS if alias.startswith("qwen2.5-coder-")]
    plain_aliases = [alias for alias in qwen_aliases if not alias.endswith("-q8")]
    assert plain_aliases  # sanity: there are some plain aliases to check

    for alias in plain_aliases:
        q8_alias = f"{alias}-q8"
        assert q8_alias in KNOWN_MODELS, f"no {q8_alias} alias for {alias}"
        plain_spec, q8_spec = KNOWN_MODELS[alias], KNOWN_MODELS[q8_alias]
        assert q8_spec.repo == plain_spec.repo  # same model, different quantization
        assert "q4_k_m" in plain_spec.filename
        assert "q8_0" in q8_spec.filename


def test_known_models_with_a_nondefault_llama_cpp_build_use_their_own_vendor_dir():
    """A model needing a different llama.cpp fork/tag must build into its
    own directory, never the official one -- building a different fork
    into vendor/llama.cpp would corrupt that checkout for every other
    model that expects the official build to still be there."""
    from coding_agent.setup_llama_cpp import REPO_URL, VENDOR_DIR

    for alias, spec in KNOWN_MODELS.items():
        if spec.llama_cpp_repo_url != REPO_URL:
            assert spec.llama_cpp_vendor_dir != VENDOR_DIR, (
                f"{alias} needs a non-default llama.cpp build but would build into "
                f"the official {VENDOR_DIR}"
            )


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
