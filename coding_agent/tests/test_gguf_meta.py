from __future__ import annotations

import struct

from coding_agent.gguf_meta import read_gguf_context_length


def _gguf_string(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _kv_entry(key: str, value_type: int, value_bytes: bytes) -> bytes:
    return _gguf_string(key) + struct.pack("<i", value_type) + value_bytes


def _build_gguf(entries: list[bytes]) -> bytes:
    header = b"GGUF" + struct.pack("<I", 3)  # magic + version
    header += struct.pack("<Q", 0)  # tensor_count
    header += struct.pack("<Q", len(entries))  # metadata_kv_count
    return header + b"".join(entries)


def test_read_gguf_context_length_finds_the_key(tmp_path):
    data = _build_gguf(
        [
            _kv_entry("general.architecture", 8, _gguf_string("qwen2")),
            _kv_entry("qwen2.context_length", 4, struct.pack("<I", 32768)),
            _kv_entry("qwen2.embedding_length", 4, struct.pack("<I", 2048)),
        ]
    )
    path = tmp_path / "fake.gguf"
    path.write_bytes(data)

    assert read_gguf_context_length(path) == 32768


def test_read_gguf_context_length_skips_arrays_and_strings_correctly(tmp_path):
    """Regression target: a key appearing after an ARRAY or STRING value
    must still be found -- this only works if those types are skipped by
    their actual encoded length, not a fixed guess."""
    data = _build_gguf(
        [
            _kv_entry("general.name", 8, _gguf_string("a fairly long model name here")),
            _kv_entry(
                "tokenizer.ggml.tokens",
                9,  # ARRAY
                struct.pack("<i", 8) + struct.pack("<Q", 3) + _gguf_string("a") + _gguf_string("bb") + _gguf_string("ccc"),
            ),
            _kv_entry("qwen2.context_length", 4, struct.pack("<I", 131072)),
        ]
    )
    path = tmp_path / "fake.gguf"
    path.write_bytes(data)

    assert read_gguf_context_length(path) == 131072


def test_read_gguf_context_length_missing_key_returns_none(tmp_path):
    data = _build_gguf([_kv_entry("general.architecture", 8, _gguf_string("qwen2"))])
    path = tmp_path / "fake.gguf"
    path.write_bytes(data)

    assert read_gguf_context_length(path) is None


def test_read_gguf_context_length_missing_file_returns_none(tmp_path):
    assert read_gguf_context_length(tmp_path / "does-not-exist.gguf") is None


def test_read_gguf_context_length_not_a_gguf_file_returns_none(tmp_path):
    path = tmp_path / "not-a-gguf.bin"
    path.write_bytes(b"not a gguf file at all, just some bytes")

    assert read_gguf_context_length(path) is None


def test_read_gguf_context_length_truncated_file_returns_none(tmp_path):
    """A kv_count that promises more entries than the file actually has
    must not raise -- just report "couldn't tell"."""
    data = _build_gguf([_kv_entry("qwen2.context_length", 4, struct.pack("<I", 32768))])
    path = tmp_path / "truncated.gguf"
    path.write_bytes(data[: len(data) - 20])  # cut off mid-entry

    assert read_gguf_context_length(path) is None
