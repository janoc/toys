"""Minimal, dependency-free reading of a GGUF file's own metadata -- just
enough to answer "how much context was this model actually trained for?"
before deciding what --ctx-size/--rope-scaling flags to start llama-server
with (see quickstart.py). Not a general GGUF library: llama.cpp ships one
(vendor/llama.cpp/gguf-py), but that's a vendored build artifact this
project doesn't control the presence of, and depending on it (or adding
numpy, which it requires) just for one integer field isn't worth it.

GGUF layout (relevant subset): magic "GGUF", version (u32), tensor_count
(u64), metadata_kv_count (u64), then that many (key, value_type, value)
entries -- a key is a u64 length-prefixed UTF-8 string, same for a STRING
value; other scalar types are fixed-width; ARRAY is an element type (i32)
and a u64 count followed by that many elements of that type.
"""

from __future__ import annotations

import struct
from pathlib import Path

# GGUFValueType values, from llama.cpp's gguf-py/gguf/constants.py.
_UINT32 = 4
_STRING = 8
_ARRAY = 9
_SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

# Metadata is always near the start of the file, well before the large
# arrays (e.g. the tokenizer vocabulary) that appear later -- this is
# more than enough without reading the whole (multi-GB) model file.
_READ_SIZE = 4 * 1024 * 1024


def _read_gguf_string(data: bytes, offset: int) -> tuple[str, int]:
    (length,) = struct.unpack_from("<Q", data, offset)
    offset += 8
    value = data[offset : offset + length].decode("utf-8", errors="replace")
    return value, offset + length


def _skip_gguf_value(data: bytes, offset: int, value_type: int) -> int:
    if value_type in _SCALAR_SIZES:
        return offset + _SCALAR_SIZES[value_type]
    if value_type == _STRING:
        (length,) = struct.unpack_from("<Q", data, offset)
        return offset + 8 + length
    if value_type == _ARRAY:
        (elem_type,) = struct.unpack_from("<i", data, offset)
        offset += 4
        (count,) = struct.unpack_from("<Q", data, offset)
        offset += 8
        for _ in range(count):
            offset = _skip_gguf_value(data, offset, elem_type)
        return offset
    raise ValueError(f"unknown GGUF value type {value_type}")


def read_gguf_context_length(path: Path) -> int | None:
    """The model's own `<arch>.context_length` metadata value (how much
    context it was actually trained for), or None if the file can't be
    read, doesn't parse as GGUF, or has no such key -- callers should fall
    back to a conservative assumption rather than guess at a value.
    """
    try:
        with open(path, "rb") as f:
            data = f.read(_READ_SIZE)
    except OSError:
        return None

    if data[:4] != b"GGUF" or len(data) < 16:
        return None
    try:
        offset = 8  # skip magic + version
        offset += 8  # tensor_count (u64), unused
        (kv_count,) = struct.unpack_from("<Q", data, offset)
        offset += 8

        for _ in range(kv_count):
            key, offset = _read_gguf_string(data, offset)
            (value_type,) = struct.unpack_from("<i", data, offset)
            offset += 4
            if key.endswith(".context_length") and value_type == _UINT32:
                (value,) = struct.unpack_from("<I", data, offset)
                return value
            offset = _skip_gguf_value(data, offset, value_type)
    except (struct.error, ValueError):
        # Truncated by _READ_SIZE before the key was found, or a genuinely
        # malformed file -- either way, we don't know, so say so.
        return None
    return None
