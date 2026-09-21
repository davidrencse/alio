from __future__ import annotations

import hashlib
import math
import os
import struct
from collections import Counter
from pathlib import Path
from typing import Any, BinaryIO

HEADER_LIMIT = 64 << 20
SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f",
           7: "?", 10: "Q", 11: "q", 12: "d"}
KEYS = {
    "general.architecture", "general.file_type", "general.quantization_version",
    "general.alignment", "split.count", "tokenizer.ggml.model", "tokenizer.ggml.pre",
    "tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id",
    "tokenizer.ggml.add_bos_token", "tokenizer.ggml.add_eos_token",
}
SUFFIXES = {
    "context_length", "block_count", "embedding_length", "attention.head_count",
    "attention.head_count_kv", "attention.key_length", "attention.value_length",
    "attention.recurrent_layers", "full_attention_interval", "nextn_predict_layers",
    "rope.dimension_count", "rope.dimension_sections", "rope.freq_base",
    "ssm.conv_kernel", "ssm.inner_size", "ssm.state_size", "ssm.time_step_rank",
    "ssm.group_count",
}


class Header:
    def __init__(self, stream: BinaryIO) -> None:
        self.stream = stream
        self.size = os.fstat(stream.fileno()).st_size
        self.limit = min(self.size, HEADER_LIMIT)

    def advance(self, size: int, keep: bool = False) -> bytes:
        if self.stream.tell() + size > self.limit:
            raise ValueError("GGUF header is truncated or exceeds the inspection limit")
        if keep:
            data = self.stream.read(size)
            if len(data) != size:
                raise ValueError("GGUF changed during inspection")
            return data
        self.stream.seek(size, os.SEEK_CUR)
        return b""

    def number(self, code: str) -> Any:
        return struct.unpack("<" + code, self.advance(struct.calcsize("<" + code), True))[0]

    def string(self, keep: bool) -> str | None:
        size = self.number("Q")
        if keep and size > 4096:
            raise ValueError("GGUF identifier exceeds inspection limit")
        data = self.advance(size, keep)
        return data.decode("utf-8") if keep else None

    def value(self, kind: int, keep: bool) -> Any:
        if kind in SCALARS:
            code = SCALARS[kind]
            if keep:
                value = self.number(code)
                if isinstance(value, float) and not math.isfinite(value):
                    raise ValueError("Non-finite GGUF metadata")
                return value
            self.advance(struct.calcsize("<" + code))
        elif kind == 8:
            return self.string(keep)
        elif kind == 9:
            item_kind = self.number("I")
            count = self.number("Q")
            if item_kind not in (SCALARS.keys() | {8}) or count > 1_000_000:
                raise ValueError("Unsupported GGUF array")
            if keep:
                if count > 4096 or item_kind == 8:
                    raise ValueError("Unsupported GGUF topology array")
                return [self.number(SCALARS[item_kind]) for _ in range(count)]
            if item_kind == 8:
                for _ in range(count):
                    self.string(False)
            else:
                self.advance(count * struct.calcsize("<" + SCALARS[item_kind]))
        else:
            raise ValueError("Unknown GGUF metadata value type")
        return None


def signature(path: Path) -> tuple[int, int, int, int, int]:
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def inspect(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError("Model must be a local regular file")
    with path.open("rb") as stream:
        header = Header(stream)
        if header.advance(4, True) != b"GGUF" or header.number("I") != 3:
            raise ValueError("M0 requires little-endian GGUF version 3")
        count, fields = header.number("Q"), header.number("Q")
        if not 0 < count <= 100_000 or fields > 4096:
            raise ValueError("GGUF header declares unsupported record counts")
        metadata = {}
        seen = set()
        for _ in range(fields):
            key = header.string(True)
            if not key or key in seen:
                raise ValueError("Missing or duplicate GGUF metadata key")
            seen.add(key)
            keep = key in KEYS or key.partition(".")[2] in SUFFIXES
            value = header.value(header.number("I"), keep)
            if keep:
                metadata[key] = value
        alignment = metadata.get("general.alignment", 32)
        if type(alignment) is not int or not 1 <= alignment <= 4096 or alignment & (alignment - 1):
            raise ValueError("Unsupported GGUF alignment")
        offsets = set()
        names = set()
        formats = Counter()
        elements = 0
        for _ in range(count):
            name = header.string(True)
            dimensions = header.number("I")
            if not name or name in names or not 1 <= dimensions <= 4:
                raise ValueError("Invalid GGUF tensor descriptor")
            names.add(name)
            shape = [header.number("Q") for _ in range(dimensions)]
            if any(not 0 < size <= 2**31 for size in shape):
                raise ValueError("Unsupported GGUF tensor dimension")
            elements += math.prod(shape)
            formats[header.number("I")] += 1
            offset = header.number("Q")
            if offset % alignment or offset in offsets:
                raise ValueError("Misaligned or duplicate GGUF tensor offset")
            offsets.add(offset)
        data_start = (stream.tell() + alignment - 1) // alignment * alignment
        if data_start + max(offsets) >= header.size:
            raise ValueError("GGUF tensor offset exceeds the artifact")
        return {"format": "GGUF v3", "file_bytes": header.size,
                "stored_tensor_region_bytes": header.size - data_start,
                "stored_tensor_elements": elements, "tensor_count": count,
                "tensor_types_by_ggml_id": dict(sorted(formats.items())),
                "metadata": metadata}


def identify(path: Path, expected_digest: str | None) -> tuple[dict[str, Any], tuple[int, int, int, int, int]]:
    before = signature(path)
    profile = inspect(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if signature(path) != before:
        raise ValueError("Model changed during identification")
    if expected_digest is not None and digest != expected_digest:
        raise ValueError("Local GGUF differs from its manifest SHA-256")
    profile["sha256"] = digest
    profile["manifest_digest_verified"] = expected_digest is not None
    return profile, before
