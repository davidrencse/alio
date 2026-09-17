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


