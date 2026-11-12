import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

from alio import baseline, discovery, gguf

ROOT = baseline.WORKSPACE


def fixture_gguf() -> bytes:
    def string(value):
        data = value.encode()
        return struct.pack("<Q", len(data)) + data

    records = string("general.architecture") + struct.pack("<I", 8) + string("qwen35")
    records += string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2)
    records += string("alpha") + string("β")
    records += string("sample.weight") + struct.pack("<IQIQ", 1, 32, 0, 0)
    header = b"GGUF" + struct.pack("<IQQ", 3, 1, 2) + records
    return header + bytes(-len(header) % 32 + 128)


