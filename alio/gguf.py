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


