from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from typing import Any

from .discovery import bounded_json
from .llama_cpp import LlamaSession, ServerConfiguration

PRESETS = {
    "balanced": ("request_ms", 0.15),
    "maximum-throughput": ("request_ms", 0.05),
    "minimum-latency": ("ttft_ms", 0.15),
    "maximum-context": (None, 0.0),
    "minimum-memory": (None, 0.0),
    "maximum-quality": (None, 0.0),
    "custom": ("request_ms", 0.0),
}


