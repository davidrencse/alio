from __future__ import annotations

import http.client
import json
import math
import shutil
import threading
import time
from pathlib import Path
from collections.abc import Callable
from dataclasses import replace
from typing import Any, Literal

from . import adaptive, discovery, gguf, prefix, speculation
from .llama_cpp import BackendFailure, LlamaCpp, LlamaSession, NgramDraft, Sampling, ServerConfiguration

MIB = 1 << 20
WORKSPACE = Path(__file__).resolve().parent.parent
CONTRACT = WORKSPACE / "project" / "verification.json"


class InsufficientMemory(ValueError):
    pass


def positive(data: dict[str, Any], key: str) -> int:
    value = data.get(key)
    if type(value) is not int or value <= 0:
        raise ValueError(f"Expected positive integer model field: {key}")
    return value


