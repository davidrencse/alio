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


