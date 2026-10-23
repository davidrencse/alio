from __future__ import annotations

import contextlib
import http.client
import json
import secrets
import stat
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .service import GENERATION_LIMIT, MODEL_ID, REQUEST_BYTES, RESPONSE_BYTES


@dataclass(frozen=True)
class Completion:
    text: str
    reasoning: str
    finish_reason: str
    elapsed_seconds: float
    first_text_seconds: float | None
    timings: dict[str, Any]


