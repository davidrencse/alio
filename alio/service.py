from __future__ import annotations

import contextlib
import hmac
import http.client
import json
import math
import os
import re
import signal
import stat
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from . import baseline, discovery, gguf
from .llama_cpp import LlamaCpp, LlamaSession, ServerConfiguration, json_object, valid_tokens

MODEL_ID = "qwen3.5-9b-abliterated"
CONTEXT = 32768
GENERATION_LIMIT = 8192
REQUEST_BYTES = 1 << 20
RESPONSE_BYTES = 4 << 20
MIN_PREFIX = 2048
MAX_OPTIMIZED_PROMPT = 8192
SESSION_HEADERS = ("x-opencode-session-id", "x-opencode-session", "x-session-id")


def shared_prefix(previous: list[int], current: list[int]) -> int:
    count = 0
    for left, right in zip(previous, current):
        if left != right:
            break
        count += 1
    return count


def owner_from(headers: Any) -> str | None:
    session_ids = {value for header in SESSION_HEADERS for value in headers.get_all(header, [])}
    if len(session_ids) == 1:
        value = next(iter(session_ids))
        if re.fullmatch(r"[A-Za-z0-9_.:-]{1,160}", value):
            return value
    return None


