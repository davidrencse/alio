from __future__ import annotations

import ast
import contextlib
import http.client
import json
import secrets
import statistics
import time
from pathlib import Path
from typing import Any

from . import discovery
from .client import TerminalClient


def function_matches(text: str, expected: str) -> bool:
    source = text.strip()
    if source.startswith('```python\n') and source.endswith('```'):
        source = source[len('```python\n'):-3]
    try:
        return ast.dump(ast.parse(source)) == ast.dump(ast.parse(expected))
    except (SyntaxError, ValueError):
        return False


