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


def status(client: TerminalClient) -> dict[str, Any]:
    with contextlib.closing(http.client.HTTPConnection('127.0.0.1', client.port, timeout=5)) as connection:
        connection.request('GET', '/alio/status', headers={'Authorization': 'Bearer ' + client.key})
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError('Local status unavailable')
        return json.loads(response.read())


