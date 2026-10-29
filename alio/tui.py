from __future__ import annotations

import contextlib
import curses
import http.client
import json
import os
import queue
import re
import subprocess
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


STATE = Path.home() / '.local/state/alio'
SESSION_ID = re.compile(r'ses_[A-Za-z0-9_\-]{1,160}\Z')


def display_text(value: Any) -> str:
    return ''.join(character if character.isprintable() else ' ' for character in str(value))


def local_models(output: str) -> list[str]:
    return sorted({line.strip() for line in output.splitlines()
                   if line.startswith(('alio/', 'ollama/')) and
                   re.fullmatch(r'[A-Za-z0-9_./:@+\-]+', line.strip())},
                  key=lambda value: (not value.startswith('alio/'), value))


