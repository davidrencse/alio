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


def local_status() -> dict[str, Any]:
    try:
        key = (STATE / 'opencode.key').read_text().strip()
        with contextlib.closing(http.client.HTTPConnection('127.0.0.1', 8097, timeout=2)) as connection:
            connection.request('GET', '/alio/status', headers={'Authorization': 'Bearer ' + key})
            response = connection.getresponse()
            if response.status != 200:
                return {'ready': False, 'reason': f'HTTP {response.status}'}
            return json.loads(response.read(65536))
    except (OSError, ValueError, http.client.HTTPException):
        return {'ready': False, 'reason': 'Service unavailable or starting'}


def catalog() -> dict[str, Any]:
    result: dict[str, Any] = {'models': [], 'sessions': [], 'errors': [], 'status': local_status()}
    for arguments, key in ((['models'], 'models'),
                           (['session', 'list', '--format', 'json', '--max-count', '50'], 'sessions')):
        try:
            process = subprocess.run(['opencode', *arguments], capture_output=True, text=True, timeout=8)
            if process.returncode or len(process.stdout) > 2 << 20:
                raise ValueError('Catalog request failed')
            if key == 'models':
                result[key] = local_models(process.stdout)
            else:
                rows = json.loads(process.stdout)
                if not isinstance(rows, list):
                    raise ValueError('Invalid session catalog')
                result[key] = [row for row in rows if isinstance(row, dict)
                               and isinstance(row.get('id'), str) and SESSION_ID.fullmatch(row['id'])]
        except (OSError, ValueError, subprocess.TimeoutExpired):
            result['errors'].append(f'Could not load {key}; press F5 to retry')
    return result


def model_config(model: str, models: list[str]) -> Path:
    if model not in models:
        raise ValueError('Select an available local model')
    base = json.loads((STATE / 'opencode-managed.json').read_text())
    base['model'] = model
    with tempfile.NamedTemporaryFile('w', dir=STATE, prefix='selection-', suffix='.json', delete=False) as stream:
        path = Path(stream.name)
        try:
            json.dump(base, stream)
            stream.flush()
            os.fsync(stream.fileno())
            destination = STATE / 'opencode-selection.json'
            os.replace(path, destination)
        finally:
            path.unlink(missing_ok=True)
    return destination


@dataclass
class ScreenState:
    tab: int = 0
    selected: list[int] = field(default_factory=lambda: [0, 0])
    models: list[str] = field(default_factory=list)
    sessions: list[dict[str, Any]] = field(default_factory=list)
    status: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    loading: bool = True

    def move(self, offset: int) -> None:
        rows = self.models if self.tab == 0 else self.sessions
        self.selected[self.tab] = max(0, min(max(0, len(rows) - 1), self.selected[self.tab] + offset))

    def action(self) -> tuple[list[str], str | None] | None:
        if self.tab == 0 and self.models:
            model = self.models[min(self.selected[0], len(self.models) - 1)]
            if model.startswith('alio/') and not self.status.get('ready'):
                self.errors = ['ALIO is unavailable or starting. Press F5 to refresh.']
                return None
            return [], model
        if self.tab == 1 and self.sessions:
            session = self.sessions[min(self.selected[1], len(self.sessions) - 1)]
            if SESSION_ID.fullmatch(session['id']):
                return ['--session', session['id']], None
        return None


