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


def dashboard(screen: Any) -> tuple[list[str], str | None] | None:
    curses.curs_set(0)
    screen.keypad(True)
    screen.timeout(100)
    if curses.has_colors():
        curses.start_color()
        curses.use_default_colors()
        curses.init_pair(1, curses.COLOR_CYAN, -1)
        curses.init_pair(2, curses.COLOR_GREEN, -1)
    state = ScreenState()
    updates: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
    def refresh() -> None:
        updates.put(catalog())
    threading.Thread(target=refresh, daemon=True).start()
    help_visible = False
    while True:
        try:
            update = updates.get_nowait()
            state.models, state.sessions = update['models'], update['sessions']
            state.status, state.errors = update['status'], update['errors']
            state.loading = False
            state.move(0)
        except queue.Empty:
            pass
        height, width = screen.getmaxyx()
        screen.erase()
        def line(y: int, text: str, attribute: int = 0) -> None:
            if 0 <= y < height and width > 1:
                with contextlib.suppress(curses.error):
                    screen.addnstr(y, 1, display_text(text), width - 2, attribute)
        accent = curses.color_pair(1) if curses.has_colors() else curses.A_BOLD
        line(1, 'ALIO  /  LOCAL INFERENCE', accent | curses.A_BOLD)
        if height < 14 or width < 48:
            line(3, 'Resize terminal to at least 48 columns x 14 rows.')
        else:
            ready = state.status.get('ready', False)
            line(3, 'Service: ' + ('READY' if ready else 'UNAVAILABLE / STARTING') +
                 ('    Context: ' + str(state.status.get('context_tokens', '?')) if ready else ''))
            calibration = state.status.get('prefix_calibration', {})
            maximum = max((row.get('prompt_tokens', 0) for row in calibration.get('cases', [])), default=0)
            line(4, f'Prefix reuse: {"validated up to " + str(maximum) + " tokens" if calibration.get("enabled") else "disabled"}'
                 f'    Cache hits: {state.status.get("cache_requests", 0)}')
            line(5, f'Working directory: {Path.cwd()}')
            line(7, ('[ MODELS ]   Sessions' if state.tab == 0 else 'Models   [ SESSIONS ]') +
                 ('    Loading...' if state.loading else ''), accent)
            rows = state.models if state.tab == 0 else [
                display_text(row.get('title', 'Untitled')) + '  /  ' + row['id'] for row in state.sessions]
            available = max(1, height - 13)
            selected = state.selected[state.tab]
            start = max(0, selected - available + 1)
            for index, row in enumerate(rows[start:start + available], start=start):
                line(9 + index - start, ('> ' if selected == index else '  ') + row,
                     curses.A_REVERSE if selected == index else 0)
            if not rows and not state.loading:
                line(9, 'No local models found.' if state.tab == 0 else 'No sessions in this project yet.')
            if help_visible:
                line(height - 5, 'Enter: open model / resume session. c: resume latest. q: quit.')
                line(height - 4, 'ALIO model uses verified fast settings; Ollama uses its own backend.')
                line(height - 3, 'In OpenCode, type / for commands or /models to change models.')
            elif state.errors:
                line(height - 3, state.errors[0])
            else:
                line(height - 3, 'ALIO fast: no thinking. Other models keep their existing provider settings.')
        line(height - 1, 'Tab: models/sessions   Enter: open   c: continue   F5: refresh   ?: help   q: quit')
        screen.refresh()
        key = screen.getch()
        if key in (ord('q'), 27):
            return None
        if key == ord('?'):
            help_visible = not help_visible
        elif key in (9, curses.KEY_LEFT, curses.KEY_RIGHT):
            state.tab = 1 - state.tab
        elif key in (curses.KEY_DOWN, ord('j')):
            state.move(1)
        elif key in (curses.KEY_UP, ord('k')):
            state.move(-1)
        elif key in (curses.KEY_ENTER, 10, 13) and not state.loading:
            action = state.action()
            if action is not None:
                return action
        elif key == ord('c') and not state.loading:
            if state.sessions:
                return ['--continue'], None
            state.errors = ['No sessions in this project yet. Choose a model to start one.']
        elif key == curses.KEY_F5 and not state.loading:
            state.loading = True
            threading.Thread(target=refresh, daemon=True).start()


def run() -> tuple[list[str], Path] | None:
    if not sys_terminal():
        raise ValueError('The TUI needs an interactive terminal. Use alio run, alio terminal, or alio --help.')
    try:
        action = curses.wrapper(dashboard)
    except KeyboardInterrupt:
        return None
    except curses.error as error:
        raise ValueError('Could not initialize the terminal. Set TERM to a supported terminal type.') from error
    if action is None:
        return None
    arguments, model = action
    config = model_config(model, [model]) if model else STATE / 'opencode-managed.json'
    return arguments, config


def sys_terminal() -> bool:
    import sys
    return sys.stdin.isatty() and sys.stdout.isatty()
