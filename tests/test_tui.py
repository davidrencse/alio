import curses
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import Mock, patch

from alio.tui import ScreenState, catalog, dashboard, display_text, local_models, local_status, model_config


class DashboardTests(unittest.TestCase):
    def test_catalog_excludes_remote_models_and_control_sequences(self):
        models = local_models('openai/remote\nollama/qwen:9b\nalio/verified\nollama/bad\x1b[2J\n')
        self.assertEqual(models, ['alio/verified', 'ollama/qwen:9b'])
        self.assertNotIn('\x1b', display_text('bad\x1b[2J\nname'))

    def test_navigation_and_resume_preserve_session_identity(self):
        state = ScreenState(models=['alio/verified', 'ollama/qwen'], status={'ready': True})
        state.move(99)
        self.assertEqual(state.action(), ([], 'ollama/qwen'))
        state.tab = 1
        state.sessions = [{'id': 'ses_test', 'title': 'fixture'}]
        self.assertEqual(state.action(), (['--session', 'ses_test'], None))
        state.sessions = [{'id': '--bad', 'title': 'fixture'}]
        self.assertIsNone(state.action())

    def test_unhealthy_alio_cannot_be_launched_but_ollama_can(self):
        state = ScreenState(models=['alio/verified', 'ollama/qwen'])
        self.assertIsNone(state.action())
        state.move(1)
        self.assertEqual(state.action(), ([], 'ollama/qwen'))

    def test_selection_is_atomic_private_and_keeps_provider_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            original = {'providers': {'alio': {'settings': {'baseURL': 'http://127.0.0.1:8097/v1'}}}}
            (path / 'opencode-managed.json').write_text(json.dumps(original))
            with patch('alio.tui.STATE', path):
                result = model_config('ollama/local', ['ollama/local'])
                selected = json.loads(result.read_text())
                self.assertEqual(selected['providers'], original['providers'])
                self.assertEqual(selected['model'], 'ollama/local')
                self.assertEqual(result.stat().st_mode & 0o077, 0)
                with self.assertRaises(ValueError):
                    model_config('remote/unavailable', ['ollama/local'])

    def test_separate_launches_keep_their_selected_model(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            original = {'providers': {'alio': {'settings': {'apiKey': '{file:~/.local/state/alio/opencode.key}'}}}}
            (path / 'opencode-managed.json').write_text(json.dumps(original))
            with patch('alio.tui.STATE', path):
                first = model_config('ollama/first', ['ollama/first'])
                second = model_config('ollama/second', ['ollama/second'])
                repeated = model_config('ollama/first', ['ollama/first'])
            self.assertNotEqual(first, second)
            self.assertEqual(first, repeated)
            self.assertEqual(len(list(path.glob('selection-*.json'))), 2)
            self.assertEqual(json.loads(first.read_text())['model'], 'ollama/first')
            self.assertEqual(json.loads(second.read_text())['model'], 'ollama/second')
            self.assertEqual(json.loads(first.read_text())['providers'], original['providers'])
            self.assertEqual(first.stat().st_mode & 0o077, 0)
            self.assertEqual(second.stat().st_mode & 0o077, 0)

    def test_failed_selection_write_does_not_leave_partial_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / 'opencode-managed.json').write_text('{}')
            with patch('alio.tui.STATE', path), patch('alio.tui.os.fsync', side_effect=OSError):
                with self.assertRaises(OSError):
                    model_config('ollama/local', ['ollama/local'])
            self.assertEqual(list(path.glob('selection-*.json')), [])

    def test_concurrent_selections_are_complete_and_isolated(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / 'opencode-managed.json').write_text('{}')
            models = ['ollama/first', 'ollama/second']
            requested = models * 10
            with patch('alio.tui.STATE', path), ThreadPoolExecutor(max_workers=6) as pool:
                selected = list(pool.map(lambda model: model_config(model, models), requested))
            self.assertEqual(len(set(selected)), 2)
            for model, config in zip(requested, selected):
                self.assertEqual(json.loads(config.read_text())['model'], model)
                self.assertEqual(config.stat().st_mode & 0o077, 0)
            self.assertEqual(len(list(path.glob('selection-*.json'))), 2)

    def test_immutable_selection_rejects_tampering_and_symlinks(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / 'opencode-managed.json').write_text('{}')
            with patch('alio.tui.STATE', path):
                config = model_config('ollama/local', ['ollama/local'])
                config.write_text('{}')
                with self.assertRaises(ValueError):
                    model_config('ollama/local', ['ollama/local'])
                config.unlink()
                config.symlink_to(path / 'opencode-managed.json')
                with self.assertRaises(ValueError):
                    model_config('ollama/local', ['ollama/local'])

    def test_refresh_clamps_inactive_tab_and_enter_matches_visible_selection(self):
        state = ScreenState(tab=1, selected=[20, 10], models=['alio/first', 'ollama/second'],
                            sessions=[{'id': 'ses_one'}], status={'ready': True})
        state.clamp()
        self.assertEqual(state.selected, [1, 0])
        state.tab = 0
        selected = state.selected[state.tab]
        start = max(0, selected - 11 + 1)
        self.assertIn(state.models[selected], state.models[start:start + 11])
        self.assertEqual(state.action(), ([], 'ollama/second'))
        state.models = []
        state.sessions = []
        state.clamp()
        self.assertEqual(state.selected, [0, 0])
        self.assertIsNone(state.action())

    def test_catalog_uses_managed_config_and_private_service(self):
        results = [CompletedProcess([], 0, 'alio/verified\n', ''),
                   CompletedProcess([], 0, '[{"id":"ses_one","title":"fixture"}]', '')]
        with patch('alio.tui.local_status', return_value={'ready': True}), \
                patch('alio.tui.subprocess.run', side_effect=results) as run, \
                patch('alio.tui.STATE', Path('/private/alio-fixture')):
            result = catalog()
        self.assertEqual(result['models'], ['alio/verified'])
        self.assertEqual(result['sessions'][0]['id'], 'ses_one')
        for call in run.call_args_list:
            self.assertEqual(call.args[0][:2], ['opencode', '--standalone'])
            self.assertEqual(call.kwargs['env']['OPENCODE_CONFIG'],
                             '/private/alio-fixture/opencode-managed.json')

    def test_invalid_service_status_is_reported_unavailable(self):
        connection = Mock()
        response = connection.getresponse.return_value
        response.status = 200
        values = ([], None, 'text', {'ready': 'yes'}, {'ready': True, 'prefix_calibration': []},
                  {'ready': True, 'prefix_calibration': {'cases': [None]}})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / 'opencode.key').write_text('test-key')
            with patch('alio.tui.STATE', path), \
                    patch('alio.tui.http.client.HTTPConnection', return_value=connection):
                for value in values:
                    with self.subTest(value=value):
                        response.read.return_value = json.dumps(value).encode()
                        self.assertFalse(local_status()['ready'])


class FakeScreen:
    def __init__(self, height, width, keys):
        self.height = height
        self.width = width
        self.keys = iter(keys)
        self.frame = {}
        self.frames = []

    def keypad(self, enabled):
        return None

    def timeout(self, milliseconds):
        return None

    def getmaxyx(self):
        return self.height, self.width

    def erase(self):
        self.frame = {}

    def addnstr(self, y, x, text, length, attribute):
        if not 0 <= y < self.height or not 0 <= x < self.width:
            raise AssertionError('Drawing outside the terminal')
        if len(text[:length]) > self.width - x - 1:
            raise AssertionError('Drawing over the right terminal boundary')
        self.frame[y] = (text[:length], attribute)

    def refresh(self):
        self.frames.append(dict(self.frame))

    def getch(self):
        return next(self.keys)


class DashboardRenderingTests(unittest.TestCase):
    def render(self, screen, colors=False):
        models = [f'alio/model-{index}' for index in range(40)]
        state = ScreenState(selected=[39, 0])
        snapshot = {'models': models, 'sessions': [], 'status': {'ready': True}, 'errors': []}
        def thread(target, daemon):
            return Mock(start=target)
        with patch('alio.tui.catalog', return_value=snapshot), \
                patch('alio.tui.ScreenState', return_value=state), \
                patch('alio.tui.threading.Thread', side_effect=thread), \
                patch('alio.tui.curses.curs_set', side_effect=curses.error('Unsupported cursor')), \
                patch('alio.tui.curses.has_colors', return_value=colors), \
                patch('alio.tui.curses.start_color'), \
                patch('alio.tui.curses.use_default_colors', side_effect=curses.error('Unsupported colors')), \
                patch('alio.tui.curses.color_pair', side_effect=AssertionError('Colors were not initialized')):
            return dashboard(screen)

    def test_help_keeps_selected_row_visible_at_minimum_and_normal_sizes(self):
        for height, width in ((14, 48), (24, 80)):
            with self.subTest(height=height, width=width):
                screen = FakeScreen(height, width, [ord('?'), ord('q')])
                self.assertIsNone(self.render(screen))
                frame = screen.frames[-1]
                selected = [row for row, (text, attribute) in frame.items() if text.startswith('> ')]
                self.assertEqual(selected, [height - 5])
                self.assertIn('model-39', frame[height - 5][0])
                self.assertIn('q:quit', frame[height - 1][0])
                self.assertIn('?:help', frame[height - 1][0])
                self.assertIn('Enter:', frame[height - 4][0])

    def test_unsupported_color_controls_fall_back_to_monochrome(self):
        screen = FakeScreen(14, 48, [ord('q')])
        self.assertIsNone(self.render(screen, colors=True))
        self.assertIn('q:quit', screen.frames[-1][13][0])

    def test_small_terminal_does_not_launch_an_invisible_selection(self):
        screen = FakeScreen(10, 40, [10, ord('q')])
        self.assertIsNone(self.render(screen))
        self.assertIn('Resize terminal', screen.frames[-1][3][0])
        self.assertIn('q:quit', screen.frames[-1][9][0])
