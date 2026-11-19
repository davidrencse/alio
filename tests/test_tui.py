import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from alio.tui import ScreenState, display_text, local_models, model_config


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
