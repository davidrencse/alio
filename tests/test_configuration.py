import json
import tempfile
import unittest
from pathlib import Path

from alio.configuration import align_provider, migrate
from alio.service import CONTEXT, GENERATION_LIMIT, MODEL_ID


class ProviderBudgetTests(unittest.TestCase):
    def test_output_budget_reserves_context_and_preserves_other_models(self):
        model = {'limit': {'context': 32768, 'output': 2048},
                 'body': {'max_tokens': 2048, 'chat_template_kwargs': {'enable_thinking': False}}}
        document = {'model': 'ollama/local', 'provider': {'ollama': {'models': {'local': {}}}},
                    'providers': {'alio': {'models': {MODEL_ID: model}}}}
        other = json.dumps(document['provider'])
        self.assertTrue(align_provider(document))
        self.assertEqual(model['limit']['input'] + model['limit']['output'], CONTEXT)
        self.assertEqual(model['limit']['output'], GENERATION_LIMIT)
        self.assertNotIn('max_tokens', model['body'])
        self.assertFalse(model['body']['chat_template_kwargs']['enable_thinking'])
        self.assertEqual(json.dumps(document['provider']), other)
        self.assertEqual(document['model'], 'ollama/local')

    def test_migration_is_private_idempotent_and_does_not_follow_symlinks(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.json'
            path.write_text(json.dumps({'providers': {'alio': {'models': {MODEL_ID: {}}}}}))
            self.assertTrue(migrate(path))
            self.assertFalse(migrate(path))
            self.assertEqual(path.stat().st_mode & 0o077, 0)
            link = path.parent / 'link.json'
            link.symlink_to(path)
            with self.assertRaises(ValueError):
                migrate(link)

    def test_unrelated_configuration_is_not_rewritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.json'
            content = '{"model": "ollama/local"}'
            path.write_text(content)
            self.assertFalse(migrate(path))
            self.assertEqual(path.read_text(), content)

    def test_small_window_defaults_leave_room_for_tools_and_respect_user_compaction(self):
        document = {'model': 'alio/' + MODEL_ID,
                    'providers': {'alio': {'models': {MODEL_ID: {}}}}}
        align_provider(document)
        self.assertEqual(document['compaction'], {'buffer': 8192, 'keep': {'tokens': 4096}})
        document['compaction'] = {'auto': False, 'buffer': '20%', 'keep': {'tokens': 5000}}
        align_provider(document)
        self.assertEqual(document['compaction'], {'auto': False, 'buffer': '20%', 'keep': {'tokens': 5000}})

    def test_invalid_nested_fields_leave_document_unchanged(self):
        for field in ('limit', 'compatibility', 'body'):
            document = {'providers': {'alio': {'models': {MODEL_ID: {field: None}}}}}
            before = json.dumps(document)
            with self.assertRaises(ValueError):
                align_provider(document)
            self.assertEqual(json.dumps(document), before)

    def test_batch_migration_validates_all_files_before_writing(self):
        from alio.configuration import migrate_installed
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            first = home / '.config/opencode/opencode.json'
            first.parent.mkdir(parents=True)
            original = json.dumps({'providers': {'alio': {'models': {MODEL_ID: {}}}}})
            first.write_text(original)
            second = home / '.local/state/alio/opencode-managed.json'
            second.parent.mkdir(parents=True)
            second.write_text('{invalid')
            with self.assertRaises(ValueError):
                migrate_installed(home)
            self.assertEqual(first.read_text(), original)

    def test_batch_write_failure_restores_previously_written_files(self):
        from unittest.mock import patch
        from alio.configuration import migrate_installed, replace_private
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            first = home / '.config/opencode/opencode.json'
            first.parent.mkdir(parents=True)
            original = json.dumps({'providers': {'alio': {'models': {MODEL_ID: {}}}}})
            first.write_text(original)
            second = home / '.local/state/alio/opencode-managed.json'
            second.parent.mkdir(parents=True)
            second.write_text(original)
            def write(path, content):
                if path == second:
                    raise OSError('injected write failure')
                replace_private(path, content)
            with patch('alio.configuration.replace_private', side_effect=write):
                with self.assertRaises(OSError):
                    migrate_installed(home)
            self.assertEqual(first.read_text(), original)
            self.assertEqual(second.read_text(), original)

    def test_failed_atomic_executable_write_preserves_previous_bytes(self):
        from unittest.mock import patch
        from alio.configuration import replace_private
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'launcher'
            path.write_bytes(b'original')
            with patch('alio.configuration.os.replace', side_effect=OSError('injected failure')):
                with self.assertRaises(OSError):
                    replace_private(path, b'new', mode=0o755)
            self.assertEqual(path.read_bytes(), b'original')
            self.assertEqual(list(path.parent.iterdir()), [path])
            replace_private(path, b'new', mode=0o755)
            self.assertEqual(path.stat().st_mode & 0o777, 0o755)
