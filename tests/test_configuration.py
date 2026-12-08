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
