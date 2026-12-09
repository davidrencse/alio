import json
import plistlib
import tempfile
import unittest
from pathlib import Path

from scripts.install import preflight


class InstallerPreflightTests(unittest.TestCase):
    def fixture(self, directory):
        root = Path(directory) / 'source'
        for name in ('alio', 'project', 'evidence'):
            (root / name).mkdir(parents=True)
        (root / 'alio/module.py').write_text('value = 1\n')
        (root / 'project/verification.json').write_text('{}')
        (root / 'evidence/m4-microbatch.json').write_text('{}')
        return root

    def test_invalid_agent_and_source_fail_without_modifying_installed_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.fixture(directory)
            target = Path(directory) / 'installed'
            target.mkdir()
            (target / 'working').write_text('preserve')
            plist = Path(directory) / 'agent.plist'
            plist.write_bytes(plistlib.dumps({'ProgramArguments': 'invalid'}))
            with self.assertRaises(ValueError):
                preflight(root, target, plist)
            (root / 'alio/module.py').write_text('def invalid(\n')
            with self.assertRaises(SyntaxError):
                preflight(root, target, plist)
            self.assertEqual((target / 'working').read_text(), 'preserve')
            self.assertEqual(plistlib.loads(plist.read_bytes())['ProgramArguments'], 'invalid')

    def test_agent_update_is_prepared_without_overwriting_user_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.fixture(directory)
            target = Path(directory) / 'installed'
            plist = Path(directory) / 'agent.plist'
            original = plistlib.dumps({'ProgramArguments': ['/old/python', '-m', 'alio', 'serve'], 'Label': 'local.alio.opencode'})
            plist.write_bytes(original)
            result = plistlib.loads(preflight(root, target, plist))
            self.assertEqual(result['ProgramArguments'][1:], ['-m', 'alio', 'serve'])
            self.assertEqual(result['WorkingDirectory'], str(target / 'runtime'))
            self.assertEqual(plist.read_bytes(), original)

    def test_arbitrary_launchagent_code_is_not_preserved_as_alio(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.fixture(directory)
            plist = Path(directory) / 'agent.plist'
            plist.write_bytes(plistlib.dumps({'ProgramArguments': ['/python', '-c', 'raise RuntimeError()'],
                                             'Label': 'local.alio.opencode'}))
            with self.assertRaisesRegex(ValueError, 'installed ALIO service'):
                preflight(root, Path(directory) / 'installed', plist)
