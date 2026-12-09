import unittest

from alio.launcher import invocation


class LauncherTests(unittest.TestCase):
    def test_resume_and_new_have_native_session_semantics(self):
        self.assertEqual(invocation(['resume']), ['opencode', '--standalone', '--continue'])
        self.assertEqual(invocation(['resume', 'ses_one']), ['opencode', '--standalone', '--session', 'ses_one'])
        for name in ('new', 'reset', 'clear'):
            self.assertEqual(invocation([name]), ['opencode', '--standalone'])
        with self.assertRaises(ValueError):
            invocation(['resume', 'one', 'two'])
        for session in ('--help', 'not-a-session', 'ses_\ninvalid'):
            with self.assertRaises(ValueError):
                invocation(['resume', session])

    def test_native_arguments_are_preserved_with_private_server_default(self):
        arguments = ['run', '--model', 'ollama/local', 'some prompt']
        self.assertEqual(invocation(arguments), ['opencode', '--standalone', *arguments])

    def test_explicit_server_controls_are_preserved_without_duplicates(self):
        for arguments in (['run', '--standalone', 'prompt'],
                          ['--server', 'http://127.0.0.1:5000'],
                          ['--server=http://127.0.0.1:5000', 'models']):
            self.assertEqual(invocation(arguments), ['opencode', *arguments])
        self.assertEqual(invocation(['run', '--', '--standalone']),
                         ['opencode', '--standalone', 'run', '--', '--standalone'])
