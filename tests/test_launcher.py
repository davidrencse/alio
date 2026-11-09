import unittest

from alio.launcher import invocation


class LauncherTests(unittest.TestCase):
    def test_resume_and_new_have_native_session_semantics(self):
        self.assertEqual(invocation(['resume']), ['opencode', '--continue'])
        self.assertEqual(invocation(['resume', 'ses_one']), ['opencode', '--session', 'ses_one'])
        for name in ('new', 'reset', 'clear'):
            self.assertEqual(invocation([name]), ['opencode'])
        with self.assertRaises(ValueError):
            invocation(['resume', 'one', 'two'])

    def test_other_native_arguments_are_preserved(self):
        arguments = ['run', '--model', 'ollama/local', 'some prompt']
        self.assertEqual(invocation(arguments), ['opencode', *arguments])
