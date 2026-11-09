import io
import json
import tempfile
import unittest
from email.message import Message
from pathlib import Path
from unittest.mock import Mock, patch

from alio.client import TerminalClient


class TerminalClientTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        key = Path(self.directory.name) / 'key'
        key.write_text('x' * 43)
        key.chmod(0o600)
        self.client = TerminalClient(key)

    def connection(self, lines):
        response = Mock()
        response.status = 200
        response.headers = Message()
        response.headers['Content-Type'] = 'text/event-stream'
        response.readline = io.BytesIO(lines).readline
        connection = Mock()
        connection.getresponse.return_value = response
        return connection

    def test_streams_answer_and_preserves_session_without_logging_prompts(self):
        event = {'choices': [{'delta': {'content': 'four', 'reasoning_content': 'calculation'},
                             'finish_reason': 'stop'}], 'timings': {'cache_n': 0}}
        connection = self.connection(b': ping\n\n' + b'data: ' + json.dumps(event).encode() +
                                     b'\n\ndata: [DONE]\n\n')
        chunks = []
        with patch('alio.client.http.client.HTTPConnection', return_value=connection):
            result = self.client.complete([{'role': 'user', 'content': '2+2'}], on_text=chunks.append)
        self.assertEqual(result.text, 'four')
        self.assertEqual(chunks, ['four'])
        self.assertEqual(result.reasoning, 'calculation')
        body = json.loads(connection.request.call_args.args[2])
        self.assertEqual(body['max_tokens'], 512)
        self.assertEqual(connection.request.call_args.args[3]['x-session-id'], self.client.session)
        connection.close.assert_called_once()

    def test_rejects_empty_answer_and_truncated_stream(self):
        for stream in (b'data: [DONE]\n\n', b'data: {"choices":[]}\n\n'):
            connection = self.connection(stream)
            with patch('alio.client.http.client.HTTPConnection', return_value=connection):
                with self.assertRaises(ValueError):
                    self.client.complete([{'role': 'user', 'content': 'hi'}])
            connection.close.assert_called_once()

    def test_interrupt_closes_connection(self):
        connection = self.connection(b'')
        connection.getresponse.return_value.readline = Mock(side_effect=KeyboardInterrupt)
        with patch('alio.client.http.client.HTTPConnection', return_value=connection):
            with self.assertRaises(KeyboardInterrupt):
                self.client.complete([{'role': 'user', 'content': 'hi'}])
        connection.close.assert_called_once()

    def test_limits_and_retries_are_explicit(self):
        for limit in (0, 8193, True):
            with self.assertRaises(ValueError):
                self.client.complete([], max_tokens=limit)
        connection = self.connection(b'')
        connection.getresponse.return_value.status = 429
        with patch('alio.client.http.client.HTTPConnection', return_value=connection):
            with self.assertRaisesRegex(ValueError, 'HTTP 429'):
                self.client.complete([{'role': 'user', 'content': 'hi'}])
        self.assertEqual(connection.request.call_count, 1)


if __name__ == '__main__':
    unittest.main()
