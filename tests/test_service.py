import contextlib
import http.client
import json
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from email.message import Message
from unittest.mock import Mock, patch

from alio.service import MODEL_ID, LocalServer, ServiceState, chat_request, owner_from, request_handler


class LocalServiceTests(unittest.TestCase):
    def test_chat_limits_and_native_overrides(self):
        body = {"model": MODEL_ID, "messages": [{"role": "user", "content": "hi"}]}
        self.assertEqual(chat_request(body.copy())["max_tokens"], 8192)
        for change in ({"cache_prompt": True}, {"max_tokens": 8193}, {"n": 2},
                       {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]}):
            with self.assertRaises(ValueError):
                chat_request({**body, **change})

    def test_scope_uses_an_explicit_unambiguous_owner(self):
        headers = Message()
        self.assertIsNone(owner_from(headers))
        headers["x-opencode-session-id"] = "ses_one"
        self.assertEqual(owner_from(headers), "ses_one")
        headers["x-session-id"] = "ses_other"
        self.assertIsNone(owner_from(headers))

    def test_cache_is_erased_on_owner_change_and_bounded_by_exact_tokens(self):
        native = Mock()
        state = ServiceState(native, "local-test", {"enabled": True, "cases": [{"prompt_tokens": 7000}]}, {}, {})
        tokens = list(range(2500))
        with patch("alio.service.prompt_tokens", return_value=tokens), patch("alio.service.erase_slot") as erase, \
                patch("alio.service.restore_prompt", side_effect=lambda native, previous: previous):
            body = {}
            actual, prefix = state.prepare(body, "ses_one")
            self.assertEqual(prefix, 0)
            state.finish("ses_one", actual, prefix, {"cache_n": 0})
            actual, prefix = state.prepare(body, "ses_one")
            self.assertEqual(prefix, len(tokens))
            state.finish("ses_one", actual, prefix, {"cache_n": len(tokens) - 4})
            erase.assert_not_called()
            actual, prefix = state.prepare(body, "ses_other")
            self.assertEqual(prefix, 0)
            erase.assert_called_once_with(native)
            self.assertFalse(body["cache_prompt"])
            state.finish("ses_other", actual, prefix, {"cache_n": 0})
            actual, prefix = state.prepare(body, "ses_other")
            state.finish("ses_other", actual, prefix, {"cache_n": len(tokens) + 1})
            self.assertFalse(state.calibration["enabled"])


class RequestAdmissionTests(unittest.TestCase):
    def test_overlapping_requests_wait_and_overflow_is_rejected(self):
        native = Mock()
        native.process.poll.return_value = None
        state = ServiceState(native, "local-test", {"enabled": False}, {}, {})
        entered = threading.Event()
        waiting = threading.Event()
        release = threading.Event()
        original_lock = state.busy
        state.busy = Mock(wraps=original_lock)
        def acquire(*args, **kwargs):
            if entered.is_set():
                waiting.set()
            return original_lock.acquire(*args, **kwargs)
        state.busy.acquire.side_effect = acquire
        calls = []
        def prepare(body, owner, *, force_restore=False):
            calls.append(owner)
            if len(calls) == 1:
                entered.set()
                if not release.wait(5):
                    raise ValueError("Test request was not released")
            return [], 0
        state.prepare = prepare
        response = Mock()
        response.status = 200
        response.headers.get_content_type.return_value = "application/json"
        response.read.return_value = b'{"timings":{"cache_n":0}}'
        native.native_request.return_value = response
        server = LocalServer(0, request_handler(state))
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        def request():
            with contextlib.closing(http.client.HTTPConnection(
                    "127.0.0.1", server.server_port, timeout=5)) as connection:
                connection.request("POST", "/v1/chat/completions", json.dumps({
                    "model": MODEL_ID, "messages": [{"role": "user", "content": "hi"}]}),
                    {"Authorization": "Bearer local-test", "Content-Type": "application/json"})
                reply = connection.getresponse()
                reply.read()
                return reply.status
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                first = pool.submit(request)
                self.assertTrue(entered.wait(2))
                second = pool.submit(request)
                self.assertTrue(waiting.wait(2))
                release.set()
                self.assertEqual(first.result(timeout=5), 200)
                self.assertEqual(second.result(timeout=5), 200)
            for _ in range(3):
                self.assertTrue(state.admitted_requests.acquire(blocking=False))
            try:
                self.assertEqual(request(), 429)
            finally:
                for _ in range(3):
                    state.admitted_requests.release()
            self.assertEqual(state.completed, 2)
        finally:
            release.set()
            server.shutdown()
            server.server_close()
            worker.join(5)


class StreamDeadlineTests(unittest.TestCase):
    def test_ping_stream_cannot_keep_generation_alive_beyond_deadline(self):
        import io
        from alio.service import REQUEST_SECONDS
        state = ServiceState(Mock(), 'local-test', {'enabled': False}, {}, {})
        state.active_request = {'started_at': 0.0}
        handler_type = request_handler(state)
        handler = handler_type.__new__(handler_type)
        handler.wfile = io.BytesIO()
        with patch('alio.service.time.monotonic', return_value=REQUEST_SECONDS + 1):
            with self.assertRaisesRegex(ValueError, 'deadline'):
                handler.relay(io.BytesIO(b': ping\n\n'))

    def test_partial_stream_is_not_treated_as_successful(self):
        import io
        state = ServiceState(Mock(), 'local-test', {'enabled': False}, {}, {})
        state.active_request = {'started_at': 0.0}
        handler_type = request_handler(state)
        handler = handler_type.__new__(handler_type)
        handler.wfile = io.BytesIO()
        with patch('alio.service.time.monotonic', return_value=1):
            with self.assertRaisesRegex(ValueError, 'before completion'):
                handler.relay(io.BytesIO(b'data: {"choices":[]}\n\n'))


class CalibrationFallbackTests(unittest.TestCase):
    def test_larger_failure_retains_only_previous_validated_cases(self):
        from alio.service import warmup_calibration
        passed = {'prompt_tokens': 2600, 'passed': True}
        with patch('alio.service.calibration_case', side_effect=[passed, OSError('idle disconnect')]), \
                patch('alio.service.erase_slot') as erase:
            result = warmup_calibration(Mock())
        self.assertTrue(result['enabled'])
        self.assertEqual(result['cases'], [passed])
        self.assertEqual(result['rejected_cases'][0]['target_tokens'], 7000)
        erase.assert_called_once()

    def test_failed_correctness_case_is_never_used_to_expand_reuse(self):
        from alio.service import warmup_calibration
        with patch('alio.service.calibration_case', return_value={'prompt_tokens': 2600, 'passed': False}):
            result = warmup_calibration(Mock())
        self.assertFalse(result['enabled'])
        self.assertEqual(result['cases'], [])


class GeneratedPrefixEvidenceTests(unittest.TestCase):
    def test_native_restore_establishes_exact_prefix_without_relaxing_counter_guard(self):
        state = ServiceState(Mock(), 'local-test', {'enabled': True, 'cases': [{'prompt_tokens': 14000}]}, {}, {})
        previous = list(range(2500))
        state.finish('session', previous, 0, {'cache_n': 0})
        current = previous + [9000, 9001, 8000]
        with patch('alio.service.prompt_tokens', return_value=current), \
                patch('alio.service.restore_prompt', return_value=previous + [9000]):
            tokens, reusable = state.prepare({}, 'session')
        self.assertEqual(reusable, len(previous) + 1)
        state.finish('session', tokens, reusable, {'cache_n': reusable})
        self.assertTrue(state.calibration['enabled'])
        self.assertEqual(state.cached_tokens, reusable)
        state.finish('session', tokens, reusable, {'cache_n': reusable + 1})
        self.assertFalse(state.calibration['enabled'])

    def test_native_restore_requires_consistent_prompt_accounting_and_one_known_token(self):
        from alio.service import restore_prompt
        native = Mock()
        reply = {'tokens': [4], 'truncated': False,
                 'timings': {'cache_n': 1, 'prompt_n': 2, 'predicted_n': 1}}
        native.native_json.return_value = reply
        self.assertEqual(restore_prompt(native, [1, 2, 3]), [1, 2, 3, 4])
        for change in ({'truncated': True}, {'tokens': [4, 5]},
                       {'timings': {'cache_n': 4, 'prompt_n': 0, 'predicted_n': 1}}):
            native.native_json.return_value = {**reply, **change}
            with self.assertRaises(ValueError):
                restore_prompt(native, [1, 2, 3])

    def test_private_token_evidence_never_reaches_public_stream(self):
        import io
        state = ServiceState(Mock(), 'local-test', {'enabled': False}, {}, {})
        state.active_request = {'started_at': 0}
        handler_type = request_handler(state)
        handler = handler_type.__new__(handler_type)
        handler.wfile = io.BytesIO()
        event = {'choices': [{'delta': {'content': 'READY'}, 'finish_reason': 'stop'}],
                 '__verbose': {'tokens': [4, 5], 'prompt': 'private'},
                 'timings': {'cache_n': 0, 'predicted_n': 2}}
        stream = io.BytesIO(b'data: ' + json.dumps(event).encode() + b'\n\ndata: [DONE]\n\n')
        with patch('alio.service.time.monotonic', return_value=1):
            timings = handler.relay(stream)
        public = handler.wfile.getvalue()
        self.assertNotIn(b'__verbose', public)
        self.assertNotIn(b'private', public)
        self.assertIn(b'READY', public)
        self.assertIn(b'[DONE]', public)
        self.assertNotIn('_generated_tokens', timings)

    def test_restore_failure_bypasses_reuse_and_erases_unproven_state(self):
        state = ServiceState(Mock(), 'local-test', {'enabled': True, 'cases': [{'prompt_tokens': 14000}]}, {}, {})
        state.owner, state.tokens, state.dirty = 'session', list(range(2500)), True
        with patch('alio.service.prompt_tokens', return_value=state.tokens), \
                patch('alio.service.restore_prompt', side_effect=ValueError('invalid probe')), \
                patch('alio.service.erase_slot') as erase:
            body = {}
            _, reusable = state.prepare(body, 'session', force_restore=True)
        self.assertEqual(reusable, 0)
        self.assertFalse(body['cache_prompt'])
        self.assertFalse(state.calibration['enabled'])
        erase.assert_called_once()


class ExactReplayTests(unittest.TestCase):
    def fixture(self):
        state = ServiceState(Mock(), 'local-test', {'enabled': True, 'cases': [{'prompt_tokens': 7000}]}, {}, {})
        state.owner, state.tokens, state.dirty = 'session-one', list(range(2500)), True
        return state

    def test_exact_replay_skips_probe_but_owner_changes_and_invalid_counts_do_not_bypass_guards(self):
        state = self.fixture()
        tokens = state.tokens.copy()
        with patch('alio.service.prompt_tokens', return_value=tokens), \
                patch('alio.service.restore_prompt') as restore, patch('alio.service.erase_slot') as erase:
            actual, prefix = state.prepare({}, 'session-one')
            self.assertEqual(prefix, len(tokens))
            restore.assert_not_called()
            self.assertEqual(state.exact_replay_attempts, 1)
            state.finish('session-one', actual, prefix, {'cache_n': len(tokens)})
            actual, prefix = state.prepare({}, 'session-two')
            self.assertEqual(prefix, 0)
            erase.assert_called_once()
            self.assertEqual(state.exact_replay_attempts, 1)
            state.finish('session-two', actual, 0, {'cache_n': 0})
            actual, prefix = state.prepare({}, 'session-two')
            state.finish('session-two', actual, prefix, {'cache_n': prefix + 1})
            self.assertFalse(state.calibration['enabled'])

    def test_full_validation_forces_existing_path_and_changed_prompts_always_restore(self):
        for changed in (False, True):
            state = self.fixture()
            tokens = state.tokens + ([8000] if changed else [])
            previous = state.tokens.copy()
            with patch('alio.service.prompt_tokens', return_value=tokens), \
                    patch('alio.service.restore_prompt', return_value=previous) as restore:
                _, prefix = state.prepare({}, 'session-one', force_restore=not changed)
            self.assertEqual(prefix, len(previous))
            restore.assert_called_once_with(state.native, previous)
            self.assertEqual(state.prefix_restore_attempts, 1)
            self.assertEqual(state.exact_replay_attempts, 0)

    def test_same_length_but_different_tokens_still_require_normalization(self):
        state = self.fixture()
        previous = state.tokens.copy()
        tokens = previous[:-1] + [9000]
        with patch('alio.service.prompt_tokens', return_value=tokens), \
                patch('alio.service.restore_prompt', return_value=previous) as restore:
            _, prefix = state.prepare({}, 'session-one')
        self.assertEqual(prefix, len(previous) - 1)
        restore.assert_called_once_with(state.native, previous)
        self.assertEqual(state.exact_replay_attempts, 0)


class TokenizationReplayTests(unittest.TestCase):
    def test_successful_identical_request_skips_tokenizer_but_full_validation_does_not(self):
        state = ServiceState(Mock(), 'key', {'enabled': True, 'cases': [{'prompt_tokens': 7000}]}, {}, {})
        tokens = list(range(2500))
        with patch('alio.service.prompt_tokens', return_value=tokens) as tokenize, \
                patch('alio.service.restore_prompt', return_value=tokens), patch('alio.service.erase_slot'):
            actual, prefix = state.prepare({'messages': ['same']}, 'owner')
            state.finish('owner', actual, prefix, {'cache_n': 0})
            actual, prefix = state.prepare({'messages': ['same']}, 'owner')
            self.assertEqual(tokenize.call_count, 1)
            self.assertEqual(actual, tokens)
            self.assertIsNot(actual, tokens)
            state.finish('owner', actual, prefix, {'cache_n': prefix})
            state.prepare({'messages': ['same']}, 'owner', force_restore=True)
            self.assertEqual(tokenize.call_count, 2)
            self.assertEqual(state.tokenization_replays, 1)

    def test_changed_fields_owner_failure_and_disabled_calibration_do_not_reuse_tokens(self):
        for change in ('messages', 'tools', 'chat_template_kwargs', 'temperature', 'owner', 'failure', 'disabled'):
            state = ServiceState(Mock(), 'key', {'enabled': True, 'cases': [{'prompt_tokens': 7000}]}, {}, {})
            tokens = list(range(2500))
            body = {'messages': ['same']}
            with patch('alio.service.prompt_tokens', return_value=tokens) as tokenize, \
                    patch('alio.service.restore_prompt', return_value=tokens), patch('alio.service.erase_slot'):
                actual, prefix = state.prepare(dict(body), 'owner')
                if change != 'failure':
                    state.finish('owner', actual, prefix, {'cache_n': 0})
                if change == 'disabled':
                    state.calibration['enabled'] = False
                elif change not in ('owner', 'failure'):
                    body[change] = 'different'
                state.prepare(body, 'another' if change == 'owner' else 'owner')
                self.assertEqual(state.tokenization_replays, 0, change)
                self.assertEqual(tokenize.call_count, 1 if change == 'disabled' else 2, change)

    def test_invalid_native_counter_does_not_promote_request_digest(self):
        state = ServiceState(Mock(), 'key', {'enabled': True, 'cases': [{'prompt_tokens': 7000}]}, {}, {})
        tokens = list(range(2500))
        with patch('alio.service.prompt_tokens', return_value=tokens), patch('alio.service.erase_slot'):
            actual, prefix = state.prepare({'messages': ['same']}, 'owner')
            state.finish('owner', actual, prefix, {'cache_n': 1})
            self.assertIsNone(state.request_digest)
            state.prepare({'messages': ['same']}, 'owner')
        self.assertEqual(state.tokenization_replays, 0)
