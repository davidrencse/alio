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
        with patch("alio.service.prompt_tokens", return_value=tokens), patch("alio.service.erase_slot") as erase:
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


