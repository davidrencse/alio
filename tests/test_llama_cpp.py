import io
import json
import unittest
from email.message import Message
from pathlib import Path
from unittest.mock import patch

from alio.baseline import MIB, WORKSPACE, attention_bytes
from alio.llama_cpp import CapabilityError, LlamaCpp, LlamaSession, Sampling, ServerConfiguration


class Stream:
    status = 200

    def __init__(self, events):
        self.headers = Message()
        self.headers["Content-Type"] = "text/event-stream"
        self.body = io.BytesIO(b"".join(
            b"data: " + json.dumps(event).encode() + b"\n\n" for event in events))

    def readline(self, limit):
        return self.body.readline(limit)


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.session = LlamaSession(None, None, "test", None,
                                    ServerConfiguration(Path("/model"), "MTL0", 128, 1), 0)
        self.sampling = Sampling(0, 42, True)

    def test_capability_rejection_precedes_backend_request(self):
        with self.assertRaisesRegex(CapabilityError, "cache_restore"):
            LlamaCpp("llama-server").require("cache_restore")
        with self.assertRaises(CapabilityError):
            self.session.complete([1, 2], 2, self.sampling, cache_prompt=True)
        with self.assertRaisesRegex(ValueError, "exceeds context"):
            self.session.complete([1, 2], 128, self.sampling)

    def test_stream_requires_final_timings_and_rejects_cache_reuse(self):
        data = [{"tokens": [4]}, {"tokens": [5]}]
        timing = {"prompt_n": 2, "cache_n": 0, "predicted_n": 2,
                  "prompt_ms": 4.0, "predicted_ms": 8.0}
        with patch("alio.llama_cpp.request", return_value=Stream([
                *data, {"stop": True, "timings": timing}])):
            metrics, tokens = self.session.complete([1, 2], 2, self.sampling)
        self.assertEqual(tokens, [4, 5])
        self.assertEqual(metrics["prefill_tokens_s"], 500)
        self.assertEqual(metrics["decode_tokens_s"], 250)
        for events in (data, [*data, {"stop": True, "timings": {**timing, "cache_n": 1}}]):
            session = LlamaSession(None, None, "test", None, self.session.configuration, 0)
            with patch.object(session, "_connection") as connection:
                with patch("alio.llama_cpp.request", return_value=Stream(events)):
                    with self.assertRaisesRegex(ValueError, "Incomplete completion"):
                        session.complete([1, 2], 2, self.sampling)
                connection.close.assert_called_once()
                with self.assertRaisesRegex(ValueError, "clean llama.cpp session"):
                    session.complete([1, 2], 2, self.sampling)

    def test_cache_hits_are_limited_to_the_exact_previous_prompt_prefix(self):
        configuration = ServerConfiguration(Path("/model"), "MTL0", 128, 1, context_checkpoints=2)
        session = LlamaSession(None, None, "test", None, configuration, 0)
        flags = configuration.flags(8123)
        self.assertIn("--cache-prompt", flags)
        self.assertIn("--no-slots", flags)
        self.assertNotIn("--slot-save-path", flags)
        self.assertEqual(flags[flags.index("--cache-ram") + 1], "0")

        def stream(prefill, cached):
            return Stream([{"tokens": [4]}, {"tokens": [5]}, {"stop": True, "timings": {
                "prompt_n": prefill, "cache_n": cached, "predicted_n": 2,
                "prompt_ms": 4.0, "predicted_ms": 8.0}}])

        with patch.object(session, "_connection"):
            with patch("alio.llama_cpp.request", return_value=stream(3, 0)):
                session.complete([1, 2, 3], 2, self.sampling, cache_prompt=True)
            with patch("alio.llama_cpp.request", return_value=stream(1, 2)):
                metrics, _ = session.complete([1, 2, 4], 2, self.sampling, cache_prompt=True)
                self.assertEqual(metrics["prefill_tokens"], 1)
                self.assertEqual(metrics["cached_prompt_tokens"], 2)
            with patch("alio.llama_cpp.request", return_value=stream(2, 1)):
                with self.assertRaisesRegex(ValueError, "Incomplete completion"):
                    session.complete([9, 2, 4], 2, self.sampling, cache_prompt=True)

        fresh = LlamaSession(None, None, "test", None, configuration, 0)
        with patch.object(fresh, "_connection"):
            with patch("alio.llama_cpp.request", return_value=stream(1, 2)):
                with self.assertRaisesRegex(ValueError, "Incomplete completion"):
                    fresh.complete([1, 2, 4], 2, self.sampling, cache_prompt=True)

    def test_quantized_rows_include_block_scale_overhead(self):
        geometry = {"kv_heads": 4, "key_head_dim": 256, "value_head_dim": 256,
                    "full_attention_layers": 8}
        self.assertEqual(attention_bytes(geometry, 32768, "f16"), 1024 * MIB)
        self.assertEqual(attention_bytes(geometry, 32768, "q8_0"), 544 * MIB)
        self.assertEqual(attention_bytes(geometry, 32768, "q4_0"), 288 * MIB)
        with self.assertRaisesRegex(ValueError, "not divisible"):
            attention_bytes({**geometry, "value_head_dim": 255}, 32768, "q4_0")


