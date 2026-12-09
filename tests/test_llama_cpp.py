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


class AdapterEvidenceTests(unittest.TestCase):
    def report(self, name):
        path = WORKSPACE / "evidence" / name
        if not path.exists():
            state = json.loads((WORKSPACE / "project" / "state.json").read_text())
            for record in state["verification"].values():
                value = record.get("evidence", [])
                evidence = [value] if isinstance(value, str) else value
                if record["status"] == "passed":
                    self.assertNotIn(f"evidence/{name}", evidence)
            self.skipTest(f"Native evidence is pending for {name}")
        result = json.loads(path.read_text())
        self.assertEqual(result["status"], "passed")
        return result

    def test_extracted_adapter_matches_m0_configuration_and_counts(self):
        current = self.report("m1-adapter.json")
        baseline = self.report("baseline.json")
        self.assertEqual(current["runtime"]["adapter"], "llama_cpp")
        self.assertEqual(current["runtime"]["version"], baseline["runtime"]["version"])
        self.assertEqual(current["model"]["sha256"], baseline["model"]["sha256"])
        for name, profile in current["profiles"].items():
            original = baseline["profiles"][name]
            self.assertEqual(profile["backend"], original["backend"])
            self.assertTrue(profile["tokenizer_round_trip"])
            for key, workload in profile["workloads"].items():
                self.assertTrue(workload["greedy_token_sequence_match"])
                for sample, previous in zip(workload["samples"],
                                            original["workloads"][key]["samples"], strict=True):
                    for metric in ("prompt_tokens", "decode_tokens", "cached_prompt_tokens"):
                        self.assertEqual(sample[metric], previous[metric])

    def test_near_capacity_and_mapped_allocations(self):
        for context in (1024, 4096):
            with self.subTest(context=context):
                report = self.report(f"m1-context-{context}.json")
                generation = report["methodology"]["generation_tokens"]
                for profile in report["profiles"].values():
                    self.assertEqual(profile["backend"]["context_per_slot"], context)
                    self.assertEqual(profile["monitoring"]["before"]["swapouts_pages"],
                                     profile["monitoring"]["after"]["swapouts_pages"])
                    measured = profile["memory_validation"]
                    for kind in ("kv", "rs"):
                        self.assertAlmostEqual(measured[kind]["reported_mib"],
                                               measured[kind]["expected_mib"], places=2)
                    self.assertLess(abs(measured["weights"]["reported_minus_stored_mib"]), 0.05)
                    workload = profile["workloads"]["near_capacity"]
                    self.assertTrue(workload["greedy_token_sequence_match"])
                    self.assertEqual(len(workload["samples"]), report["methodology"]["repeats_per_workload"])
                    for sample in workload["samples"]:
                        self.assertEqual(sample["prompt_tokens"] + sample["decode_tokens"], context - 1)
                        self.assertEqual(sample["decode_tokens"], generation)
                        self.assertEqual(sample["cached_prompt_tokens"], 0)

    def test_prefix_evidence_exercises_native_restoration_and_no_match(self):
        report = self.report("m2-prefix.json")
        candidate = report["profiles"]["isolated_prefix"]
        self.assertTrue(report["prefix_comparison"]["passed"])
        self.assertGreater(candidate["checkpoints"]["restored"], 0)
        self.assertLessEqual(candidate["checkpoints"]["max_retained"],
                             report["methodology"]["context_checkpoints"])
        for profile in report["profiles"].values():
            memory = profile["monitoring"]
            self.assertEqual(memory["before"]["swapouts_pages"], memory["after"]["swapouts_pages"])
        for name, workload in candidate["workloads"].items():
            self.assertTrue(workload["greedy_token_sequence_match"])
            for sample in workload["samples"]:
                self.assertEqual(sample["prefill_tokens"] + sample["cached_prompt_tokens"],
                                 sample["prompt_tokens"])
                self.assertEqual(sample["cached_prompt_tokens"] > 0, name != "different_prefix")

    def test_independent_prefix_run_reproduces_the_hit_counts_and_prefill_gain(self):
        original = self.report("m2-prefix.json")
        repeat = self.report("m2-prefix-repeat.json")
        self.assertEqual(original["model"]["sha256"], repeat["model"]["sha256"])
        self.assertEqual(original["runtime"]["version"], repeat["runtime"]["version"])
        self.assertEqual(original["methodology"], repeat["methodology"])
        self.assertNotEqual(original["completed_at_utc"], repeat["completed_at_utc"])
        current = repeat["profiles"]["isolated_prefix"]["workloads"]
        self.assertTrue(repeat["prefix_comparison"]["passed"])
        for name, previous in original["profiles"]["isolated_prefix"]["workloads"].items():
            self.assertTrue(current[name]["greedy_token_sequence_match"])
            self.assertEqual(
                [row["cached_prompt_tokens"] for row in previous["samples"]],
                [row["cached_prompt_tokens"] for row in current[name]["samples"]],
            )

    def test_precision_evidence_reserves_f16_and_keeps_lossy_candidates_experimental(self):
        report = self.report("m2-precision.json")
        for name, expected in {"f16": 1024, "q8_0": 544, "q4_0": 288}.items():
            profile = report["profiles"][name]
            self.assertEqual(profile["backend"]["context_per_slot"], 32768)
            validation = profile["memory_validation"]
            self.assertAlmostEqual(validation["kv"]["reported_mib"], expected)
            self.assertAlmostEqual(validation["rs"]["reported_mib"], 50.25)
            memory = profile["monitoring"]
            self.assertEqual(memory["before"]["swapouts_pages"], memory["after"]["swapouts_pages"])
            self.assertGreaterEqual(profile["admission"]["estimated_total_bytes"],
                                    report["estimates"]["estimated_f16_attention_bytes"])
            for workload in profile["workloads"].values():
                for sample in workload["samples"]:
                    self.assertEqual(sample["cached_prompt_tokens"], 0)
        for result in report["precision_comparison"].values():
            self.assertEqual(result["promotion_status"], "held_for_quality_validation")
            self.assertGreater(result["combined_cache_reduction_fraction"], 0)


class TokenizerTransportTests(unittest.TestCase):
    def test_tokenizer_operations_do_not_reuse_an_expired_idle_connection(self):
        import contextlib
        import http.client
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from unittest.mock import Mock
        observed = []
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *arguments):
                return
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                observed.append(self.path)
                reply = {'tokens': [1, 2]} if self.path == '/tokenize' else {'content': 'fixture'}
                data = json.dumps(reply).encode()
                self.send_response(200)
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        expired = Mock()
        expired.host, expired.port = '127.0.0.1', server.server_port
        expired.request.side_effect = http.client.RemoteDisconnected('expired keepalive')
        session = LlamaSession(None, expired, 'test', None,
                              ServerConfiguration(Path('/model'), 'MTL0', 32768, 2), 0)
        try:
            self.assertEqual(session.tokenize('fixture', add_special=False), [1, 2])
            self.assertEqual(session.detokenize([1, 2]), 'fixture')
            self.assertEqual(session.tokenize('fixture', add_special=False), [1, 2])
            expired.request.assert_not_called()
            self.assertEqual(observed, ['/tokenize', '/detokenize', '/tokenize'])
        finally:
            server.shutdown()
            server.server_close()
            worker.join(5)
