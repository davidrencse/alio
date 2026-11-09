import json
import unittest
from pathlib import Path

from alio import adaptive
from alio.baseline import WORKSPACE
from alio.llama_cpp import ServerConfiguration


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        self.owner = object()
        self.objective = adaptive.Objective.create("balanced", None)
        self.validated = {"exact_replay": adaptive.ValidatedWorkload(4, 3, 100, 50),
                          "changed_suffix": adaptive.ValidatedWorkload(4, 3, 110, 75)}

    def test_gate_requires_owner_exact_tokens_and_supported_prompt_shape(self):
        policy = adaptive.PrefixPolicy(self.objective, self.validated, self.owner)
        tokens = [1, 2, 3, 4]
        self.assertTrue(policy.choose(self.owner, tokens, tokens.copy()).use_cache)
        self.assertTrue(policy.choose(self.owner, tokens, [1, 2, 3, 5]).use_cache)
        self.assertFalse(policy.choose(self.owner, tokens, [1, 2, 8, 5]).use_cache)
        self.assertFalse(policy.choose(self.owner, tokens, tokens + [5]).use_cache)
        self.assertFalse(policy.choose(object(), tokens, tokens).use_cache)

    def test_rollback_needs_window_and_latches_after_regression_or_correctness_failure(self):
        policy = adaptive.PrefixPolicy(self.objective, self.validated, self.owner)
        tokens = [1, 2, 3, 4]
        decision = policy.choose(self.owner, tokens, tokens)
        for delay in (120, 60):
            policy.observe(decision, {"request_ms": delay, "cached_prompt_tokens": 3}, correct=True)
            self.assertTrue(policy.choose(self.owner, tokens, tokens).use_cache)
        policy.observe(decision, {"request_ms": 1, "cached_prompt_tokens": 0}, correct=True)
        self.assertEqual(policy.choose(self.owner, tokens, tokens).reason, "measured_regression")
        policy.observe(decision, {"request_ms": 1, "cached_prompt_tokens": 3}, correct=True)
        self.assertFalse(policy.choose(self.owner, tokens, tokens).use_cache)
        other = adaptive.PrefixPolicy(self.objective, self.validated, self.owner)
        other.observe(decision, {}, correct=False)
        self.assertEqual(other.choose(self.owner, tokens, tokens).reason, "output_mismatch")

    def test_conservative_and_custom_profiles(self):
        tokens = [1, 2, 3, 4]
        for name in ("maximum-context", "minimum-memory", "maximum-quality"):
            policy = adaptive.PrefixPolicy(adaptive.Objective.create(name, None), self.validated, self.owner)
            self.assertEqual(policy.choose(self.owner, tokens, tokens).reason, "profile_prefers_fresh")
        with self.assertRaises(ValueError):
            adaptive.Objective.create("custom", float("nan"))
        with self.assertRaises(ValueError):
            adaptive.Objective.create("balanced", 0.2)
        self.assertEqual(adaptive.Objective.create("custom", 0.3).minimum_gain, 0.3)

    def test_measured_compatibility_requires_independent_matching_reports(self):
        paths = [WORKSPACE / "evidence" / name for name in ("m2-prefix.json", "m2-prefix-repeat.json")]
        report = json.loads(paths[0].read_text())
        config = ServerConfiguration(Path("/model"), "MTL0", 4096, 120,
                                     explicit_gpu_offload=True, cpu_threads=6, context_checkpoints=2)
        arguments = [self.objective, report["model"]["sha256"], report["runtime"]["version"],
                     report["hardware"], config, report["methodology"]]
        self.assertEqual(set(adaptive.load_validation(paths, *arguments)), {"exact_replay", "changed_suffix"})
        self.assertEqual(adaptive.load_validation(paths[:1] * 2, *arguments), {})
        self.assertEqual(adaptive.load_validation([paths[0], Path("/missing-evidence")], *arguments), {})
        arguments[1] = "different-digest"
        self.assertEqual(adaptive.load_validation(paths, *arguments), {})

    def test_native_balanced_run_and_fresh_recovery(self):
        path = WORKSPACE / "evidence" / "m3-adaptive.json"
        if not path.exists():
            state = json.loads((WORKSPACE / "project" / "state.json").read_text())
            self.assertNotEqual(state["verification"].get("V3-01", {}).get("status"), "passed")
            self.skipTest("Native adaptive report is pending")
        report = json.loads(path.read_text())
        comparison = report["adaptive_comparison"]
        self.assertEqual(report["status"], "passed")
        self.assertEqual(comparison["selected"], ["changed_suffix", "exact_replay"])
        for name, trial in comparison["workloads"].items():
            self.assertTrue(trial["greedy_token_sequence_match"])
            self.assertTrue(trial["valid_selection"])
            if name != "different_prefix":
                self.assertGreater(trial["prime_and_request_latency_reduction_fraction"], 0.15)
        controlled = report["profiles"]["adaptive_prefix"]
        for sample in controlled["workloads"]["different_prefix"]["samples"]:
            self.assertFalse(sample["cache_requested"])
            self.assertEqual(sample["cached_prompt_tokens"], 0)
        fresh = comparison["recovery"]
        self.assertTrue(fresh["first_backend_reaped"])
        self.assertTrue(fresh["greedy_token_sequence_match"])
        retry = fresh["fresh_retry"]
        self.assertEqual(retry["workloads"]["retry"]["cached_prompt_tokens"], 0)
        for profile in (*report["profiles"].values(), retry):
            observed = profile["monitoring"]
            self.assertEqual(observed["before"]["swapouts_pages"], observed["after"]["swapouts_pages"])
