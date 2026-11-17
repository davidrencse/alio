import json
import unittest
from pathlib import Path

from alio.baseline import WORKSPACE
from alio.llama_cpp import NgramDraft, ServerConfiguration, parse_speculation_counters
from alio.speculation import assess, reproduced, request_counters


class SpeculationTests(unittest.TestCase):
    def test_native_counter_parsing_and_exact_deltas(self):
        baseline = {
            "generated_tokens": 0, "proposed_tokens": 0, "accepted_tokens": 0, "verification_steps": 0}
        payload = b"""# TYPE llamacpp:tokens_predicted_total counter
llamacpp:tokens_predicted_total 9.6e1
llamacpp:spec_decode_num_draft_tokens_total 124
llamacpp:spec_decode_num_accepted_tokens_total 45
llamacpp:spec_decode_num_drafts_total 17
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 9
"""
        counters = parse_speculation_counters(payload)
        self.assertEqual(request_counters(baseline, counters, 96, 8), counters)
        with self.assertRaisesRegex(ValueError, "disagree"):
            request_counters(baseline, counters, 96, 0)
        with self.assertRaisesRegex(ValueError, "disagree"):
            request_counters(baseline, {**counters, "accepted_tokens": 100}, 96, 8)
        with self.assertRaisesRegex(ValueError, "Missing"):
            parse_speculation_counters(payload.split(b"llamacpp:spec_decode_num_drafts_total")[0])
        with self.assertRaisesRegex(ValueError, "Malformed"):
            parse_speculation_counters(payload + b"llamacpp:tokens_predicted_total 96\n")

    def test_native_flags_bound_ngram_proposals_and_leave_default_disabled(self):
        def flags(**settings):
            return ServerConfiguration(Path("/model"), "MTL0", 4096, 120, **settings).flags(8877)

        default = flags()
        self.assertEqual(default[default.index("--spec-type") + 1], "none")
        self.assertNotIn("--metrics", default)
        candidate = flags(ngram=NgramDraft(4, 8), metrics=True)
        self.assertEqual(candidate[candidate.index("--spec-type") + 1], "ngram-simple")
        self.assertEqual(candidate[candidate.index("--spec-ngram-simple-size-m") + 1], "8")
        self.assertIn("--no-cache-prompt", candidate)
        with self.assertRaises(ValueError):
            NgramDraft(4, 17)

    def test_faster_candidate_with_different_output_is_rejected(self):
        def result(rate, latency, parity=True, accepted=10):
            return {"workloads": {"fixture": {
                "medians": {"decode_tokens_s": rate, "request_ms": latency},
                "acceptance_fraction": 0.5, "greedy_token_sequence_match": parity,
                "counter_totals": {"accepted_tokens": accepted}}}}

        report = assess({"speculation_disabled": result(25, 2000),
                         "correct": result(30, 1600),
                         "token_change": result(40, 1200, parity=False),
                         "no_draft": result(40, 1200, accepted=0),
                         "slower_request": result(40, 2100)}, 0.05)
        self.assertEqual(report["eligible_for_independent_repeat"], {"fixture": "correct"})
        self.assertEqual(report["default"], "speculation_disabled")

    def test_native_speculation_evidence(self):
        path = WORKSPACE / "evidence" / "m4-speculation.json"
        if not path.exists():
            state = json.loads((WORKSPACE / "project" / "state.json").read_text())
            self.assertNotEqual(state["verification"].get("V4-01", {}).get("status"), "passed")
            self.skipTest("Native speculation report is pending")
        report = json.loads(path.read_text())
        control = report["profiles"]["speculation_disabled"]["workloads"]
        comparison = report["speculation_comparison"]
        self.assertEqual(report["status"], "passed")
        self.assertEqual(set(control), {"repeated_code", "new_code"})
        for workload in control.values():
            self.assertEqual(workload["counter_totals"]["proposed_tokens"], 0)
            self.assertTrue(workload["greedy_token_sequence_match"])
        self.assertEqual(comparison["default"], "speculation_disabled")
        for name, profile in report["profiles"].items():
            if profile.get("status") == "backend_rejected":
                self.assertIn(name, comparison["backend_rejections"])
                continue
            counters = profile["monitoring"]
            self.assertEqual(counters["before"]["swapouts_pages"], counters["after"]["swapouts_pages"])
            for case, workload in profile["workloads"].items():
                self.assertEqual(len(workload["samples"]), report["methodology"]["repeats_per_workload"])
                total = workload["counter_totals"]
                self.assertLessEqual(total["accepted_tokens"], total["proposed_tokens"])
                for sample in workload["samples"]:
                    self.assertEqual(sample["cached_prompt_tokens"], 0)
                    self.assertEqual(sample["speculation"]["generated_tokens"], sample["decode_tokens"])
                    self.assertEqual(sample["prompt_tokens"], control[case]["samples"][0]["prompt_tokens"])

    def test_replicated_candidate_is_scoped_to_repeated_code(self):
        root = WORKSPACE / "evidence"
        replica = root / "m4-speculation-repeat.json"
        if not replica.exists():
            state = json.loads((WORKSPACE / "project" / "state.json").read_text())
            self.assertNotEqual(state["verification"].get("V4-02", {}).get("status"), "passed")
            self.skipTest("Independent speculation repeat is pending")
        initial = json.loads((root / "m4-speculation.json").read_text())
        repeated = json.loads(replica.read_text())
        self.assertEqual(reproduced(initial, repeated), {"repeated_code": "ngram_4_8"})
        self.assertEqual(reproduced(initial, initial), {})
        for profile in repeated["profiles"].values():
            memory = profile["monitoring"]
            self.assertEqual(memory["before"]["swapouts_pages"], memory["after"]["swapouts_pages"])
