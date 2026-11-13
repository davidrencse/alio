import json
import unittest

from alio.baseline import MIB, WORKSPACE, assess_microbatch


class MicrobatchTests(unittest.TestCase):
    def test_gate_requires_gain_and_preserved_output(self):
        def profile(ttft, request, parity=True):
            return {"workloads": {"fixture": {
                "greedy_token_sequence_match": parity,
                "summary": {"ttft_ms": {"p50": ttft}, "request_ms": {"p50": request}},
            }}}

        scores = assess_microbatch({
            "microbatch_512": profile(500, 1000),
            "microbatch_256": profile(400, 900),
            "microbatch_1024": profile(350, 800, False),
        }, {"baseline_microbatch_tokens": 512, "minimum_prefill_gain": 0.05})
        self.assertEqual(scores["eligible_for_independent_repeat"], {"fixture": "microbatch_256"})

    def test_native_microbatch_evidence(self):
        path = WORKSPACE / "evidence" / "m4-microbatch.json"
        if not path.exists():
            state = json.loads((WORKSPACE / "project" / "state.json").read_text())
            self.assertNotEqual(state["verification"].get("V4-03", {}).get("status"), "passed")
            self.skipTest("Native microbatch report is pending")
        report = json.loads(path.read_text())
        self.assertEqual(report["status"], "passed")
        self.assertEqual(set(report["profiles"]), {"microbatch_256", "microbatch_512", "microbatch_1024"})
        method = report["methodology"]
        for name, profile in report["profiles"].items():
            setup = profile["backend"]
            self.assertEqual(setup["context_per_slot"], 32768)
            self.assertEqual(setup["settings_from_startup_log"]["n_ubatch"], int(name.rsplit("_", 1)[1]))
            self.assertEqual(setup["settings_from_startup_log"]["flash_attn"], "enabled")
            self.assertLessEqual(profile["compute_and_output_mib"] * MIB,
                                 report["estimates"]["runtime_overhead_allowance_bytes"])
            observed = profile["monitoring"]
            self.assertEqual(observed["before"]["swapouts_pages"], observed["after"]["swapouts_pages"])
            for workload in profile["workloads"].values():
                self.assertEqual(len(workload["samples"]), method["repeats_per_workload"])
                for sample in workload["samples"]:
                    self.assertEqual(sample["cached_prompt_tokens"], 0)
                    self.assertEqual(sample["decode_tokens"], method["generation_tokens"])
