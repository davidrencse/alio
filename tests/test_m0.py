import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

from alio import baseline, discovery, gguf

ROOT = baseline.WORKSPACE


def fixture_gguf() -> bytes:
    def string(value):
        data = value.encode()
        return struct.pack("<Q", len(data)) + data

    records = string("general.architecture") + struct.pack("<I", 8) + string("qwen35")
    records += string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2)
    records += string("alpha") + string("β")
    records += string("sample.weight") + struct.pack("<IQIQ", 1, 32, 0, 0)
    header = b"GGUF" + struct.pack("<IQQ", 3, 1, 2) + records
    return header + bytes(-len(header) % 32 + 128)


class ModelTests(unittest.TestCase):
    def test_header_inspection_and_fingerprint(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model"
            model.write_bytes(fixture_gguf())
            info, identity = gguf.identify(model, None)
            self.assertEqual(info["metadata"], {"general.architecture": "qwen35"})
            self.assertEqual(info["stored_tensor_elements"], 32)
            self.assertEqual(len(info["sha256"]), 64)
            self.assertEqual(gguf.signature(model), identity)
            with self.assertRaisesRegex(ValueError, "manifest SHA-256"):
                gguf.identify(model, "0" * 64)

    def test_truncated_descriptor_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.gguf"
            model.write_bytes(fixture_gguf()[:96])
            with self.assertRaisesRegex(ValueError, "truncated"):
                gguf.inspect(model)

    def test_manifest_rejects_paths_in_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifests" / "registry" / "library" / "qwen" / "test"
            manifest.parent.mkdir(parents=True)
            manifest.write_text(json.dumps({"layers": [{"digest": "sha256:../../outside"}]}))
            with self.assertRaisesRegex(ValueError, "digest"):
                discovery.ollama_models(root)

    def test_hybrid_budget(self):
        model = {"file_bytes": 5627045248, "metadata": {
            "general.architecture": "qwen35", "qwen35.context_length": 262144,
            "qwen35.block_count": 32, "qwen35.full_attention_interval": 4,
            "qwen35.attention.head_count": 16, "qwen35.attention.head_count_kv": 4,
            "qwen35.attention.key_length": 256, "qwen35.attention.value_length": 256,
            "qwen35.ssm.conv_kernel": 4, "qwen35.ssm.inner_size": 4096,
            "qwen35.ssm.state_size": 128, "qwen35.ssm.group_count": 16}}
        budget = baseline.model_budget(model, 32768)
        self.assertEqual(budget["full_attention_layers"], 8)
        self.assertEqual(budget["recurrent_layers"], 24)
        self.assertEqual(budget["estimated_f16_attention_bytes"], 1024 * 2**20)
        self.assertEqual(budget["estimated_f32_recurrent_bytes"], 52690944)
        model["metadata"]["qwen35.nextn_predict_layers"] = 1
        with self.assertRaisesRegex(ValueError, "no MTP"):
            baseline.model_budget(model, 32768)


class GuardTests(unittest.TestCase):
    def test_swapping_and_pressure_rejected(self):
        normal = {"darwin_pressure_level": 1, "swapouts_pages": 0}
        baseline.safe_pressure(normal, normal)
        with self.assertRaisesRegex(ValueError, "observed swapouts"):
            baseline.safe_pressure({**normal, "swapouts_pages": 2}, normal)
        with self.assertRaisesRegex(ValueError, "normal Darwin pressure"):
            baseline.safe_pressure({**normal, "darwin_pressure_level": 2}, normal)

    def test_thermal_speed_limit_rejected(self):
        with self.assertRaisesRegex(ValueError, "CPU speed limit"):
            baseline.safe_thermal({"thermal_warning_level": None, "cpu_speed_limit_percent": 80})

    def test_unified_budget_uses_minimum_of_limits(self):
        hw = {"os": "Darwin", "cpu_architecture": "arm64", "physical_memory_bytes": 16 << 30,
              "system_memory_free_percent": 90,
              "memory_pressure": {"darwin_pressure_level": 1, "swapouts_pages": 0,
                                  "vm_page_bytes": 16384, "wired_pages": 65536, "compressor_pages": 0},
              "thermal": {"thermal_warning_level": None, "cpu_speed_limit_percent": None},
              "devices": [{"id": "MTL0", "memory_kind": "unified", "api": "Metal",
                           "reported_capacity_mib": 12288, "reported_free_mib": 10240}]}
        components = {"weight_artifact_bytes": 5 << 30, "estimated_f16_attention_bytes": 1 << 30,
                      "estimated_f32_recurrent_bytes": 64 << 20, "runtime_overhead_allowance_bytes": 2 << 30}
        self.assertEqual(baseline.admission(hw, components)["ceiling_bytes"], 9 << 30)
        with self.assertRaisesRegex(ValueError, "exceeds admission cap"):
            baseline.admission(hw, {**components, "weight_artifact_bytes": 8 << 30})


class ContractTests(unittest.TestCase):
    def test_requirement_and_architecture_references_resolve(self):
        spec = json.loads((ROOT / "project" / "specification.json").read_text())
        arch = json.loads((ROOT / "project" / "architecture.json").read_text())
        verification = json.loads(baseline.CONTRACT.read_text())
        requirements = {row["id"] for row in spec["requirements"]}
        checks = {row["id"] for row in verification["checks"]}
        milestones = {row["id"] for row in arch["milestones"]}
        components = {row["id"] for row in arch["components"]}
        self.assertEqual(len(requirements), len(spec["requirements"]))
        self.assertEqual(len(milestones), len(arch["milestones"]))
        self.assertEqual(len(components), len(arch["components"]))
        self.assertEqual(len(checks), len(verification["checks"]))
        for row in spec["requirements"]:
            self.assertIn(row["milestone"], milestones)
            if "verification" in row:
                self.assertIn(row["verification"], checks)
        for row in arch["milestones"]:
            self.assertTrue(set(row["acceptance"]) <= requirements | checks)
            self.assertTrue(set(row["depends_on"]) <= milestones)
        for row in arch["components"]:
            self.assertTrue(set(row["depends_on"]) <= components)
            if row.get("entry", "").startswith("alio/"):
                self.assertTrue((ROOT / row["entry"]).is_file())

    def test_shipped_evidence_consistency(self):
        report_path = ROOT / "evidence" / "baseline.json"
        if not report_path.exists():
            state_path = ROOT / "project" / "state.json"
            if state_path.exists():
                state = json.loads(state_path.read_text())
                self.assertNotEqual(state.get("verification", {}).get("V0-03", {}).get("status"), "passed")
            self.skipTest("Native baseline report has not been recorded on this checkout")
        report = json.loads(report_path.read_text())
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["methodology"], json.loads(baseline.CONTRACT.read_text())["methodology"])
        self.assertEqual(set(report["profiles"]), {"default_under_controls", "explicit_metal_threads"})
        context = report["methodology"]["configured_context_tokens"]
        self.assertLessEqual(report["admission"]["estimated_total_bytes"], report["admission"]["ceiling_bytes"])
        self.assertRegex(report["model"]["sha256"], r"^[0-9a-f]{64}$")
        measured = []
        for profile in report["profiles"].values():
            self.assertTrue(profile["tokenizer_round_trip"])
            backend = profile["backend"]
            self.assertEqual(backend["context_per_slot"], context)
            self.assertEqual(backend["offloaded_layers"], backend["model_layers_for_offload"])
            self.assertGreater(backend["offloaded_layers"], 0)
            for kind, estimate_key in (("kv", "estimated_f16_attention_bytes"),
                                       ("rs", "estimated_f32_recurrent_bytes")):
                observed = sum(row["mib"] for row in backend["buffer_allocations_mib"][kind])
                self.assertAlmostEqual(observed, report["estimates"][estimate_key] / baseline.MIB, places=2)
            memory = profile["monitoring"]
            self.assertEqual(memory["before"]["swapouts_pages"], memory["after"]["swapouts_pages"])
            self.assertGreater(memory["sampled_peak_process_rss_bytes"], 0)
            self.assertLessEqual(memory["sampled_peak_process_rss_bytes"], profile["admission"]["ceiling_bytes"])
            counts = []
            for workload in profile["workloads"].values():
                self.assertTrue(workload["greedy_token_sequence_match"])
                samples = workload["samples"]
                self.assertEqual(len(samples), report["methodology"]["repeats_per_workload"])
                counts.append(samples[0]["prompt_tokens"])
                for sample in samples:
                    self.assertEqual(sample["prompt_tokens"], counts[-1])
                    self.assertEqual(sample["decode_tokens"], report["methodology"]["generation_tokens"])
                    self.assertEqual(sample["cached_prompt_tokens"], 0)
                    for metric in ("ttft_ms", "request_ms", "prefill_tokens_s", "decode_tokens_s"):
                        self.assertTrue(math.isfinite(sample[metric]))
                        self.assertGreater(sample[metric], 0)
                for metric in ("ttft_ms", "request_ms", "prefill_tokens_s", "decode_tokens_s"):
                    values = [sample[metric] for sample in samples]
                    self.assertEqual(workload["summary"][metric]["p50"], sorted(values)[1])
                    self.assertEqual(workload["summary"][metric]["p95"], max(values))
            measured.append(counts)
        self.assertEqual(*measured)
        self.assertGreater(measured[0][1], measured[0][0])
