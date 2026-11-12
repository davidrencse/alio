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


