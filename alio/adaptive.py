from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from typing import Any

from .discovery import bounded_json
from .llama_cpp import LlamaSession, ServerConfiguration

PRESETS = {
    "balanced": ("request_ms", 0.15),
    "maximum-throughput": ("request_ms", 0.05),
    "minimum-latency": ("ttft_ms", 0.15),
    "maximum-context": (None, 0.0),
    "minimum-memory": (None, 0.0),
    "maximum-quality": (None, 0.0),
    "custom": ("request_ms", 0.0),
}


@dataclass(frozen=True)
class Objective:
    name: str
    metric: str | None
    minimum_gain: float

    @classmethod
    def create(cls, name: str, custom_gain: float | None) -> Objective:
        metric, gain = PRESETS[name]
        if name == "custom":
            if custom_gain is None or not math.isfinite(custom_gain) or not 0 <= custom_gain < 1:
                raise ValueError("Custom profile requires a finite minimum gain in [0, 1)")
            gain = custom_gain
        elif custom_gain is not None:
            raise ValueError("Minimum gain override requires the custom profile")
        return cls(name, metric, gain)


@dataclass(frozen=True)
class ValidatedWorkload:
    prompt_tokens: int
    minimum_prefix_tokens: int
    cold_ms: float
    cached_ms: float


def flag_identity(configuration: ServerConfiguration) -> list[str]:
    flags = configuration.flags(0)
    flags[flags.index("--port") + 1] = "<ephemeral>"
    flags[flags.index("--model") + 1] = "<verified-local-gguf>"
    return flags


def hardware_identity(hardware: dict[str, Any]) -> dict[str, Any]:
    return {key: hardware.get(key) for key in (
        "os", "os_version", "machine", "cpu_architecture", "cpu_name",
        "physical_memory_bytes", "cpu_core_groups", "graphics")}


def load_validation(paths: list[Path], objective: Objective, model_sha256: str, runtime_version: str,
                    hardware: dict[str, Any], configuration: ServerConfiguration,
                    methodology: dict[str, Any]) -> dict[str, ValidatedWorkload]:
    if objective.metric is None:
        return {}
    if len(paths) < 2:
        return {}
    try:
        evidence = [bounded_json(path) for path in paths]
        return verified_workloads(evidence, objective, model_sha256, runtime_version, hardware,
                                  configuration, methodology)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


def verified_workloads(evidence: list[dict[str, Any]], objective: Objective, model_sha256: str,
                       runtime_version: str, hardware: dict[str, Any], configuration: ServerConfiguration,
                       methodology: dict[str, Any]) -> dict[str, ValidatedWorkload]:
    timestamps = {item["completed_at_utc"] for item in evidence}
    if len(timestamps) != len(evidence) or any(not isinstance(stamp, str) or not stamp for stamp in timestamps):
        return {}
    match_fields = ("configured_context_tokens", "prefix_tokens", "context_checkpoints",
                    "generation_tokens", "sampling")
    for report in evidence:
        reference = report["profiles"]["prefix_disabled"]
        candidate = report["profiles"]["isolated_prefix"]
        if (report.get("status") != "passed" or not report["prefix_comparison"]["passed"] or
                report["model"]["sha256"] != model_sha256 or report["runtime"]["version"] != runtime_version or
                hardware_identity(report["hardware"]) != hardware_identity(hardware) or
                candidate["flags"] != flag_identity(configuration) or
                any(report["methodology"].get(name) != methodology[name] for name in match_fields) or
                any(profile["monitoring"]["before"]["swapouts_pages"] !=
                    profile["monitoring"]["after"]["swapouts_pages"] for profile in (reference, candidate))):
            return {}
    validated = {}
    for case in ("exact_replay", "changed_suffix"):
        cold = []
        cached = []
        lengths = set()
        for report in evidence:
            reference = report["profiles"]["prefix_disabled"]["workloads"][case]
            candidate = report["profiles"]["isolated_prefix"]["workloads"][case]
            if not all(workload["greedy_token_sequence_match"] for workload in (reference, candidate)):
                break
            samples = candidate["samples"]
            if len(samples) < 3 or not all(row["cached_prompt_tokens"] > 0 for row in samples):
                break
            lengths.update(row["prompt_tokens"] for row in samples)
            cold.append(reference["summary"][objective.metric]["p50"])
            cached.append(candidate["summary"][objective.metric]["p50"])
        else:
            values = cold + cached
            if (len(lengths) == 1 and all(type(value) in (float, int) and math.isfinite(value) and value > 0
                                          for value in values) and
                    max(cached) <= min(cold) * (1 - objective.minimum_gain)):
                validated[case] = ValidatedWorkload(lengths.pop(), methodology["prefix_tokens"],
                                                    min(cold), max(cached))
    return validated


@dataclass(frozen=True)
class Decision:
    case: str
    use_cache: bool
    reason: str
    shared_tokens: int


