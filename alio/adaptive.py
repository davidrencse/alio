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


class PrefixPolicy:
    def __init__(self, objective: Objective, validated: dict[str, ValidatedWorkload], owner: LlamaSession) -> None:
        self.objective = objective
        self.validated = validated
        self.owner = owner
        self.window: deque[float] = deque(maxlen=3)
        self.disabled_reason: str | None = None

    def choose(self, session: LlamaSession, previous: list[int], tokens: list[int]) -> Decision:
        if session is not self.owner:
            return Decision("unverified", False, "session_mismatch", 0)
        shared = 0
        for old, new in zip(previous, tokens):
            if old != new:
                break
            shared += 1
        if shared == len(previous) == len(tokens):
            case = "exact_replay"
        elif shared:
            case = "changed_suffix"
        else:
            case = "different_prefix"
        budget = self.validated.get(case)
        if self.disabled_reason:
            return Decision(case, False, self.disabled_reason, shared)
        if self.objective.metric is None:
            return Decision(case, False, "profile_prefers_fresh", shared)
        if not budget or len(tokens) != budget.prompt_tokens or shared < budget.minimum_prefix_tokens:
            return Decision(case, False, "outside_validated_prefix", shared)
        return Decision(case, True, "validated_prefix", shared)

    def observe(self, decision: Decision, sample: dict[str, Any], *, correct: bool) -> None:
        if not decision.use_cache or self.disabled_reason is not None:
            return
        if not correct:
            self.disabled_reason = "output_mismatch"
            return
        budget = self.validated[decision.case]
        metric = self.objective.metric
        if metric is None:
            raise ValueError("Fresh-only policy cannot observe cached requests")
        self.window.append(sample[metric] / budget.cold_ms if sample["cached_prompt_tokens"] else 1.0)
        if len(self.window) == self.window.maxlen and median(self.window) >= 0.95:
            self.disabled_reason = "measured_regression"

    def record(self) -> dict[str, Any]:
        return {"objective": asdict(self.objective),
                "validated_workloads": {name: asdict(item) for name, item in self.validated.items()},
                "observation_window": list(self.window), "rollback_reason": self.disabled_reason}


def assess(profiles: dict[str, Any], validated: set[str]) -> dict[str, Any]:
    reference = profiles["prefix_disabled"]["workloads"]
    candidate = profiles["adaptive_prefix"]["workloads"]
    policy = profiles["adaptive_prefix"]["policy"]
    metric = policy["objective"]["metric"]
    minimum_gain = policy["objective"]["minimum_gain"]
    workloads = {}
    for name, trial in candidate.items():
        baseline = reference[name]
        cold = baseline["summary"]
        measured = trial["summary"]
        prefill_fraction = cold["prefill_ms"]["p50"] / cold["request_ms"]["p50"]
        choices = trial["samples"]
        cache_used = name in validated
        gain = 0.0 if metric is None else 1 - measured[metric]["p50"] / cold[metric]["p50"]
        workloads[name] = {
            "classification": "prefill_dominant" if prefill_fraction >= 0.5 else "generation_or_overhead_dominant",
            "cold_prefill_fraction": prefill_fraction,
            "objective_reduction_fraction": gain,
            "prime_and_request_latency_reduction_fraction": (
                1 - measured["pair_request_ms"]["p50"] / cold["pair_request_ms"]["p50"]),
            "greedy_token_sequence_match": (trial["greedy_token_sequence_match"] and
                                            baseline["greedy_token_sequence_match"]),
            "valid_selection": (all(row["cache_requested"] == cache_used and
                                    (row["cached_prompt_tokens"] > 0) == cache_used for row in choices) and
                                (not cache_used or gain >= minimum_gain)),
        }
    return {"selected": sorted(validated), "workloads": workloads,
            "passed": policy["rollback_reason"] is None and
            all(item["greedy_token_sequence_match"] and item["valid_selection"] for item in workloads.values())}
