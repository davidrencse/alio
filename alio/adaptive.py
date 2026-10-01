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


