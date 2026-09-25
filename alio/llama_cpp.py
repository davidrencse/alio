from __future__ import annotations

import contextlib
import http.client
import json
import math
import os
import re
import secrets
import signal
import socket
import subprocess
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, BinaryIO

from . import discovery


class CapabilityError(ValueError):
    pass


class BackendFailure(ValueError):
    pass


@dataclass(frozen=True)
class Sampling:
    temperature: float
    seed: int
    ignore_eos: bool


@dataclass(frozen=True)
class NgramDraft:
    lookup_tokens: int
    draft_tokens: int

    def __post_init__(self) -> None:
        if type(self.lookup_tokens) is not int or type(self.draft_tokens) is not int or not (
                2 <= self.lookup_tokens <= self.draft_tokens <= 16):
            raise ValueError("N-gram speculation requires a bounded lookup and draft length")


@dataclass(frozen=True)
class ServerConfiguration:
    model: Path
    device: str
    context_tokens: int
    request_timeout_s: int
    explicit_gpu_offload: bool = False
    cpu_threads: int | None = None
    context_checkpoints: int = 0
    attention_cache_type: str = "f16"
    force_flash_attention: bool = False
    ngram: NgramDraft | None = None
    metrics: bool = False
    microbatch_tokens: int | None = None
    chat_model: str | None = None
    slot_actions: Path | None = None

    def flags(self, port: int) -> list[str]:
        flags = [
            "--offline", "--host", "127.0.0.1", "--port", str(port),
            "--model", str(self.model), "--alias", "alio-m0", "--ctx-size", str(self.context_tokens),
            "--parallel", "1", "--device", self.device,
            "--cache-ram", "0", "--no-cache-idle-slots", "--no-cache-prompt",
            "--ctx-checkpoints", "0", "--no-context-shift", "--no-ui", "--no-jinja",
            "--cache-type-k", self.attention_cache_type, "--cache-type-v", self.attention_cache_type,
            "--spec-type", "none",
            "--log-verbosity", "4", "--timeout", str(self.request_timeout_s),
        ]
        if self.explicit_gpu_offload:
            flags.extend(("--n-gpu-layers", "all"))
        if self.cpu_threads is not None:
            flags.extend(("--threads", str(self.cpu_threads), "--threads-batch", str(self.cpu_threads)))
        if self.context_checkpoints:
            flags[flags.index("--ctx-checkpoints") + 1] = str(self.context_checkpoints)
            flags[flags.index("--no-cache-prompt")] = "--cache-prompt"
            flags.extend(("--cache-reuse", "0", "--no-slots"))
        if self.force_flash_attention:
            flags.extend(("--flash-attn", "on"))
        if self.metrics:
            flags.append("--metrics")
        if self.ngram:
            flags[flags.index("--spec-type") + 1] = "ngram-simple"
            flags.extend(("--spec-ngram-simple-size-n", str(self.ngram.lookup_tokens),
                          "--spec-ngram-simple-size-m", str(self.ngram.draft_tokens)))
        if self.microbatch_tokens is not None:
            flags.extend(("--ubatch-size", str(self.microbatch_tokens)))
        if self.chat_model is not None:
            flags[flags.index("--alias") + 1] = self.chat_model
            flags[flags.index("--no-jinja")] = "--jinja"
            if "--no-slots" in flags:
                flags[flags.index("--no-slots")] = "--slots"
            flags.extend(("--n-predict", "8192", "--sse-ping-interval", "2", "--sleep-idle-seconds", "90"))
        if self.slot_actions is not None:
            flags.extend(("--slot-save-path", str(self.slot_actions)))
        return flags


def json_object(data: bytes) -> dict[str, Any]:
    try:
        value = json.loads(data)
    except (UnicodeError, ValueError) as error:
        raise ValueError("Backend returned malformed JSON") from error
    if not isinstance(value, dict):
        raise ValueError("Backend JSON response must be an object")
    return value


def valid_tokens(value: Any) -> bool:
    return isinstance(value, list) and all(type(token) is int and token >= 0 for token in value)


SPEC_COUNTERS = {
    "generated_tokens": "tokens_predicted_total",
    "proposed_tokens": "spec_decode_num_draft_tokens_total",
    "accepted_tokens": "spec_decode_num_accepted_tokens_total",
    "verification_steps": "spec_decode_num_drafts_total",
}


def parse_speculation_counters(content: bytes) -> dict[str, int]:
    names = {f"llamacpp:{value}".encode(): key for key, value in SPEC_COUNTERS.items()}
    counts = {}
    for line in content.splitlines():
        parts = line.split()
        if not parts or parts[0] not in names:
            continue
        name = names[parts[0]]
        if (name in counts or len(parts) != 2 or
                not re.fullmatch(rb"[0-9]{1,16}(?:\.[0-9]{1,16})?(?:[eE][+-]?[0-9]{1,2})?", parts[1])):
            raise ValueError("Malformed native speculation counter")
        value = Decimal(parts[1].decode("ascii"))
        if value != value.to_integral_value() or value > 10**15:
            raise ValueError("Native speculation counter is outside integer bounds")
        counts[name] = int(value)
    if counts.keys() != SPEC_COUNTERS.keys():
        raise ValueError("Missing native speculation counters")
    return counts


def request(connection: http.client.HTTPConnection, key: str, path: str,
            body: dict[str, Any] | None = None) -> http.client.HTTPResponse:
    headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
    connection.request("POST" if body is not None else "GET", path,
                       body=json.dumps(body) if body is not None else None, headers=headers)
    return connection.getresponse()


def read_json(connection: http.client.HTTPConnection, key: str, path: str,
              body: dict[str, Any] | None = None) -> dict[str, Any]:
    response = request(connection, key, path, body)
    if response.status != 200:
        raise ValueError(f"llama-server {path} returned HTTP {response.status}")
    value = response.read((1 << 20) + 1)
    if len(value) > 1 << 20:
        raise ValueError(f"llama-server {path} exceeded the response size limit")
    return json_object(value)


def _sample_completion(connection: http.client.HTTPConnection, key: str, tokens: list[int],
                       generation_tokens: int, sampling: Sampling,
                       reusable_prefix: int | None) -> tuple[dict[str, Any], list[int]]:
    start = time.monotonic()
    response = request(connection, key, "/completion", {
        "prompt": tokens, "n_predict": generation_tokens,
        "stream": True, "cache_prompt": reusable_prefix is not None, "return_tokens": True,
        "temperature": sampling.temperature, "seed": sampling.seed,
        "ignore_eos": sampling.ignore_eos,
    })
    if response.status != 200 or response.headers.get_content_type() != "text/event-stream":
        raise ValueError(f"Unexpected completion response HTTP {response.status}")
    generated = []
    arrivals = []
    final = None
    for _ in range(2048):
        line = response.readline(65537)
        arrived = time.monotonic()
        if not line:
            break
        if len(line) > 65536:
            raise ValueError("Completion event exceeds the size limit")
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            break
        event = json_object(payload)
        if "error" in event:
            raise ValueError("Backend reported a streaming inference error")
        chunk = event.get("tokens", [])
        if not valid_tokens(chunk):
            raise ValueError("Backend returned invalid token IDs")
        if chunk:
            arrivals.append(arrived)
            generated.extend(chunk)
        if final is not None:
            raise ValueError("Backend emitted an event after completion")
        if event.get("stop") is True:
            final = event.get("timings")
        if len(generated) > generation_tokens:
            raise ValueError("Backend exceeded the requested token budget")
    else:
        raise ValueError("Completion exceeded the event limit")
    cached = final.get("cache_n") if isinstance(final, dict) else None
    prefilled = final.get("prompt_n") if isinstance(final, dict) else None
    if (type(cached) is not int or type(prefilled) is not int or
            not 0 <= cached <= (reusable_prefix or 0) or prefilled < 1 or
            cached + prefilled != len(tokens) or len(generated) != generation_tokens or
            final.get("predicted_n") != len(generated) or len(arrivals) < 2):
        raise ValueError("Incomplete completion or unexpected prefill, cache or decode token counts")
    promptly, decode = final.get("prompt_ms"), final.get("predicted_ms")
    if not all(type(value) in (int, float) and math.isfinite(value) and value > 0
               for value in (promptly, decode)):
        raise ValueError("Backend returned invalid timing samples")
    return ({"prompt_tokens": len(tokens), "decode_tokens": len(generated), "cached_prompt_tokens": cached,
             "prefill_tokens": prefilled, "prefill_ms": promptly,
             "prefill_tokens_s": prefilled * 1000 / promptly,
             "decode_tokens_s": len(generated) * 1000 / decode,
             "ttft_ms": (arrivals[0] - start) * 1000,
             "request_ms": (time.monotonic() - start) * 1000,
             "token_event_gap_ms": [(end - before) * 1000
                                    for before, end in zip(arrivals, arrivals[1:])]},
            generated)


def backend_observations(log: str, context: int) -> dict[str, Any]:
    offloaded = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", log)
    n_ctx = discovery.observed(r"\bn_ctx_seq\s*=\s*(\d+)", log)
    if not offloaded or int(offloaded[-1][0]) != int(offloaded[-1][1]) or int(offloaded[-1][0]) == 0:
        raise ValueError(f"Backend did not report full GPU offload (reported layer counts: {offloaded})")
    if n_ctx != context:
        raise ValueError(f"Backend reported context {n_ctx}, requested {context}")
    buffers = {}
    for kind in ("model", "KV", "RS", "compute", "output"):
        rows = re.findall(rf"^.*?:\s+(\S+)\s+{kind} buffer size\s*=\s*([0-9.]+) MiB", log, re.M)
        buffers[kind.lower()] = [{"device": device, "mib": float(size)} for device, size in rows]
    settings = {}
    for name in ("n_batch", "n_ubatch", "flash_attn", "n_threads", "n_threads_batch"):
        values = re.findall(rf"\b{name}\s*=\s*([\w-]+)", log)
        if values:
            settings[name] = int(values[-1]) if values[-1].isdecimal() else values[-1]
    return {"context_per_slot": n_ctx, "offloaded_layers": int(offloaded[-1][0]),
            "model_layers_for_offload": int(offloaded[-1][1]), "buffer_allocations_mib": buffers,
            "settings_from_startup_log": settings}


