from __future__ import annotations

import http.client
import json
import math
import shutil
import threading
import time
from pathlib import Path
from collections.abc import Callable
from dataclasses import replace
from typing import Any, Literal

from . import adaptive, discovery, gguf, prefix, speculation
from .llama_cpp import BackendFailure, LlamaCpp, LlamaSession, NgramDraft, Sampling, ServerConfiguration

MIB = 1 << 20
WORKSPACE = Path(__file__).resolve().parent.parent
CONTRACT = WORKSPACE / "project" / "verification.json"


class InsufficientMemory(ValueError):
    pass


def positive(data: dict[str, Any], key: str) -> int:
    value = data.get(key)
    if type(value) is not int or value <= 0:
        raise ValueError(f"Expected positive integer model field: {key}")
    return value


def model_budget(model: dict[str, Any], context: int, *, speculation_checkpoints: bool = False) -> dict[str, int]:
    metadata = model["metadata"]
    if (metadata.get("general.architecture") != "qwen35" or
            metadata.get("split.count", 1) != 1 or "qwen35.attention.recurrent_layers" in metadata or
            metadata.get("qwen35.nextn_predict_layers", 0) != 0):
        raise ValueError("M0 admission supports single-file qwen35 with periodic attention and no MTP layers")
    if context > positive(metadata, "qwen35.context_length") or context % 256:
        raise ValueError("Context exceeds the model limit or requires unbudgeted padding")
    layers = positive(metadata, "qwen35.block_count")
    interval = positive(metadata, "qwen35.full_attention_interval")
    full = layers // interval
    recurrent = layers - full
    heads = positive(metadata, "qwen35.attention.head_count")
    kv_heads = positive(metadata, "qwen35.attention.head_count_kv")
    if not full or not recurrent or heads % kv_heads:
        raise ValueError("Unsupported qwen35 attention layout")
    key = positive(metadata, "qwen35.attention.key_length")
    value = positive(metadata, "qwen35.attention.value_length")
    convolution = positive(metadata, "qwen35.ssm.conv_kernel")
    inner = positive(metadata, "qwen35.ssm.inner_size")
    state = positive(metadata, "qwen35.ssm.state_size")
    groups = positive(metadata, "qwen35.ssm.group_count")
    estimate = {
        "layers": layers, "full_attention_layers": full, "recurrent_layers": recurrent,
        "attention_heads": heads, "kv_heads": kv_heads, "key_head_dim": key, "value_head_dim": value,
        "weight_artifact_bytes": model["file_bytes"],
        "estimated_f16_attention_bytes": context * full * kv_heads * (key + value) * 2,
        "estimated_f32_recurrent_bytes": recurrent * 4 * (
            (convolution - 1) * (inner + 2 * groups * state) + inner * state),
        "runtime_overhead_allowance_bytes": 2 * 1024 * MIB,
    }
    if speculation_checkpoints:
        estimate["speculation_checkpoint_allowance_bytes"] = 2 * (
            estimate["estimated_f16_attention_bytes"] + estimate["estimated_f32_recurrent_bytes"] + MIB)
    return estimate


def add_checkpoint_budget(budget: dict[str, int], count: int) -> None:
    full_state = budget["estimated_f16_attention_bytes"] + budget["estimated_f32_recurrent_bytes"]
    budget["checkpoint_allowance_bytes"] = (count + 1) * (full_state + MIB)


def attention_bytes(budget: dict[str, int], context: int, precision: str) -> int:
    block_elements, block_bytes = {"f16": (1, 2), "q8_0": (32, 34), "q4_0": (32, 18)}[precision]
    key_width = budget["kv_heads"] * budget["key_head_dim"]
    value_width = budget["kv_heads"] * budget["value_head_dim"]
    if key_width % block_elements or value_width % block_elements:
        raise ValueError("Attention cache row is not divisible by its quantization block")
    return context * budget["full_attention_layers"] * (key_width + value_width) // block_elements * block_bytes


def safe_pressure(sample: dict[str, Any], initial: dict[str, Any]) -> None:
    if sample["darwin_pressure_level"] != 1 or sample["swapouts_pages"] is None:
        raise ValueError("Memory guard requires normal Darwin pressure and an observable swap counter")
    if sample["swapouts_pages"] != initial["swapouts_pages"]:
        raise ValueError("Memory guard observed swapouts during the experiment")


def safe_thermal(sample: dict[str, Any]) -> None:
    warning = sample["thermal_warning_level"]
    speed_limit = sample["cpu_speed_limit_percent"]
    if (warning is not None and warning > 0) or (speed_limit is not None and speed_limit < 100):
        raise ValueError("Thermal guard observed a warning or CPU speed limit")


def admission(hardware: dict[str, Any], budget: dict[str, int]) -> dict[str, Any]:
    if hardware["os"] != "Darwin" or hardware["cpu_architecture"] != "arm64":
        raise ValueError("M0 baseline requires native Darwin ARM64")
    metal = [item for item in hardware["devices"]
             if item["api"] == "Metal" and item["memory_kind"] == "unified"]
    if len(metal) != 1 or not hardware["physical_memory_bytes"]:
        raise ValueError("M0 requires one discoverable unified-memory Metal device")
    initial = hardware["memory_pressure"]
    safe_pressure(initial, initial)
    safe_thermal(hardware["thermal"])
    if hardware["system_memory_free_percent"] is None or hardware["system_memory_free_percent"] < 50:
        raise ValueError("M0 requires at least 50% system-wide memory free as reported by memory_pressure")
    os_reserve = 3 * 1024 * MIB
    metal_headroom = 1024 * MIB
    current_overhead = (initial["wired_pages"], initial["compressor_pages"], initial["vm_page_bytes"])
    if any(value is None for value in current_overhead):
        raise ValueError("Cannot establish current wired and compressed memory")
    wired, compressed, page_bytes = current_overhead
    nonreclaimable = (wired + compressed) * page_bytes
    cap = min(hardware["physical_memory_bytes"] - nonreclaimable - os_reserve,
              min(metal[0]["reported_capacity_mib"], metal[0]["reported_free_mib"]) * MIB - metal_headroom)
    estimate = sum(budget[key] for key in (
        "weight_artifact_bytes", "estimated_f16_attention_bytes", "estimated_f32_recurrent_bytes",
        "runtime_overhead_allowance_bytes")) + sum(budget.get(key, 0) for key in (
            "checkpoint_allowance_bytes", "speculation_checkpoint_allowance_bytes"))
    if estimate > cap:
        raise InsufficientMemory(f"Proposed model footprint {estimate} bytes exceeds admission cap {cap} bytes")
    return {"device_id": metal[0]["id"], "ceiling_bytes": cap,
            "estimated_total_bytes": estimate, "os_reserve_bytes": os_reserve,
            "wired_and_compressed_bytes": nonreclaimable, "metal_headroom_bytes": metal_headroom}


def percentile(samples: list[float], fraction: float) -> float:
    return sorted(samples)[math.ceil(len(samples) * fraction) - 1]


def fixture_tokens(session: LlamaSession, methodology: dict[str, Any]) -> dict[str, list[int]]:
    workloads = {}
    for name, count in methodology["fixtures"].items():
        fixture = ("def sum_squares(values):\n    return sum(x * x for x in values)\n\n" * count
                   + "# Write tests that cover empty lists and negative values.\n")
        workloads[name] = session.tokenize(fixture, add_special=True)
    target = methodology.get("near_capacity_prompt_tokens")
    if target is not None:
        seed = workloads["long_repetitions"]
        if not seed:
            raise ValueError("Tokenizer produced an empty context fixture")
        repetitions, remainder = divmod(target, len(seed))
        workloads["near_capacity"] = seed * repetitions + seed[:remainder]
    return workloads


def local_model(selector: str) -> tuple[Path, str | None, str]:
    candidate = Path(selector).expanduser()
    if candidate.is_file():
        return candidate.resolve(), None, candidate.name
    for model in discovery.ollama_models(discovery.model_root()):
        if model["tag"] == selector:
            if len(model["gguf"]) != 1:
                raise ValueError("Selected manifest does not have one available GGUF model layer")
            layer = model["gguf"][0]
            return discovery.model_root() / "blobs" / layer["blob"], layer["sha256"], selector
    raise ValueError("Select an existing GGUF file or an exact tag from the discovery report")


def monitor(session: LlamaSession, stopped: threading.Event, deadline: float, ceiling: int,
            initial: dict[str, Any], monitor_state: dict[str, Any]) -> None:
    while not stopped.is_set():
        try:
            if time.monotonic() > deadline:
                raise ValueError("Profile exceeded its wall-clock time budget")
            current = discovery.pressure()
            safe_pressure(current, initial)
            rss = discovery.integer((discovery.probe("/bin/ps", "-o", "rss=", "-p",
                                                        str(session.process.pid)) or "").strip())
            monitor_state["samples"] += 1
            if rss is not None:
                monitor_state["rss_bytes"] = max(monitor_state["rss_bytes"], rss * 1024)
                if rss * 1024 > ceiling:
                    raise ValueError("Sampled process RSS exceeded the admission ceiling")
            if monitor_state["samples"] % 5 == 0:
                safe_thermal(discovery.thermal())
        except (OSError, ValueError) as error:
            monitor_state["error"] = str(error)
            session.interrupt()
            return
        stopped.wait(0.8)


def baseline_workloads(session: LlamaSession, methodology: dict[str, Any],
                       expected: dict[str, list[int]]) -> dict[str, Any]:
    sampling = Sampling(**methodology["sampling"])
    candidate_microbatch = session.configuration.microbatch_tokens
    record_divergence = (session.configuration.attention_cache_type != "f16" or
                         candidate_microbatch != methodology.get("baseline_microbatch_tokens"))
    workloads = {}
    for name, tokens in fixture_tokens(session, methodology).items():
        results = []
        mismatches = 0
        for iteration in range(methodology["warmups_per_workload"] + methodology["repeats_per_workload"]):
            sample, output = session.complete(tokens, methodology["generation_tokens"], sampling)
            if output != expected.setdefault(name, output):
                if not record_divergence:
                    raise ValueError(f"Greedy output token sequence differed for {name}")
                mismatches += 1
            if iteration >= methodology["warmups_per_workload"]:
                results.append(sample)
        fields = ("prefill_tokens_s", "decode_tokens_s", "ttft_ms", "request_ms")
        summary = {field: {"p50": percentile([row[field] for row in results], 0.5),
                           "p95": percentile([row[field] for row in results], 0.95)}
                   for field in fields}
        gaps = [gap for row in results for gap in row["token_event_gap_ms"]]
        summary["token_event_gap_ms"] = {"p50": percentile(gaps, 0.5), "p95": percentile(gaps, 0.95)}
        workloads[name] = {"samples": results, "summary": summary,
                           "greedy_token_sequence_match": mismatches == 0}
        if "attention_cache_types" in methodology or candidate_microbatch is not None:
            workloads[name]["greedy_mismatches_including_warmup"] = mismatches
    return workloads


def run_profile(adapter: LlamaCpp, configuration: ServerConfiguration, accepted: dict[str, Any],
                methodology: dict[str, Any], expected: dict[str, list[int]], *,
                objective: adaptive.Objective | None = None,
                validated: dict[str, adaptive.ValidatedWorkload] | None = None,
                trial: Callable[[LlamaSession], dict[str, Any]] | None = None) -> dict[str, Any]:
    initial = discovery.pressure()
    safe_pressure(initial, initial)
    starting_thermal = discovery.thermal()
    safe_thermal(starting_thermal)
    state: dict[str, Any] = {"samples": 0, "rss_bytes": 0}
    policy = None
    with adapter.launch(configuration) as session:
        stopped = threading.Event()
        watchdog = threading.Thread(target=monitor, args=(
            session, stopped, session.started + methodology["profile_timeout_s"],
            accepted["ceiling_bytes"], initial, state), daemon=True)
        watchdog.start()
        try:
            ready_seconds, setup = session.wait_ready()
            parity_text = "def café(x):\n    return x + 1\n"
            parity_ids = session.tokenize(parity_text, add_special=False)
            if not parity_ids or session.detokenize(parity_ids) != parity_text:
                raise ValueError("Tokenizer round-trip failed")
            if objective:
                policy = adaptive.PrefixPolicy(objective, validated or {}, session)
            if (configuration.microbatch_tokens is not None and
                    setup["settings_from_startup_log"].get("n_ubatch") != configuration.microbatch_tokens):
                raise ValueError("Native runtime did not apply the requested microbatch size")
            if trial:
                workloads = trial(session)
            elif "prefix_tokens" in methodology:
                workloads = prefix.workloads(session, methodology, expected, policy)
            elif "ngram_candidates" in methodology:
                workloads = speculation.workloads(session, methodology, expected)
            else:
                workloads = baseline_workloads(session, methodology, expected)
            checkpoints = (session.checkpoint_observations()
                           if configuration.context_checkpoints else None)
        except (OSError, ValueError, http.client.HTTPException) as error:
            if state.get("error"):
                raise ValueError(state["error"]) from error
            if isinstance(error, ValueError):
                raise
            raise ValueError(f"Native inference interrupted ({type(error).__name__})") from error
        finally:
            stopped.set()
            watchdog.join()
    if state.get("error") or state["samples"] < 2 or not state["rss_bytes"]:
        raise ValueError(state.get("error", "Insufficient memory observations"))
    ending = discovery.pressure()
    safe_pressure(ending, initial)
    ending_thermal = discovery.thermal()
    safe_thermal(ending_thermal)
    logged_flags = adaptive.flag_identity(configuration)
    return {"flags": logged_flags, "admission": accepted, "startup_to_ready_s": ready_seconds, "backend": setup,
            "tokenizer_round_trip": True, "workloads": workloads,
            **({"checkpoints": checkpoints} if checkpoints is not None else {}),
            **({"policy": policy.record()} if policy else {}),
            "monitoring": {"before": initial, "after": ending, "samples": state["samples"],
                           "sampled_peak_process_rss_bytes": state["rss_bytes"],
                           "thermal_before": starting_thermal, "thermal_after": ending_thermal}}


def readmit(server: str, budget: dict[str, Any], baseline_pressure: dict[str, Any],
            timeout_s: int) -> dict[str, Any]:
    began = time.monotonic()
    while True:
        snapshot = discovery.host(server)
        safe_pressure(snapshot["memory_pressure"], baseline_pressure)
        try:
            accepted = admission(snapshot, budget)
        except InsufficientMemory:
            if time.monotonic() - began >= timeout_s:
                raise
            time.sleep(1)
        else:
            accepted["elapsed_recheck_s"] = time.monotonic() - began
            return accepted


def assess_microbatch(profiles: dict[str, Any], method: dict[str, Any]) -> dict[str, Any]:
    reference_name = f"microbatch_{method['baseline_microbatch_tokens']}"
    reference = profiles[reference_name]["workloads"]
    scores = {}
    for name, profile in profiles.items():
        if name == reference_name:
            continue
        outcomes = {}
        for fixture, workload in profile["workloads"].items():
            cold = reference[fixture]["summary"]
            trial = workload["summary"]
            outcomes[fixture] = {
                "ttft_reduction_fraction": 1 - trial["ttft_ms"]["p50"] / cold["ttft_ms"]["p50"],
                "request_latency_reduction_fraction": 1 - trial["request_ms"]["p50"] / cold["request_ms"]["p50"],
                "greedy_token_sequence_match": workload["greedy_token_sequence_match"],
            }
        scores[name] = outcomes
    threshold = method["minimum_prefill_gain"]
    eligible = {}
    for fixture in reference:
        accepted = [(name, cases[fixture]["ttft_reduction_fraction"]) for name, cases in scores.items()
                    if cases[fixture]["greedy_token_sequence_match"] and
                    cases[fixture]["ttft_reduction_fraction"] >= threshold and
                    cases[fixture]["request_latency_reduction_fraction"] > 0]
        if accepted:
            eligible[fixture] = max(accepted, key=lambda candidate: candidate[1])[0]
    return {"reference": reference_name, "candidates": scores, "eligible_for_independent_repeat": eligible}


def run_fresh_after_failure(adapter: LlamaCpp, configuration: ServerConfiguration, server: str,
                            budget: dict[str, Any], pressure: dict[str, Any], methodology: dict[str, Any],
                            expected: dict[str, list[int]], identity: tuple[int, int, int, int, int], *,
                            trial: Callable[[LlamaSession], dict[str, Any]] | None = None) -> dict[str, Any]:
    fresh_budget = {key: value for key, value in budget.items() if key != "checkpoint_allowance_bytes"}
    accepted = readmit(server, fresh_budget, pressure, methodology["reclaim_timeout_s"])
    if gguf.signature(configuration.model) != identity:
        raise ValueError("Model changed before the fresh retry")
    return run_profile(adapter, replace(configuration, context_checkpoints=0), accepted,
                       methodology, expected, trial=trial)


def recovery_probe(adapter: LlamaCpp, configuration: ServerConfiguration, server: str,
                   budget: dict[str, Any], pressure: dict[str, Any], methodology: dict[str, Any],
                   expected: dict[str, list[int]], identity: tuple[int, int, int, int, int],
                   objective: adaptive.Objective, validated: dict[str, adaptive.ValidatedWorkload]
                   ) -> dict[str, Any]:
    sampling = Sampling(**methodology["sampling"])
    generation = methodology["generation_tokens"]
    interrupted = None
    stopped_at = None

    def fail_cached(session: LlamaSession) -> dict[str, Any]:
        nonlocal interrupted, stopped_at
        source, _ = prefix.fixtures(session, methodology)
        session.complete(source, generation, sampling)
        if not adaptive.PrefixPolicy(objective, validated, session).choose(session, source, source).use_cache:
            raise ValueError("Recovery probe requires a validated exact replay")
        interrupted = session.process
        stopped_at = time.monotonic()
        session.interrupt()
        session.process.wait(timeout=5)
        session.complete(source, generation, sampling, cache_prompt=True)
        raise ValueError("Interrupted backend unexpectedly completed")

    accepted = readmit(server, budget, pressure, methodology["reclaim_timeout_s"])
    try:
        run_profile(adapter, configuration, accepted, methodology, expected, trial=fail_cached)
    except BackendFailure:
        if interrupted is None or stopped_at is None or interrupted.poll() is None:
            raise
    else:
        raise ValueError("Recovery probe did not observe a backend failure")

    def fresh_retry(session: LlamaSession) -> dict[str, Any]:
        source, _ = prefix.fixtures(session, methodology)
        sample, tokens = session.complete(source, generation, sampling)
        if tokens != expected["exact_replay"] or sample["cached_prompt_tokens"]:
            raise ValueError("Fresh recovery request did not match the tuned reference")
        return {"retry": sample}

    fresh = run_fresh_after_failure(adapter, configuration, server, budget, pressure, methodology,
                                   expected, identity, trial=fresh_retry)
    return {"first_backend_reaped": True, "fresh_retry": fresh, "greedy_token_sequence_match": True,
            "failure_to_verified_response_ms": (time.monotonic() - stopped_at) * 1000}


def execute(selector: str, backend: str, context: int | None = None,
            near_capacity: bool = False, *,
            experiment: Literal["methodology", "prefix_methodology", "precision_methodology",
                                "adaptive_methodology", "speculation_methodology",
                                "microbatch_methodology"] = "methodology",
            objective: adaptive.Objective | None = None
            ) -> dict[str, Any]:
    server = shutil.which(backend)
    if server is None:
        raise ValueError("llama-server is missing")
    runtime = discovery.runtime_version(server)
    if not runtime or not runtime["version"]:
        raise ValueError("Could not identify llama-server version")
    verification = json.loads(CONTRACT.read_text())
    method = verification[experiment]
    adaptive_experiment = experiment == "adaptive_methodology"
    prefix_reuse = experiment == "prefix_methodology" or adaptive_experiment
    precision_experiment = experiment == "precision_methodology"
    speculation_experiment = experiment == "speculation_methodology"
    microbatch_experiment = experiment == "microbatch_methodology"
    if context is not None:
        candidates = json.loads((WORKSPACE / "project" / "specification.json").read_text())
        if context not in candidates["candidate_context_lengths"]:
            raise ValueError("Select a configured benchmark context length")
        method["configured_context_tokens"] = context
    if near_capacity:
        method["near_capacity_prompt_tokens"] = (method["configured_context_tokens"]
                                                 - method["generation_tokens"] - 1)
    path, digest, label = local_model(selector)
    hardware = discovery.host(server)
    budget = model_budget(gguf.inspect(path), method["configured_context_tokens"],
                          speculation_checkpoints=speculation_experiment)
    if prefix_reuse:
        add_checkpoint_budget(budget, method["context_checkpoints"])
    admission(hardware, budget)
    model, identity = gguf.identify(path, digest)
    budget = model_budget(model, method["configured_context_tokens"],
                          speculation_checkpoints=speculation_experiment)
    if prefix_reuse:
        add_checkpoint_budget(budget, method["context_checkpoints"])
    hardware = discovery.host(server)
    accepted = admission(hardware, budget)
    threads = sum(group["physical_cores"] or 0 for group in hardware["cpu_core_groups"]
                  if group["name"] in {"Performance", "Super"})
    if not threads:
        raise ValueError("Cannot derive a tuned thread reference from discovered CPU groups")
    results = {}
    expected: dict[str, list[int]] = {}
    before = hardware["memory_pressure"]
    adapter = LlamaCpp(server)
    ngram_candidates = {}
    microbatch_candidates = {}
    if prefix_reuse:
        candidate_name = "adaptive_prefix" if adaptive_experiment else "isolated_prefix"
        profiles = [("prefix_disabled", threads, 0, "f16"),
                    (candidate_name, threads, method["context_checkpoints"], "f16")]
    elif precision_experiment:
        profiles = [(precision, threads, 0, precision) for precision in method["attention_cache_types"]]
    elif speculation_experiment:
        for item in method["ngram_candidates"]:
            configuration = NgramDraft(item["lookup_tokens"], item["draft_tokens"])
            ngram_candidates[f"ngram_{configuration.lookup_tokens}_{configuration.draft_tokens}"] = configuration
        profiles = [(name, threads, 0, "f16") for name in ("speculation_disabled", *ngram_candidates)]
    elif microbatch_experiment:
        sizes = [method["baseline_microbatch_tokens"], *method["microbatch_candidates"]]
        microbatch_candidates = {f"microbatch_{size}": size for size in sizes}
        profiles = [(name, threads, 0, "f16") for name in microbatch_candidates]
    else:
        profiles = [("default_under_controls", None, 0, "f16"), ("explicit_metal_threads", threads, 0, "f16")]
    validated: dict[str, adaptive.ValidatedWorkload] = {}
    recovery = None
    rollback = None
    for name, cpu_threads, checkpoints, precision in profiles:
        profile_admission = readmit(server, budget, before, method["reclaim_timeout_s"])
        if gguf.signature(path) != identity:
            raise ValueError("Model changed between experiment phases")
        configuration = ServerConfiguration(path.resolve(), profile_admission["device_id"],
                                            method["configured_context_tokens"], method["inference_timeout_s"],
                                            explicit_gpu_offload=cpu_threads is not None, cpu_threads=cpu_threads,
                                            context_checkpoints=checkpoints, attention_cache_type=precision,
                                            force_flash_attention=precision_experiment or microbatch_experiment,
                                            ngram=ngram_candidates.get(name), metrics=speculation_experiment,
                                            microbatch_tokens=microbatch_candidates.get(name))
        policy_objective = objective if name == "adaptive_prefix" else None
        if policy_objective:
            evidence_root = (WORKSPACE / "evidence").resolve()
            validation_paths = [(WORKSPACE / item).resolve() for item in method["validation_reports"]]
            validated = adaptive.load_validation([item for item in validation_paths if item.is_relative_to(evidence_root)],
                                                 policy_objective, model["sha256"], runtime["version"],
                                                 hardware, configuration, method)
            if not validated:
                configuration = replace(configuration, context_checkpoints=0)
        try:
            results[name] = run_profile(adapter, configuration, profile_admission, method, expected,
                                        objective=policy_objective, validated=validated)
        except BackendFailure as error:
            if configuration.ngram:
                safe_pressure(discovery.pressure(), before)
                safe_thermal(discovery.thermal())
                results[name] = {"status": "backend_rejected", "error": str(error),
                                 "flags": adaptive.flag_identity(configuration)}
                continue
            if not policy_objective or not configuration.context_checkpoints:
                raise
            rollback = {"reason": "backend_failure"}
        else:
            if policy_objective and results[name]["policy"]["rollback_reason"]:
                rollback = {"reason": results[name]["policy"]["rollback_reason"]}
            elif policy_objective and not adaptive.assess(results, set(validated))["passed"]:
                rollback = {"reason": "acceptance_gate"}
        if rollback:
            rollback["fresh_profile"] = run_fresh_after_failure(
                adapter, configuration, server, budget, before, method, expected, identity)
            if not all(item["greedy_token_sequence_match"] for item in rollback["fresh_profile"]["workloads"].values()):
                raise ValueError("Fresh fallback output differed from the tuned reference")
            if name not in results:
                break
        if configuration.context_checkpoints and not rollback:
            observed = results[name]["checkpoints"]
            if (observed["max_retained"] > checkpoints or
                    observed["max_checkpoint_mib"] * MIB > budget["checkpoint_allowance_bytes"] // (checkpoints + 1)):
                raise ValueError("Observed checkpoint allocation exceeds the admitted envelope")
        allocations = results[name]["backend"]["buffer_allocations_mib"]
        if microbatch_experiment:
            compute_mib = sum(row["mib"] for row in allocations["compute"] + allocations["output"])
            if not 0 < compute_mib * MIB <= budget["runtime_overhead_allowance_bytes"]:
                raise ValueError("Native compute and output buffers exceeded the admitted envelope")
            results[name]["compute_and_output_mib"] = compute_mib
        results[name]["memory_validation"] = {}
        expected_buffers = {"kv": attention_bytes(budget, method["configured_context_tokens"], precision),
                            "rs": budget["estimated_f32_recurrent_bytes"]}
        for kind, expected_bytes in expected_buffers.items():
            measured = sum(row["mib"] for row in allocations[kind])
            if not measured or abs(measured - expected_bytes / MIB) > 0.02:
                raise ValueError(f"Observed {kind} allocation disagrees with the qwen35 estimate")
            results[name]["memory_validation"][kind] = {
                "expected_mib": expected_bytes / MIB, "reported_mib": measured}
        model_buffers = sum(row["mib"] for row in allocations["model"])
        if not model_buffers:
            raise ValueError("Backend did not report weight buffer allocations")
        stored_weights = model["stored_tensor_region_bytes"] / MIB
        results[name]["memory_validation"]["weights"] = {
            "stored_tensor_region_mib": stored_weights, "reported_buffer_mib": model_buffers,
            "reported_minus_stored_mib": model_buffers - stored_weights}
        if policy_objective and not rollback and "exact_replay" in validated and method["probe_backend_failure"]:
            recovery = recovery_probe(adapter, configuration, server, budget, before, method, expected,
                                      identity, policy_objective, validated)
    if gguf.signature(path) != identity:
        raise ValueError("Model changed during benchmarking")
    safe_pressure(discovery.pressure(), before)
    comparison = prefix.assess(results) if prefix_reuse and not adaptive_experiment else None
    controller_comparison = None
    if adaptive_experiment:
        controller_comparison = ({"selected": [], "passed": False, "rollback": rollback} if rollback else
                                 adaptive.assess(results, set(validated)))
        controller_comparison["recovery"] = recovery
    precision_results = None
    if precision_experiment:
        f16 = results["f16"]["memory_validation"]
        original_kv = f16["kv"]["reported_mib"]
        original_cache = original_kv + f16["rs"]["reported_mib"]
        precision_results = {
            name: {"attention_kv_reduction_fraction": 1 - trial["memory_validation"]["kv"]["reported_mib"] / original_kv,
                   "combined_cache_reduction_fraction": 1 - sum(
                       trial["memory_validation"][key]["reported_mib"] for key in ("kv", "rs")) / original_cache,
                   "greedy_token_sequence_match": all(
                       case["greedy_token_sequence_match"] for case in trial["workloads"].values()),
                   "promotion_status": "held_for_quality_validation"}
            for name, trial in results.items() if name != "f16"
        }
    speculation_results = (speculation.assess(results, method["minimum_decode_gain"])
                           if speculation_experiment else None)
    microbatch_results = assess_microbatch(results, method) if microbatch_experiment else None
    failed = any(item and not item["passed"] for item in (comparison, controller_comparison))
    return {"schema_version": 1, "status": "rejected" if failed else "passed",
            "completed_at_utc": discovery.now(),
            **({"prefix_comparison": comparison} if comparison is not None else {}),
            **({"adaptive_comparison": controller_comparison} if controller_comparison is not None else {}),
            **({"precision_comparison": precision_results} if precision_results is not None else {}),
            **({"speculation_comparison": speculation_results} if speculation_results is not None else {}),
            **({"microbatch_comparison": microbatch_results} if microbatch_results is not None else {}),
            "runtime": {**runtime, "adapter": "llama_cpp",
                        "adapter_capabilities": sorted(adapter.capabilities())}, "hardware": hardware,
            "model": {"selector": label, **model}, "methodology": method, "estimates": budget,
            "admission": accepted, "profiles": results,
            "limitations": ["Synthetic raw text completions",
                            ("Near-capacity fixture uses repeated token IDs with one context position reserved"
                             if near_capacity else "Context allocation verified; fixtures do not fill the context"),
                            "Greedy token equality on fixtures is a smoke check", "Process RSS is sampled and is not total unified-memory use",
                            "Token-event gaps are observed on the stream; multiple tokens may share one event",
                            "Profiles executed in fixed order in one host session"]}
