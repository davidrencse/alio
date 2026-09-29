from __future__ import annotations

import statistics
from typing import Any

from .adaptive import PrefixPolicy
from .llama_cpp import LlamaSession, Sampling


def fixtures(session: LlamaSession, methodology: dict[str, Any]) -> tuple[list[int], dict[str, list[int]]]:
    seed = session.tokenize("def square(x):\n    return x * x\n\n", add_special=False)
    tail = session.tokenize("\n# Write a unit test for square.\n", add_special=False)
    sibling = session.tokenize("\n# Explain the square function.\n", add_special=False)
    if not seed or not tail or not sibling or tail == sibling:
        raise ValueError("Tokenizer did not produce distinct prefix fixtures")
    length, remainder = divmod(methodology["prefix_tokens"], len(seed))
    prefix = seed * length + seed[:remainder]
    source = prefix + tail
    unrelated_head = session.tokenize("Review ", add_special=False)
    if not unrelated_head or unrelated_head[0] == source[0]:
        raise ValueError("Negative control must differ at its first token")
    return source, {"exact_replay": source, "changed_suffix": prefix + sibling,
                    "different_prefix": unrelated_head + sibling}


def workloads(session: LlamaSession, methodology: dict[str, Any],
              reference: dict[str, list[int]], policy: PrefixPolicy | None = None) -> dict[str, Any]:
    sampling = Sampling(**methodology["sampling"])
    generation = methodology["generation_tokens"]
    repeats = methodology["repeats_per_workload"]
    warmups = methodology["warmups_per_workload"]
    source, prompts = fixtures(session, methodology)
    cache_enabled = bool(session.configuration.context_checkpoints)
    result = {}
    for name, prompt in prompts.items():
        samples = []
        mismatches = 0
        for iteration in range(warmups + repeats):
            prime, _ = session.complete(source, generation, sampling)
            decision = policy.choose(session, source, prompt) if policy else None
            sample, output = session.complete(prompt, generation, sampling,
                                              cache_prompt=decision.use_cache if decision else cache_enabled)
            correct = output == reference.setdefault(name, output)
            mismatches += not correct
            sample["pair_request_ms"] = prime["request_ms"] + sample["request_ms"]
            if policy and decision:
                policy.observe(decision, sample, correct=correct)
                sample["decision"] = decision.reason
                sample["cache_requested"] = decision.use_cache
            if iteration >= warmups:
                samples.append(sample)
        summary = {}
        for field in ("prefill_ms", "ttft_ms", "request_ms", "pair_request_ms",
                      "decode_tokens_s", "cached_prompt_tokens"):
            values = [sample[field] for sample in samples]
            summary[field] = {"p50": statistics.median(values), "p95": max(values)}
        result[name] = {"samples": samples, "summary": summary,
                        "greedy_token_sequence_match": mismatches == 0,
                        "greedy_mismatches_including_warmup": mismatches}
    return result


def assess(profiles: dict[str, Any], candidate_name: str = "isolated_prefix") -> dict[str, Any]:
    control = profiles["prefix_disabled"]["workloads"]
    candidate = profiles[candidate_name]["workloads"]
    results = {}
    for name, measured in candidate.items():
        baseline = control[name]
        cached_samples = [row["cached_prompt_tokens"] for row in measured["samples"]]
        expect_hit = name != "different_prefix"
        cache_pattern_matches = min(cached_samples) > 0 if expect_hit else max(cached_samples) == 0
        previous = baseline["summary"]["prefill_ms"]["p50"]
        current = measured["summary"]["prefill_ms"]["p50"]
        baseline_pair = baseline["summary"]["pair_request_ms"]["p50"]
        candidate_pair = measured["summary"]["pair_request_ms"]["p50"]
        results[name] = {
            "median_prefill_reduction_fraction": (previous - current) / previous,
            "median_pair_latency_reduction_fraction": (baseline_pair - candidate_pair) / baseline_pair,
            "cache_pattern_matches": cache_pattern_matches,
            "greedy_token_sequence_match": (baseline["greedy_token_sequence_match"] and
                                            measured["greedy_token_sequence_match"]),
        }
    checkpoint = profiles[candidate_name]["checkpoints"]
    return {"workloads": results,
            "passed": (all(case["cache_pattern_matches"] and case["greedy_token_sequence_match"]
                           for case in results.values()) and
                       all(results[name]["median_prefill_reduction_fraction"] > 0
                           for name in ("exact_replay", "changed_suffix")) and checkpoint["restored"] > 0)}
