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


