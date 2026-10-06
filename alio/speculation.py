from __future__ import annotations

from statistics import median
from typing import Any

from .adaptive import hardware_identity
from .llama_cpp import LlamaSession, Sampling


def request_counters(before: dict[str, int], after: dict[str, int],
                     generated: int, draft_length: int) -> dict[str, int]:
    delta = {name: count - before[name] for name, count in after.items()}
    proposed = delta["proposed_tokens"]
    accepted = delta["accepted_tokens"]
    steps = delta["verification_steps"]
    if (delta["generated_tokens"] != generated or any(value < 0 for value in delta.values()) or
            accepted > min(proposed, generated) or steps > generated or
            proposed > draft_length * generated or (draft_length == 0 and proposed + accepted + steps)):
        raise ValueError("Native speculation counters disagree with the completed request")
    return delta


def workloads(session: LlamaSession, methodology: dict[str, Any],
              reference: dict[str, list[int]]) -> dict[str, Any]:
    generation = methodology["generation_tokens"]
    warmups = methodology["warmups_per_workload"]
    sampling = Sampling(**methodology["sampling"])
    draft_length = session.configuration.ngram.draft_tokens if session.configuration.ngram else 0
    prompts = {
        "repeated_code": ("def sum_squares(values):\n    total = 0\n    for value in values:\n" +
                          "        total += value * value\n" * methodology["repeated_lines"]),
        "new_code": ("def merge_sorted_runs(left, right):\n"
                     "    \"\"\"Merge two sorted lists, preserving duplicates and input order.\"\"\"\n"
                     "    result = []\n    left_index = 0\n    right_index = 0\n"),
    }
    results = {}
    before = session.speculation_counters()
    if any(before.values()):
        raise ValueError("Speculation experiment needs a fresh native session")
    for name, prompt in prompts.items():
        tokens = session.tokenize(prompt, add_special=True)
        mismatches = 0
        samples = []
        for index in range(warmups + methodology["repeats_per_workload"]):
            elapsed, output = session.complete(tokens, generation, sampling)
            after = session.speculation_counters()
            counts = request_counters(before, after, generation, draft_length)
            before = after
            mismatches += output != reference.setdefault(name, output)
            if index >= warmups:
                samples.append({**elapsed, "speculation": counts})
        totals = {key: sum(row["speculation"][key] for row in samples) for key in before}
        results[name] = {
            "samples": samples, "counter_totals": totals,
            "acceptance_fraction": (totals["accepted_tokens"] / totals["proposed_tokens"]
                                    if totals["proposed_tokens"] else None),
            "greedy_mismatches_including_warmup": mismatches,
            "greedy_token_sequence_match": mismatches == 0,
            "medians": {field: median(row[field] for row in samples) for field in
                        ("prefill_ms", "prefill_tokens_s", "decode_tokens_s", "ttft_ms", "request_ms")},
        }
    return results


