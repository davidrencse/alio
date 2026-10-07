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


def assess(profiles: dict[str, Any], minimum_decode_gain: float) -> dict[str, Any]:
    control = profiles["speculation_disabled"]["workloads"]
    if not all(item["greedy_token_sequence_match"] for item in control.values()):
        raise ValueError("Speculation reference produced divergent greedy output")
    candidates = {}
    eligible = {}
    rejected = {}
    for name, profile in profiles.items():
        if name == "speculation_disabled":
            continue
        if "workloads" not in profile:
            rejected[name] = profile
            continue
        rows = {}
        for fixture, candidate in profile["workloads"].items():
            current = candidate["medians"]
            reference = control[fixture]["medians"]
            gain = current["decode_tokens_s"] / reference["decode_tokens_s"] - 1
            request_gain = 1 - current["request_ms"] / reference["request_ms"]
            parity = candidate["greedy_token_sequence_match"]
            accepted = candidate["counter_totals"]["accepted_tokens"]
            rows[fixture] = {
                "decode_throughput_gain_fraction": gain,
                "request_latency_reduction_fraction": request_gain,
                "acceptance_fraction": candidate["acceptance_fraction"],
                "greedy_token_sequence_match": parity,
                "eligible_for_repeat": parity and accepted > 0 and gain >= minimum_decode_gain and request_gain > 0,
            }
        candidates[name] = rows
    for fixture in control:
        options = [(name, rows[fixture]["decode_throughput_gain_fraction"]) for name, rows in candidates.items()
                   if rows[fixture]["eligible_for_repeat"]]
        if options:
            eligible[fixture] = max(options, key=lambda option: option[1])[0]
    return {"candidates": candidates, "eligible_for_independent_repeat": eligible,
            "backend_rejections": rejected, "default": "speculation_disabled"}


def reproduced(first: dict[str, Any], second: dict[str, Any]) -> dict[str, str]:
    if (first["status"] != "passed" or second["status"] != "passed" or
            first["completed_at_utc"] == second["completed_at_utc"] or
            first["model"]["sha256"] != second["model"]["sha256"] or
            first["runtime"]["version"] != second["runtime"]["version"] or
            hardware_identity(first["hardware"]) != hardware_identity(second["hardware"]) or
            first["methodology"] != second["methodology"]):
        return {}
    left = first["speculation_comparison"]["eligible_for_independent_repeat"]
    right = second["speculation_comparison"]["eligible_for_independent_repeat"]
    return {case: candidate for case, candidate in left.items() if right.get(case) == candidate}
