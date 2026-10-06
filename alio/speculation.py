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


