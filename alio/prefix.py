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


