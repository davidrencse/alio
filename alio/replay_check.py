from __future__ import annotations

import statistics
import time
from pathlib import Path
from typing import Any

from . import discovery
from .client import TerminalClient
from .client_check import function_matches, status


def execute(key_file: Path, port: int) -> dict[str, Any]:
    client = TerminalClient(key_file.expanduser(), port, timeout=45)
    before = status(client)
    if not before.get('ready') or before.get('active_request'):
        raise ValueError('Run replay comparison only when ALIO is healthy and idle')
    source = 'def identity(x):\n    return x\n\n' * 1100
    messages = [{'role': 'user', 'content': source +
                 '\nWrite only a Python function named square taking x and returning x multiplied by x. No Markdown.'}]
    expected = 'def square(x):\n    return x * x\n'
    prime = client.complete(messages, thinking=False, max_tokens=128)
    correct = function_matches(prime.text, expected) and prime.finish_reason == 'stop'
    rows = []
    failure = None
    requests = 1
    for pair in range(9):
        modes = ('full', 'auto') if pair % 2 == 0 else ('auto', 'full')
        for mode in modes:
            try:
                result = client.complete(messages, thinking=False, max_tokens=128, prefix_validation=mode)
                requests += 1
            except (OSError, ValueError) as error:
                failure = type(error).__name__
                break
            valid = (function_matches(result.text, expected) and result.text == prime.text
                     and result.finish_reason == 'stop' and result.timings.get('cache_n', 0) > 2048
                     and result.timings.get('cache_n', 0) + result.timings.get('prompt_n', 0)
                     == prime.timings.get('prompt_n'))
            correct &= valid
            rows.append({'pair': pair, 'warmup': pair == 0, 'validation': mode,
                         'elapsed_seconds': result.elapsed_seconds,
                         'first_text_seconds': result.first_text_seconds,
                         'finish_reason': result.finish_reason, 'correct': valid,
                         'timings': result.timings})
        if failure:
            break
    deadline = time.monotonic() + 3
    after = status(client)
    while after.get('active_request') and time.monotonic() < deadline:
        time.sleep(0.05)
        after = status(client)
    full = [row['elapsed_seconds'] for row in rows if not row['warmup'] and row['validation'] == 'full']
    auto = [row['elapsed_seconds'] for row in rows if not row['warmup'] and row['validation'] == 'auto']
    baseline = statistics.median(full) if full else None
    candidate = statistics.median(auto) if auto else None
    gain = 1 - candidate / baseline if baseline and candidate else None
    fast_delta = after.get('exact_replay_attempts', 0) - before.get('exact_replay_attempts', 0)
    restore_delta = after.get('prefix_restore_attempts', 0) - before.get('prefix_restore_attempts', 0)
    observed = after['completed_requests'] - before['completed_requests']
    passed = (failure is None and correct and len(full) == len(auto) == 8 and gain is not None and gain >= 0.05
              and fast_delta == restore_delta == 9 and observed == requests
              and after['prefix_calibration']['enabled'] and after.get('guard_error') is None)
    return {'schema_version': 1, 'status': 'passed' if passed else 'rejected',
            'completed_at_utc': discovery.now(), 'model': before['model'], 'context_tokens': before['context_tokens'],
            'runtime': before['startup'], 'sampling': {'seed': 42, 'temperature': 0, 'thinking': False, 'max_tokens': 128},
            'methodology': {'excluded_warmup_pairs': 1, 'measured_pairs': 8,
                            'order': 'alternating full/auto and auto/full', 'minimum_latency_gain': 0.05,
                            'baseline': 'Previously deployed full native prefix normalization',
                            'candidate': 'Skip normalization only for exactly identical known input tokens',
                            'latency': 'Complete endpoint latency including validation and generation'},
            'rows': rows, 'median_full_validation_seconds': baseline, 'median_exact_replay_seconds': candidate,
            'request_latency_reduction_fraction': gain, 'all_outputs_correct_and_identical': correct,
            'exact_replay_attempts': fast_delta, 'prefix_restore_attempts': restore_delta,
            'tokenization_replays': after.get('tokenization_replays', 0) - before.get('tokenization_replays', 0),
            'completed_request_delta': observed, 'expected_requests': requests, 'failure_type': failure,
            'guard_error': after.get('guard_error'),
            'sampled_peak_native_rss_bytes': after.get('sampled_peak_native_rss_bytes'),
            'limitations': ['One synthetic exact-repeat coding fixture. Growing conversations still normalize native state.',
                            'No claim of decode-throughput or general agentic-task improvement.',
                            'Sampled process RSS is not peak total unified memory.']}
