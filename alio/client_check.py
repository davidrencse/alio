from __future__ import annotations

import ast
import contextlib
import http.client
import json
import secrets
import statistics
import time
from pathlib import Path
from typing import Any

from . import discovery
from .client import TerminalClient


def function_matches(text: str, expected: str) -> bool:
    source = text.strip()
    if source.startswith('```python\n') and source.endswith('```'):
        source = source[len('```python\n'):-3]
    try:
        return ast.dump(ast.parse(source)) == ast.dump(ast.parse(expected))
    except (SyntaxError, ValueError):
        return False


def status(client: TerminalClient) -> dict[str, Any]:
    with contextlib.closing(http.client.HTTPConnection('127.0.0.1', client.port, timeout=5)) as connection:
        connection.request('GET', '/alio/status', headers={'Authorization': 'Bearer ' + client.key})
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError('Local status unavailable')
        return json.loads(response.read())


def execute(key_file: Path, port: int, long_prefix: bool = False) -> dict[str, Any]:
    client = TerminalClient(key_file.expanduser(), port, timeout=45)
    startup = status(client)
    source = 'def identity(x):\n    return x\n\n' * (1100 if long_prefix else 300)
    prompt = source + '\nWrite only a Python function named square taking x and returning x multiplied by x. No Markdown.'
    messages = [{'role': 'user', 'content': prompt}]
    expected = 'def square(x):\n    return x * x\n'
    rows = []
    outputs_match = True
    for iteration in range(4):
        client.session = secrets.token_hex(24)
        outputs = []
        for mode in ('fresh', 'repeat'):
            result = client.complete(messages, thinking=False, max_tokens=128)
            outputs.append(result.text)
            if not function_matches(result.text, expected):
                raise ValueError('Coding fixture produced an unexpected function')
            rows.append({'iteration': iteration, 'warmup': iteration == 0, 'mode': mode,
                         'elapsed_seconds': result.elapsed_seconds,
                         'first_text_seconds': result.first_text_seconds,
                         'finish_reason': result.finish_reason, 'timings': result.timings,
                         'function_ast_correct': True})
        outputs_match &= outputs[0] == outputs[1]
    cold = [row for row in rows if not row['warmup'] and row['mode'] == 'fresh']
    warm = [row for row in rows if not row['warmup'] and row['mode'] == 'repeat']
    reuse_valid = all(row['timings'].get('cache_n') == 0 for row in cold) and all(
        row['timings'].get('cache_n', 0) > 2048 for row in warm)
    history = [*messages, {'role': 'assistant', 'content': outputs[-1]},
               {'role': 'user', 'content': 'Now write only a Python function increment(x) that returns x + 1. No Markdown.'}]
    growing = client.complete(history, thinking=False, max_tokens=128)
    growing_correct = function_matches(growing.text, 'def increment(x):\n    return x + 1\n')
    client.session = secrets.token_hex(24)
    isolated = client.complete(messages, thinking=False, max_tokens=128)
    isolation = isolated.timings.get('cache_n') == 0 and function_matches(isolated.text, expected)
    interrupted = False
    def cancel(chunk: str) -> None:
        raise KeyboardInterrupt
    try:
        client.complete([{'role': 'user', 'content': 'Write a Python list containing every integer from 1 through 500.'}],
                        thinking=False, max_tokens=512, on_text=cancel)
    except KeyboardInterrupt:
        interrupted = True
    started = time.monotonic()
    while time.monotonic() - started < 15:
        current = status(client)
        if current.get('active_request') is None:
            break
        time.sleep(0.1)
    else:
        raise ValueError('Cancelled request did not release the service slot within 15 seconds')
    slot_release_seconds = time.monotonic() - started
    followup = client.complete([{'role': 'user', 'content': 'Reply with exactly READY.'}],
                               thinking=False, max_tokens=16)
    recovery = followup.text.strip() == 'READY'
    cold_ms = statistics.median(row['timings']['prompt_ms'] for row in cold)
    warm_ms = statistics.median(row['timings']['prompt_ms'] for row in warm)
    guard_error = status(client).get('guard_error')
    passed = (outputs_match and reuse_valid and growing_correct and isolation and interrupted
              and recovery and guard_error is None and warm_ms < cold_ms * 0.85)
    return {'schema_version': 1, 'status': 'passed' if passed else 'rejected',
            'completed_at_utc': discovery.now(),
            'model': startup['model'], 'context_tokens': startup['context_tokens'],
            'runtime': startup['startup'], 'prefix_calibration': startup['prefix_calibration'],
            'sampling': {'temperature': 0, 'seed': 42, 'thinking': False, 'max_tokens': 128},
            'comparison': 'Same unmodified native runtime, fresh session prefill versus exact-prefix reuse through ALIO. Not a separate gateway-overhead benchmark.',
            'rows': rows, 'deterministic_outputs_equal': outputs_match, 'cache_counters_valid': reuse_valid,
            'median_fresh_prefill_ms': cold_ms, 'median_cached_prefill_ms': warm_ms,
            'median_fresh_request_seconds': statistics.median(row['elapsed_seconds'] for row in cold),
            'median_cached_request_seconds': statistics.median(row['elapsed_seconds'] for row in warm),
            'long_prefix_fixture': long_prefix,
            'prefill_reduction_fraction': 1 - warm_ms / cold_ms,
            'growing_conversation': {'function_ast_correct': growing_correct, 'timings': growing.timings},
            'cross_session_isolation': isolation,
            'cancellation': {'interrupted': interrupted, 'slot_release_seconds': slot_release_seconds,
                             'followup_correct': recovery},
            'guard_error': guard_error,
            'limitations': ['Synthetic Python fixtures are checked by AST without executing model output.',
                            'No-thinking mode is explicit and not a claim of equal quality to thinking mode.',
                            'Thinking mode, full coding-agent tasks, and gateway overhead versus direct backend require further verification.',
                            'No prompts or generated answers are persisted in this report.']}
