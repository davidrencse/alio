import contextlib
import http.client
import json
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from alio.service import GENERATION_LIMIT, MODEL_ID, REQUEST_SECONDS


def main():
    root = Path(__file__).resolve().parent.parent
    key = (Path.home() / '.local/state/alio/opencode.key').read_text().strip()
    headers = {'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json',
               'x-session-id': 'synthetic-output-budget-verification'}
    for _ in range(60):
        try:
            with contextlib.closing(http.client.HTTPConnection('127.0.0.1', 8097, timeout=2)) as connection:
                connection.request('GET', '/health', headers=headers)
                response = connection.getresponse()
                response.read()
                if response.status == 200:
                    break
        except OSError:
            pass
        time.sleep(1)
    else:
        raise SystemExit('ALIO service did not become healthy')
    items = 1400
    schema = {'type': 'array', 'items': {'type': 'integer', 'const': 0},
              'minItems': items, 'maxItems': items}
    body = {'model': MODEL_ID, 'stream': True, 'max_tokens': GENERATION_LIMIT,
            'temperature': 0, 'seed': 42, 'chat_template_kwargs': {'enable_thinking': False},
            'messages': [{'role': 'user', 'content': 'Return a JSON array containing exactly 1400 zeros. No explanation.'}],
            'response_format': {'type': 'json_schema', 'schema': schema}}
    started = time.monotonic()
    text = []
    finish = None
    done = False
    timings = {}
    with contextlib.ExitStack() as resources:
        connection = resources.enter_context(contextlib.closing(
            http.client.HTTPConnection('127.0.0.1', 8097, timeout=REQUEST_SECONDS)))
        connection.request('POST', '/v1/chat/completions', json.dumps(body), headers)
        response = resources.enter_context(contextlib.closing(connection.getresponse()))
        if response.status != 200:
            raise SystemExit(f'Synthetic output check failed with HTTP {response.status}')
        while line := response.readline(1 << 20):
            if time.monotonic() - started > REQUEST_SECONDS:
                raise SystemExit('Synthetic output check exceeded its deadline')
            if not line.startswith(b'data:'):
                continue
            raw = line[5:].strip()
            if raw == b'[DONE]':
                done = True
                break
            event = json.loads(raw)
            timings.update(event.get('timings', {}))
            for choice in event.get('choices', []):
                chunk = choice.get('delta', {}).get('content')
                if isinstance(chunk, str):
                    text.append(chunk)
                finish = choice.get('finish_reason') or finish
    try:
        values = json.loads(''.join(text))
        correct = values == [0] * items
    except ValueError:
        correct = False
    passed = correct and done and finish == 'stop' and timings.get('predicted_n', 0) > 2048
    report = {'schema_version': 1, 'status': 'passed' if passed else 'rejected',
              'fixture': 'schema-constrained harmless JSON array', 'expected_items': items,
              'content_correct': correct, 'completion_marker': done, 'finish_reason': finish,
              'configured_output_tokens': GENERATION_LIMIT, 'previous_output_tokens': 2048,
              'deadline_seconds': REQUEST_SECONDS, 'elapsed_seconds': time.monotonic() - started,
              'timings': timings, 'scope': 'Verifies output can exceed the former cap and finish; not a quality or throughput benchmark.'}
    (root / 'evidence/output-budget.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))
    return int(not passed)


if __name__ == '__main__':
    raise SystemExit(main())
