from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def compare(before: dict, after: dict) -> dict:
    comparable = (before['status'] == after['status'] == 'passed'
                  and before['model'] == after['model']
                  and before['runtime']['model_sha256'] == after['runtime']['model_sha256']
                  and before['runtime']['llama_cpp'] == after['runtime']['llama_cpp']
                  and before['context_tokens'] == after['context_tokens']
                  and before['sampling'] == after['sampling']
                  and before['methodology'] == after['methodology'])
    medians = []
    for report in (before, after):
        rows = [row for row in report['rows'] if not row['warmup'] and row['validation'] == 'auto']
        if len(rows) != 8 or not all(row['correct'] for row in rows):
            raise ValueError('Expected eight correct exact-replay measurements per run')
        medians.append({field: statistics.median(row[field] for row in rows)
                        for field in ('first_text_seconds', 'elapsed_seconds')})
    first_text_gain = 1 - medians[1]['first_text_seconds'] / medians[0]['first_text_seconds']
    latency_gain = 1 - medians[1]['elapsed_seconds'] / medians[0]['elapsed_seconds']
    passed = (comparable and first_text_gain >= 0.05 and latency_gain >= 0
              and after.get('tokenization_replays') == 9)
    return {'schema_version': 1, 'status': 'passed' if passed else 'rejected',
            'comparable': comparable, 'before_medians': medians[0], 'after_medians': medians[1],
            'first_text_latency_reduction_fraction': first_text_gain,
            'total_latency_reduction_fraction': latency_gain,
            'tokenization_replays': after.get('tokenization_replays'),
            'limitations': ['Sequential before/after runs across a service restart, not randomized across binaries.',
                            'One exact-repeat coding fixture with eight measured repetitions in each run.',
                            'No claim of decode-throughput or changed-conversation improvement.']}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--before', type=Path, required=True)
    parser.add_argument('--after', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = compare(json.loads(args.before.read_text()), json.loads(args.after.read_text()))
    result['evidence'] = [str(args.before), str(args.after)]
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
    return int(result['status'] != 'passed')


if __name__ == '__main__':
    raise SystemExit(main())
