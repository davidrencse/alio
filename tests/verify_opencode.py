import ast
import argparse
import json
import subprocess
import tempfile
import time
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root))
    from alio.tui import local_status
    parser = argparse.ArgumentParser()
    parser.add_argument('--require-cache-reuse', action='store_true')
    arguments = parser.parse_args()
    before = local_status()
    if not before.get('ready') or before.get('active_request'):
        raise SystemExit('Run integration verification only when ALIO is healthy and idle')
    with tempfile.TemporaryDirectory(prefix='alio-coding-verification-') as directory:
        fixture = Path(directory) / 'sample.py'
        fixture.write_text('def square(x):\n    return x + x\n')
        prompt = (f'Fix the bug in {fixture}. The square function must return x multiplied by x, '
                  'so square(3) returns 9. Read the file and update it using the edit tool. '
                  'Do not run any shell commands.')
        started = time.monotonic()
        process = subprocess.run([
            'alio', 'run', '--standalone', '--agent', 'build', '--auto', '--archived',
            '--format', 'json', prompt], cwd=directory, capture_output=True, text=True, timeout=180)
        events = []
        for line in process.stdout.splitlines():
            try:
                events.append(json.loads(line))
            except ValueError:
                pass
        tools = [{'name': event.get('part', {}).get('tool'),
                  'status': event.get('part', {}).get('state', {}).get('status')}
                 for event in events if event.get('type') == 'tool_use']
        try:
            actual = ast.dump(ast.parse(fixture.read_text()))
            correct = actual in [ast.dump(ast.parse(source)) for source in (
                'def square(x):\n    return x * x\n', 'def square(x):\n    return x ** 2\n')]
        except (SyntaxError, ValueError):
            correct = False
        successful = {tool['name'] for tool in tools if tool['status'] == 'completed'}
        retries = sum(event.get('type') == 'retry' for event in events)
        errors = sum(event.get('type') == 'error' for event in events)
        after = local_status()
        cache_hits = after.get('cache_requests', 0) - before.get('cache_requests', 0)
        cached_tokens = after.get('cached_tokens', 0) - before.get('cached_tokens', 0)
        reused = cache_hits > 0 and cached_tokens > 0 and after.get('prefix_calibration', {}).get('enabled') is True
        passed = (process.returncode == 0 and correct and {'read', 'edit'} <= successful and not retries
                  and not errors and after.get('guard_error') is None
                  and (not arguments.require_cache_reuse or reused))
        report = {'schema_version': 1, 'status': 'passed' if passed else 'rejected',
                  'launcher': 'alio', 'provider': 'alio/qwen3.5-9b-abliterated',
                  'opencode_version': subprocess.check_output(['opencode', '--version'], text=True).strip(),
                  'exit_code': process.returncode, 'tool_events': tools,
                  'edited_file_correct': correct, 'retry_count': retries, 'error_count': errors,
                  'elapsed_seconds': time.monotonic() - started,
                  'cache_hit_requests': cache_hits, 'cached_tokens': cached_tokens,
                  'reuse_required': arguments.require_cache_reuse, 'reuse_verified': reused,
                  'guard_error': after.get('guard_error'),
                  'scope': 'One disposable-file read and edit task with no thinking; AST verification without executing generated code.',
                  'limitations': ['Does not establish general coding quality or long-running stability.',
                                  'No claim of cache reuse for tool-heavy prompts above the calibrated prefix limit.']}
        (root / 'evidence/opencode-coding.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report))
        return int(not passed)


if __name__ == '__main__':
    raise SystemExit(main())
