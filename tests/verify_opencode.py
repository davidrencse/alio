import ast
import json
import subprocess
import tempfile
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent.parent
    with tempfile.TemporaryDirectory(prefix='alio-coding-verification-') as directory:
        fixture = Path(directory) / 'sample.py'
        fixture.write_text('def square(x):\n    return x + x\n')
        prompt = (f'Fix the bug in {fixture}. The square function must return x multiplied by x, '
                  'so square(3) returns 9. Read the file and update it using the edit tool. '
                  'Do not run any shell commands.')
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
        passed = process.returncode == 0 and correct and {'read', 'edit'} <= successful and not retries and not errors
        report = {'schema_version': 1, 'status': 'passed' if passed else 'rejected',
                  'launcher': 'alio', 'provider': 'alio/qwen3.5-9b-abliterated',
                  'opencode_version': subprocess.check_output(['opencode', '--version'], text=True).strip(),
                  'exit_code': process.returncode, 'tool_events': tools,
                  'edited_file_correct': correct, 'retry_count': retries, 'error_count': errors,
                  'scope': 'One disposable-file read and edit task with no thinking; AST verification without executing generated code.',
                  'limitations': ['Does not establish general coding quality or long-running stability.',
                                  'No claim of cache reuse for tool-heavy prompts above the calibrated prefix limit.']}
        (root / 'evidence/opencode-coding.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report))
        return int(not passed)


if __name__ == '__main__':
    raise SystemExit(main())
