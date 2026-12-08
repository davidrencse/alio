import json
import os
import subprocess
from pathlib import Path


def git(root, *arguments):
    environment = os.environ.copy()
    environment['GIT_TERMINAL_PROMPT'] = '0'
    return subprocess.run(['git', *arguments], cwd=root, env=environment, check=True,
                          capture_output=True, text=True).stdout


def main():
    root = Path(__file__).resolve().parent.parent
    plan = json.loads((root / 'project/history-manifest.json').read_text())
    expected = 'redarmr <150967374+davidrencse@users.noreply.github.com>'
    authors = set(git(root, 'log', '--all', '--format=%an <%ae>|%cn <%ce>').splitlines())
    if authors != {expected + '|' + expected}:
        raise SystemExit('Author/committer identity audit failed. Nothing was pushed.')
    if git(root, 'status', '--porcelain').strip():
        raise SystemExit('Commit or preserve local changes before publishing. Nothing was pushed.')
    if git(root, 'remote', 'get-url', 'origin').strip() != plan['repository_url']:
        raise SystemExit('Origin does not match the authorized repository. Nothing was pushed.')
    try:
        git(root, 'push', '-u', 'origin', 'main')
        for stage in plan['stages']:
            git(root, 'push', 'origin', stage['branch'])
    except subprocess.CalledProcessError:
        raise SystemExit('Publishing failed. Authenticate command-line Git and rerun. No force push is used.')
    print('Published main and reconstructed feature branches without force.')
    print('Pull-request entries in the manifest are modeled history, not GitHub PR artifacts.')


if __name__ == '__main__':
    main()
