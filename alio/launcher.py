from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


def invocation(arguments: list[str]) -> list[str]:
    if arguments and arguments[0] == 'resume':
        if len(arguments) > 2:
            raise ValueError('Use alio resume [session-id]')
        if len(arguments) == 2 and not re.fullmatch(r'ses_[A-Za-z0-9_\-]{1,160}', arguments[1]):
            raise ValueError('Supply a session ID from alio session list')
        arguments = ['--session', arguments[1]] if len(arguments) == 2 else ['--continue']
    elif arguments and arguments[0] in ('new', 'reset', 'clear'):
        if len(arguments) != 1:
            raise ValueError('Use alio new to open a fresh session')
        arguments = []
    options = arguments[:arguments.index('--')] if '--' in arguments else arguments
    explicit_server = any(argument in ('--standalone', '--server') or argument.startswith('--server=')
                          for argument in options)
    return ['opencode', *([] if explicit_server else ['--standalone']), *arguments]


def main() -> int:
    arguments = sys.argv[1:]
    if arguments and arguments[0] in ('help', '--help', '-h'):
        print('alio                  Open the ALIO model and session dashboard')
        print('alio tui              Open the ALIO dashboard')
        print('alio open             Open OpenCode directly')
        print('alio resume [id]      Resume the latest or a named OpenCode session')
        print('alio new              Open a fresh OpenCode session')
        print('alio models           List models available to OpenCode')
        print('alio terminal [text]  Use the minimal terminal client with no thinking')
        print('alio verify           Run the scoped synthetic terminal verification')
        print('alio status           Show local service health without conversation content')
        print('alio restart          Restart an idle local service')
        print('OpenCode uses a private server so model selection is honored. Explicit --server overrides it.')
        print('Other arguments are passed to OpenCode. Use /models inside OpenCode to switch models.')
        return 0
    if arguments and arguments[0] in ('terminal', 'verify'):
        from .__main__ import main as engine_main
        sys.argv = ['alio', 'chat', '--no-thinking', *arguments[1:]] if arguments[0] == 'terminal' else [
            'alio', 'client-check', *arguments[1:]]
        return engine_main()
    if arguments in (['status'], ['restart']):
        import json
        from .tui import local_status
        status = local_status()
        if arguments == ['status']:
            print(json.dumps(status, indent=2))
            return int(not status.get('ready'))
        if status.get('active_request'):
            print('ALIO is serving a request. Cancel it before restarting.', file=sys.stderr)
            return 1
        try:
            return subprocess.run(['launchctl', 'kickstart', '-k',
                                   f'gui/{os.getuid()}/local.alio.opencode'], check=False).returncode
        except OSError:
            print('The installed macOS user service could not be restarted.', file=sys.stderr)
            return 1
    executable = shutil.which('opencode')
    config = Path.home() / '.local/state/alio/opencode-managed.json'
    if executable is None or not config.is_file():
        print('ALIO: OpenCode or the installed ALIO provider configuration is unavailable', file=sys.stderr)
        return 1
    try:
        if not arguments or arguments == ['tui']:
            from .tui import run
            selected = run()
            if selected is None:
                return 0
            arguments, config = selected
        elif arguments == ['open']:
            arguments = []
        command = invocation(arguments)
    except (OSError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 1
    os.environ['OPENCODE_CONFIG'] = str(config)
    command[0] = executable
    try:
        os.execv(executable, command)
    except OSError:
        print('ALIO could not start OpenCode. Check that its executable is available.', file=sys.stderr)
        return 1
    return 1
