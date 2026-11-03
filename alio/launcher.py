from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


def invocation(arguments: list[str]) -> list[str]:
    if arguments and arguments[0] == 'resume':
        if len(arguments) > 2:
            raise ValueError('Use alio resume [session-id]')
        return ['opencode', '--session', arguments[1]] if len(arguments) == 2 else ['opencode', '--continue']
    if arguments and arguments[0] in ('new', 'reset', 'clear'):
        if len(arguments) != 1:
            raise ValueError('Use alio new to open a fresh session')
        return ['opencode']
    return ['opencode', *arguments]


