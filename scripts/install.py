import hashlib
import json
import os
import plistlib
import shutil
import sys
import tempfile
from pathlib import Path


def preflight(root: Path, destination: Path, plist: Path) -> bytes | None:
    for source in (root / 'alio').glob('*.py'):
        compile(source.read_text(), str(source), 'exec')
    for relative in ('project/verification.json', 'evidence/m4-microbatch.json'):
        if not isinstance(json.loads((root / relative).read_text()), dict):
            raise ValueError('Required runtime evidence must contain an object')
    if not plist.exists() and not plist.is_symlink():
        return None
    if plist.is_symlink():
        raise ValueError('LaunchAgent must be a regular local file')
    data = plistlib.loads(plist.read_bytes())
    if not isinstance(data, dict):
        raise ValueError('LaunchAgent must contain a dictionary')
    arguments = data.get('ProgramArguments')
    if not isinstance(arguments, list) or not arguments or not all(isinstance(arg, str) for arg in arguments):
        raise ValueError('LaunchAgent needs a valid executable argument list')
    module_arguments = arguments[1:]
    if module_arguments[:1] == ['-B']:
        module_arguments = module_arguments[1:]
    if data.get('Label') != 'local.alio.opencode' or module_arguments[:3] != ['-m', 'alio', 'serve']:
        raise ValueError('LaunchAgent must describe the installed ALIO service')
    data['ProgramArguments'][0] = sys.executable
    data['WorkingDirectory'] = str(destination / 'runtime')
    data['ThrottleInterval'] = 60
    data['KeepAlive'] = {'SuccessfulExit': False}
    data['ProcessType'] = 'Background'
    data['Umask'] = 0o077
    return plistlib.dumps(data)


def install():
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root))
    from alio.configuration import migrate_installed, replace_private
    if sys.platform != 'darwin':
        raise SystemExit('This verified installer supports macOS only. CUDA and other platforms remain experimental.')
    if not shutil.which('llama-server') or not shutil.which('opencode'):
        raise SystemExit('Install llama-server and OpenCode separately before installing ALIO. Nothing was downloaded.')
    destination = Path.home() / '.local/state/alio'
    plist = Path.home() / 'Library/LaunchAgents/local.alio.opencode.plist'
    agent_data = preflight(root, destination, plist)
    destination.mkdir(parents=True, exist_ok=True, mode=0o700)
    destination.chmod(0o700)
    configuration = destination / 'opencode-managed.json'
    if not configuration.is_file():
        raise SystemExit('This release requires a locally verified model and provider configuration. Run discovery and admission before creating the service. No generic model is assumed compatible.')
    with tempfile.TemporaryDirectory(prefix='alio-stage-', dir=destination) as temporary:
        stage = Path(temporary)
        for directory in ('alio', 'project', 'evidence'):
            (stage / directory).mkdir()
        for source in (root / 'alio').glob('*.py'):
            shutil.copy2(source, stage / 'alio' / source.name)
        for relative in ('project/verification.json', 'evidence/m4-microbatch.json'):
            shutil.copy2(root / relative, stage / relative)
        manifest = {str(path.relative_to(stage)): hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in stage.rglob('*') if path.is_file()}
        changed = migrate_installed(Path.home())
        current = destination / 'runtime'
        previous = destination / 'runtime.previous'
        if previous.exists():
            shutil.rmtree(previous)
        if current.exists():
            os.replace(current, previous)
        try:
            os.replace(stage, current)
        except OSError:
            if previous.exists():
                os.replace(previous, current)
            raise
    launcher = Path.home() / '.local/bin/alio'
    launcher.parent.mkdir(parents=True, exist_ok=True)
    replace_private(launcher, b'#!/usr/bin/env python3\nimport sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path.home() / ".local/state/alio/runtime"))\nfrom alio.launcher import main\nraise SystemExit(main())\n', mode=0o755)
    replace_private(destination / 'installed-files.json', (json.dumps(manifest, indent=2) + '\n').encode())
    if agent_data is not None:
        replace_private(plist, agent_data)
    print(f'Installed runtime snapshot; aligned {len(changed)} provider configurations. Run alio restart when inference is idle.')


if __name__ == '__main__':
    install()
