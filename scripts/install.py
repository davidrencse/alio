import hashlib
import json
import os
import plistlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def install():
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root))
    from alio.configuration import migrate_installed
    if sys.platform != 'darwin':
        raise SystemExit('This verified installer supports macOS only. CUDA and other platforms remain experimental.')
    if not shutil.which('llama-server') or not shutil.which('opencode'):
        raise SystemExit('Install llama-server and OpenCode separately before installing ALIO. Nothing was downloaded.')
    destination = Path.home() / '.local/state/alio'
    destination.mkdir(parents=True, exist_ok=True, mode=0o700)
    destination.chmod(0o700)
    configuration = destination / 'opencode-managed.json'
    if not configuration.is_file():
        raise SystemExit('This release requires a locally verified model and provider configuration. Run discovery and admission before creating the service. No generic model is assumed compatible.')
    changed = migrate_installed(Path.home())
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
    launcher.write_text('#!/usr/bin/env python3\nimport sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path.home() / ".local/state/alio/runtime"))\nfrom alio.launcher import main\nraise SystemExit(main())\n')
    launcher.chmod(0o755)
    (destination / 'installed-files.json').write_text(json.dumps(manifest, indent=2) + '\n')
    plist = Path.home() / 'Library/LaunchAgents/local.alio.opencode.plist'
    if plist.exists():
        data = plistlib.loads(plist.read_bytes())
        data['ProgramArguments'][0] = sys.executable
        data['WorkingDirectory'] = str(destination / 'runtime')
        data['ThrottleInterval'] = 60
        data['KeepAlive'] = {'SuccessfulExit': False}
        data['ProcessType'] = 'Background'
        data['Umask'] = 0o077
        with tempfile.NamedTemporaryFile('wb', dir=plist.parent, delete=False) as stream:
            plistlib.dump(data, stream)
            path = Path(stream.name)
        os.replace(path, plist)
    print(f'Installed runtime snapshot; aligned {len(changed)} provider configurations. Run alio restart when inference is idle.')


if __name__ == '__main__':
    install()
