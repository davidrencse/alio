from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .service import CONTEXT, GENERATION_LIMIT, MODEL_ID


def object_field(document: dict[str, Any], name: str) -> dict[str, Any]:
    value = document.get(name, {})
    if not isinstance(value, dict):
        raise ValueError(f'Configuration field {name} must be an object')
    return value


def align_provider(document: dict[str, Any]) -> bool:
    models = object_field(object_field(object_field(document, 'providers'), 'alio'), 'models')
    if MODEL_ID not in models:
        return False
    model = models[MODEL_ID]
    if not isinstance(model, dict):
        raise ValueError('ALIO model configuration must be an object')
    limits = object_field(model, 'limit')
    compatibility = object_field(model, 'compatibility')
    body = object_field(model, 'body')
    compaction = None
    keep = None
    if document.get('model') == 'alio/' + MODEL_ID:
        compaction = object_field(document, 'compaction')
        keep = object_field(compaction, 'keep')
    limits.update({'context': CONTEXT, 'input': CONTEXT - GENERATION_LIMIT, 'output': GENERATION_LIMIT})
    model['limit'] = limits
    compatibility['maxTokensField'] = 'max_tokens'
    model['compatibility'] = compatibility
    body.pop('max_tokens', None)
    body.pop('max_completion_tokens', None)
    if compaction is not None and keep is not None:
        compaction.setdefault('buffer', 8192)
        keep.setdefault('tokens', 4096)
        compaction['keep'] = keep
        document['compaction'] = compaction
    return True


def replacement(path: Path) -> tuple[bytes, bytes] | None:
    if path.is_symlink() or not path.is_file():
        raise ValueError('Provider configuration must be a regular local file')
    original = path.read_bytes()
    document = json.loads(original)
    if not isinstance(document, dict):
        raise ValueError('Provider configuration must contain an object')
    if not align_provider(document):
        return None
    content = (json.dumps(document, indent=2, allow_nan=False) + '\n').encode()
    return (original, content) if content != original else None


def replace_private(path: Path, content: bytes, mode: int = 0o600) -> None:
    with tempfile.NamedTemporaryFile('wb', dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            os.fchmod(stream.fileno(), mode)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def migrate(path: Path) -> bool:
    change = replacement(path)
    if change is None:
        return False
    replace_private(path, change[1])
    return True


def migrate_installed(home: Path) -> list[str]:
    state = home / '.local/state/alio'
    candidates = [home / '.config/opencode/opencode.json', *(
        state / name for name in ('opencode-managed.json', 'opencode-selection.json',
                                 'opencode-provider.json', 'opencode-trial.json'))]
    changes = [(path, change) for path in candidates if path.exists() or path.is_symlink()
               if (change := replacement(path)) is not None]
    written = []
    try:
        for path, (original, content) in changes:
            replace_private(path, content)
            written.append((path, original))
    except OSError:
        for path, original in reversed(written):
            replace_private(path, original)
        raise
    return [str(path) for path, _ in changes]
