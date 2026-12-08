from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .service import CONTEXT, GENERATION_LIMIT, MODEL_ID


def align_provider(document: dict[str, Any]) -> bool:
    model = document.get('providers', {}).get('alio', {}).get('models', {}).get(MODEL_ID)
    if not isinstance(model, dict):
        return False
    limits = model.setdefault('limit', {})
    limits.update({'context': CONTEXT, 'input': CONTEXT - GENERATION_LIMIT, 'output': GENERATION_LIMIT})
    model.setdefault('compatibility', {})['maxTokensField'] = 'max_tokens'
    body = model.get('body', {})
    if not isinstance(body, dict):
        raise ValueError('ALIO provider body must be an object')
    body.pop('max_tokens', None)
    body.pop('max_completion_tokens', None)
    if document.get('model') == 'alio/' + MODEL_ID:
        compaction = document.setdefault('compaction', {})
        if not isinstance(compaction, dict):
            raise ValueError('Compaction configuration must be an object')
        compaction.setdefault('buffer', 8192)
        keep = compaction.setdefault('keep', {})
        if not isinstance(keep, dict):
            raise ValueError('Compaction keep configuration must be an object')
        keep.setdefault('tokens', 4096)
    return True


def migrate(path: Path) -> bool:
    if path.is_symlink():
        raise ValueError('Provider configuration must be a regular local file')
    original = path.read_text()
    document = json.loads(original)
    if not isinstance(document, dict):
        raise ValueError('Provider configuration must contain an object')
    if not align_provider(document):
        return False
    content = json.dumps(document, indent=2) + '\n'
    if content == original:
        return False
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    return True


def migrate_installed(home: Path) -> list[str]:
    state = home / '.local/state/alio'
    candidates = [home / '.config/opencode/opencode.json', *(
        state / name for name in ('opencode-managed.json', 'opencode-selection.json',
                                 'opencode-provider.json', 'opencode-trial.json'))]
    return [str(path) for path in candidates if path.is_file() and migrate(path)]
