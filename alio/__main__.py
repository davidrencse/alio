from __future__ import annotations

import argparse
import fcntl
import http.client
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from . import adaptive, baseline, client, client_check, discovery, service


def output(report: dict[str, Any], path: Path | None) -> None:
    content = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if path is None:
        sys.stdout.write(content)
        return
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def inference_lock() -> Path:
    shared = Path.home() / ".local" / "state" / "alio" / "process.lock"
    return shared if shared.is_file() else baseline.CONTRACT


