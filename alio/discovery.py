from __future__ import annotations

import datetime
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

MIB = 1 << 20


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


