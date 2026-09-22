from __future__ import annotations

import contextlib
import http.client
import json
import math
import os
import re
import secrets
import signal
import socket
import subprocess
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, BinaryIO

from . import discovery


class CapabilityError(ValueError):
    pass


class BackendFailure(ValueError):
    pass


@dataclass(frozen=True)
class Sampling:
    temperature: float
    seed: int
    ignore_eos: bool


