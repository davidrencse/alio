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


@dataclass(frozen=True)
class NgramDraft:
    lookup_tokens: int
    draft_tokens: int

    def __post_init__(self) -> None:
        if type(self.lookup_tokens) is not int or type(self.draft_tokens) is not int or not (
                2 <= self.lookup_tokens <= self.draft_tokens <= 16):
            raise ValueError("N-gram speculation requires a bounded lookup and draft length")


