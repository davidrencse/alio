import json
import unittest
from pathlib import Path

from alio.baseline import WORKSPACE
from alio.llama_cpp import NgramDraft, ServerConfiguration, parse_speculation_counters
from alio.speculation import assess, reproduced, request_counters


