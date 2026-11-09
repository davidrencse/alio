import io
import json
import unittest
from email.message import Message
from pathlib import Path
from unittest.mock import patch

from alio.baseline import MIB, WORKSPACE, attention_bytes
from alio.llama_cpp import CapabilityError, LlamaCpp, LlamaSession, Sampling, ServerConfiguration


