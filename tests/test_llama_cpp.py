import io
import json
import unittest
from email.message import Message
from pathlib import Path
from unittest.mock import patch

from alio.baseline import MIB, WORKSPACE, attention_bytes
from alio.llama_cpp import CapabilityError, LlamaCpp, LlamaSession, Sampling, ServerConfiguration


class Stream:
    status = 200

    def __init__(self, events):
        self.headers = Message()
        self.headers["Content-Type"] = "text/event-stream"
        self.body = io.BytesIO(b"".join(
            b"data: " + json.dumps(event).encode() + b"\n\n" for event in events))

    def readline(self, limit):
        return self.body.readline(limit)


