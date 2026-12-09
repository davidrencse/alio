from __future__ import annotations

import contextlib
import http.client
import json
import secrets
import stat
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .service import GENERATION_LIMIT, MODEL_ID, REQUEST_BYTES, RESPONSE_BYTES


@dataclass(frozen=True)
class Completion:
    text: str
    reasoning: str
    finish_reason: str
    elapsed_seconds: float
    first_text_seconds: float | None
    timings: dict[str, Any]


class TerminalClient:
    def __init__(self, key_file: Path, port: int = 8097, timeout: float = 180) -> None:
        if not 1024 <= port <= 65535 or not 0 < timeout <= 600:
            raise ValueError("Invalid local endpoint port or timeout")
        info = key_file.stat()
        if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077:
            raise ValueError("The local key file must have private permissions")
        self.key = key_file.read_text().strip()
        if not self.key or len(self.key) > 128 or not self.key.isascii():
            raise ValueError("Invalid local authentication key")
        self.port = port
        self.timeout = timeout
        self.session = secrets.token_hex(24)

    def complete(self, messages: list[dict[str, Any]], *, max_tokens: int = 512,
                 thinking: bool = True, on_text: Callable[[str], None] | None = None,
                 on_reasoning: Callable[[str], None] | None = None,
                 prefix_validation: str = "auto") -> Completion:
        if prefix_validation not in ("auto", "full"):
            raise ValueError("Prefix validation mode must be auto or full")
        if type(max_tokens) is not int or not 1 <= max_tokens <= GENERATION_LIMIT:
            raise ValueError("Generation limit must be between 1 and 8192")
        body = json.dumps({"model": MODEL_ID, "messages": messages, "stream": True,
                           "max_tokens": max_tokens, "temperature": 0, "seed": 42,
                           "chat_template_kwargs": {"enable_thinking": thinking},
                           "stream_options": {"include_usage": True}}).encode()
        if len(body) > REQUEST_BYTES:
            raise ValueError("Conversation exceeds the local request size limit")
        started = time.monotonic()
        text: list[str] = []
        reasoning: list[str] = []
        finish = None
        first = None
        timings: dict[str, Any] = {}
        total = 0
        with contextlib.ExitStack() as resources:
            connection = resources.enter_context(contextlib.closing(http.client.HTTPConnection(
                "127.0.0.1", self.port, timeout=self.timeout)))
            connection.request("POST", "/v1/chat/completions", body, {
                "Authorization": "Bearer " + self.key, "Content-Type": "application/json",
                "x-session-id": self.session, "x-alio-prefix-validation": prefix_validation})
            response = resources.enter_context(contextlib.closing(connection.getresponse()))
            if response.status != 200:
                raise ValueError(f"Local endpoint returned HTTP {response.status}")
            if response.headers.get_content_type() != "text/event-stream":
                raise ValueError("Expected a streamed local response")
            while True:
                remaining = self.timeout - (time.monotonic() - started)
                if remaining <= 0:
                    raise TimeoutError("Local generation exceeded its deadline")
                if connection.sock is not None:
                    connection.sock.settimeout(remaining)
                line = response.readline(REQUEST_BYTES + 1)
                if not line:
                    raise ValueError("Local stream ended without a completion marker")
                total += len(line)
                if len(line) > REQUEST_BYTES or total > RESPONSE_BYTES:
                    raise ValueError("Local stream exceeded the response limit")
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                try:
                    event = json.loads(data)
                except (ValueError, UnicodeError) as error:
                    raise ValueError("Invalid local stream event") from error
                if not isinstance(event, dict) or "error" in event:
                    raise ValueError("Local generation reported an invalid event or error")
                if isinstance(event.get("timings"), dict):
                    timings.update(event["timings"])
                for choice in event.get("choices", []):
                    delta = choice.get("delta", {})
                    chunk = delta.get("content")
                    thought = delta.get("reasoning_content")
                    if isinstance(chunk, str) and chunk:
                        if first is None:
                            first = time.monotonic() - started
                        text.append(chunk)
                        if on_text:
                            on_text(chunk)
                    if isinstance(thought, str) and thought:
                        reasoning.append(thought)
                        if on_reasoning:
                            on_reasoning(thought)
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]
        if finish not in ("stop", "length"):
            raise ValueError("Local response has no supported finish reason")
        if not "".join(text).strip():
            raise ValueError("Local model returned an empty answer")
        return Completion("".join(text), "".join(reasoning), finish,
                          time.monotonic() - started, first, timings)


def run(key_file: Path, port: int, prompt: str | None, max_tokens: int,
        thinking: bool, timeout: float, show_reasoning: bool) -> None:
    client = TerminalClient(key_file.expanduser(), port, timeout)
    messages: list[dict[str, Any]] = []
    interactive = prompt is None and sys.stdin.isatty()
    if prompt is None and not interactive:
        prompt = sys.stdin.read(REQUEST_BYTES + 1)
    while True:
        if interactive:
            try:
                prompt = input("you> ")
            except EOFError:
                return
            if prompt.strip() in ("/quit", "/exit"):
                return
            if prompt.strip() == "/new":
                messages.clear()
                client.session = secrets.token_hex(24)
                continue
        if not prompt or not prompt.strip():
            if interactive:
                continue
            raise ValueError("Supply a nonempty prompt")
        candidate = [*messages, {"role": "user", "content": prompt}]
        def emit(chunk: str) -> None:
            print(chunk, end="", flush=True)
        def thought(chunk: str) -> None:
            print(chunk, end="", file=sys.stderr, flush=True)
        result = client.complete(candidate, max_tokens=max_tokens, thinking=thinking,
                                 on_text=emit, on_reasoning=thought if show_reasoning else None)
        print()
        print(json.dumps({"elapsed_seconds": round(result.elapsed_seconds, 3),
                          "first_text_seconds": round(result.first_text_seconds, 3)
                          if result.first_text_seconds is not None else None,
                          "finish_reason": result.finish_reason,
                          "timings": result.timings}), file=sys.stderr)
        if not interactive:
            return
        assistant: dict[str, Any] = {"role": "assistant", "content": result.text}
        if result.reasoning:
            assistant["reasoning_content"] = result.reasoning
        messages = [*candidate, assistant]
