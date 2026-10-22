from __future__ import annotations

import contextlib
import hmac
import http.client
import json
import math
import os
import re
import signal
import stat
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from . import baseline, discovery, gguf
from .llama_cpp import LlamaCpp, LlamaSession, ServerConfiguration, json_object, valid_tokens

MODEL_ID = "qwen3.5-9b-abliterated"
CONTEXT = 32768
GENERATION_LIMIT = 8192
REQUEST_BYTES = 1 << 20
RESPONSE_BYTES = 4 << 20
MIN_PREFIX = 2048
MAX_OPTIMIZED_PROMPT = 8192
SESSION_HEADERS = ("x-opencode-session-id", "x-opencode-session", "x-session-id")


def shared_prefix(previous: list[int], current: list[int]) -> int:
    count = 0
    for left, right in zip(previous, current):
        if left != right:
            break
        count += 1
    return count


def owner_from(headers: Any) -> str | None:
    session_ids = {value for header in SESSION_HEADERS for value in headers.get_all(header, [])}
    if len(session_ids) == 1:
        value = next(iter(session_ids))
        if re.fullmatch(r"[A-Za-z0-9_.:-]{1,160}", value):
            return value
    return None


def chat_request(body: dict[str, Any]) -> dict[str, Any]:
    if body.get("model") != MODEL_ID:
        raise ValueError("Unknown local model")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages or len(messages) > 512:
        raise ValueError("Supply a bounded list of chat messages")
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("Invalid chat message")
        content = message.get("content")
        if isinstance(content, list) and any(
            not isinstance(item, dict) or item.get("type") != "text" or not isinstance(item.get("text"), str)
            for item in content
        ):
            raise ValueError("The local model endpoint supports text chat only")
        if content is not None and not isinstance(content, (str, list)):
            raise ValueError("Invalid message content")
    if any(field in body for field in ("prompt", "cache_prompt", "id_slot", "n_predict", "chat_template",
                                       "lora", "media", "attachments", "cache_reuse")):
        raise ValueError("Unsupported native override on the chat endpoint")
    choices = body.get("n", 1)
    if type(choices) is not int or choices != 1:
        raise ValueError("The local endpoint supports one completion at a time")
    if type(body.get("stream", False)) is not bool:
        raise ValueError("Invalid streaming setting")
    limits = [body[name] for name in ("max_tokens", "max_completion_tokens") if name in body]
    if any(type(value) is not int or not 1 <= value <= GENERATION_LIMIT for value in limits):
        raise ValueError("Generation limit must be between 1 and 8192 tokens")
    if not limits:
        body["max_tokens"] = GENERATION_LIMIT
    return body


def prompt_tokens(native: LlamaSession, body: dict[str, Any]) -> list[int]:
    rendered = native.native_json("/apply-template", body).get("prompt")
    if not isinstance(rendered, str):
        raise ValueError("Native chat template did not render")
    tokens = native.native_json("/tokenize", {"content": rendered, "add_special": True,
                                               "parse_special": True}).get("tokens")
    if not valid_tokens(tokens):
        raise ValueError("Native tokenizer response was invalid")
    return tokens


def erase_slot(native: LlamaSession) -> None:
    result = native.native_json("/slots/0?action=erase", {})
    if result.get("id_slot") != 0 or type(result.get("n_erased")) is not int or result["n_erased"] < 0:
        raise ValueError("Native slot erasure was not confirmed")


def warmup_calibration(native: LlamaSession) -> dict[str, Any]:
    source = "def square(x):\n    return x * x\n\n"
    observations = []
    for expected_tokens in (2600, 7000):
        repetitions = expected_tokens * 16 // len(native.tokenize(source * 16, add_special=False))
        body = {
            "model": MODEL_ID, "max_tokens": 16, "temperature": 0, "seed": 42,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": source * repetitions +
                          "\nReply with exactly the word READY and no explanation."}],
        }
        tokens = prompt_tokens(native, body)
        if not MIN_PREFIX <= len(tokens) <= MAX_OPTIMIZED_PROMPT:
            return {"enabled": False, "reason": "calibration_prompt_outside_bounds"}
        measures = []
        for reuse in (False, True):
            response = native.native_json("/v1/chat/completions", {**body, "cache_prompt": reuse})
            message = response["choices"][0]["message"]
            timing = response["timings"]
            measures.append((message.get("content"), timing))
        cold, warm = measures
        valid = (
            isinstance(cold[0], str) and cold[0].strip().upper() == "READY" and cold[0] == warm[0] and
            cold[1]["cache_n"] == 0 and 0 < warm[1]["cache_n"] <= len(tokens) and
            cold[1]["prompt_n"] == warm[1]["prompt_n"] + warm[1]["cache_n"] == len(tokens) and
            warm[1]["prompt_ms"] < cold[1]["prompt_ms"] * 0.85
        )
        observations.append({"prompt_tokens": len(tokens), "cached_tokens": warm[1]["cache_n"],
                             "cold_prefill_ms": cold[1]["prompt_ms"],
                             "cached_prefill_ms": warm[1]["prompt_ms"], "passed": valid})
        erase_slot(native)
    return {"enabled": all(row["passed"] for row in observations), "cases": observations}


class ServiceState:
    def __init__(self, native: LlamaSession, api_key: str, calibration: dict[str, Any],
                 startup: dict[str, Any], monitor: dict[str, Any]) -> None:
        self.native = native
        self.api_key = api_key
        self.calibration = calibration
        self.startup = startup
        self.monitor = monitor
        self.busy = threading.Lock()
        self.admitted_requests = threading.BoundedSemaphore(3)
        self.owner: str | None = None
        self.tokens: list[int] = []
        self.dirty = False
        self.completed = 0
        self.cache_requests = 0
        self.cached_tokens = 0
        self.scoped_requests = 0
        self.active_request: dict[str, Any] | None = None
        self.last_request: dict[str, Any] | None = None

    def prepare(self, body: dict[str, Any], owner: str | None) -> tuple[list[int], int]:
        if self.dirty and (owner is None or owner != self.owner or not self.tokens):
            erase_slot(self.native)
            self.dirty = False
        tokens = prompt_tokens(self.native, body) if owner and self.calibration["enabled"] else []
        common = shared_prefix(self.tokens, tokens) if owner and owner == self.owner else 0
        validated_max = max((case["prompt_tokens"] for case in self.calibration.get("cases", [])), default=0)
        reusable = common if MIN_PREFIX <= common and len(tokens) <= validated_max else 0
        self.owner = None
        self.tokens = []
        self.dirty = True
        body["cache_prompt"] = reusable > 0
        return tokens, reusable

    def finish(self, owner: str | None, tokens: list[int], reusable: int,
               timings: dict[str, Any]) -> None:
        cached = timings.get("cache_n")
        valid = type(cached) is int and 0 <= cached <= reusable
        if valid:
            self.owner = owner
            self.tokens = tokens
        elif reusable:
            self.calibration = {**self.calibration, "enabled": False, "reason": "invalid_native_cache_counter"}
        self.completed += 1
        self.scoped_requests += int(owner is not None)
        self.cache_requests += int(reusable > 0)
        self.cached_tokens += cached if valid else 0

    def status(self) -> dict[str, Any]:
        return {
            "model": MODEL_ID, "context_tokens": CONTEXT,
            "ready": self.native.process.poll() is None and not self.monitor.get("error"),
            "startup": self.startup, "prefix_calibration": self.calibration,
            "completed_requests": self.completed, "scoped_requests": self.scoped_requests,
            "cache_requests": self.cache_requests, "cached_tokens": self.cached_tokens,
            "guard_error": self.monitor.get("error"),
            "active_request": self.active_request, "last_request": self.last_request,
        }


def request_handler(state: ServiceState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def setup(self) -> None:
            self.request.settimeout(15)
            super().setup()

        def log_message(self, format: str, *args: Any) -> None:
            return

        def send_json(self, status: int, value: dict[str, Any]) -> None:
            data = json.dumps(value, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)

        def fail(self, status: int, message: str) -> None:
            self.send_json(status, {"error": {"message": message, "type": "alio_error", "code": status}})

        def authenticated(self) -> bool:
            header = self.headers.get("Authorization", "").encode("utf-8")
            if hmac.compare_digest(header, b"Bearer " + state.api_key.encode("ascii")):
                return True
            self.fail(401, "Local ALIO authentication required")
            return False

        def do_GET(self) -> None:
            if not self.authenticated():
                return
            status = state.status()
            if self.path == "/health":
                self.send_json(200 if status["ready"] else 503, {"status": "ok" if status["ready"] else "unavailable"})
            elif self.path == "/alio/status":
                self.send_json(200, status)
            elif self.path == "/v1/models" and status["ready"]:
                self.send_json(200, {"object": "list", "data": [
                    {"id": MODEL_ID, "object": "model", "owned_by": "alio", "created": 0}]})
            elif self.path == "/v1/models":
                self.fail(503, "ALIO backend is unavailable")
            else:
                self.fail(404, "Unknown ALIO endpoint")

        def do_POST(self) -> None:
            if not self.authenticated():
                return
            if self.path != "/v1/chat/completions":
                self.fail(404, "Unknown ALIO endpoint")
                return
            if not state.status()["ready"]:
                self.fail(503, "ALIO backend is unavailable")
                return
            lengths = self.headers.get_all("Content-Length", [])
            if (len(lengths) != 1 or not re.fullmatch(r"[0-9]{1,8}", lengths[0]) or
                    self.headers.get("Transfer-Encoding") is not None):
                self.fail(400, "Expected one bounded Content-Length")
                return
            size = int(lengths[0])
            if not 0 < size <= REQUEST_BYTES:
                self.fail(413, "Request body exceeds the local limit")
                return
            if not state.admitted_requests.acquire(blocking=False):
                self.fail(429, "The bounded local request queue is full")
                return
            if not state.busy.acquire(timeout=60):
                state.admitted_requests.release()
                self.fail(503, "Timed out waiting for the local inference slot")
                return
            try:
                try:
                    body = chat_request(json_object(self.rfile.read(size)))
                except ValueError as error:
                    self.fail(400, str(error))
                    return
                except TimeoutError:
                    self.fail(408, "Timed out reading the request")
                    return
                owner = owner_from(self.headers)
                state.active_request = {
                    "started_at": time.monotonic(),
                    "body_bytes": size,
                    "stream": body.get("stream") is True,
                    "max_tokens": body.get("max_tokens", body.get("max_completion_tokens")),
                    "message_count": len(body["messages"]),
                    "body_fields": sorted(body),
                    "stop_count": len(body.get("stop", [])) if isinstance(body.get("stop", []), list) else None,
                    "template_thinking": body.get("chat_template_kwargs", {}).get("enable_thinking")
                    if isinstance(body.get("chat_template_kwargs"), dict) else None,
                    "temperature": body.get("temperature"),
                    "reasoning_effort": body.get("reasoning_effort"),
                    "tool_count": len(body.get("tools", [])) if isinstance(body.get("tools", []), list) else -1,
                    "owner_present": owner is not None,
                    "session_header_names": sorted(header.lower() for header in SESSION_HEADERS
                                                    if self.headers.get_all(header)),
                }
                sent = False
                try:
                    tokens, cache = state.prepare(body, owner)
                    with contextlib.closing(state.native.native_connection()) as connection:
                        response = state.native.native_request(connection, self.path, body)
                        if response.status != 200:
                            self.fail(response.status, "The local model could not complete this request")
                            return
                        if response.headers.get_content_type() == "text/event-stream":
                            self.send_response(200)
                            self.send_header("Content-Type", "text/event-stream")
                            self.send_header("Connection", "close")
                            self.end_headers()
                            sent = True
                            timings = self.relay(response)
                        else:
                            data = response.read(RESPONSE_BYTES + 1)
                            if len(data) > RESPONSE_BYTES:
                                raise ValueError("Native response exceeded the configured limit")
                            reply = json_object(data)
                            timings = reply.get("timings", {})
                            sent = True
                            self.send_json(200, reply)
                    state.finish(owner, tokens, cache, timings if isinstance(timings, dict) else {})
                    state.last_request = {
                        "elapsed_seconds": round(time.monotonic() - state.active_request["started_at"], 3),
                        "request_fields": state.active_request["body_fields"],
                        "stop_count": state.active_request["stop_count"],
                        "template_thinking": state.active_request["template_thinking"],
                        "temperature": state.active_request["temperature"],
                        "native_prompt_tokens": timings.get("prompt_n"),
                        "native_cached_tokens": timings.get("cache_n"),
                        "native_prompt_ms": timings.get("prompt_ms"),
                        "native_decode_ms": timings.get("predicted_ms"),
                        "response_streamed": body.get("stream") is True,
                        "stream_content_bytes": timings.get("stream_content_bytes"),
                        "stream_reasoning_bytes": timings.get("stream_reasoning_bytes"),
                        "stream_tool_call_count": timings.get("stream_tool_call_count"),
                        "finish_reason": timings.get("finish_reason"),
                    }
                except (OSError, ValueError, http.client.HTTPException):
                    state.owner = None
                    state.tokens = []
                    state.dirty = True
                    if not sent:
                        self.fail(502, "Local inference was interrupted")
            finally:
                state.active_request = None
                state.busy.release()
                state.admitted_requests.release()

        def relay(self, response: http.client.HTTPResponse) -> dict[str, Any]:
            timings: dict[str, Any] = {"stream_content_bytes": 0, "stream_reasoning_bytes": 0,
                                      "stream_tool_call_count": 0}
            total = 0
            while line := response.readline(REQUEST_BYTES + 1):
                total += len(line)
                if len(line) > REQUEST_BYTES or total > RESPONSE_BYTES:
                    raise ValueError("Native stream exceeded the response limit")
                self.wfile.write(line)
                if line.startswith(b"data:"):
                    content = line[5:].strip()
                    if content == b"[DONE]":
                        self.wfile.write(b"\n")
                        return timings
                    event = json_object(content)
                    choices = event.get("choices", [])
                    if choices and isinstance(choices[0], dict):
                        delta = choices[0].get("delta", {})
                        if isinstance(delta, dict):
                            text = delta.get("content")
                            reasoning = delta.get("reasoning_content")
                            calls = delta.get("tool_calls", [])
                            timings["stream_content_bytes"] += (
                                len(text.encode()) if isinstance(text, str) else 0)
                            timings["stream_reasoning_bytes"] += (
                                len(reasoning.encode()) if isinstance(reasoning, str) else 0)
                            timings["stream_tool_call_count"] = max(
                                timings["stream_tool_call_count"], len(calls) if isinstance(calls, list) else 0)
                        reason = choices[0].get("finish_reason")
                        if isinstance(reason, str):
                            timings["finish_reason"] = reason
                    timing = event.get("timings")
                    if isinstance(timing, dict):
                        timings.update(timing)
            raise ValueError("Native stream ended before completion")

    return Handler


class LocalServer(ThreadingHTTPServer):
    request_queue_size = 4

    def __init__(self, port: int, handler: type[BaseHTTPRequestHandler]) -> None:
        super().__init__(("127.0.0.1", port), handler)
        self.connections = threading.BoundedSemaphore(8)

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self.connections.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.connections.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.connections.release()

    def handle_error(self, request: Any, client_address: Any) -> None:
        return


