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

from . import adaptive, baseline, client, client_check, discovery, replay_check, service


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


def main() -> int:
    parser = argparse.ArgumentParser(prog="python3 -m alio")
    commands = parser.add_subparsers(dest="command", required=True)
    chat = commands.add_parser("chat")
    chat.add_argument("prompt", nargs="?")
    chat.add_argument("--port", type=int, default=8097)
    chat.add_argument("--key-file", type=Path, default=Path.home() / ".local/state/alio/opencode.key")
    chat.add_argument("--max-tokens", type=int, default=512)
    chat.add_argument("--timeout", type=float, default=180)
    chat.add_argument("--no-thinking", action="store_true")
    chat.add_argument("--show-reasoning", action="store_true")
    client_verification = commands.add_parser("client-check")
    client_verification.add_argument("--port", type=int, default=8097)
    client_verification.add_argument("--key-file", type=Path,
                                     default=Path.home() / ".local/state/alio/opencode.key")
    client_verification.add_argument("--output", type=Path)
    client_verification.add_argument("--long-prefix", action="store_true")
    replay_verification = commands.add_parser("replay-check")
    replay_verification.add_argument("--port", type=int, default=8097)
    replay_verification.add_argument("--key-file", type=Path,
                                     default=Path.home() / ".local/state/alio/opencode.key")
    replay_verification.add_argument("--output", type=Path)
    discover = commands.add_parser("discover")
    local_service = commands.add_parser("serve")
    local_service.add_argument("--model", required=True)
    local_service.add_argument("--port", type=int, default=8097)
    local_service.add_argument("--key-file", type=Path, required=True)
    local_service.add_argument("--status-log", type=Path, required=True)
    local_service.add_argument("--server", default="llama-server")
    benchmark = commands.add_parser("baseline")
    prefix = commands.add_parser("prefix-experiment")
    precision = commands.add_parser("cache-precision-experiment")
    speculation = commands.add_parser("speculation-experiment")
    microbatch = commands.add_parser("microbatch-experiment")
    controller = commands.add_parser("adaptive-experiment")
    controller.add_argument("--profile", choices=adaptive.PRESETS, default="balanced")
    controller.add_argument("--min-gain", type=float, help="minimum relative latency gain for the custom profile")
    for command in (benchmark, prefix, precision, controller, speculation, microbatch):
        command.add_argument("--model", required=True, help="local GGUF path or exact Ollama manifest tag")
    benchmark.add_argument("--context", type=int, help="configured context length; default is 32768")
    benchmark.add_argument("--near-capacity", action="store_true",
                           help="also measure a synthetic prompt that fills context except for generation and one token")
    for command in (discover, benchmark, prefix, precision, controller, speculation, microbatch):
        command.add_argument("--server", default="llama-server")
        command.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    try:
        if arguments.command == "replay-check":
            report = replay_check.execute(arguments.key_file, arguments.port)
            output(report, arguments.output)
            return int(report["status"] != "passed")
        if arguments.command == "client-check":
            report = client_check.execute(arguments.key_file, arguments.port, arguments.long_prefix)
            output(report, arguments.output)
            return int(report["status"] != "passed")
        if arguments.command == "chat":
            client.run(arguments.key_file, arguments.port, arguments.prompt, arguments.max_tokens,
                       not arguments.no_thinking, arguments.timeout, arguments.show_reasoning)
            return 0
        if arguments.command == "serve":
            if not 1024 <= arguments.port <= 65535:
                raise ValueError("Select a valid unprivileged loopback port")
            with inference_lock().open() as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as error:
                    raise ValueError("Another local ALIO service or inference experiment is active") from error
                service.serve(arguments.model, arguments.server, arguments.port, arguments.key_file,
                              log_file=arguments.status_log)
            return 0
        if arguments.command != "discover":
            with inference_lock().open() as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as error:
                    raise ValueError("An inference experiment is already running in this workspace") from error
                report = baseline.execute(arguments.model, arguments.server,
                                          getattr(arguments, "context", None),
                                          getattr(arguments, "near_capacity", False),
                                          experiment={"baseline": "methodology",
                                                      "prefix-experiment": "prefix_methodology",
                                                      "cache-precision-experiment": "precision_methodology",
                                                      "speculation-experiment": "speculation_methodology",
                                                      "microbatch-experiment": "microbatch_methodology",
                                                      "adaptive-experiment": "adaptive_methodology"}[arguments.command],
                                          objective=(adaptive.Objective.create(arguments.profile, arguments.min_gain)
                                                     if arguments.command == "adaptive-experiment" else None))
        else:
            report = discovery.discover(arguments.server)
        output(report, arguments.output)
    except (OSError, ValueError, KeyError, http.client.HTTPException, subprocess.TimeoutExpired) as error:
        message = str(error) if isinstance(error, ValueError) else type(error).__name__
        print(f"ALIO {arguments.command}: {message}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return int(report.get("status") == "rejected")


if __name__ == "__main__":
    raise SystemExit(main())
