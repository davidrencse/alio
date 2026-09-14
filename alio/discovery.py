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


def capture(*argv: str, timeout: int = 8, include_stderr: bool = False) -> str:
    executable = shutil.which(argv[0])
    if executable is None:
        raise OSError(f"Missing executable: {argv[0]}")
    result = subprocess.run([executable, *argv[1:]], capture_output=True,
                            text=True, timeout=timeout, env=process_environment())
    if result.returncode:
        raise OSError(f"{Path(argv[0]).name} exited with status {result.returncode}")
    return result.stdout + result.stderr if include_stderr else result.stdout


def process_environment() -> dict[str, str]:
    return {"PATH": os.defpath + ":/opt/homebrew/bin:/usr/local/bin",
            "HOME": str(Path.home()), "LC_ALL": "C"}


def probe(*argv: str, timeout: int = 8, include_stderr: bool = False) -> str | None:
    try:
        return capture(*argv, timeout=timeout, include_stderr=include_stderr)
    except (OSError, subprocess.TimeoutExpired):
        return None


def sysctl(name: str) -> str | None:
    output = probe("/usr/sbin/sysctl", "-n", name)
    return output.strip() if output is not None else None


def integer(value: str | None) -> int | None:
    return int(value) if value is not None and value.isdecimal() else None


def observed(pattern: str, content: str | None) -> int | None:
    match = re.search(pattern, content or "", re.M)
    return int(match[1]) if match else None


def pressure() -> dict[str, int | None]:
    vm_stats = probe("/usr/bin/vm_stat")
    return {
        "darwin_pressure_level": integer(sysctl("kern.memorystatus_vm_pressure_level")),
        "swapouts_pages": observed(r"^Swapouts:\s+(\d+)\.", vm_stats),
        "swapins_pages": observed(r"^Swapins:\s+(\d+)\.", vm_stats),
        "vm_page_bytes": observed(r"page size of (\d+) bytes", vm_stats),
        "wired_pages": observed(r"^Pages wired down:\s+(\d+)\.", vm_stats),
        "compressor_pages": observed(r"^Pages occupied by compressor:\s+(\d+)\.", vm_stats),
    }


def thermal() -> dict[str, Any]:
    output = probe("/usr/bin/pmset", "-g", "therm")
    return {"source": "pmset -g therm", "thermal_warning_level": observed(
        r"(?:Thermal warning level|Thermal_Level)\s*[:=]\s*(\d+)", output),
        "cpu_speed_limit_percent": observed(r"CPU_Speed_Limit\s*=\s*(\d+)", output),
        "no_thermal_warning_recorded": ("No thermal warning level has been recorded" in output
                                        if output is not None else None)}


def runtime_version(name: str) -> dict[str, Any] | None:
    path = shutil.which(name)
    if path is None:
        return None
    output = probe(path, "--version", include_stderr=True)
    lines = [line for line in (output or "").splitlines()
             if line.startswith(("version:", "built with ", "ollama version is "))]
    return {"version": "\n".join(lines) or None}


def devices(output: str | None) -> list[dict[str, Any]]:
    found = []
    for match in re.finditer(r"^\s+(\S+): (.+) \((\d+) MiB, (\d+) MiB free\)$", output or "", re.M):
        name, description, capacity, free = match.groups()
        metal = name.startswith("MTL")
        found.append({"id": name, "name": description, "api": "Metal" if metal else name,
                      "memory_kind": "unified" if metal and platform.machine() == "arm64"
                      and platform.system() == "Darwin" else None,
                      "reported_capacity_mib": int(capacity), "reported_free_mib": int(free),
                      "source": "llama-server --list-devices"})
    return found


