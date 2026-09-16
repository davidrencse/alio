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


def host(server: str = "llama-server") -> dict[str, Any]:
    darwin = platform.system() == "Darwin"
    levels = []
    if darwin:
        for index in range(min(integer(sysctl("hw.nperflevels")) or 0, 32)):
            levels.append({"name": sysctl(f"hw.perflevel{index}.name"),
                           "physical_cores": integer(sysctl(f"hw.perflevel{index}.physicalcpu"))})
    display_output = probe("/usr/sbin/system_profiler", "-json", "SPDisplaysDataType") if darwin else None
    displays = json.loads(display_output).get("SPDisplaysDataType", []) if display_output else []
    storage = shutil.disk_usage(Path.cwd())
    pressure_text = probe("/usr/bin/memory_pressure", "-Q") if darwin else None
    return {
        "observed_at_utc": now(), "os": platform.system(),
        "os_version": platform.mac_ver()[0] if darwin else platform.release(),
        "machine": sysctl("hw.model") if darwin else None, "cpu_architecture": platform.machine(),
        "cpu_name": sysctl("machdep.cpu.brand_string") if darwin else None,
        "physical_cores": integer(sysctl("hw.physicalcpu")) if darwin else None,
        "logical_cpus": os.cpu_count(), "cpu_core_groups": levels,
        "physical_memory_bytes": integer(sysctl("hw.memsize")) if darwin else None,
        "storage": {"volume_bytes": storage.total, "available_bytes": storage.free},
        "devices": devices(probe(server, "--list-devices", timeout=20)),
        "graphics": [{"chipset": item.get("sppci_model"),
                      "gpu_cores": integer(str(item.get("sppci_cores"))),
                      "metal_family_id": item.get("spdisplays_mtlgpufamilysupport")}
                     for item in displays],
        "system_memory_free_percent": observed(r"System-wide memory free percentage: (\d+)%", pressure_text),
        "memory_pressure": pressure() if darwin else None,
        "thermal": thermal() if darwin else None,
        "available_ram_bytes": None, "memory_bandwidth_bytes_s": None,
        "cpu_utilization": None, "gpu_utilization": None, "energy_joules": None,
    }


def bounded_json(path: Path) -> dict[str, Any]:
    with path.open("rb") as stream:
        content = stream.read((2 << 20) + 1)
    if len(content) > 2 << 20:
        raise ValueError("Model manifest exceeds size limit")
    value = json.loads(content)
    if not isinstance(value, dict):
        raise ValueError("Model manifest must be an object")
    return value


def ollama_models(root: Path) -> list[dict[str, Any]]:
    manifests = root / "manifests"
    records = []
    for path in sorted(manifests.glob("*/*/*/*")):
        if not path.is_file() or not path.resolve().is_relative_to(manifests.resolve()):
            continue
        manifest = bounded_json(path)
        layers = manifest.get("layers")
        if not isinstance(layers, list) or len(layers) > 10_000:
            raise ValueError("Invalid model manifest layers")
        entry: dict[str, Any] = {"tag": str(path.relative_to(manifests)), "layer_count": len(layers),
                                 "present_layer_count": 0, "present_layer_bytes": 0, "gguf": []}
        for layer in layers:
            if not isinstance(layer, dict) or not isinstance(layer.get("digest"), str):
                raise ValueError("Invalid model manifest layer")
            match = re.fullmatch(r"sha256:([0-9a-f]{64})", layer["digest"])
            if not match:
                raise ValueError("Invalid model manifest digest")
            blob = root / "blobs" / ("sha256-" + match[1])
            if blob.is_symlink() or not blob.is_file() or blob.stat().st_size != layer.get("size"):
                continue
            entry["present_layer_count"] += 1
            entry["present_layer_bytes"] += layer["size"]
            if layer.get("mediaType") == "application/vnd.ollama.image.model":
                with blob.open("rb") as stream:
                    if stream.read(4) == b"GGUF":
                        entry["gguf"].append({"sha256": match[1], "blob": blob.name,
                                              "bytes": layer["size"]})
        entry["representation"] = ("Ollama GGUF" if entry["gguf"] else
                                   "Ollama tensor package" if any(
                                       layer.get("mediaType") == "application/vnd.ollama.image.tensor"
                                       for layer in layers) else "unclassified")
        records.append(entry)
    return records


def model_root() -> Path:
    return Path(os.environ.get("OLLAMA_MODELS", Path.home() / ".ollama" / "models")).expanduser()


def discover(server: str) -> dict[str, Any]:
    local_roots = [Path.cwd() / "models", Path.home() / "Models",
                   Path.home() / ".cache" / "llama.cpp", Path.home() / ".lmstudio" / "models",
                   Path(os.environ.get("HF_HUB_CACHE", Path(os.environ.get(
                       "HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"))]
    formats = {".gguf": [], ".safetensors": []}
    for directory in local_roots:
        if directory.is_dir():
            for path in sorted(directory.rglob("*")):
                if path.suffix in formats and path.is_file():
                    formats[path.suffix].append({"name": str(path.relative_to(directory)),
                                                  "bytes": path.stat().st_size})
    runtimes = {name: runtime_version(name) for name in (server, "llama-bench", "ollama")}
    runtimes.update({name: {"importable": importlib.util.find_spec(name) is not None}
                     for name in ("mlx", "mlx_lm")})
    return {"schema_version": 1, "hardware": host(server), "runtimes": runtimes,
            "models": {"ollama": ollama_models(model_root()), "standalone_by_extension": formats,
                       "standalone_roots_checked": [str(path).replace(str(Path.home()), "~", 1)
                                                    for path in local_roots]}}
