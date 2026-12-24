"""The environment a run happened in: Python packages, host, hardware, container."""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import socket
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .runner import find_command
from .signals import ask

# Runs inside the interpreter being described, so it must work on old Pythons
# and must not import anything from the project directory.
_PROBE = r"""
import sys
sys.path[:] = [p for p in sys.path if p not in ("", ".")]
import json, platform, re
out = {
    "version": platform.python_version(),
    "implementation": platform.python_implementation(),
    "executable": sys.executable,
    "packages": [],
}
try:
    from importlib import metadata
except ImportError:
    metadata = None
if metadata is not None:
    found = {}
    for dist in metadata.distributions():
        try:
            name = dist.metadata["Name"]
            version = dist.version
        except Exception:
            continue
        if not name or not version:
            continue
        key = re.sub(r"[-_.]+", "-", name).lower()
        extra = ""
        try:
            raw = dist.read_text("direct_url.json")
            if raw:
                info = json.loads(raw)
                commit = (info.get("vcs_info") or {}).get("commit_id")
                if commit:
                    extra = " (vcs " + str(commit) + ")"
                elif (info.get("dir_info") or {}).get("editable"):
                    extra = " (editable)"
        except Exception:
            pass
        found.setdefault(key, key + "==" + str(version) + extra)
    out["packages"] = sorted(found.values())
print(json.dumps(out))
"""

_PYTHON_NAME = re.compile(r"(python|pypy)[0-9.]*(\.exe)?", re.IGNORECASE)


def is_python_name(path: str) -> bool:
    """Is this file named like a Python interpreter?"""
    return _PYTHON_NAME.fullmatch(os.path.basename(path)) is not None


def find_python(argv: list[str], explicit: str | None, cwd: str = "") -> tuple[str | None, str]:
    """Pick the interpreter to describe, and say how it was chosen.

    ``flag``: the caller named it. ``command``: the command itself is a Python
    interpreter. ``path``: the first ``python3`` or ``python`` on PATH, which
    is a guess when the command is a shell script or another launcher. The
    command starts in ``cwd``.
    """
    if explicit:
        return explicit, "flag"
    if argv and is_python_name(argv[0]):
        resolved = find_command(argv[0], cwd)
        if resolved:
            return resolved, "command"
    for name in ("python3", "python"):
        resolved = find_command(name, cwd)
        if resolved:
            return resolved, "path"
    return None, "none"


def probe_python(executable: str, cwd: str | None = None) -> dict[str, Any] | None:
    """Ask an interpreter for its version and installed packages."""
    try:
        proc = ask([executable, "-c", _PROBE], cwd=cwd, capture_output=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    lines = proc.stdout.decode("utf-8", "replace").strip().splitlines()
    if not lines:
        return None
    try:
        data = json.loads(lines[-1])
    except ValueError:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("packages"), list):
        return None
    return data


def environment_description(probe: dict[str, Any]) -> dict[str, Any]:
    """The part of a probe that the environment hash covers."""
    return {
        "implementation": str(probe.get("implementation", "")),
        "version": str(probe.get("version", "")),
        "packages": [str(item) for item in probe["packages"]],
    }


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _sysctl(name: str) -> str | None:
    try:
        proc = ask(["sysctl", "-n", name], capture_output=True, timeout=10, text=True)
    except (OSError, subprocess.SubprocessError):
        return None
    value = proc.stdout.strip()
    return value if proc.returncode == 0 and value else None


def cpu_model(root: Path = Path("/")) -> str | None:
    system = platform.system()
    if system == "Darwin":
        return _sysctl("machdep.cpu.brand_string")
    cpuinfo = _read(root / "proc" / "cpuinfo")
    if cpuinfo:
        # x86 has "model name". Some ARM boards only have "Hardware" or "cpu model".
        for wanted in ("model name", "hardware", "cpu model"):
            for line in cpuinfo.splitlines():
                key, _, value = line.partition(":")
                if key.strip().lower() == wanted and value.strip():
                    return value.strip()
    return platform.processor() or None


def memory_bytes() -> int | None:
    try:
        return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, OSError, ValueError):
        return None


def gpus() -> list[dict[str, str]]:
    """NVIDIA GPUs as ``nvidia-smi`` reports them. Empty when there is no ``nvidia-smi``."""
    tool = shutil.which("nvidia-smi")
    if tool is None:
        return []
    try:
        proc = ask(
            [tool, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            timeout=30,
            text=True,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0:
        return []
    found = []
    for line in proc.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) == 3 and fields[0]:
            found.append({"name": fields[0], "memory": fields[1], "driver": fields[2]})
    return found


def host_facts() -> dict[str, Any]:
    uname = platform.uname()
    return {
        "hostname": socket.gethostname(),
        "system": uname.system,
        "release": uname.release,
        "machine": uname.machine,
        "cpu": cpu_model(),
        "cpu_count": os.cpu_count(),
        "memory_bytes": memory_bytes(),
        "gpus": gpus(),
    }


_CONTAINER_ID = re.compile(
    r"(?:/docker/containers/|/docker[/-]|/libpod-|cri-containerd-)([0-9a-f]{64})"
)
_KEY_VALUE = re.compile(r'^\s*(\w+)\s*=\s*"?(.*?)"?\s*$')


def _container_id(root: Path) -> str | None:
    for name in ("mountinfo", "cgroup"):
        text = _read(root / "proc" / "self" / name)
        if text:
            match = _CONTAINER_ID.search(text)
            if match:
                return match.group(1)
    return None


def container_facts(
    environ: Mapping[str, str] | None = None, root: Path = Path("/")
) -> dict[str, Any] | None:
    """What can be learned about the container from inside it, or None outside one.

    A plain Docker container cannot see its own image id. Pass it in with
    ``PROOFOFRUN_IMAGE`` (or ``proofofrun run --image``) when you start the
    container.
    """
    env = os.environ if environ is None else environ
    runtime: str | None = None
    image: str | None = None
    image_source: str | None = None

    containerenv = _read(root / "run" / ".containerenv")
    if env.get("MODAL_TASK_ID") or env.get("MODAL_IMAGE_ID"):
        runtime = "modal"
        if env.get("MODAL_IMAGE_ID"):
            image, image_source = env["MODAL_IMAGE_ID"], "env:MODAL_IMAGE_ID"
    elif env.get("APPTAINER_CONTAINER") or env.get("SINGULARITY_CONTAINER"):
        runtime = "apptainer"
        name = "APPTAINER_CONTAINER" if env.get("APPTAINER_CONTAINER") else "SINGULARITY_CONTAINER"
        image, image_source = env[name], f"env:{name}"
    elif containerenv is not None:
        runtime = "podman"
        fields = {}
        for line in containerenv.splitlines():
            match = _KEY_VALUE.match(line)
            if match:
                fields[match.group(1)] = match.group(2)
        if fields.get("imageid"):
            image, image_source = fields["imageid"], "file:/run/.containerenv"
        elif fields.get("image"):
            image, image_source = fields["image"], "file:/run/.containerenv"
    elif (root / ".dockerenv").exists():
        runtime = "docker"
    elif env.get("KUBERNETES_SERVICE_HOST"):
        runtime = "kubernetes"
    elif env.get("container"):
        runtime = env["container"]

    if env.get("PROOFOFRUN_IMAGE"):
        image, image_source = env["PROOFOFRUN_IMAGE"], "env:PROOFOFRUN_IMAGE"

    container_id = _container_id(root) if runtime or image else None
    if runtime is None and image is None:
        return None
    return {
        "runtime": runtime,
        "image": image,
        "image_source": image_source,
        "container_id": container_id,
    }
