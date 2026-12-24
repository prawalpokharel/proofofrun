"""Environment, host and container facts.

Container detection is tested here against fixture directories and environment
variables that imitate what each runtime shows from the inside.
"""

from __future__ import annotations

import json
import os
import platform
import sys
from pathlib import Path

import pytest

from proofofrun import envinfo
from proofofrun.envinfo import (
    container_facts,
    cpu_model,
    environment_description,
    find_python,
    gpus,
    host_facts,
    probe_python,
)
from proofofrun.receipts import digest

HEX = "0123456789abcdef" * 4


def make_root(tmp_path: Path, files: dict[str, str]) -> Path:
    root = tmp_path / "root"
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    root.mkdir(parents=True, exist_ok=True)
    return root


def test_outside_a_container(tmp_path: Path) -> None:
    assert container_facts({}, make_root(tmp_path, {})) is None


def test_docker_shows_its_container_id_but_not_its_image(tmp_path: Path) -> None:
    mountinfo = (
        f"771 767 254:1 /docker/containers/{HEX}/resolv.conf /etc/resolv.conf rw - ext4 /dev/vda1\n"
    )
    root = make_root(tmp_path, {".dockerenv": "", "proc/self/mountinfo": mountinfo})
    assert container_facts({}, root) == {
        "runtime": "docker",
        "image": None,
        "image_source": None,
        "container_id": HEX,
    }


def test_the_image_can_be_passed_in(tmp_path: Path) -> None:
    root = make_root(tmp_path, {".dockerenv": ""})
    facts = container_facts({"PROOFOFRUN_IMAGE": "ghcr.io/acme/train@sha256:abc"}, root)
    assert facts == {
        "runtime": "docker",
        "image": "ghcr.io/acme/train@sha256:abc",
        "image_source": "env:PROOFOFRUN_IMAGE",
        "container_id": None,
    }
    # Outside any container the variable is still recorded.
    bare = container_facts({"PROOFOFRUN_IMAGE": "img"}, make_root(tmp_path / "bare", {}))
    assert bare is not None and (bare["runtime"], bare["image"]) == (None, "img")


def test_podman_writes_its_image_id_to_a_file(tmp_path: Path) -> None:
    containerenv = (
        f'engine="podman-4.9.3"\nimage="docker.io/library/python:3.12"\nimageid="{HEX}"\n'
    )
    cgroup = f"0::/machine.slice/libpod-{HEX[::-1]}.scope\n"
    root = make_root(tmp_path, {"run/.containerenv": containerenv, "proc/self/cgroup": cgroup})
    assert container_facts({}, root) == {
        "runtime": "podman",
        "image": HEX,
        "image_source": "file:/run/.containerenv",
        "container_id": HEX[::-1],
    }
    named = make_root(tmp_path / "named", {"run/.containerenv": 'image="quay.io/x/y:1"\n'})
    facts = container_facts({}, named)
    assert facts is not None and facts["image"] == "quay.io/x/y:1"


def test_modal_and_apptainer_and_kubernetes(tmp_path: Path) -> None:
    root = make_root(tmp_path, {})
    modal = container_facts({"MODAL_TASK_ID": "ta-1", "MODAL_IMAGE_ID": "im-123"}, root)
    assert modal is not None
    assert (modal["runtime"], modal["image"], modal["image_source"]) == (
        "modal",
        "im-123",
        "env:MODAL_IMAGE_ID",
    )
    apptainer = container_facts({"APPTAINER_CONTAINER": "/images/train.sif"}, root)
    assert apptainer is not None
    assert (apptainer["runtime"], apptainer["image"]) == ("apptainer", "/images/train.sif")
    singularity = container_facts({"SINGULARITY_CONTAINER": "/images/old.sif"}, root)
    assert singularity is not None
    assert singularity["image_source"] == "env:SINGULARITY_CONTAINER"

    cgroup = f"0::/kubepods.slice/kubepods-pod1.slice/cri-containerd-{HEX}.scope\n"
    kube_root = make_root(tmp_path / "kube", {"proc/self/cgroup": cgroup})
    kube = container_facts({"KUBERNETES_SERVICE_HOST": "10.0.0.1"}, kube_root)
    assert kube == {
        "runtime": "kubernetes",
        "image": None,
        "image_source": None,
        "container_id": HEX,
    }
    assert container_facts({"container": "lxc"}, root) == {
        "runtime": "lxc",
        "image": None,
        "image_source": None,
        "container_id": None,
    }


def test_cpu_model_from_proc_cpuinfo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    x86 = "processor\t: 0\nmodel\t\t: 85\nmodel name\t: Intel(R) Xeon(R) CPU @ 2.20GHz\n"
    assert cpu_model(make_root(tmp_path / "x86", {"proc/cpuinfo": x86})) == (
        "Intel(R) Xeon(R) CPU @ 2.20GHz"
    )
    arm = "processor\t: 0\nBogoMIPS\t: 108.00\nHardware\t: BCM2835\n"
    assert cpu_model(make_root(tmp_path / "arm", {"proc/cpuinfo": arm})) == "BCM2835"


def test_host_facts_on_this_machine() -> None:
    facts = host_facts()
    assert set(facts) == {
        "hostname",
        "system",
        "release",
        "machine",
        "cpu",
        "cpu_count",
        "memory_bytes",
        "gpus",
    }
    assert facts["system"] == platform.system()
    assert facts["cpu_count"] == os.cpu_count()
    assert facts["memory_bytes"] is None or facts["memory_bytes"] > 2**20
    assert isinstance(facts["gpus"], list)


def test_gpus_are_read_from_nvidia_smi(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "nvidia-smi"
    fake.write_text(
        "#!/bin/sh\n"
        'echo "Tesla T4, 15360 MiB, 535.104.05"\n'
        'echo "NVIDIA A100-SXM4-40GB, 40960 MiB, 535.104.05"\n'
    )
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ["PATH"])
    assert gpus() == [
        {"name": "Tesla T4", "memory": "15360 MiB", "driver": "535.104.05"},
        {"name": "NVIDIA A100-SXM4-40GB", "memory": "40960 MiB", "driver": "535.104.05"},
    ]
    fake.write_text("#!/bin/sh\necho 'NVIDIA-SMI has failed' >&2\nexit 9\n")
    assert gpus() == []


def test_no_nvidia_smi_means_no_gpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    assert gpus() == []


def test_which_interpreter_is_described(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert find_python(["anything"], "/opt/py/bin/python") == ("/opt/py/bin/python", "flag")
    assert find_python([sys.executable, "train.py"], None) == (sys.executable, "command")
    # A command with a folder in it is looked for from the folder of the run.
    home, name = os.path.split(sys.executable)
    beside = os.path.join(home, ".", name)
    assert find_python([f"./{name}", "train.py"], None, home) == (beside, "command")
    assert find_python([f"./{name}", "train.py"], None, str(tmp_path))[1] == "path"

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "python3"
    fake.write_text("#!/bin/sh\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir))
    # A shell script says nothing about its interpreter, so PATH is the best guess.
    assert find_python(["bash", "train.sh"], None) == (str(fake), "path")
    assert find_python(["python3.12", "train.py"], None) == (str(fake), "path")
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    assert find_python(["bash", "train.sh"], None) == (None, "none")


def test_probe_lists_installed_packages() -> None:
    probe = probe_python(sys.executable)
    assert probe is not None
    assert probe["version"] == platform.python_version()
    assert probe["implementation"] == platform.python_implementation()
    names = [item.split("==")[0] for item in probe["packages"]]
    assert "pytest" in names
    assert names == sorted(names) and len(names) == len(set(names))
    assert probe_python(str(Path(sys.executable).with_name("no-such-python"))) is None


def test_the_package_list_says_how_a_package_was_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two commits of a package that comes from git often have the same version."""
    origins = {
        "from_git": {"vcs_info": {"vcs": "git", "commit_id": "c" * 40}},
        "In.Place": {"dir_info": {"editable": True}},
        "from-a-folder": {"dir_info": {}},
        "plain": None,
    }
    for number, (name, origin) in enumerate(origins.items()):
        folder = tmp_path / f"package{number}-1.0.dist-info"
        folder.mkdir()
        (folder / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n")
        if origin is not None:
            origin["url"] = "https://example.invalid/"
            (folder / "direct_url.json").write_text(json.dumps(origin))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    probe = probe_python(sys.executable)
    assert probe is not None and {
        f"from-git==1.0 (vcs {'c' * 40})",
        "in-place==1.0 (editable)",
        "from-a-folder==1.0",
        "plain==1.0",
    } <= set(probe["packages"])


def test_the_environment_hash_covers_version_and_packages() -> None:
    base = {"implementation": "CPython", "version": "3.12.1", "packages": ["numpy==2.0.0"]}
    same = environment_description({**base, "executable": "/somewhere/else/python"})
    assert digest(same) == digest(environment_description(base))
    upgraded = environment_description({**base, "packages": ["numpy==2.0.1"]})
    other_python = environment_description({**base, "version": "3.12.2"})
    assert len({digest(same), digest(upgraded), digest(other_python)}) == 3


def test_probe_script_ignores_modules_in_the_project(tmp_path: Path) -> None:
    """A json.py in the experiment's folder must not be imported by the probe."""
    (tmp_path / "json.py").write_text("raise SystemExit('the project shadowed json')\n")
    (tmp_path / "platform.py").write_text("raise SystemExit('the project shadowed platform')\n")
    probe = probe_python(sys.executable, str(tmp_path))
    assert probe is not None and probe["version"] == platform.python_version()
    assert envinfo._PROBE.lstrip().startswith("import sys")
