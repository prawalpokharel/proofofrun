"""Shared fixtures: a temporary git project and a way to drive the CLI in it."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from proofofrun.cli import main
from proofofrun.receipts import Store

PY = sys.executable

# A stand-in for an experiment. It is deterministic: 130 of 160 items pass, so
# accuracy is 0.8125.
TRAIN = """\
import json
import sys

args = sys.argv[1:]
lr = float(args[args.index("--lr") + 1]) if "--lr" in args else 0.1
hits = sum(1 for i in range(160) if (i * 7 + 3) % 16 < 13)
accuracy = hits / 160
print("accuracy", accuracy)
with open("results.json", "w") as handle:
    json.dump({"accuracy": accuracy, "n_test": 160, "loss": {"final": 0.2314}}, handle)
"""

# Writes its first argument, as given, to the file named by its second.
EMIT = """\
import sys

with open(sys.argv[2], "w") as handle:
    handle.write(sys.argv[1])
"""

# Writes each file it is given, with the text after the equals sign.
WRITE = """\
import sys

for item in sys.argv[1:]:
    name, _, text = item.partition("=")
    with open(name, "w") as handle:
        handle.write(text)
"""

TRAIN_COMMAND = ("--metrics", "results.json", "--", PY, "train.py")
WRITES_MODEL = ("--metrics", "r.json", "--", PY, "write.py", 'r.json={"acc": 0.5}')

_UNSET = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "PROOFOFRUN_IMAGE",
    "PROOFOFRUN_NESTING",
    "MODAL_TASK_ID",
    "MODAL_IMAGE_ID",
    "APPTAINER_CONTAINER",
    "SINGULARITY_CONTAINER",
    "KUBERNETES_SERVICE_HOST",
    "container",
    "PYTHONDONTWRITEBYTECODE",
    "PYTHONPYCACHEPREFIX",
)


@pytest.fixture(autouse=True)
def neutral_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the developer's git settings and any container variables out of the tests."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    for name in ("GIT_AUTHOR_NAME", "GIT_COMMITTER_NAME"):
        monkeypatch.setenv(name, "Test Author")
    for name in ("GIT_AUTHOR_EMAIL", "GIT_COMMITTER_EMAIL"):
        monkeypatch.setenv(name, "test@example.invalid")
    for name in _UNSET:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def temporary_folder(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Path]:
    """Send temporary files to a folder of pytest's, and check that proofofrun leaves none."""
    folder = tmp_path_factory.mktemp("temporary")
    monkeypatch.setenv("TMPDIR", str(folder))
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    yield folder
    left = sorted(path.name for path in folder.glob("proofofrun-*"))
    assert left == [], f"left in the temporary folder: {left}"


def stray(signum: int, _frame: object) -> None:
    """Fail the test that a signal reaches, where by default the signal would end pytest."""
    raise AssertionError(f"{signal.Signals(signum).name} reached the test process")


# What the default_signals fixture puts in place.
DEFAULT_SIGNALS = {
    signal.SIGTERM: signal.SIG_DFL,
    signal.SIGHUP: signal.SIG_DFL,
    signal.SIGINT: signal.default_int_handler,
    signal.SIGUSR1: stray,
    signal.SIGUSR2: stray,
}


@pytest.fixture
def default_signals() -> Iterator[None]:
    """The default signal handlers, also when pytest runs under nohup or in the background.

    SIGUSR1 and SIGUSR2 fail the test they reach instead of ending pytest.
    """
    defaults = DEFAULT_SIGNALS
    previous = {signum: signal.signal(signum, handler) for signum, handler in defaults.items()}
    yield
    for signum, handler in previous.items():
        signal.signal(signum, handler)


@dataclass
class Recorded:
    code: int
    receipt: dict[str, Any]
    err: str


class Sandbox:
    """A temporary project to run proofofrun in."""

    def __init__(self, path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        self.path = path
        self.capsys = capsys
        self.store = Store(path / ".proofofrun")

    def git(self, *args: str, cwd: Path | None = None) -> str:
        proc = subprocess.run(
            ["git", *args], cwd=cwd or self.path, capture_output=True, text=True, check=True
        )
        return proc.stdout.rstrip("\n")

    def write(self, name: str, text: str) -> Path:
        target = self.path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        return target

    def commit(self, message: str = "change") -> str:
        self.git("add", "-A")
        self.git("commit", "-q", "-m", message)
        return self.git("rev-parse", "HEAD")

    def cli(self, *args: str, cwd: Path | None = None) -> tuple[int, str, str]:
        """Run the CLI in this project. Returns (exit code, stdout, stderr)."""
        self.capsys.readouterr()
        code = main(["-C", str(cwd or self.path), *args])
        captured = self.capsys.readouterr()
        return code, captured.out, captured.err

    def run(self, *args: str, cwd: Path | None = None) -> Recorded:
        """``proofofrun run`` with these arguments, and the receipt it wrote."""
        before = set(self.store.paths())
        code, _, err = self.cli("run", *args, cwd=cwd)
        new = [path for path in self.store.paths() if path not in before]
        assert len(new) == 1, f"expected one new receipt, got {len(new)}: {err}"
        return Recorded(code, self.store.load_file(new[0]), err)

    def train(self, *options: str, args: tuple[str, ...] = ()) -> dict[str, Any]:
        """Run the stand-in experiment and return its receipt."""
        return self.run(*options, *TRAIN_COMMAND, *args).receipt

    def emit(self, text: str, *options: str, file: str = "results.json") -> Recorded:
        """Record a run that writes ``text`` to a results file."""
        return self.run("--metrics", file, *options, "--", PY, "emit.py", text, file)

    def check(self, report: str, *options: str, name: str = "report.md") -> tuple[int, str]:
        """Write ``report`` to a file and check it. Returns (exit code, stdout)."""
        self.write(name, report)
        code, out, _ = self.cli("check", name, *options)
        return code, out

    def tag(self, receipt: dict[str, Any], suffix: str = "") -> str:
        return f"[run:{receipt['id'][:12]}{suffix}]"


@pytest.fixture
def plain(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> Sandbox:
    """A project directory that is not a git repository."""
    path = tmp_path / "plain"
    path.mkdir()
    box = Sandbox(path, capsys)
    box.write("train.py", TRAIN)
    box.write("emit.py", EMIT)
    return box


@pytest.fixture
def sandbox(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> Sandbox:
    """A git repository with the stand-in experiment committed."""
    path = tmp_path / "project"
    path.mkdir()
    box = Sandbox(path, capsys)
    box.git("init", "-q", "-b", "main")
    box.write("train.py", TRAIN)
    box.write("emit.py", EMIT)
    box.commit("initial")
    return box


@pytest.fixture
def experiment(sandbox: Sandbox) -> Sandbox:
    """A project with its code, its data and its outputs in one directory."""
    sandbox.write("write.py", WRITE)
    sandbox.write("exp/train.py", "lr = 0.1\n")
    sandbox.write("exp/data.csv", "a,b\n1,2\n")
    sandbox.commit("experiment")
    return sandbox


def names(sandbox: Sandbox, tree: str) -> list[str]:
    """The files in a git tree."""
    return sandbox.git("ls-tree", "-r", "--name-only", tree).split("\n")


def generated(sandbox: Sandbox, path: str, was: str | None = None) -> dict[str, str | None]:
    """What a receipt says about a source file that its run just wrote over the text ``was``."""
    command = ["git", "hash-object", "--stdin"]
    old = None
    if was is not None:
        old = subprocess.run(command, input=was, capture_output=True, text=True, check=True).stdout
    return {"path": path, "was": old and old.strip(), "blob": sandbox.git("hash-object", path)}


def library(sandbox: Sandbox) -> Path:
    """Another repository, beside the project."""
    path = sandbox.path.parent / "library"
    path.mkdir()
    sandbox.git("init", "-q", "-b", "main", cwd=path)
    (path / "lib.py").write_text("FACTOR = 2\n")
    sandbox.git("add", "-A", cwd=path)
    sandbox.git("commit", "-q", "-m", "library", cwd=path)
    return path
