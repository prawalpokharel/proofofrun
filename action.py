"""What action.yml runs: ``proofofrun check --strict`` in a clone that GitHub Actions made.

actions/checkout gets the newest commit alone. check compares it with the code of each run,
so this gets the rest first: the history, the snapshots of uncommitted code, and the commits
that are on no branch any more. It needs git and Python 3.10 or newer, and no packages. It
runs the proofofrun next to it, unless the workflow asks for a version from PyPI.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import secrets
import shlex
import subprocess
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path

TREES = "refs/proofofrun/trees/"
FETCH = ("fetch", "--quiet", "--no-recurse-submodules")
# The digits of a receipt in a tag, or in a comment for the numbers after it.
CITED = re.compile(rb"(?:\[run:|\brun=)([0-9a-fA-F]{6,64})")


class Stop(Exception):
    """The reason why nothing can be checked, for the person who wrote the workflow."""


def command(name: str, text: str) -> None:
    """Print a line that the runner acts on."""
    for char in "%\r\n":
        text = text.replace(char, f"%{ord(char):02X}")
    print(f"::{name}::{text}", flush=True)


@contextlib.contextmanager
def folded(title: str) -> Iterator[None]:
    """Let the log show this title, and what is printed meanwhile only on a click."""
    command("group", title)
    try:
        yield
    finally:
        command("endgroup", "")


def ask(*args: str, text: str = "") -> str | None:
    """What git answers, or None if it fails. What it says about an error is in the log."""
    done = subprocess.run(["git", *args], input=os.fsencode(text), stdout=subprocess.PIPE)
    return None if done.returncode else os.fsdecode(done.stdout)


def trust_the_checkout() -> None:
    """Let git read the clone in a container too, where it belongs to another user.

    git takes this setting from the environment since version 2.38.
    """
    count = int(os.environ.get("GIT_CONFIG_COUNT") or 0)
    os.environ[f"GIT_CONFIG_KEY_{count}"] = "safe.directory"
    os.environ[f"GIT_CONFIG_VALUE_{count}"] = "*"
    os.environ["GIT_CONFIG_COUNT"] = str(count + 1)


def find_reports(lines: str) -> list[str]:
    """The files that git tracks and that match. A line that matches none is an error."""
    patterns = [line.strip() for line in lines.splitlines() if line.strip()]
    if not patterns:
        raise Stop("Name the write-ups to check in `reports`.")
    names = ask("--glob-pathspecs", "ls-files", "-z", "--error-unmatch", "--", *patterns)
    if names is None:
        raise Stop("A line in `reports` matches no file that git tracks. Each needs its own line.")
    return [name for name in names.split("\0") if name]


def cited_runs(reports: Iterable[str], top: Path) -> list[dict[str, object]]:
    """What the receipts that the write-ups cite say about git."""
    text = b"\n".join(Path(report).read_bytes() for report in reports)
    cited = tuple({digits.decode().lower() for digits in CITED.findall(text)})
    states = []
    for path in sorted((top / ".proofofrun" / "receipts").glob("*.json")):
        if path.name.startswith(cited):
            with contextlib.suppress(ValueError, TypeError, KeyError):  # check reports that one
                states.append(dict(json.loads(path.read_bytes())["git"]))
    return states


def absent(objects: Iterable[object]) -> list[str]:
    """Those of these git objects that the clone does not have."""
    ids = sorted({name for name in objects if re.fullmatch("[0-9a-f]{40,64}", str(name))})
    answers = ask("cat-file", "--batch-check", text="".join(f"{name}\n" for name in ids)) or ""
    return [line.split()[0] for line in answers.splitlines() if line.endswith(" missing")]


def fetch_code(reports: Iterable[str], top: Path) -> None:
    """Get the code that check compares with."""
    advice = "For a private repository, actions/checkout has to keep its credentials."
    if ask("rev-parse", "--is-shallow-repository") != "false\n" and (
        # The checkout of a tag can have left another object under its name, hence --force.
        ask(*FETCH, "--unshallow", "--tags", "--force", "origin") is None
    ):
        raise Stop(f"git could not get the history from origin. {advice}")
    offered = ask("ls-remote", "origin", f"{TREES}*")
    if offered is None:
        raise Stop(f"git could not ask origin for the snapshots. {advice}")
    runs = cited_runs(reports, top)
    # One for the code before a run and one for the code after it. Few runs need both.
    trees = absent(run.get(when) for run in runs for when in ("tree", "tree_after"))
    refs = [f"{TREES}{tree}" for tree in trees if f"{TREES}{tree}\n" in offered]
    if refs and ask(*FETCH, "--no-tags", "origin", *(f"{ref}:{ref}" for ref in refs)) is None:
        raise Stop("git could not get the snapshots from origin.")
    # After a squash merge, the commits of a pull request are on no branch. GitHub still has
    # them and gives them to whoever names them. One that was never pushed is refused by name.
    wanted = absent(run.get("commit") for run in runs)
    while wanted:
        done = subprocess.run(
            ["git", *FETCH, "--no-tags", "origin", *wanted], stderr=subprocess.PIPE, text=True
        )
        if done.returncode == 0:
            break
        refused = [commit for commit in wanted if commit in done.stderr]
        if not refused:  # then something else is wrong, and check says what it could not compare
            print(done.stderr, end="", flush=True)
            break
        wanted = [commit for commit in wanted if commit not in refused]


def its_own() -> list[str | Path]:
    """The start of a command for the proofofrun that is next to this file."""
    start = "import sys; sys.path.insert(0, sys.argv.pop(1))"
    start += "; from proofofrun.cli import main; sys.exit(main())"
    # With -B it leaves no compiled files there, which can be a folder of the checkout.
    return [sys.executable, "-I", "-B", "-c", start, Path(__file__).resolve().parent / "src"]


def installed(version: str) -> list[str | Path]:
    """Install a version of proofofrun outside the checkout. Returns the start of a command."""
    temporary = Path(os.environ["RUNNER_TEMP"])
    python = temporary / f"proofofrun-{version}" / "bin" / "python"
    pip = ("-m", "pip", "install", "--quiet", "--disable-pip-version-check")
    steps = [[python, "-I", *pip, f"proofofrun=={version}"]]
    if not python.exists():
        steps.insert(0, [sys.executable, "-I", "-m", "venv", python.parents[1]])
    if any(subprocess.run(step, cwd=temporary).returncode for step in steps):
        raise Stop(f"proofofrun {version} could not be installed.")
    return [python, "-I", "-m", "proofofrun"]


def main() -> int:
    try:
        if os.name == "nt":
            raise Stop("It runs on Linux and macOS. proofofrun was never tried on Windows.")
        trust_the_checkout()
        os.chdir(os.environ["INPUT_DIRECTORY"])
        top = ask("rev-parse", "--show-toplevel")
        if top is None:
            raise Stop(
                "git finds no repository here. Put actions/checkout before this step. In a "
                "container, git has to be 2.38 or newer."
            )
        reports = find_reports(os.environ["INPUT_REPORTS"])
        try:
            options = shlex.split(os.environ["INPUT_OPTIONS"])
        except ValueError as error:
            raise Stop(f"`options` cannot be split into words: {error}.") from error
        with folded("Get the code of the runs"):
            fetch_code(reports, Path(top.removesuffix("\n")))
        start = its_own()
        if version := os.environ["INPUT_VERSION"]:
            with folded(f"Install proofofrun {version}"):
                start = installed(version)
    except (Stop, OSError, ValueError) as reason:
        command("error title=proofofrun", str(reason))
        return 2
    # A name in a write-up or a file must not be read as a command for the runner.
    pause = secrets.token_hex(16)
    command("stop-commands", pause)
    try:
        # With -I no file or setting of the checkout can take the place of a module.
        return subprocess.run([*start, "check", "--strict", *options, "--", *reports]).returncode
    finally:
        command(pause, "")


if __name__ == "__main__":
    sys.exit(main())
