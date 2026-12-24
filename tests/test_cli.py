"""The command line as a user meets it: entry points, list, show, snippet and the demo."""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import DEFAULT_SIGNALS, PY, Sandbox
from proofofrun import __version__, gitstate
from proofofrun.cli import main
from proofofrun.receipts import short
from proofofrun.snippet import AGENT_SNIPPET

PROJECT = Path(__file__).resolve().parents[1]
SCRIPT = shutil.which("proofofrun", path=str(Path(sys.executable).parent))


def test_python_dash_m_runs_the_cli() -> None:
    proc = subprocess.run(
        [PY, "-m", "proofofrun", "--version"], capture_output=True, text=True, check=True
    )
    assert proc.stdout.strip() == f"proofofrun {__version__}"


@pytest.mark.skipif(SCRIPT is None, reason="proofofrun is not installed next to this Python")
def test_the_installed_command_runs(tmp_path: Path) -> None:
    assert SCRIPT is not None
    proc = subprocess.run([SCRIPT, "--version"], capture_output=True, text=True, check=True)
    assert proc.stdout.strip() == f"proofofrun {__version__}"
    # End to end through the real entry point, in a directory that is not a repository.
    proc = subprocess.run(
        [SCRIPT, "run", "--", PY, "-c", "print('hello from the command')"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert proc.stdout == "hello from the command\n"
    assert "proofofrun: cite it as [run:" in proc.stderr
    assert len(list((tmp_path / ".proofofrun" / "receipts").glob("*.json"))) == 1


def test_no_command_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 2
    out = capsys.readouterr().out
    assert "usage: proofofrun" in out
    for command in ("run", "check", "verify", "list", "show", "snippet"):
        assert f"    {command} " in out


def test_the_help_says_where_the_documentation_is(capsys: pytest.CaptureFixture[str]) -> None:
    """The agents of a trial had only the installed package, and that did not say."""
    project = (PROJECT / "pyproject.toml").read_text(encoding="utf-8")
    (url,) = re.findall(r'(?m)^Repository = "(.+)"$', project)
    with pytest.raises(SystemExit) as stopped:
        main(["--help"])
    assert stopped.value.code == 0
    assert capsys.readouterr().out.endswith(f"\nDocumentation: {url}\n")


def test_a_directory_that_does_not_exist(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["-C", "/no/such/directory/anywhere", "list"]) == 2
    assert "not a directory" in capsys.readouterr().err


def test_snippet_prints_the_instructions_for_an_agent(sandbox: Sandbox) -> None:
    code, out, _ = sandbox.cli("snippet")
    assert code == 0
    assert out == AGENT_SNIPPET
    assert "proofofrun run --metrics results.json -- <command>" in out
    # Every tag names its value.
    assert "[run:3fa9c1d2a0b4#accuracy]" in out and "[run:3fa9c1d2a0b4]" not in out
    assert "proofofrun check --strict <write-up.md>" in out and "proofofrun verify" in out
    assert "commit `.proofofrun/` with it" in out


def test_list(sandbox: Sandbox) -> None:
    code, out, _ = sandbox.cli("list")
    assert code == 0 and out.startswith("no receipts in ")
    first = sandbox.train()
    sandbox.write("train.py", (sandbox.path / "train.py").read_text() + "# tweak\n")
    second = sandbox.run("--name", "after tweak", "--", PY, "train.py").receipt
    code, out, _ = sandbox.cli("list")
    assert code == 0
    lines = out.splitlines()
    assert len(lines) == 2
    assert lines[0].startswith(first["id"][:12] + "  ")
    assert f"exit 0    {first['git']['tree'][:10]} clean    3 results  {PY} train.py" in lines[0]
    assert (
        f"{second['git']['tree'][:10]} dirty    0 results  (after tweak) {PY} train.py" in lines[1]
    )

    sandbox.store.receipt_path(first["id"]).write_text("{}")
    code, out, _ = sandbox.cli("list")
    assert code == 1 and "BAD RECEIPT  " in out


def test_show(sandbox: Sandbox) -> None:
    sandbox.write("data.csv", "a\n1\n")
    sandbox.commit()
    receipt = sandbox.train("--input", "data.csv", "--name", "baseline")
    code, out, _ = sandbox.cli("show", receipt["id"][:8])
    assert code == 0
    lines = out.splitlines()
    assert lines[0] == f"receipt {receipt['id']}"
    assert f"  tag        [run:{receipt['id'][:12]}]" in lines
    assert "  name       baseline" in lines
    assert f"  command    {PY} train.py" in lines
    assert f"  directory  {sandbox.path}" in lines
    assert "  exit       0" in lines
    tree, commit = receipt["git"]["tree"][:10], receipt["git"]["commit"][:10]
    assert f"  code       commit {commit}, tree {tree} (clean)" in lines
    assert any(line.startswith("  input      data.csv  (file, sha256 ") for line in lines)
    assert "  results    results.json" in lines
    assert "               accuracy = 0.8125" in lines
    assert any(line.startswith("  python     CPython ") for line in lines)
    assert any(line.startswith("  host       ") for line in lines)
    assert any(line.startswith("  log        .proofofrun/printed/") for line in lines)

    code, out, _ = sandbox.cli("show", receipt["id"], "--json")
    assert code == 0 and json.loads(out) == receipt

    code, _, err = sandbox.cli("show", "000000000000")
    assert code == 2 and "no receipt with id 000000000000" in err


def test_show_says_how_much_it_leaves_out(sandbox: Sandbox) -> None:
    """It printed the first six of these files as if there were no more."""
    names = [f"n{number:02}.txt" for number in range(57)]
    for name in names:
        sandbox.write(name, "")
    body = dict(sandbox.train())
    del body["id"]
    assert len(body["git"]["changes"]) == 50 and body["git"]["changes_omitted"] == 7
    body["git"] |= {"changed_during_run": names[:50], "changed_during_run_omitted": 3}
    body["git"]["ignored"] = names[:7]
    code, out, _ = sandbox.cli("show", sandbox.store.write_receipt(body)["id"])
    assert code == 0
    shown = ", ".join(names[:6])
    assert f"(dirty: ?? {shown.replace(' ', ' ?? ')} and 51 more)" in out
    assert f" the tree leaves out: {shown} and 1 more\n" in out
    assert f" changed during the run: {shown} and 47 more\n" in out


def test_show_says_what_a_run_did_to_its_outputs(sandbox: Sandbox) -> None:
    for name in ("out/a", "out/b", "old/x", "one", "same"):
        sandbox.write(name, "1")
    sandbox.commit()
    declared = [word for path in ("out", "old", "one", "same", "never") for word in ("-o", path)]
    work = "echo 2 > out/a; echo 3 > out/c; echo 3 > out/d; rm -r out/b old one"
    receipt = sandbox.run(*declared, "--", "sh", "-c", work).receipt
    code, out, _ = sandbox.cli("show", receipt["id"])
    rows = [line.split(None, 1)[1] for line in out.splitlines() if line.startswith("  output ")]
    hashes = [short(entry.get("sha256")) for entry in receipt["outputs"]]
    assert code == 0 and rows == [
        f"out  (dir, sha256 {hashes[0]}, 2 files created, 1 file changed, 1 file deleted)",
        "old  (missing, deleted by this run)",
        "one  (missing, deleted by this run)",
        f"same  (file, sha256 {hashes[3]}, NOT written by this run)",
        "never  (missing, NOT written by this run)",
    ]


def test_show_says_what_a_receipt_does_not_know(sandbox: Sandbox) -> None:
    # What a Linux container on ARM records: no CPU model and no image id.
    body = dict(sandbox.train())
    del body["id"]
    body["host"] = {**body["host"], "cpu": None, "memory_bytes": None}
    body["container"] = {
        "runtime": "docker",
        "image": None,
        "image_source": None,
        "container_id": "ab" * 32,
    }
    rebuilt = sandbox.store.write_receipt(body)
    code, out, _ = sandbox.cli("show", rebuilt["id"])
    assert code == 0
    lines = out.splitlines()
    host = next(line for line in lines if line.startswith("  host "))
    assert ", CPU model unknown, " in host and ", memory unknown, " in host
    assert "None" not in host
    assert "  container  docker, id abababababab, image not recorded" in lines


@pytest.mark.skipif(SCRIPT is None, reason="proofofrun is not installed next to this Python")
def test_the_demo_script(tmp_path: Path) -> None:
    """examples/demo.sh is what the README walks through. It has to keep working."""
    assert SCRIPT is not None
    env = dict(os.environ)
    env["PATH"] = str(Path(SCRIPT).parent) + os.pathsep + env["PATH"]
    proc = subprocess.run(
        ["sh", str(PROJECT / "examples" / "demo.sh"), str(tmp_path / "demo")],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    out = proc.stdout
    # The invented numbers are caught, and the real ones are not.
    assert "report.md:4:40  NO RECEIPT  0.93  no run recorded a value that rounds to 0.93" in out
    assert "report.md:4:48  NO RECEIPT  +12%  no run recorded a value that rounds to +12%" in out
    assert "report.md:3" not in out.split("== 4.")[0]
    assert "4 numbers checked against 1 receipt: 2 traced, 2 with a problem." in out
    assert "2 numbers checked against 1 receipt: 2 traced, 0 with a problem.\nOK" in out
    # Stale code is caught.
    assert "STALE  0.81  the code changed after run" in out and ": train.py\n" in out
    # So is a baseline that was measured with a patch still applied.
    assert "WRONG CODE  0.875  run " in out
    assert " in train.py\n" in out
    listing = out.split("$ proofofrun list\n")[1].splitlines()[:2]
    assert " clean " in listing[0] and " dirty " in listing[1]
    # And a results file edited by hand.
    assert out.count("FAIL  results file results.json has changed since the run") == 2
    assert "FAILED  2 of 2 receipts did not verify" in out
    assert out.count("(exit status 1)") == 4


def unread() -> int:
    """The writing end of a pipe whose reader has gone, as after ``| head``."""
    reader, writer = os.pipe()
    os.close(reader)
    return writer


@pytest.mark.parametrize("args", [("check", "-v", "report.md"), ("check", "--help"), ("snippet",)])
def test_output_that_nobody_reads(sandbox: Sandbox, args: tuple[str, ...]) -> None:
    """`proofofrun check -v report.md | head -2` printed a traceback."""
    sandbox.write("report.md", "".join(f"Value 0.{number:04d}\n" for number in range(3000)))
    writer = unread()
    proc = subprocess.run(
        [PY, "-m", "proofofrun", *args],
        cwd=sandbox.path,
        stdout=writer,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
        timeout=60,
    )
    os.close(writer)
    assert (proc.returncode, proc.stderr) == (141, "")


def test_a_run_whose_output_nobody_reads_goes_on_and_is_logged(sandbox: Sandbox) -> None:
    writer = unread()
    program = "print('x' * 300_000); raise SystemExit(5)"
    proc = subprocess.run(
        [PY, "-m", "proofofrun", "run", "--", PY, "-c", program],
        cwd=sandbox.path,
        stdout=writer,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
        timeout=60,
    )
    os.close(writer)
    assert proc.returncode == 5, proc.stderr
    (log,) = sandbox.store.logs_dir.glob("*.txt")
    assert log.read_bytes() == b"x" * 300_000 + b"\n"


def test_a_run_keeps_its_exit_status_when_nobody_reads_its_messages(sandbox: Sandbox) -> None:
    writer = unread()
    proc = subprocess.run(
        [PY, "-m", "proofofrun", "run", "--", "sh", "-c", "echo out; exit 3"],
        cwd=sandbox.path,
        stdout=subprocess.PIPE,
        stderr=writer,
        text=True,
        check=False,
        timeout=60,
    )
    os.close(writer)
    assert (proc.returncode, proc.stdout) == (3, "out\n")
    assert len(sandbox.store.paths()) == 1


@pytest.mark.parametrize("args", [("list",), ("run", "--", "true")], ids=["list", "run"])
def test_a_working_directory_that_was_removed(tmp_path: Path, args: tuple[str, ...]) -> None:
    folder = tmp_path / "gone"
    folder.mkdir()
    proc = subprocess.run(
        ["sh", "-c", 'rmdir "$PWD" && exec "$@"', "sh", PY, "-m", "proofofrun", *args],
        cwd=folder,
        capture_output=True,
        text=True,
        check=False,
    )
    message = "proofofrun: the current directory does not exist any more\n"
    assert (proc.returncode, proc.stdout, proc.stderr) == (2, "", message)


def with_closed(descriptor: int, sandbox: Sandbox, *args: str) -> tuple[int, str, str]:
    """proofofrun as a shell starts it with ``2>&-``, which closes a descriptor."""
    proc = subprocess.run(
        ["sh", "-c", f'exec "$@" {descriptor}>&-', "sh", PY, "-m", "proofofrun", *args],
        cwd=sandbox.path,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode, proc.stdout, proc.stderr


def test_messages_do_not_go_to_stdout_when_stderr_is_closed(sandbox: Sandbox) -> None:
    """Python's print writes to stdout when it is given None for a file."""
    shell = ("sh", "-c", "echo out; echo err >&2; exit 3")
    assert with_closed(2, sandbox, "run", "--", *shell) == (3, "out\n", "")
    (log,) = sandbox.store.logs_dir.glob("*.txt")
    assert sorted(log.read_text().split()) == ["err", "out"]
    assert with_closed(2, sandbox, "check", "absent.md") == (2, "", "")


def test_a_run_and_a_check_whose_stdout_is_closed(sandbox: Sandbox) -> None:
    code, out, err = with_closed(1, sandbox, "run", "--", "sh", "-c", "echo out; exit 3")
    assert (code, out) == (3, "") and "cite it as" in err
    (log,) = sandbox.store.logs_dir.glob("*.txt")
    assert log.read_text() == "out\n"
    sandbox.write("report.md", "Accuracy 0.93.\n")
    assert with_closed(1, sandbox, "check", "report.md") == (1, "", "")


@pytest.mark.usefixtures("default_signals")
@pytest.mark.parametrize("name", ["SIGTERM", "SIGHUP", "SIGUSR1", "SIGUSR2"])
@pytest.mark.parametrize("command", [("check", "report.md"), ("verify",)])
def test_a_stop_signal_during_check_or_verify_leaves_nothing_behind(
    sandbox: Sandbox,
    monkeypatch: pytest.MonkeyPatch,
    temporary_folder: Path,
    command: tuple[str, ...],
    name: str,
) -> None:
    """A check that was stopped left its folder in the system's temporary folder.

    SIGUSR1 and SIGUSR2 still did, because they ended proofofrun without a handler.
    """
    signum = getattr(signal, name)
    sandbox.train()
    sandbox.write("report.md", "Accuracy 0.8125.\n")
    snapshot = gitstate.Scratch.snapshot

    def stop_then_snapshot(self: gitstate.Scratch, excludes: gitstate.Excludes) -> object:
        os.kill(os.getpid(), signum)
        return snapshot(self, excludes)

    monkeypatch.setattr(gitstate.Scratch, "snapshot", stop_then_snapshot)
    code, _, _ = sandbox.cli(*command)
    assert code == 128 + signum
    assert list(temporary_folder.iterdir()) == []
    assert signal.getsignal(signum) is DEFAULT_SIGNALS[signum]


@pytest.mark.parametrize(
    ("encoding", "printed"),
    [("ascii", b"\\u22123.4 "), ("latin-1", b" 2.5\xd7 "), ("ascii", b" 2.5\\xd7 ")],
)
def test_a_terminal_that_cannot_show_every_character(
    sandbox: Sandbox, encoding: str, printed: bytes
) -> None:
    """check ended with a traceback at the first such character."""
    sandbox.write(
        "report.md", "Accuracy fell by \u22123.4 points, and training is 2.5\xd7 faster.\n"
    )
    proc = subprocess.run(
        [PY, "-m", "proofofrun", "check", "report.md"],
        cwd=sandbox.path,
        env={**os.environ, "PYTHONIOENCODING": encoding},
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 1 and b"FAILED" in proc.stdout, proc.stderr
    assert printed in proc.stdout


def test_the_default_snapshot_limit() -> None:
    from proofofrun.cli import build_parser

    assert build_parser().parse_args(["run"]).snapshot_limit_mb == 100
