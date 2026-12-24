"""A signal that stops a run reaches the command, and reaches it once."""

from __future__ import annotations

import contextlib
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import pytest

from conftest import PY, Sandbox
from proofofrun import runner, signals
from proofofrun.signals import Witness

# Says "noted" for every signal it gets. It ends a moment after it has had as many as its
# argument says, so one more would be in the output as well.
NOTE_SIGNALS = """
import os, signal, sys, time

got = 0

def note(signum, frame):  # print() fails if one signal comes while it writes for another
    global got
    got += 1
    os.write(1, b"noted " + signal.Signals(signum).name.encode() + b"\\n")

for name in ("SIGINT", "SIGTERM", "SIGUSR1", "SIGUSR2"):
    signal.signal(getattr(signal, name), note)
print("ready", flush=True)
give_up = time.monotonic() + 60
while got < int(sys.argv[1]) and time.monotonic() < give_up:
    time.sleep(0.05)
time.sleep(1.5)
"""

# The same in a process group of its own, as timeout makes one for itself.
NOTE_SIGNALS_ALONE = "import os; os.setpgid(0, 0)\n" + NOTE_SIGNALS

# Runs its other arguments in a terminal of their own. Each time they say that they are ready
# for one it types a Ctrl-C there, or sends the signal to that one process, as a script would.
IN_A_TERMINAL = """
import os, pty, signal, sys

how, source, *command = sys.argv[1:]
child, terminal = pty.fork()
if child == 0:
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    if source == "file":
        os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
    os.execv(command[0], command)
seen = b""
sent = 0
try:
    while chunk := os.read(terminal, 1024):
        seen += chunk
        if b"ready" in seen and sent < 2 and seen.count(b"noted") >= sent:
            sent += 1
            if how == "typed":
                os.write(terminal, b"\\x03")
            else:
                os.kill(child, signal.SIGINT)
except OSError:  # how Linux says that the other end is closed
    pass
sys.exit(os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]))
"""


def noted(sandbox: Sandbox) -> list[str]:
    """The signals that the command of the only run says it got."""
    ((receipt,), _) = sandbox.store.load_all()
    log = sandbox.store.log_path(receipt["log"]["sha256"]).read_text()
    return [line.removeprefix("noted ") for line in log.splitlines() if line != "ready"]


@pytest.mark.parametrize("command", [NOTE_SIGNALS, NOTE_SIGNALS_ALONE], ids=["in", "out"])
@pytest.mark.parametrize("source", ["file", "terminal"])
@pytest.mark.parametrize("how", ["typed", "sent"])
def test_ctrl_c_in_a_terminal(sandbox: Sandbox, how: str, source: str, command: str) -> None:
    """A typed one reaches the command by itself, and one that a program sends does not.

    The first reached it twice in `proofofrun run -- command < file`, and the second ends a
    command that is saving its work. A later version took every one for typed, and then a
    script in a terminal could not stop a run. The one after that took a typed one for one
    that the command has, also if it was out of the process group, and nothing could stop
    `proofofrun run -- timeout 1h command` from the keyboard.
    """
    run = [PY, "-m", "proofofrun", "run", "--", PY, "-c", command, "2"]
    proc = subprocess.run(
        [PY, "-c", IN_A_TERMINAL, how, source, *run],
        cwd=sandbox.path,
        capture_output=True,
        timeout=180,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert noted(sandbox) == ["SIGINT", "SIGINT"]


@pytest.mark.usefixtures("default_signals")
def test_signals_to_the_whole_group(sandbox: Sandbox) -> None:
    """timeout sends one to its group, and the command got it from there and from run."""
    command = [PY, "-m", "proofofrun", "run", "--", PY, "-c", NOTE_SIGNALS, "7"]
    with subprocess.Popen(
        command,
        cwd=sandbox.path,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    ) as process:
        assert process.stdout is not None
        assert process.stdout.readline() == b"ready\n"
        # Two at once, and one that follows as soon as the command has those. None of them
        # is passed on.
        os.killpg(process.pid, signal.SIGTERM)
        os.killpg(process.pid, signal.SIGINT)
        seen = {process.stdout.readline() for _ in range(2)}
        os.killpg(process.pid, signal.SIGTERM)
        assert process.stdout.readline() == b"noted SIGTERM\n"
        time.sleep(1)
        # These are for proofofrun alone, so they are.
        for signals_at_once in ([signal.SIGTERM, signal.SIGINT], [signal.SIGTERM], [signal.SIGINT]):
            for signum in signals_at_once:
                process.send_signal(signum)
            seen |= {process.stdout.readline() for _ in signals_at_once}
        _, err = process.communicate()
    assert process.returncode == 0, err
    assert seen == {b"noted SIGINT\n", b"noted SIGTERM\n"}
    got = noted(sandbox)
    assert (got.count("SIGTERM"), got.count("SIGINT")) == (4, 3), got


@pytest.mark.parametrize(
    "to", ["run alone", "the whole group", "each process in turn", "each process, the last first"]
)
@pytest.mark.parametrize("name", ["SIGUSR1", "SIGUSR2"])
def test_a_signal_that_slurm_can_send_before_a_time_limit(
    sandbox: Sandbox, name: str, to: str
) -> None:
    """It reaches the command once, and the run goes on to its receipt.

    Either signal ended proofofrun without a receipt, and a command that printed after that
    failed with a broken pipe. SLURM sends the signal to the job steps, or to the batch
    script alone, which can pass it on to run.
    """
    signum = getattr(signal, name)
    command = [PY, "-m", "proofofrun", "run", "--", PY, "-c", NOTE_SIGNALS, "1"]
    with subprocess.Popen(
        command,
        cwd=sandbox.path,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    ) as process:
        assert process.stdout is not None
        assert process.stdout.readline() == b"ready\n"
        pids = sorted(pid for pid, _ in members(process.pid))
        assert len(pids) == 3, members(process.pid)  # run, its witness and the command
        if to == "run alone":
            process.send_signal(signum)
        elif to == "the whole group":
            os.killpg(process.pid, signum)
        else:
            for pid in pids if to == "each process in turn" else pids[::-1]:
                os.kill(pid, signum)
        _, err = process.communicate()
    assert process.returncode == 0, err
    assert noted(sandbox) == [name]


@pytest.mark.parametrize("to", ["the group of run", "each process in turn"])
def test_a_command_that_has_left_the_process_group(sandbox: Sandbox, to: str) -> None:
    """A signal to the group of run misses it, so run has to pass that one on."""
    command = [PY, "-m", "proofofrun", "run", "--", PY, "-c", NOTE_SIGNALS_ALONE, "1"]
    with subprocess.Popen(
        command, cwd=sandbox.path, stdout=subprocess.PIPE, start_new_session=True
    ) as process:
        assert process.stdout is not None
        assert process.stdout.readline() == b"ready\n"
        if to == "the group of run":
            os.killpg(process.pid, signal.SIGTERM)
        else:
            children = [each.pid for each in running() if each.parent == process.pid]
            assert len(children) == 3  # two witnesses and the command
            for pid in (process.pid, *children):
                os.kill(pid, signal.SIGTERM)
        out, _ = process.communicate()
    assert process.returncode == 0
    assert out == b"noted SIGTERM\n"


def test_a_signal_that_takes_a_while_to_reach_every_process(sandbox: Sandbox) -> None:
    """SLURM signals the processes of a job one after the other, and that can take 0.15 s.

    run waited for 0.05 s before it asked its witness, so the command could get two.
    """
    command = [PY, "-m", "proofofrun", "run", "--", PY, "-c", NOTE_SIGNALS, "1"]
    for _ in range(5):
        with subprocess.Popen(
            command, cwd=sandbox.path, stdout=subprocess.PIPE, start_new_session=True
        ) as process:
            assert process.stdout is not None
            assert process.stdout.readline() == b"ready\n"
            others = [pid for pid, _ in members(process.pid) if pid != process.pid]
            first = time.monotonic()
            process.send_signal(signal.SIGUSR1)
            time.sleep(0.12)
            for pid in sorted(others):  # the witness, then the command
                os.kill(pid, signal.SIGUSR1)
            took = time.monotonic() - first
            out, _ = process.communicate()
        assert process.returncode == 0
        if took < 0.22:  # or this computer was too busy to do it in time
            assert out == b"noted SIGUSR1\n"
            return
    pytest.skip("this computer is too busy")


def test_a_signal_that_comes_twice_in_a_row(sandbox: Sandbox) -> None:
    """At a time limit SLURM sent SIGTERM twice to each process, up to 0.22 s apart.

    The first one ends the witness. The second one can miss the witness that takes its
    place, and then run passed it on to a command that had it already.
    """
    command = [PY, "-m", "proofofrun", "run", "--", PY, "-c", NOTE_SIGNALS, "2"]
    for _ in range(5):
        with subprocess.Popen(
            command, cwd=sandbox.path, stdout=subprocess.PIPE, start_new_session=True
        ) as process:
            assert process.stdout is not None
            assert process.stdout.readline() == b"ready\n"
            run, witness, child = sorted(pid for pid, _ in members(process.pid))
            for pid in (run, witness, child):
                os.kill(pid, signal.SIGTERM)
            assert process.stdout.readline() == b"noted SIGTERM\n"
            seen = time.monotonic()
            with contextlib.suppress(ProcessLookupError):  # run has seen that the witness ended
                while True:
                    os.kill(witness, 0)
                    seen = time.monotonic()
                    time.sleep(0.001)
            for pid in (run, child):
                os.kill(pid, signal.SIGTERM)
            took = time.monotonic() - seen
            out, _ = process.communicate()
        assert process.returncode == 0
        if took < 0.2:  # or this computer was too busy to do it in time
            assert out == b"noted SIGTERM\n"
            return
    pytest.skip("this computer is too busy")


# Says what its process id is, and then waits for a signal to end it. The process in the
# background keeps the output open, so run is still there for a second after that.
WAIT_FOR_THE_END = "sleep 5 & echo $$; exec sleep 60"


@pytest.mark.usefixtures("default_signals")
@pytest.mark.parametrize("name", ["SIGINT", "SIGTERM", "SIGHUP", "SIGUSR1", "SIGUSR2"])
def test_a_command_that_dies_of_a_signal_before_run_gets_its_own(
    sandbox: Sandbox, name: str
) -> None:
    """run took its own for a wish to stop it, and threw the receipt away.

    At a time limit SLURM signals each process of a job in turn, and the command can be the
    first. timeout signals run, then its whole group.
    """
    signum = getattr(signal, name)
    with subprocess.Popen(
        [PY, "-m", "proofofrun", "run", "--", "sh", "-c", WAIT_FOR_THE_END],
        cwd=sandbox.path,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    ) as process:
        assert process.stdout is not None
        command = int(process.stdout.readline())
        os.kill(command, signum)
        give_up = time.monotonic() + 30
        with contextlib.suppress(ProcessLookupError):  # run has noted that the command ended
            while time.monotonic() < give_up:
                os.kill(command, 0)
                time.sleep(0.002)
        process.send_signal(signum)
        time.sleep(0.1)
        process.send_signal(signum)
        err = process.communicate()[1].decode()
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)  # the process in the background
    assert process.returncode == 128 + signum, err
    ((receipt,), _) = sandbox.store.load_all()
    assert (receipt["exit_code"], receipt["signal"]) == (128 + signum, name)
    assert f"proofofrun: cite it as [run:{receipt['id'][:12]}]" in err
    assert "did not get it" not in err


# Runs proofofrun with its arguments, and sends it a SIGUSR1 in the moment after run has put
# its handler for that signal in place.
JUST_AS_THE_HANDLER_IS_SET = """
import os, signal, sys
from proofofrun.cli import main

put_in_place = signal.signal

def put_in_place_then_send(signum, handler):
    before = put_in_place(signum, handler)
    if signum == signal.SIGUSR1 and getattr(handler, "__name__", "") == "forward":
        os.kill(os.getpid(), signum)
    return before

signal.signal = put_in_place_then_send
sys.exit(main(sys.argv[1:]))
"""


def test_a_signal_just_as_its_handler_is_put_in_place(sandbox: Sandbox) -> None:
    """The handler that was there before had not been noted yet, so proofofrun ended."""
    command = [PY, "-c", JUST_AS_THE_HANDLER_IS_SET, "run", "--", PY, "-c", "print('done')"]
    proc = subprocess.run(
        command, cwd=sandbox.path, capture_output=True, text=True, timeout=120, check=False
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == "done\n"
    assert "note: SIGUSR1 came before the command started or after it ended" in proc.stderr


# Makes the file its argument names once it is ready for a signal, then says which one it
# got. It gives up after 30 seconds.
WAIT_FOR_ONE = """
import signal, sys, time

got = []
for name in ("SIGINT", "SIGTERM", "SIGUSR1", "SIGUSR2"):
    signal.signal(getattr(signal, name), lambda signum, frame: got.append(signum))
open(sys.argv[1], "w").close()
give_up = time.monotonic() + 30
while not got and time.monotonic() < give_up:
    time.sleep(0.05)
for signum in got:
    print("noted", signal.Signals(signum).name)
"""


@pytest.mark.usefixtures("default_signals")
@pytest.mark.parametrize("name", ["SIGTERM", "SIGUSR1"])
@pytest.mark.parametrize("thread", ["the courier", "a pump"])
def test_a_signal_that_another_thread_of_run_takes(
    sandbox: Sandbox, tmp_path: Path, thread: str, name: str
) -> None:
    """Linux can let any thread of a process take a signal sent to the process.

    Python runs the handler in the main thread, which waited for the command without a
    timeout. So the signal was passed on only after the command had ended. Here it is sent
    to one of the other threads of run.
    """
    signum = getattr(signal, name)
    kind = signals.Courier if thread == "the courier" else runner._Pump
    ready = tmp_path / "ready"

    def send() -> None:
        give_up = time.monotonic() + 60
        while time.monotonic() < give_up:
            taker = [each for each in threading.enumerate() if isinstance(each, kind)]
            if ready.exists() and taker and taker[0].ident is not None:
                signal.pthread_kill(taker[0].ident, signum)
                return
            time.sleep(0.01)

    sender = threading.Thread(target=send)
    sender.start()
    try:
        code, _, err = sandbox.cli("run", "--", PY, "-c", WAIT_FOR_ONE, str(ready))
    finally:
        sender.join()
    assert code == 0, err
    assert noted(sandbox) == [name]


def test_the_witness(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(signals, "_PATIENCE", 0.5)
    witness = Witness()
    process = witness._process
    if process is None:
        pytest.skip("there is no cat here")
    both = [signal.SIGINT, signal.SIGTERM]
    assert not witness.got(both)
    assert witness._process is process
    process.send_signal(signal.SIGTERM)
    assert witness.got(both)
    # It ended for another reason, or it is stopped and cannot say.
    for other in (signal.SIGHUP, signal.SIGKILL, signal.SIGSTOP):
        process = witness._process
        assert process is not None and process.returncode is None
        process.send_signal(other)
        assert not witness.got(both)
        assert process.returncode in (-other, -signal.SIGKILL)
    process = witness._process
    witness.dismiss()
    assert process is not None and process.returncode == -signal.SIGKILL


def test_a_signal_after_something_else_has_ended_the_witnesses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After pkill -P for the children of run, the next signal to run did not reach the command."""
    monkeypatch.setattr(signals, "_LOOK_EVERY", 0.05, raising=False)
    monkeypatch.setattr(signals, "_LONG_AGO", 0.2, raising=False)
    courier = signals.Courier()
    witnesses = [courier._beside, courier._apart]
    ended = [witness._process for witness in witnesses]
    if None in ended:
        pytest.skip("there is no cat here")
    command = subprocess.Popen(["cat"], stdin=subprocess.PIPE)
    try:
        courier.serve(command, [])
        for process in ended:
            process.send_signal(signal.SIGTERM)
        deadline = time.monotonic() + 20
        while any(witness._process in (None, *ended) for witness in witnesses):
            assert time.monotonic() < deadline, "nothing replaced them"
            time.sleep(0.02)
        courier.take(signal.SIGTERM)
        assert command.wait(20) == -signal.SIGTERM
    finally:
        command.kill()
        command.communicate()
        courier.dismiss()


def test_a_witness_that_ended_just_now_is_kept() -> None:
    """The signal that ended it can still be on its way to run, and has to be known by then."""
    witness = Witness()
    process = witness._process
    if process is None:
        pytest.skip("there is no cat here")
    process.send_signal(signal.SIGTERM)
    process.wait(20)
    for _ in range(3):
        witness.look()
    assert witness.got([signal.SIGTERM])
    witness.dismiss()


def test_a_system_without_cat(sandbox: Sandbox, monkeypatch: pytest.MonkeyPatch) -> None:
    """Then a Ctrl-C was typed if there is a keyboard, and any other signal is passed on."""
    monkeypatch.setattr(signals.subprocess, "Popen", lambda *args, **options: missing())
    witness = Witness()
    for keyboard in (True, False):
        monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda answer=keyboard: answer))
        assert witness.got([signal.SIGINT]) is keyboard
        assert not witness.got([signal.SIGTERM])
    witness.dismiss()


@pytest.mark.parametrize("code", [-signal.SIGTERM, -signal.SIGUSR1, -signal.SIGKILL, 1, 0])
def test_a_program_that_a_signal_ends_is_asked_again(
    monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    """A few times, but not for ever, and not if it failed for a reason of its own."""
    calls = []

    def run(command: list[str], **options: object) -> SimpleNamespace:
        calls.append(command)
        return SimpleNamespace(returncode=code)

    monkeypatch.setattr(signals.subprocess, "run", run)
    assert signals.ask(["git", "status"]).returncode == code
    assert len(calls) == (10 if code in (-signal.SIGTERM, -signal.SIGUSR1) else 1)


def missing() -> None:
    raise FileNotFoundError(2, "No such file or directory", "cat")


class Process(NamedTuple):
    pid: int
    parent: int
    group: int
    name: str


def running() -> list[Process]:
    """The processes on this computer, without those that have ended."""
    if not Path("/proc/self/stat").exists():
        listing = ["ps", "-A", "-o", "pid=,ppid=,pgid=,state=,comm="]
        rows = subprocess.run(listing, capture_output=True, text=True, check=True).stdout
        found = [tuple(row.split(None, 4)) for row in rows.splitlines()]
    else:  # a small container has no ps
        found = []
        for path in Path("/proc").glob("[0-9]*/stat"):
            with contextlib.suppress(OSError):
                # As in "1234 (cat) S 1 1230 ...", and a name can have anything in it.
                pid, rest = path.read_text(errors="replace").split(" (", 1)
                name, rest = rest.rsplit(")", 1)
                state, parent, group = rest.split()[:3]
                found.append((pid, parent, group, state, name))
    return [
        Process(int(pid), int(parent), int(group), Path(name).name)
        for pid, parent, group, state, name in found
        if not state.startswith("Z")
    ]


def members(group: int) -> list[tuple[int, str]]:
    """The ids and names of the processes in a process group, without those that have ended."""
    return [(each.pid, each.name) for each in running() if each.group == group]


def test_no_process_is_left_behind(sandbox: Sandbox, temporary_folder: Path) -> None:
    """Not even if proofofrun is killed. Its temporary folder is, and no program can help that."""
    command = [PY, "-m", "proofofrun", "run", "--", PY, "-c", NOTE_SIGNALS, "1"]
    with subprocess.Popen(
        command, cwd=sandbox.path, stdout=subprocess.PIPE, start_new_session=True
    ) as process:
        assert process.stdout is not None
        assert process.stdout.readline() == b"ready\n"
        during = [each for each in running() if process.pid in (each.group, each.parent)]
        os.killpg(process.pid, signal.SIGTERM)  # the command then ends by itself
        process.kill()
    assert [each.name for each in during].count("cat") == 2, during
    for leftover in temporary_folder.glob("proofofrun-*"):
        shutil.rmtree(leftover)
    for _ in range(100):
        left = [each for each in running() if each.pid in [one.pid for one in during]]
        if not left:
            return
        time.sleep(0.1)
    pytest.fail(f"still there: {left}")
