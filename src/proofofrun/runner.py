"""Run the command, pass its output through, and keep a copy as the log."""

from __future__ import annotations

import contextlib
import datetime as dt
import errno
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import IO, Any, BinaryIO

from .signals import NOTICES, STOPS, Courier, catchable

try:
    import select

    _CAN_POLL = os.name == "posix"
except ImportError:  # pragma: no cover - select exists everywhere CPython runs
    _CAN_POLL = False

# How long to keep reading after the command has exited. A background process
# it left behind can hold the output open, and print to it, for ever.
_GRACE_SECONDS = 1.0
# Past that deadline what is already waiting in the pipe is still read, up to this
# much, so the log has the command's last lines even if our own output is read slowly.
_LATE_BYTES = 1 << 20
# How often the main thread wakes while the command runs. See _tell_when_it_ends.
_STEP = 0.05


class CommandStartError(Exception):
    """The command could not be started at all."""

    def __init__(self, message: str, exit_code: int) -> None:
        super().__init__(message)
        self.exit_code = exit_code


@dataclass(frozen=True)
class Moment:
    """The time now, by a clock that only counts and by the UTC clock."""

    ns: int = field(default_factory=time.monotonic_ns)
    utc: dt.datetime = field(default_factory=lambda: dt.datetime.now(dt.timezone.utc))


@dataclass
class Outcome:
    exit_code: int
    signal: str | None = None
    output_left_open: bool = False
    # The command itself, and not what is done around it. Reading what a background process
    # left in the pipe comes after the end.
    started: Moment = field(default_factory=Moment)
    ended: Moment = field(default_factory=Moment)
    log_error: OSError | None = None  # why the log is not complete, if it is not


class _Drain:
    """When the readers stop: a deadline once the command has exited, or at once."""

    def __init__(self) -> None:
        self.deadline: float | None = None
        self.halted = threading.Event()


class _Log:
    """The stored copy of the output.

    A write that fails, as on a full disk, is kept as ``error``. The command still has
    to be read from, or it would wait for ever on a full pipe.
    """

    def __init__(self, file: BinaryIO) -> None:
        self.file = file
        self.lock = threading.Lock()
        self.error: OSError | None = None

    def write(self, chunk: bytes) -> None:
        with self.lock:
            if self.error is None:
                try:
                    self.file.write(chunk)
                    self.file.flush()
                except OSError as error:
                    self.error = error


class _Sink:
    """Our own stdout or stderr, where the output is passed on.

    The bytes go straight to the file descriptor where there is one. A thread that
    waits inside a buffered writer keeps its lock, and Python aborts when it exits
    while a thread has that lock.
    """

    def __init__(self, stream: Any) -> None:
        self.buffer = getattr(stream, "buffer", None)
        self.descriptor: int | None = None
        if self.buffer is not None and os.name == "posix":
            with contextlib.suppress(OSError, ValueError):
                stream.flush()
                self.descriptor = stream.fileno()

    def write(self, chunk: bytes) -> None:
        if self.descriptor is None:
            self.buffer.write(chunk)
            self.buffer.flush()
            return
        rest = memoryview(chunk)
        while rest:
            try:
                rest = rest[os.write(self.descriptor, rest) :]
            except BlockingIOError:  # something made our output non-blocking, and it is full
                select.select([], [self.descriptor], [])


def _ready(descriptor: int, timeout: float) -> bool:
    """Is there output to read, or has it ended, within ``timeout`` seconds?"""
    if not _CAN_POLL:
        return True
    try:
        return bool(select.select([descriptor], [], [], timeout)[0])
    except ValueError:
        return True  # select takes no descriptor above 1023; wait in the read instead


class _Pump(threading.Thread):
    """Copies one stream of the command to the log and to our own output."""

    def __init__(self, source: IO[bytes], stream: Any, log: _Log, drain: _Drain) -> None:
        super().__init__(daemon=True)
        self.descriptor = source.fileno()
        self.sink: _Sink | None = _Sink(stream)
        if self.sink.buffer is None:
            self.sink = None
        self.log = log
        self.drain = drain
        self.left_open = False  # something still held the output open when reading stopped
        self.reading_since: float | None = None
        # Not is_alive(): before Python 3.13, a join() that a signal interrupts marks a
        # thread as stopped while it still runs.
        self.done = threading.Event()

    def run(self) -> None:
        try:
            self._copy()
        finally:
            self.done.set()

    def _copy(self) -> None:
        late = 0
        while not self.drain.halted.is_set():
            deadline = self.drain.deadline
            overdue = deadline is not None and time.monotonic() >= deadline
            try:
                if not _ready(self.descriptor, 0 if overdue else 0.2):
                    if overdue:
                        self.left_open = True
                        return
                    continue
                self.reading_since = time.monotonic()
                chunk = os.read(self.descriptor, 65536)
            except OSError:
                return
            self.reading_since = None
            if not chunk:
                return
            self.log.write(chunk)
            if self.sink is not None:
                try:
                    self.sink.write(chunk)
                except (OSError, ValueError):
                    self.sink = None  # its reader went away; keep filling the log
            if overdue:
                late += len(chunk)
                if late >= _LATE_BYTES:
                    self.left_open = True
                    return

    def finish(self, deadline: float) -> None:
        """Wait until the command's output is in the log and has been passed on.

        While the reader of our own output is slow or paused, this waits for it, as any
        command in a pipe does. It gives up only on a read that still waits after the
        deadline, because a background process holds the output open. That happens only
        where the output cannot be polled.
        """
        while not self.done.wait(0.1):
            since = self.reading_since
            if since is not None and time.monotonic() > max(since, deadline) + _GRACE_SECONDS:
                self.left_open = True
                return


def _tell_when_it_ends(process: subprocess.Popen[bytes], exited: threading.Event) -> None:
    """Start a thread that waits for the command, and sets ``exited`` when it has ended.

    The main thread waits for that event in steps of ``_STEP`` seconds. Linux can let any of
    our threads take a signal sent to proofofrun. Python runs its handler in the main thread,
    but only once that thread runs Python code again, so a plain wait there would hold the
    signal back until the command had ended.
    """

    def wait() -> None:
        try:
            process.wait()
        finally:
            exited.set()

    threading.Thread(target=wait, daemon=True).start()


def find_command(name: str, cwd: str, environ: Mapping[str, str] | None = None) -> str | None:
    """The file that the command ``name`` starts in the folder ``cwd``, if there is one.

    It is the first on the PATH that may be executed, as for a shell.
    """
    path = (os.environ if environ is None else environ).get("PATH", os.defpath)
    for folder in [""] if os.path.dirname(name) else path.split(os.pathsep):
        found = os.path.join(cwd, folder, name)
        if os.path.isfile(found) and os.access(found, os.X_OK):
            return found
    return None


def _file_of(name: str, cwd: str, environ: Mapping[str, str] | None) -> tuple[str | None, bytes]:
    """The file that the command ``name`` starts, if there is one, and its first bytes."""
    found = name if os.path.dirname(name) else find_command(name, cwd, environ)
    place = os.path.join(cwd, found or "")
    if not os.path.isfile(place):
        return None, b""
    with contextlib.suppress(OSError), open(place, "rb") as file:
        return found, file.read(1024)
    return found, b""


def _not_found(name: str, cwd: str, environ: Mapping[str, str] | None) -> CommandStartError:
    """The error for a command when the system says that a file is not there.

    It says so too when the command is there and the program that runs it is not. That is the
    one in the first line of a script, such as the Python of a virtual environment that was
    moved, or the loader of a program that was built for another system.
    """
    found, start = _file_of(name, cwd, environ)
    if found is None:
        return CommandStartError(f"command not found: {name}", 127)
    script = re.match(rb"#![ \t]*([^ \t\n]+)", start)
    if script is None:
        why = "the file is there, but the loader that it needs is not"
    else:
        why = f"its first line names {os.fsdecode(script[1])}, which does not exist"
    return CommandStartError(f"cannot start {name}: {why}", 126)


def _start(argv: list[str], cwd: str, environ: Mapping[str, str] | None) -> subprocess.Popen[bytes]:
    # Popen goes on along the PATH if the first file does not start. A shell stops there.
    on_path = None if os.path.dirname(argv[0]) else find_command(argv[0], cwd, environ)

    def start(command: list[str], program: str | None = None) -> subprocess.Popen[bytes]:
        return subprocess.Popen(
            command,
            executable=program,
            cwd=cwd,
            env=environ,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            close_fds=False,  # a shell opens one for each <(...) among the arguments
        )

    try:
        try:
            return start(argv, on_path)
        except OSError as error:
            script, text = _file_of(argv[0], cwd, environ)
            # A program for another kind of computer has bytes that no text has.
            if error.errno != errno.ENOEXEC or script is None or b"\0" in text:
                raise
            # A script that does not name its interpreter. A shell, env and nohup do the same.
            return start(["/bin/sh", script, *argv[1:]])
    except FileNotFoundError as error:
        raise _not_found(argv[0], cwd, environ) from error
    except PermissionError as error:
        raise CommandStartError(f"permission denied: {argv[0]}", 126) from error
    except OSError as error:
        raise CommandStartError(f"cannot start {argv[0]}: {error}", 126) from error


def run_and_log(
    argv: list[str],
    cwd: str,
    log: BinaryIO,
    exited: threading.Event | None = None,
    environ: Mapping[str, str] | None = None,
) -> Outcome:
    """Run ``argv`` and copy its stdout and stderr to ours and to ``log``.

    The command gets our environment variables, or those in ``environ``.

    A command killed by a signal is reported as 128 plus the signal number, as
    a shell would report it. From the moment the command is started until it exits,
    SIGINT, SIGTERM, SIGHUP, SIGUSR1 and SIGUSR2 are passed on to it, unless the whole
    process group got the signal. Once it has exited, ``exited`` is set, and they go to the
    handlers that were in place before. So does a SIGUSR1 or SIGUSR2 that comes while the
    command is started: passed on at once, it would end most commands before they can handle
    it. Reading stops one second after the command exits, even if a background process it
    left behind still prints. What the command itself printed is always read to the end,
    however slowly our own output is read.
    """
    exited = threading.Event() if exited is None else exited
    process: subprocess.Popen[bytes] | None = None
    early: list[int] = []  # signals that arrived while the command was being started
    previous: dict[int, Any] = {}
    courier: Courier | None = None

    def forward(signum: int, frame: Any) -> None:
        if process is None and signum not in notices:
            early.append(signum)
            return
        if process is not None and courier is not None and not exited.is_set():
            courier.take(signum)
            return
        # There is no command to pass it on to, so the signal is for proofofrun itself.
        handler = previous.get(signum, signal.SIG_DFL)
        if callable(handler):
            handler(signum, frame)
        elif handler == signal.SIG_DFL:
            signal.signal(signum, signal.SIG_DFL)
            os.kill(os.getpid(), signum)

    notices = catchable(*NOTICES)
    if threading.current_thread() is threading.main_thread():
        for signum in catchable(*STOPS) + notices:
            # The handler there is noted first: a SIGUSR1 that comes as soon as forward is in
            # place goes back to it, and would otherwise end proofofrun.
            previous[signum] = signal.getsignal(signum)
            with contextlib.suppress(OSError, ValueError):
                signal.signal(signum, forward)

    def restore() -> None:
        for signum, handler in previous.items():
            with contextlib.suppress(OSError, ValueError):
                signal.signal(signum, handler)
        previous.clear()
        if courier is not None:
            courier.dismiss()

    # The handlers are in place before the command is. An exception raised by a handler
    # inside Popen would end proofofrun and leave the command running on its own.
    try:
        if previous:
            courier = Courier()
        started = Moment()
        process = _start(argv, cwd, environ)
    except BaseException:
        restore()
        raise
    if courier is not None:
        courier.serve(process, early)

    copy = _Log(log)
    drain = _Drain()
    assert process.stdout is not None and process.stderr is not None
    pumps = [
        _Pump(source, stream, copy, drain)
        for source, stream in ((process.stdout, sys.stdout), (process.stderr, sys.stderr))
    ]
    try:
        for pump in pumps:
            pump.start()
        _tell_when_it_ends(process, exited)
        while True:
            try:
                while not exited.wait(_STEP):
                    pass
                code = process.wait()
                break
            except KeyboardInterrupt:
                if exited.is_set():
                    raise  # the command had exited, so the Ctrl-C was for proofofrun
                continue  # the command got the same Ctrl-C; wait for it to finish
        ended = Moment()
        restore()
        drain.deadline = time.monotonic() + _GRACE_SECONDS
        for pump in pumps:
            pump.finish(drain.deadline)
    finally:
        restore()
        # Stop the readers before their pipes are closed, so neither reads a
        # descriptor that has been closed or reused.
        drain.halted.set()
        for pump in pumps:
            pump.done.wait(1.0)
        process.stdout.close()
        process.stderr.close()

    left_open = any(pump.left_open for pump in pumps)
    outcome = Outcome(code, None, left_open, started, ended, copy.error)
    if code < 0:
        outcome.exit_code = 128 - code
        try:
            outcome.signal = signal.Signals(-code).name
        except ValueError:
            outcome.signal = f"signal {-code}"
    return outcome
