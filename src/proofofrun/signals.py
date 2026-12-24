"""Signals that reach proofofrun while the command runs, and whether the command has them."""

from __future__ import annotations

import contextlib
import os
import queue
import select
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

# Signals that come within this time are taken to have been sent in the same way. SLURM can
# signal the processes of a job one after the other. On a busy computer that took it up to
# 0.15 s, and at a time limit it did so twice, up to 0.22 s apart.
_MOMENT = 0.25
# How long the witness may take to answer. It is a process that has nothing else to do.
_PATIENCE = 2.0
# How often to look whether something has ended a witness while no signal came, and how long
# ago that has to be. Within that time it can still have been a signal that is on its way.
_LOOK_EVERY = 1.0
_LONG_AGO = 5.0

# Signals that ask a program to stop. run passes them on to its command. They stop run itself
# before the command starts, and after it has ended if they come again.
STOPS = ("SIGINT", "SIGTERM", "SIGHUP")
# Signals that ask a program to do something, such as save its work. SLURM can be asked to
# send one before a time limit. run passes them on to its command, and they never stop run.
NOTICES = ("SIGUSR1", "SIGUSR2")


def catchable(*names: str) -> list[int]:
    """The named signals that exist on this system and are not ignored.

    One that is ignored has to stay ignored, for the command as well: that is how
    nohup keeps a run alive when the terminal closes.
    """
    signals = [getattr(signal, name, None) for name in names]
    return [
        signum
        for signum in signals
        if signum is not None and signal.getsignal(signum) != signal.SIG_IGN
    ]


# How often a program is asked again. SLURM can send up to three signals in a row, and a
# person who types Ctrl-C can send a few more.
_ASK_AGAIN = 10


def ask(
    command: list[str], *, tidy_up: Callable[[], None] | None = None, **options: Any
) -> subprocess.CompletedProcess[Any]:
    """Run a program that proofofrun needs an answer from.

    A signal that goes to every process of a run ends this program as well. If proofofrun
    itself goes on after that signal, it still needs the answer, so it asks again. Before
    that it calls ``tidy_up``. If proofofrun is to stop, its signal handler sees to that.
    """
    for _ in range(_ASK_AGAIN):
        done = subprocess.run(command, check=False, **options)
        if -done.returncode not in [getattr(signal, name, None) for name in STOPS + NOTICES]:
            break
        if tidy_up is not None:
            tidy_up()
    return done


class Witness:
    """A process that shows which signals went to other processes than proofofrun as well.

    It is ``cat``, which sends back what it is sent, unless a signal has ended it. It is in
    our process group. With ``apart`` it is in a session of its own, so only a sender that
    signals every process of the run one by one ends it.
    """

    def __init__(self, apart: bool = False) -> None:
        self._apart = apart
        self._process: subprocess.Popen[bytes] | None = None
        self._ended: float | None = None
        self.renew()

    def look(self) -> None:
        """Start a new process if this one ended long ago, so of no signal that is to come."""
        if self._process is None or self._process.poll() is None:
            return
        now = time.monotonic()
        if self._ended is None:
            self._ended = now
        elif now - self._ended > _LONG_AGO:
            self.renew()

    def renew(self) -> None:
        """Start a new process in place of the one there is."""
        self.dismiss()
        self._ended = None
        if os.name == "posix":
            with contextlib.suppress(OSError):
                self._process = subprocess.Popen(
                    ["cat"],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    start_new_session=self._apart,
                )

    def dismiss(self) -> None:
        """End the process."""
        process, self._process = self._process, None
        if process is not None:
            process.kill()
            process.communicate()

    def got(self, signals: list[int]) -> bool:
        """Did it get one of these signals, which have just arrived here?"""
        process = self._process
        if process is None:
            if self._apart:
                return False
            # There is no cat, or this is Windows. A Ctrl-C was typed if there is a keyboard.
            return signal.SIGINT in signals and sys.stdin is not None and sys.stdin.isatty()
        if self._answers(process):
            return False
        ended_by = None
        with contextlib.suppress(subprocess.TimeoutExpired):
            ended_by = -process.wait(_PATIENCE)
        self.renew()
        return ended_by in signals

    @staticmethod
    def _answers(process: subprocess.Popen[bytes]) -> bool:
        assert process.stdin is not None and process.stdout is not None
        with contextlib.suppress(OSError, ValueError):  # nobody reads the pipe once it has ended
            os.write(process.stdin.fileno(), b"?")
            if select.select([process.stdout], [], [], _PATIENCE)[0]:
                return os.read(process.stdout.fileno(), 1) == b"?"
        return False


def _in_our_group(command: subprocess.Popen[bytes]) -> bool:
    try:
        return os.getpgid(command.pid) == os.getpgrp()
    except (AttributeError, OSError):  # this is Windows, or the command has ended
        return True


class Courier(threading.Thread):
    """Passes signals on to the command, unless it has them already.

    The command has every signal that was sent to each process of the run in turn. It has
    those that went to our whole group too, unless it has left the group, as ``timeout``
    does. A Ctrl-C that is typed goes to the group in front of the terminal, and ``timeout``
    signals its group as well. Passing such a one on would be worse than losing it: the
    second one ends a command that is saving its work after the first, or makes it save
    twice.

    This is a thread because Python runs the handlers of two signals one after the other.
    """

    def __init__(self) -> None:
        super().__init__(daemon=True)
        # Each signal with the time it came, and None at the end.
        self._arrived: queue.SimpleQueue[tuple[int, float] | None] = queue.SimpleQueue()
        self._command: subprocess.Popen[bytes] | None = None
        self._beside = Witness()
        self._apart = Witness(apart=True)

    def serve(self, command: subprocess.Popen[bytes], early: list[int]) -> None:
        """Start to pass signals on. The ``early`` ones came while the command was started."""
        for signum in early:
            # Even if the whole group got it, because the command may not have been there yet.
            with contextlib.suppress(OSError):
                command.send_signal(signum)
        if early:
            self._beside.renew()
            self._apart.renew()
        self._command = command
        self.start()

    def take(self, signum: int) -> None:
        """Hand over a signal. This is for signal handlers, so it must not wait."""
        self._arrived.put((signum, time.monotonic()))

    def dismiss(self) -> None:
        """Stop, once the command has ended or could not be started."""
        if self._command is None:
            self._end()
        elif self.is_alive():
            self._arrived.put(None)
            self.join()

    def _end(self) -> None:
        self._beside.dismiss()
        self._apart.dismiss()

    def _has(self, command: subprocess.Popen[bytes], signals: list[int]) -> bool:
        """Does the command have these signals, which have just arrived here, already?"""
        each_process, our_group = self._apart.got(signals), self._beside.got(signals)
        return each_process or (our_group and _in_our_group(command))

    def run(self) -> None:
        command = self._command
        assert command is not None
        same_until: dict[int, float] = {}
        while True:
            try:
                arrived = [self._arrived.get(timeout=_LOOK_EVERY)]
            except queue.Empty:
                self._beside.look()
                self._apart.look()
                continue
            if arrived[0] is not None:
                time.sleep(_MOMENT)
            with contextlib.suppress(queue.Empty):
                while True:
                    arrived.append(self._arrived.get_nowait())
            if None in arrived:
                self._end()
                return
            signals = [each for each in arrived if each is not None]
            if self._has(command, [signum for signum, _ in signals]):
                # The witnesses are new ones now. SLURM can have listed the processes for its
                # second SIGTERM before, so the same signal again can miss the new ones.
                now = time.monotonic()
                same_until = {signum: now + _MOMENT for signum, _ in signals}
                continue
            for signum, came in signals:
                if came > same_until.get(signum, 0.0):
                    with contextlib.suppress(OSError):
                        command.send_signal(signum)
