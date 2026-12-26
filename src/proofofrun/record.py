"""Record one run: capture the state, run the command, write the receipt."""

from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import os
import posixpath
import re
import secrets
import signal
import sys
import threading
import time
from collections.abc import Collection, Iterable, Iterator
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, TextIO

from . import __version__
from .codestate import CodeState, Declared, Signatures
from .envinfo import (
    container_facts,
    environment_description,
    find_python,
    host_facts,
    probe_python,
)
from .gitstate import GitError, Repo, delete_temporary_folders, find_repo
from .hashing import (
    describe,
    look,
    one_form,
    sha256_file,
    signature,
    version_in,
    version_of,
)
from .metrics import load_metrics
from .outputs import (
    MAX_WROTE,
    changed_files,
    could_mix,
    files_left,
    listing,
    results_written,
)
from .receipts import (
    SCHEMA,
    STORE_DIRNAME,
    UNFINISHED,
    ReceiptError,
    Store,
    digest,
    is_absolute,
    one_line,
    short,
)
from .runner import CommandStartError, run_and_log
from .signals import NOTICES, STOPS, catchable

IGNORE_FILE = "ignore"
DEFAULT_SNAPSHOT_LIMIT = 100 * 1024 * 1024
# Past this many numbers in one results file, a number in a write-up is likely
# to match one of them by chance.
MANY_VALUES = 200
# The command gets this variable. A run that it starts can then say which run it is part of.
NESTING = "PROOFOFRUN_NESTING"
_NESTING_MARK = re.compile(r"[0-9a-f]{12}(?:/[0-9a-f]{12}){0,30}")
# The folders of an absolute path, up to the last slash. Messages from git have such paths.
_FOLDERS = re.compile(r"(?<![\w.~/\\-])(?:[A-Za-z]:)?(?:[/\\][^/\\\n'\"]*)*[/\\](?=[^/\\\s'\"])")


def _only_names(text: str, folders: Iterable[str]) -> str:
    """``text`` with nothing but the last part of each absolute path in it.

    Those in one of ``folders`` go first, because the name of a folder can have a quote in it,
    and that is also how a message ends a path.
    """
    for folder in sorted(folders, key=len, reverse=True):
        text = text.replace(folder.rstrip("/") + "/", "/")
    return _FOLDERS.sub("", text)


@dataclass
class Project:
    """Where receipts live, and the repository around them if there is one."""

    root: Path
    repo: Repo | None
    store: Store
    no_repo_reason: str | None = None

    def why_no_repo(self) -> str:
        """Why there is no repository to compare with, worded as a clause."""
        reason = self.no_repo_reason
        if not reason or reason.startswith("not a git repository"):
            return "this is not a git repository"
        return f"git cannot read this repository ({reason})"

    def spelled(self, paths: Iterable[str]) -> list[str]:
        """These paths as git writes them, if there is a repository."""
        return list(paths) if self.repo is None else self.repo.spelled(paths)


def real_path(path: str | os.PathLike[str]) -> str:
    """``path`` without symbolic links, and with the letters that a folder has on the disk.

    The disk of a Mac takes MyProject for a folder myproject, and git uses the second name.
    """
    real = os.path.realpath(path)
    if sys.platform == "darwin":
        import fcntl

        with contextlib.suppress(OSError):  # it is not there, or not a folder
            folder = os.open(real, os.O_RDONLY | os.O_DIRECTORY)
            try:
                found = fcntl.fcntl(folder, fcntl.F_GETPATH, bytes(1024))
            finally:
                os.close(folder)
            return os.fsdecode(found.partition(b"\0")[0]) or real
    return real


def find_project(cwd: Path) -> Project:
    cwd = Path(real_path(cwd))
    repo, reason = find_repo(cwd)
    if repo is not None:
        root = Path(real_path(repo.root))
        return Project(root, Repo(root), Store(root / STORE_DIRNAME))
    for candidate in (cwd, *cwd.parents):
        if os.path.isdir(candidate / STORE_DIRNAME):
            return Project(candidate, None, Store(candidate / STORE_DIRNAME), reason)
    return Project(cwd, None, Store(cwd / STORE_DIRNAME), reason)


def hashed(value: str) -> str:
    """What a private receipt stores for a name it must not reveal."""
    return "sha256:" + hashlib.sha256(value.encode("utf-8", "replace")).hexdigest()[:16]


def read_ignore_file(project: Project) -> list[str]:
    """The project's own patterns for paths that are not part of the experiment."""
    path = project.store.root / IGNORE_FILE
    try:
        # Bytes that are not UTF-8 are read as they are in the names of files.
        lines = path.read_bytes().decode("utf-8-sig", "surrogateescape").splitlines()
    except OSError:
        return []
    lines = [line.strip() for line in lines]
    return project.spelled(line for line in lines if line and not line.startswith("#"))


def stored_path(raw: str, cwd: Path, project: Project) -> tuple[str, Path]:
    """How a declared path is written in a receipt, and where it is on disk.

    Paths inside the project are stored relative to its root with forward
    slashes, so a receipt still makes sense in another checkout.
    """
    absolute = os.path.abspath(os.path.join(cwd, raw))
    absolute = os.path.join(real_path(os.path.dirname(absolute)), os.path.basename(absolute))
    try:
        relative = Path(absolute).relative_to(project.root)
    except ValueError:
        return Path(absolute).as_posix(), Path(absolute)
    return project.spelled([relative.as_posix()])[0], Path(absolute)


def _signatures(
    declared: list[tuple[str, Path]], project: Project, only: Iterable[str] | None = None
) -> Signatures:
    """The signature of each declared path, with the names in a directory as git writes them."""
    wanted = None if only is None else set(only)
    found: Signatures = {}
    for stored, path in declared:
        if wanted is not None and stored not in wanted:
            continue
        stamps = signature(path)
        if stamps is not None:
            stamps = dict(zip(project.spelled(stamps), stamps.values(), strict=True))
        found[stored] = stamps
    return found


def resolve_stored(stored: str, root: Path) -> Path:
    return Path(stored) if is_absolute(stored) else root / stored


def place_of(stored: str, root: Path) -> str:
    """Where a declared path really is, so that two ways to name one place are equal."""
    return one_form(real_path(resolve_stored(stored, root)))


def link_of(stored: str, root: Path) -> str:
    """Where a declared path is itself. If it is a link, ``place_of`` says where that leads."""
    folder, name = os.path.split(stored)
    return one_form(f"{place_of(folder, root)}/{name}")


def inside(folder: str, name: str) -> str:
    """The path of a file in a declared folder. The empty name is that of what was declared."""
    return f"{folder}/{name}" if name else folder


def _utc(moment: dt.datetime) -> str:
    return (
        moment.astimezone(dt.timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")
    )


@dataclass
class RunRequest:
    argv: list[str]
    cwd: Path
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    metrics: list[str] = field(default_factory=list)
    name: str | None = None
    python: str | None = None
    image: str | None = None
    snapshot: bool = True
    snapshot_limit: int = DEFAULT_SNAPSHOT_LIMIT
    private: bool = False


def _written(before: Any, after: Any) -> bool:
    if after is None:
        return False
    return before is None or before != after


def discard(stream: TextIO | None) -> None:
    """Drop what is left in ``stream`` after its reader went away.

    Python writes it once more at exit. If that fails too, it prints an error and
    changes the exit code.
    """
    if stream is None:
        return
    with contextlib.suppress(OSError, ValueError):
        devnull = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(devnull, stream.fileno())
        finally:
            os.close(devnull)


def _tell(text: str, err: TextIO) -> None:
    """Print a message. If nobody reads it any more, the run keeps its exit code all the same."""
    try:
        print(one_line(text), file=err)
    except (OSError, ValueError):
        if err is sys.stderr:
            discard(err)


class Interrupted(Exception):
    """A signal that stops proofofrun arrived while proofofrun itself was working."""

    def __init__(self, signum: int) -> None:
        super().__init__(signum)
        self.signum = signum


# SLURM, systemd and timeout can send a stop signal to each process of a run, and SLURM and
# timeout can send it twice. One that comes this long after another is a new request.
_NEW_REQUEST_SECONDS = 2.0


@dataclass
class _Progress:
    """What a stop signal or a failed write has to know about a run that is part way through."""

    err: TextIO
    leftovers: list[Path] = field(default_factory=list)
    receipt: Path | None = None  # where the receipt goes, set just before it is written
    exit_code: int | None = None  # the command's, once it has exited
    missed: list[int] = field(default_factory=list)  # SIGUSR1 and SIGUSR2 it did not get
    exited: threading.Event = field(default_factory=threading.Event)  # set once it has ended
    asked_at: float | None = None  # when the first stop signal after that came

    def goes_on(self, signum: int) -> bool:
        """Does the run go on after this stop signal?

        It does if the command has ended and only the receipt is left to write. The command
        can have died of the same signal before run gets its own, and the receipt is what
        remains of its work. A new request stops the run.
        """
        if not self.exited.is_set():
            return False
        if self.asked_at is not None:
            return time.monotonic() - self.asked_at < _NEW_REQUEST_SECONDS
        self.asked_at = time.monotonic()
        with contextlib.suppress(RuntimeError):  # the signal came while another line was printed
            _tell(
                f"proofofrun: note: {signal.Signals(signum).name} came after the command had "
                "ended, so the receipt is written first. To stop that, send it again after "
                f"{_NEW_REQUEST_SECONDS:g} seconds",
                self.err,
            )
        return True


@contextlib.contextmanager
def stop_cleanly(progress: _Progress | None = None) -> Iterator[None]:
    """Turn SIGINT, SIGTERM and SIGHUP into an exception, so temporary files are removed.

    SIGUSR1 and SIGUSR2 do the same, except in a run, which gives its ``progress``. There
    they are meant for the command, so they never stop the run: one that the command cannot
    get is noted. While the command is running, the runner passes all of these signals on to
    it instead. After that a stop signal lets the run write its receipt, and a second one
    stops it.
    """
    previous: dict[int, Any] = {}
    ending = False
    if threading.current_thread() is threading.main_thread():

        def stop(signum: int, _frame: Any) -> None:
            if ending or (progress is not None and progress.goes_on(signum)):
                return
            raise KeyboardInterrupt if signum == signal.SIGINT else Interrupted(signum)

        def miss(signum: int, _frame: Any) -> None:
            if progress is not None:
                progress.missed.append(signum)

        handlers = [(signum, stop) for signum in catchable(*STOPS)]
        notice = stop if progress is None else miss
        handlers += [(signum, notice) for signum in catchable(*NOTICES)]
        for signum, handler in handlers:
            with contextlib.suppress(OSError, ValueError):
                previous[signum] = signal.signal(signum, handler)
    try:
        yield
    finally:
        ending = True  # so that a signal does not stop this
        delete_temporary_folders()
        for signum, handler in previous.items():
            with contextlib.suppress(OSError, ValueError):
                signal.signal(signum, handler)


def record(request: RunRequest, err: TextIO) -> tuple[dict[str, Any] | None, int]:
    """Run the command and write its receipt.

    Returns the receipt, or None when the run was stopped or wrote none, and the exit code to use.
    """
    progress = _Progress(err)
    try:
        with stop_cleanly(progress):
            return _record(request, err, progress)
    except (Interrupted, KeyboardInterrupt) as stop:
        signum = stop.signum if isinstance(stop, Interrupted) else signal.SIGINT
        name = signal.Signals(signum).name
        if progress.receipt is not None and progress.receipt.exists():
            # The receipt was already in place, and it is complete.
            written = short(progress.receipt.stem)
            _tell(f"proofofrun: stopped by {name} after receipt {written} was written", err)
            _tell(f"proofofrun: cite it as [run:{written}]", err)
        else:
            _tell(f"proofofrun: stopped by {name}; no receipt was written", err)
        return None, 128 + signum
    except (OSError, GitError) as error:
        # The disk is full, for example. The command has not started if it has no exit code.
        if progress.exit_code is None:
            _tell(f"proofofrun: cannot record a run, so the command was not run: {error}", err)
            return None, 2
        _tell(
            f"proofofrun: the command finished with exit status {progress.exit_code}, but no "
            f"receipt was written: {error}",
            err,
        )
        return None, progress.exit_code or 2
    finally:
        for leftover in progress.leftovers:
            with contextlib.suppress(OSError):
                leftover.unlink()


# Folders that a run cannot declare as a whole. Its receipt is written there last, so a hash
# of all that is in them would be out of date at once.
_OWN = {".": "the project root", STORE_DIRNAME: f"the folder {STORE_DIRNAME}"}
_INSTEAD = {
    "input": "Declare the files that another run wrote",
    "output": "Declare the files that the command writes, or a folder that is there for them",
    "results file": "Declare the JSON file that the command writes",
}


def _declared(
    kind: str, paths: Iterable[str], cwd: Path, project: Project, warnings: list[str]
) -> list[tuple[str, Path]]:
    """What a run declared as one kind of file, each as it is stored and as it is found."""
    found = []
    for raw in paths:
        stored, path = stored_path(raw, cwd, project)
        if stored in _OWN:
            why = ""
            if kind == "input" and stored == "." and project.repo is not None:
                why = "The code tree has the project already. "
            warnings.append(
                f"{_OWN[stored]} was declared as {'a' if kind[0] == 'r' else 'an'} {kind}, and it "
                f"is left out of the {kind}s. {why}{_INSTEAD[kind]}"
            )
        else:
            found.append((stored, path))
    return found


def _declared_in(folder: Path, declared: Iterable[tuple[str, Path]]) -> list[str]:
    """The declared paths that are in ``folder``, each as its path from there."""
    root = real_path(folder)
    found = set()
    for _, path in declared:
        with contextlib.suppress(ValueError):  # it is somewhere else
            found.add(path.relative_to(root).as_posix())
    return sorted(found - {"."})


class _Input:
    """A declared input: its files before the command, and which are others after it."""

    def __init__(
        self,
        stored: str,
        path: Path,
        written: list[tuple[str, Path]],
        project: Project,
        private: bool,
    ) -> None:
        self.stored, self.path = stored, path
        # What the run declares as its output does not belong to what it reads. It is not
        # there yet, or it is the version of an earlier run.
        self.without = _declared_in(path, written) if os.path.isdir(path) else []
        read_at = dt.datetime.now(dt.timezone.utc)
        self.stamps = signature(path, self.without)
        about, files = look(path, self.without)
        self.versions = {file[1]: version_of(file) for file in files}
        # The command starts later, and another run can add a file here before it does.
        self.record = {"path": stored, **about, "read_at": _utc(read_at)}
        if self.without:
            self.record["without"] = self.without
        if about["kind"] == "dir":
            # A private receipt does not name files that the run only read.
            self.record["listing"] = None if private else listing(files, project.spelled)

    def changed(self, project: Project) -> dict[str, bool]:
        """The files that are not what they were before the command, by their paths from here.

        The empty name is that of the input itself. Each file has whether it was there before.
        """
        if self.record["kind"] not in ("file", "dir"):
            return {}
        now = signature(self.path, self.without)
        # A file can have come after the first look, been hashed, and be gone again.
        found = {*changed_files(self.stamps, now), *(self.versions.keys() - (now or {}).keys())}
        names = sorted(name for name in found if self._is_other(name))
        if self.record["kind"] == "dir" and names:
            there = [not name or name in self.versions for name in names]
            return dict(zip(project.spelled(names), there, strict=True))
        return {"": True} if names or now is None else {}

    def _is_other(self, name: str) -> bool:
        """Is this file no longer what was hashed, although a touch changes its stamp as well?

        The hash decides that. It is what the receipt has, and it is newer than the stamp:
        another run can have written the file in between.
        """
        if not name:  # an empty file has the hash of an empty directory
            about = describe(self.path)
            return any(about.get(key) != self.record[key] for key in ("kind", "sha256"))
        if name in self.versions:
            return version_in(self.path, name) != self.versions[name]
        # A hash of the directory does not cover pipes and sockets.
        full = os.path.join(self.path, name)
        return os.path.isfile(full) or os.path.islink(full)


def _about_input(stored: str, changed: list[str]) -> tuple[str, str]:
    """What to say about an input that changed during the run, and advice for the user."""
    text = f"input {stored} changed while the command ran"
    if len(changed) > 3:
        text += f" ({len(changed)} files in it)"
    elif changed != [stored]:
        text += f" ({', '.join(changed)})"
    them = "it" if len(changed) == 1 else "them"
    return text, f"If the command writes {them}, declare {them} with --output as well"


def _led_elsewhere(led: dict[str, str], cwd: Path, project: Project) -> list[str]:
    """What to say about declared paths that lead to another place than when the run started.

    ``led`` has the place of each in the receipt. A link on the way is followed at the start,
    because the code is recorded then, and git does not see what is behind a link.
    """
    found = []
    for raw, stored in led.items():
        now, _ = stored_path(raw, cwd, project)
        if place_of(now, project.root) != place_of(stored, project.root):
            found.append(
                f"'{raw}' was {stored} when the run started, and the receipt is about that file. "
                f"A link on the way leads to {now} now. Let the command copy what it wrote to a "
                "path that stays the same, and declare that one"
            )
    return found


def _wrote(before: Signatures, after: Signatures, root: Path) -> set[str]:
    """The files that the run wrote in what it declared as output, by where they really are."""
    found = set()
    for stored, stamps in before.items():
        names = changed_files(stamps, after[stored])
        if (stamps is None) != (after[stored] is None):
            names.append("")  # it came or went as a whole
        place = place_of(stored, root)
        found.update(one_form(inside(place, name)) for name in names)
    return found


def _left_by_run(
    stored: str, path: Path, before: Any, after: Any, project: Project, private: bool
) -> dict[str, Any]:
    """An output or a results file as a receipt has it.

    ``before`` and ``after`` are its signatures. Of a directory the receipt lists the files
    that the run wrote, and those that it left alone.
    """
    about, files = look(path)
    entry = {"path": stored, **about, "written_by_run": _written(before, after)}
    if entry["written_by_run"] and before is None:
        entry["created_by_run"] = True
    if entry["kind"] == "missing" and before is not None:
        entry["deleted_by_run"] = True
    if after is not None and os.path.isdir(path):
        wrote, others = files_left(before, after, files, project.spelled)
        if entry["written_by_run"]:
            entry["wrote"] = wrote
        if entry["kind"] == "dir":
            # A private receipt does not name files that the run did not write.
            entry["others"] = None if private else others
    return entry


def _not_written(
    stored: str,
    path: Path,
    stamps: Collection[str] | None,
    project: Project,
    code: CodeState | None,
) -> str:
    """What it means for an output that the run did not write it. ``stamps`` has its files.

    It counts like any other file of the project then, so it can be one that git ignores.
    """
    text = f"output {stored} was not written by this run"
    place = stored
    if os.path.islink(path):  # the code tree has the link, and not what is behind it
        real = os.path.relpath(real_path(path), project.root)
        (place,) = project.spelled([real.replace(os.sep, "/")])
    files = {posixpath.normpath(inside(place, name)) for name in stamps or ()}
    held = code.holds(files) if code is not None and files else None
    if held is None:
        return text
    if not held:
        return f"{text}, and the code tree does not have its content"
    what, it = ("it", "it") if len(held) == len(files) else ("what the code tree has of it", "that")
    return (
        f"{text}, so {what} counts as code: a later change to {it} makes this run's numbers stale"
    )


def _results(
    metrics: list[tuple[str, Path]],
    before: Signatures,
    after: Signatures,
    project: Project,
    private: bool,
) -> tuple[list[dict[str, Any]], list[str]]:
    """The results files as a receipt has them, with their numbers, and what is wrong with them."""
    records: list[dict[str, Any]] = []
    warnings: list[str] = []
    for stored, path in metrics:
        entry = _left_by_run(stored, path, before[stored], after[stored], project, private)
        entry["values"] = {}
        records.append(entry)
        if entry["kind"] != "file":
            warnings.append(f"results file {stored} is {entry['kind']} after the run")
            continue
        values, notes = load_metrics(path)
        if values is None:
            entry["error"] = notes[0]
            warnings.append(f"results file {stored}: {notes[0]}")
            continue
        entry["values"] = values
        warnings.extend(f"results file {stored}: {note}" for note in notes)
        if len(values) > MANY_VALUES:
            warnings.append(
                f"results file {stored} has {len(values)} numbers; with that many, "
                "a number in a write-up can match one by chance. Declare a file of "
                "final results, or name the result in the tag: [run:<id>#<name>]"
            )
        if not entry["written_by_run"]:
            warnings.append(
                f"results file {stored} was not written by this run; "
                "its numbers are left over from before and will not count"
            )
    return records, warnings


def _written_twice(body: dict[str, Any], store: Store, known: set[str]) -> list[str]:
    """What to say about runs that wrote one of this run's results files while it was going on.

    Only the receipts that came since are read, and ``known`` has the names of the others.
    """
    warnings = []
    ours = results_written(body)
    for path in store.paths() if ours else []:
        if path.name in known:
            continue
        try:
            other = store.load_file(path)
        except ReceiptError:
            continue
        both = sorted(ours.keys() & results_written(other).keys())
        if both and could_mix(body, other):
            warnings.append(
                f"run {short(other['id'])} wrote {both[0]} as well while this command ran, so one "
                "of the two receipts can have the numbers of the other run. Give each run a "
                "results file of its own"
            )
    return warnings


def _names_used_twice(records: list[dict[str, Any]]) -> str:
    """An example of a name that has different numbers in two results files, or ""."""
    first: dict[str, tuple[str, str]] = {}
    for entry in records:
        for name, text in entry["values"].items() if entry["written_by_run"] else []:
            path, value = first.setdefault(name, (entry["path"], text))
            if path != entry["path"] and Decimal(value) != Decimal(text):
                return f"{name} is {value} in {path} and {text} in {entry['path']}"
    return ""


def _left_out(receipt: dict[str, Any], store: Store, repo: Repo) -> list[str]:
    """A note if git ignores a part of what this run stored, so that a commit has not all of it.

    There is none if the pattern names the folder of the receipts. Somebody wants it then.
    """
    stored = {
        store.receipt_path(receipt["id"]): "receipt",
        store.log_path(receipt["log"]["sha256"]): "log",
    }
    if receipt["environment"]:
        stored[store.env_path(receipt["environment"]["hash"])] = "package list"
    parts = {os.path.relpath(path, repo.root): what for path, what in stored.items()}
    try:
        found = [
            (parts.get(path, path), pattern, source)
            for path, pattern, source in repo.ignored(list(parts))
            if STORE_DIRNAME.strip(".") not in pattern
        ]
    except GitError:
        return []
    if not found:
        return []
    what = " and the ".join(name for name, _, _ in found)
    _, pattern, source = found[0]
    return [
        f"git ignores the {what} of this run, because {source} has the pattern {pattern}. "
        f"verify needs all of a receipt, also in a clone. To commit it, use git add -f "
        f"{STORE_DIRNAME}"
    ]


def _record(
    request: RunRequest, err: TextIO, progress: _Progress
) -> tuple[dict[str, Any] | None, int]:
    cwd = Path(real_path(request.cwd))
    project = find_project(cwd)
    root, store, repo = project.root, project.store, project.repo
    warnings: list[str] = []

    try:
        store.prepare(in_git=repo is not None)
    except OSError as error:
        _tell(f"proofofrun: cannot write to {store.root}: {error}", err)
        return None, 2

    inputs, outputs, metrics = (
        _declared(kind, paths, cwd, project, warnings)
        for kind, paths in (
            ("input", request.inputs),
            ("output", request.outputs),
            ("results file", request.metrics),
        )
    )
    places = list(
        dict.fromkeys(stored for stored, _ in outputs + metrics if not is_absolute(stored))
    )

    # The inputs come first, because to hash them can take minutes, and the code should be
    # recorded just before the command starts.
    read = [
        _Input(stored, path, outputs + metrics, project, request.private) for stored, path in inputs
    ]
    for entry in (one.record for one in read):
        if entry["kind"] not in ("file", "dir"):
            warnings.append(f"input {entry['path']} is {entry['kind']}")

    with contextlib.ExitStack() as stack:
        code: CodeState | None = None
        if repo is None:
            reason = project.no_repo_reason or "not a git repository"
            warnings.append(f"the code state is not recorded: {reason}")
        else:
            code = CodeState(
                repo,
                store,
                Declared(places, (stored for stored, _ in inputs)),
                read_ignore_file(project),
                request.snapshot_limit if request.snapshot else None,
                stack,
            )
            warnings.extend(code.before())

        environment: dict[str, Any] | None = None
        executable, found_by = find_python(request.argv, request.python, str(cwd))
        if executable is None:
            warnings.append("no Python interpreter was found, so the environment is not recorded")
        else:
            probe = probe_python(executable, str(cwd))
            if probe is None:
                warnings.append(
                    f"{executable} could not be inspected, so the environment is not recorded"
                )
            else:
                description = environment_description(probe)
                shown = str(probe.get("executable") or executable)
                environment = {
                    "hash": store.write_env(description),
                    "python_version": description["version"],
                    "implementation": description["implementation"],
                    "executable": os.path.basename(shown) if request.private else shown,
                    "found_by": found_by,
                    "packages": len(description["packages"]),
                }

        host = host_facts()
        container = container_facts()
        if request.private:
            host["hostname"] = hashed(str(host["hostname"]))
            # Docker names a container after the first digits of its id, so the
            # id would give the host name away.
            if container and container.get("container_id"):
                container["container_id"] = hashed(container["container_id"])
        if request.image:
            container = dict(container or {"runtime": None, "container_id": None})
            container["image"] = request.image
            container["image_source"] = "flag"
        if request.private and container and is_absolute(container.get("image") or ""):
            # Apptainer gives the path of the image file.
            container["image"] = os.path.basename(container["image"].rstrip("/"))

        before = _signatures(outputs + metrics, project)
        written = [*request.outputs, *request.metrics]
        led = {raw: stored_path(raw, cwd, project)[0] for raw in written}
        known = {path.name for path in store.paths()}
        outer = _NESTING_MARK.fullmatch(os.environ.get(NESTING, ""))
        nesting = "/".join([*([outer.group()] if outer else []), secrets.token_hex(6)])

        temporary_log = store.logs_dir / f"{UNFINISHED}{secrets.token_hex(6)}.txt"
        progress.leftovers.append(temporary_log)
        try:
            with open(temporary_log, "wb") as log:
                environ = {**os.environ, NESTING: nesting}
                outcome = run_and_log(request.argv, str(cwd), log, progress.exited, environ)
                progress.exit_code = outcome.exit_code
                if outcome.log_error is not None:
                    raise outcome.log_error
        except CommandStartError as error:
            with contextlib.suppress(OSError):
                temporary_log.unlink()
            _tell(f"proofofrun: {error}", err)
            return None, error.exit_code
        elapsed = outcome.ended.ns - outcome.started.ns
        if outcome.output_left_open:
            warnings.append(
                "a background process kept the output open after the command exited; "
                "the log stops 1 second after the command did, and the process can end the next "
                "time it prints. Send its output to a file to let it go on"
            )

        # First what can change after the command has ended: the numbers and the code. To
        # hash the outputs can take minutes.
        after = _signatures(outputs + metrics, project)
        wrote = _wrote(before, after, root)
        declared = {place_of(stored, root) for stored in before}
        about_inputs = []
        for one in read:
            place, names = place_of(one.stored, root), one.changed(project)
            changed = [inside(one.stored, name) for name in names]
            led_on = link_of(one.stored, root) in wrote  # the run pointed ckpt/latest elsewhere
            others = {
                inside(one.stored, name): was_there
                for name, was_there in names.items()
                if not led_on and one_form(inside(place, name)) not in wrote
            }
            one.record["written_by_run"] = bool(changed) and not others
            if others:
                if len(others) > MAX_WROTE:
                    one.record["changed_during_run"] = [one.stored]
                else:
                    # The command may have read one version or the other of a file that was
                    # there. It cannot have missed one that was not.
                    for key, was_there in ("changed_during_run", True), ("added_during_run", False):
                        paths = [path for path, was in others.items() if was is was_there]
                        if paths:
                            one.record[key] = paths
                text, advice = _about_input(one.stored, list(others))
                warnings.append(f"{text}, and verify will report that. {advice}")
            elif changed and place not in declared:  # only a folder over it
                text, advice = _about_input(one.stored, changed)
                about_inputs.append(
                    f"{text}. It is in a directory that was declared as output, so verify takes "
                    "that for the work of the command, although somebody can have edited it "
                    f"meanwhile. {advice}"
                )
        metric_records, about_metrics = _results(metrics, before, after, project, request.private)
        about_code = []
        if code is not None:
            about_code = code.after(
                before, after, lambda only: _signatures(outputs + metrics, project, only)
            )
        # Another run can have started since the command ended, and this one may have seen its
        # files. From here on it only looks at its outputs.
        recorded_at = dt.datetime.now(dt.timezone.utc)
        output_records = []
        for stored, path in outputs:
            entry = _left_by_run(
                stored, path, before[stored], after[stored], project, request.private
            )
            if entry["kind"] not in ("file", "dir"):
                warnings.append(f"output {stored} is {entry['kind']} after the run")
            elif not entry["written_by_run"]:
                warnings.append(_not_written(stored, path, after[stored], project, code))
            output_records.append(entry)

        warnings.extend(about_metrics + _led_elsewhere(led, cwd, project) + about_code)

    # A log that is there already has the same content, unless somebody has edited it.
    log_sha256, log_bytes = sha256_file(temporary_log)
    os.replace(temporary_log, store.log_path(log_sha256))
    progress.leftovers.remove(temporary_log)

    in_project = os.path.relpath(cwd, root).replace(os.sep, "/")
    body: dict[str, Any] = {
        "schema": SCHEMA,
        "tool": f"proofofrun {__version__}",
        "name": request.name,
        "argv": list(request.argv),
        "cwd": None if request.private else cwd.as_posix(),
        "cwd_in_project": in_project,
        "started_at": _utc(outcome.started.utc),
        "ended_at": _utc(outcome.ended.utc),
        "recorded_at": _utc(recorded_at),
        "duration_seconds": f"{elapsed / 1e9:.3f}",
        "exit_code": outcome.exit_code,
        "signal": outcome.signal,
        "git": code.info if code is not None else None,
        "environment": environment,
        "host": host,
        "container": container,
        "nesting": nesting,
        "inputs": [one.record for one in read],
        "outputs": output_records,
        "metrics": metric_records,
        "log": {"sha256": log_sha256, "bytes": log_bytes},
    }
    warnings.extend(_written_twice(body, store, known))
    if request.private:
        files = [str(path) for _, path in inputs + outputs + metrics] + [executable or ""]
        files += filter(os.path.isabs, written)
        folders = {str(root), str(cwd), os.path.expanduser("~"), *map(os.path.dirname, files)}
        body["warnings"] = [_only_names(text, folders - {""}) for text in warnings]
    else:
        body["warnings"] = warnings
    progress.receipt = store.receipt_path(digest(body))
    receipt = store.write_receipt(body)

    for warning in warnings:
        _tell(f"proofofrun: warning: {warning}", err)
    if code is not None:
        about_inputs += [*code.notes, *_left_out(receipt, store, code.repo)]
    for note in about_inputs:
        _tell(f"proofofrun: note: {note}", err)
    for name in dict.fromkeys(signal.Signals(signum).name for signum in progress.missed):
        if name != outcome.signal:  # or the command died of its own before run got this one
            _tell(
                f"proofofrun: note: {name} came before the command started or after it ended, "
                "so the command did not get it",
                err,
            )
    name = short(receipt["id"])
    _tell(f"proofofrun: {summary_line(receipt)}", err)
    twice = _names_used_twice(metric_records)
    if twice:
        _tell(
            f"proofofrun: note: {twice}. In a tag, put the file before such a name: "
            f"[run:{name}#<file>:<name>]",
            err,
        )
    _tell(f"proofofrun: cite it as [run:{name}]", err)
    return receipt, outcome.exit_code


def metric_count(receipt: dict[str, Any]) -> int:
    return sum(
        len(entry.get("values", {}))
        for entry in receipt.get("metrics", [])
        if entry.get("written_by_run")
    )


def summary_line(receipt: dict[str, Any]) -> str:
    """One line that says what a receipt is."""
    parts = [f"receipt {short(receipt['id'])}", f"exit {receipt['exit_code']}"]
    parts.append(f"{float(receipt['duration_seconds']):.1f}s")
    git = receipt.get("git")
    if git:
        state = "dirty" if git["dirty"] else "clean"
        parts.append(f"tree {git['tree'][:10]} {state}")
    else:
        parts.append("no code tree")
    count = metric_count(receipt)
    parts.append(f"{count} result{'' if count == 1 else 's'}")
    return "  ".join(parts)
