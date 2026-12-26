"""The git side of a receipt: the commit, and the working tree as it actually is.

The working tree is hashed the way ``git add -A && git write-tree`` would hash
it, using a private index so the user's own index and working tree are never
touched. The result is a git tree id that covers tracked changes and untracked
files, and leaves out what ``.gitignore`` leaves out.
"""

from __future__ import annotations

import contextlib
import errno
import fnmatch
import os
import re
import secrets
import shutil
import subprocess
import tempfile
import threading
import unicodedata
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any, NamedTuple

from .hashing import is_junk
from .signals import ask

REF_PREFIX = "refs/proofofrun/trees/"
# The tree without any file, where git names objects with SHA-1 and with SHA-256.
EMPTY_TREES = (
    "4b825dc642cb6eb9a060e54bf8d69288fbee4904",
    "6ef19b41225c5369f1c104d45d8d85efa9b057b53b14b4b9b939dd74decc5321",
)
# Where a tree has the placeholder of a file whose content is not stored. It is not
# the file's own path, so restoring a tree never overwrites the file itself.
HASHED_DIR = ".proofofrun/hashed/"
_HASH = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")  # SHA-1, or SHA-256 where git uses that
# Where a message of git starts. A file name in one can have a line break, and a program that
# git starts, such as a filter, prints something of its own.
_MESSAGES = re.compile(r"^(?=(?:error|warning|fatal|hint):)", re.MULTILINE)
# What git add says about a file that it cannot read, or that it adds under no circumstances.
_ITS_OWN_FAULT = re.compile(
    r"open\(\".+?\"\): [^\n]*|invalid path '.+?'$|'.+?/' does not have a commit checked out"
    r"|.+?: can only add regular files[^\n]*",
    re.DOTALL | re.MULTILINE,
)
# And after the reason, if there is one.
_NOT_ADDED = re.compile(
    r"unable to (?:index file|add) '(.+?)'(?: to index)?$", re.DOTALL | re.MULTILINE
)
# Its warnings about a folder that it cannot look into, and about a file of rules that it cannot
# read, such as a .gitignore. Those in the home folder of the user are not about the code.
_FOLDER = re.compile(r"could not open directory '([^/].*?)': [^\n]*", re.DOTALL)
_RULES = re.compile(r"unable to access '[^/].*?': [^\n]*", re.DOTALL)
# The name in one of these lines. A line about a file that is not a regular one starts with it.
_SUBJECT = re.compile(r"open\(\"(.+?)\"\): |[^']*'(.+?)'|(.+?): ", re.DOTALL)
# How a line about a tracked file in a locked folder ends. It starts with the name as well, and
# not with a word such as error. A program that git starts can print one like it.
_NO_ACCESS = tuple(f": {os.strerror(code)}" for code in (errno.EACCES, errno.EPERM, errno.EIO))
# And one about a file or folder that was gone when git got to it. Nothing is missing then.
_GONE = f": {os.strerror(errno.ENOENT)}"

# Never source, and written as a side effect of running code.
JUNK_PATTERNS = ("**/__pycache__/**", "**/*.py[co]", "**/.DS_Store")
# Files that usually hold keys or passwords. The snapshot is stored under a ref
# that may be pushed, so a run never stores their content. The tree has a
# placeholder for each that names the git blob id of the content, so an edit to
# one still changes the tree.
SECRET_PATTERNS = (
    "**/.env",
    "**/.env.*",
    "**/.envrc",
    "**/.npmrc",
    "**/.pypirc",
    "**/credentials",
    "**/credentials.json",
    "**/secrets.json",
    "**/secrets.toml",
    "**/secrets.yaml",
    "**/secrets.yml",
    "**/*.pem",
    "**/*.key",
    "**/*.p12",
    "**/*.pfx",
    "**/id_rsa",
    "**/id_dsa",
    "**/id_ecdsa",
    "**/id_ed25519",
    "**/.netrc",
    "**/.pgpass",
    "**/.git-credentials",
)


# Files with these names are code wherever they are, also in a directory that a run
# declared as its output.
SOURCE_SUFFIXES = (
    *(".py", ".pyx", ".ipynb", ".sh", ".bash", ".zsh", ".r", ".R", ".Rmd", ".jl", ".m", ".lua"),
    *(".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".cu", ".cuh", ".rs", ".go", ".java", ".scala"),
    *(".js", ".ts", ".pl", ".rb", ".sql", ".f90", ".stan", ".smk", ".mk"),
)
SOURCE_NAMES = ("Makefile", "Dockerfile", "Snakefile")

# How many paths one git command is given at a time.
_BATCH = 500
# How often git add is started again when a file went away or shrank while it was working.
_TRIES = 10
# Objects that are deleted again are not compressed. That took most of the time of a check.
_NOT_COMPRESSED = ("core.looseCompression=0", "pack.compression=0")


class _Folders(threading.local):
    """The temporary folders of this thread. Another one can be in the middle of its own run."""

    def __init__(self) -> None:
        self.paths: list[str] = []


_FOLDERS = _Folders()


class GitError(RuntimeError):
    """A git command that has to work did not."""


def delete_temporary_folders() -> None:
    """Delete those that are still there because a stop signal came at the wrong moment."""
    while _FOLDERS.paths:
        shutil.rmtree(_FOLDERS.paths[-1], ignore_errors=True)
        _FOLDERS.paths.pop()


def is_source(path: str) -> bool:
    """Does the name of this file say that it is code?"""
    return path.endswith(SOURCE_SUFFIXES) or path.rsplit("/", 1)[-1] in SOURCE_NAMES


def covered(path: str, paths: Collection[str]) -> bool:
    """Is ``path`` one of ``paths``, or inside a directory that is?"""
    parts = path.split("/")
    return any("/".join(parts[:end]) in paths for end in range(len(parts), 0, -1))


def is_ignored(path: str, patterns: Iterable[str]) -> bool:
    """Does one of the project's ignore patterns cover ``path``?

    A pattern is a shell-style glob matched against the whole path from the
    top of the project, and ``*`` also crosses ``/``. A pattern that names a
    directory covers everything in it.
    """
    return ignored_by(path, patterns) is not None


def ignored_by(path: str, patterns: Iterable[str]) -> str | None:
    """The first of the project's ignore patterns that covers ``path``, if one does."""
    for pattern in patterns:
        bare = pattern.rstrip("/")
        if bare and (fnmatch.fnmatchcase(path, bare) or fnmatch.fnmatchcase(path, bare + "/*")):
            return pattern
    return None


def _flagged(listing: bytes, off_disk: Callable[[bytes, bytes], bool]) -> list[bytes]:
    """Entries of ``git ls-files -v -s -z`` whose flags make git skip the file on disk.

    Each one as ``git update-index --index-info`` takes it: mode, hash, stage and path. A file
    that a sparse checkout keeps ``off_disk`` keeps its flag and its committed content.
    """
    found: list[bytes] = []
    for line in listing.split(b"\0"):
        tag, entry = line[:1], line[2:]
        path = entry.partition(b"\t")[2]
        if path and (tag.islower() or tag == b"S") and not off_disk(tag, path):
            found.append(entry)
    return found


def _object(name: str) -> str:
    """``name``, the hash of a git object, unless git would take it for an option.

    These come from receipts, and a receipt can come from somebody else. With
    ``--output=FILE`` for a tree, git diff-tree empties that file.
    """
    if name.startswith("-"):
        raise GitError(f"{name!r} is not the name of a git object")
    return name


def _may_be_revision(text: str) -> bool:
    """Can this, which is from a report, be given to git as the name of a commit?"""
    return bool(text) and not text.startswith("-") and "\0" not in text


def _escaped(path: str) -> str:
    """``path`` as a git glob that matches only that path and starts with a backslash."""
    text = "".join("\\" + char if char in "*?[\\" else char for char in path)
    return text if text.startswith("\\") else "\\" + text


def _has_name(path: str, pattern: str) -> bool:
    """Does the last part of ``path`` match ``pattern``, a glob such as ``**/*.pem``?"""
    return fnmatch.fnmatchcase(path.rsplit("/", 1)[-1], pattern.removeprefix("**/"))


def _real(path: str) -> str:
    """The file that a path in a tree stands for: a placeholder stands for another file."""
    return path.removeprefix(HASHED_DIR)


@dataclass(frozen=True)
class Excludes:
    """Paths left out of a tree hash.

    ``paths`` are literal, ``patterns`` are git globs for files that are never
    source, and ``ignore`` holds the project's own patterns from
    ``.proofofrun/ignore``. A file whose name matches ``hashed`` has a
    placeholder in the tree that names the git blob id of its content. The
    content itself is never stored. ``kept`` names the files and the repositories that
    stay in the tree although one of ``paths`` covers them: code that was there before
    a run wrote in the same place.
    """

    paths: tuple[str, ...] = ()
    patterns: tuple[str, ...] = JUNK_PATTERNS
    ignore: tuple[str, ...] = ()
    hashed: tuple[str, ...] = ()
    kept: frozenset[str] = frozenset()

    def hashes_only(self, path: str) -> bool:
        """Does the tree have a placeholder for this file, if it has the file at all?"""
        return any(_has_name(path, pattern) for pattern in self.hashed)

    def leaves_out(self, path: str) -> bool:
        """Is ``path`` at or under one of ``paths`` and not kept, or does ``ignore`` cover it?"""
        return (covered(path, self.paths) and not covered(path, self.kept)) or (
            is_ignored(path, self.ignore)
        )

    def exclude_specs(self) -> list[str]:
        literal = [f":(exclude,literal){path}" for path in self.paths]
        return literal + [f":(exclude,glob){pattern}" for pattern in self.patterns]

    def path_specs(self) -> list[str]:
        """``paths``, excluded in a form ``git add`` accepts for a path git ignores.

        ``git add`` fails when a literal pathspec names a path that
        ``.gitignore`` covers, even if the pathspec excludes it: it takes that
        for a request to add an ignored file. A glob that starts with an
        escape is not compared that way, and matches the same paths.
        """
        specs: list[str] = []
        for path in self.paths:
            glob = _escaped(path)
            specs += [f":(exclude,glob){glob}", f":(exclude,glob){glob}/**"]
        return specs

    def ignore_specs(self) -> list[str]:
        """The ignore patterns that git reads just as ``is_ignored`` does, excluded.

        git stores every file it adds, so a file that is taken out of the tree afterwards
        still takes up space. A pattern that git might read more widely is not here,
        because git add would then pass over an edited file that the pattern does not
        cover. All patterns are applied to the tree itself later, by ``is_ignored``.
        """
        specs: list[str] = []
        for pattern in self.ignore:
            bare = pattern.rstrip("/")
            plain = bare.isascii() and bare.isprintable() and not any(c in bare for c in "?[\\")
            if not plain or {"", ".", ".."} & set(bare.split("/")):
                continue
            # git add fails when the fixed start of a pathspec names a path that .gitignore
            # covers. An escape or a star at the start leaves no fixed part.
            spec = bare if bare.startswith("*") else "\\" + bare
            specs += [f":(exclude){spec}", f":(exclude){spec}/*"]
        return specs

    def add_specs(self) -> list[str]:
        """What ``git add`` leaves out. Hashed files are added apart, so nothing stores them."""
        patterns = self.patterns + self.hashed
        return (
            self.path_specs()
            + [f":(exclude,glob){pattern}" for pattern in patterns]
            + self.ignore_specs()
        )

    def match_specs(self) -> list[str]:
        literal = [f":(literal){path}" for path in self.paths]
        return literal + [f":(glob){pattern}" for pattern in self.patterns]


def recorded_excludes(git: dict[str, Any]) -> Excludes:
    """What the code tree of a receipt leaves out, from the ``git`` part of the receipt."""
    return Excludes(
        paths=tuple(git.get("excluded", [])),
        patterns=tuple(git.get("excluded_patterns", [])),
        ignore=tuple(git.get("ignored", [])),
        hashed=tuple(git.get("hashed_patterns", [])),
        kept=frozenset(git.get("kept", [])),
    )


@dataclass(frozen=True)
class Change:
    """One line of ``git status``."""

    path: str
    status: str
    submodule: str = "N..."

    @property
    def untracked(self) -> bool:
        return self.status == "??"

    @property
    def dirty_submodule(self) -> bool:
        return self.submodule.startswith("S") and self.submodule[2:] != ".."

    @property
    def nested(self) -> bool:
        """Is this an untracked directory with a git repository of its own, such as a clone?

        git status lists every untracked file by its name, and only such a directory as one.
        """
        return self.untracked and self.path.endswith("/")


@dataclass
class Errors:
    """What git add said about files that it could not hash, and about anything else that failed."""

    files: list[str] = field(default_factory=list)  # why, in its own words
    names: list[str] = field(default_factory=list)  # all of them once Scratch.errors() has asked
    other: list[str] = field(default_factory=list)  # such as a filter that failed
    # It goes on without a .gitignore that it cannot read. The tree has all files then.
    rules: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return any(vars(self).values())

    def __iadd__(self, more: Errors) -> Errors:
        for kind, lines in vars(more).items():
            getattr(self, kind).extend(lines)
        return self

    def beyond(self, known: Errors) -> Errors:
        """Those that ``known`` does not have."""
        there = {kind: set(lines) for kind, lines in vars(known).items()}
        return Errors(
            *(
                [line for line in mine if line not in there[kind]]
                for kind, mine in vars(self).items()
            )
        )


def _read_errors(raw: bytes) -> tuple[Errors, str]:
    """The errors in what git add printed, and why it could not store a file, if that is one."""
    errors, lost = Errors(), ""
    waiting: list[str] = []  # errors that can be the reason for the next line
    for message in _MESSAGES.split(_text(raw)):
        # The first one can be what comes before any message of git.
        kind, _, text = message.partition(": ") if _MESSAGES.match(message) else ("", "", message)
        folder = _FOLDER.match(text) if kind == "warning" else None
        rules = _RULES.match(text) if kind == "warning" else None
        refused = _NOT_ADDED.match(text) if kind == "error" else None
        fault = _ITS_OWN_FAULT.match(text) if kind == "error" else None
        known = folder or rules or refused or fault
        line = known.group() if known else text.partition("\n")[0] if kind else ""
        if folder:
            if not line.endswith(_GONE):
                errors.files.append(line)
                errors.names.append(folder.group(1))
        elif rules:
            errors.rules.append(line)
        elif refused:
            reason = waiting.pop() if waiting else ""
            if reason.endswith(": failed to insert into database") and waiting:
                reason = waiting.pop()
            # Since version 2.53, git says this about a repository that it refuses, too.
            by_rule = line.startswith("unable to add '") or line.endswith("/'")
            if by_rule or _ITS_OWN_FAULT.match(reason):
                if reason and not _SUBJECT.match(reason):
                    reason = f"{refused.group(1)}: {reason}"
                errors.files.append(reason or line)
            else:
                lost = lost or reason or line
        elif kind in ("error", "fatal"):
            waiting.append(line)
        rest = text[len(line) :].splitlines()
        errors.other += [each for each in rest if each.endswith(_NO_ACCESS)]
    for line in waiting:
        (errors.files if _ITS_OWN_FAULT.match(line) else errors.other).append(line)
    return errors, lost


class Listing(NamedTuple):
    """What git sees in one folder."""

    tracked: set[str]  # also files that are gone, and submodules
    files: set[str]  # new files that git would add
    repositories: set[str]  # folders of other repositories, such as clones


# git sets some of these for a hook, and then every git command there is about the repository
# of the hook. A command about another repository has to go without them. The list is that of
# git rev-parse --local-env-vars, but for the settings that somebody gave with git -c.
_ABOUT_ONE_REPOSITORY = (
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_COMMON_DIR",
    "GIT_CONFIG",
    "GIT_DIR",
    "GIT_GRAFT_FILE",
    "GIT_IMPLICIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_NO_REPLACE_OBJECTS",
    "GIT_OBJECT_DIRECTORY",
    "GIT_PREFIX",
    "GIT_REPLACE_REF_BASE",
    "GIT_SHALLOW_FILE",
    "GIT_WORK_TREE",
)


def _env(extra: Mapping[str, str | None] | None = None) -> dict[str, str]:
    """The environment for a git command. What is None in ``extra`` is taken out of it."""
    env = dict(os.environ)
    env["GIT_OPTIONAL_LOCKS"] = "0"
    env["GIT_TERMINAL_PROMPT"] = "0"
    # git translates its messages, the "error:" and "fatal:" prefixes included.
    # They are read here, so ask for the untranslated ones.
    env["LC_ALL"] = "C"
    env["LANGUAGE"] = "C"
    # These change how git reads every pathspec it is given here.
    for name in ("LITERAL", "GLOB", "NOGLOB", "ICASE"):
        env.pop(f"GIT_{name}_PATHSPECS", None)
    for name, value in (extra or {}).items():
        if value is None:
            env.pop(name, None)
        else:
            env[name] = value
    return env


def _run(
    args: list[str],
    cwd: Path,
    extra: Mapping[str, str | None] | None = None,
    stdin: bytes | None = None,
    config: Iterable[str] = (),
) -> subprocess.CompletedProcess[bytes]:
    index = (extra or {}).get("GIT_INDEX_FILE")
    if index:
        # The user's hooks are about the user's index, and this is a private one.
        config = [*config, "core.hooksPath=/dev/null"]
    command = [
        "git",
        # Set to true, this makes git mark every file it adds to an index as unchanged
        # from then on, so a second look at the working tree would miss an edit.
        "-c",
        "core.ignoreStat=false",
        # A split index would put part of a private index into the repository.
        "-c",
        "core.splitIndex=false",
        # This can name a program that git starts and asks which files changed. It can be
        # wrong, and git status is also run in repositories inside this one, which may
        # come from anywhere.
        "-c",
        "core.fsmonitor=false",
        # Set to true, this makes git add refuse a file whose line endings it would change.
        # It protects what a user commits, and nothing here is a commit.
        "-c",
        "core.safecrlf=false",
        *(part for setting in config for part in ("-c", setting)),
        *args,
    ]
    env = _env(extra)

    def tidy_up() -> None:
        # git removes its lock file when SIGTERM ends it, but not when SIGUSR1 does. The
        # index is one of our own, which nothing else uses.
        if index:
            with contextlib.suppress(OSError):
                os.unlink(f"{index}.lock")

    try:
        return ask(command, tidy_up=tidy_up, cwd=cwd, env=env, input=stdin, capture_output=True)
    except (OSError, ValueError) as error:
        # git is gone, or it cannot be given such arguments: they are too long together, as
        # they can be in a receipt that somebody wrote by hand.
        raise GitError(f"git could not be started ({error})") from error


def _text(raw: bytes) -> str:
    return raw.decode("utf-8", "replace")


def _first_line(raw: bytes, fallback: str) -> str:
    lines = [line.strip() for line in _text(raw).splitlines() if line.strip()]
    return lines[0] if lines else fallback


def parse_status(raw: bytes) -> list[Change]:
    """Parse ``git status --porcelain=v2 -z``."""
    changes: list[Change] = []
    parts = raw.split(b"\0")
    index = 0
    while index < len(parts):
        entry = parts[index]
        index += 1
        if not entry:
            continue
        kind = entry[:1]
        if kind == b"1":
            fields = entry.split(b" ", 8)
            status, submodule, path = fields[1], fields[2], fields[8]
        elif kind == b"2":
            fields = entry.split(b" ", 9)
            status, submodule, path = fields[1], fields[2], fields[9]
            index += 1  # the original path of a rename follows as its own entry
        elif kind == b"u":
            fields = entry.split(b" ", 10)
            status, submodule, path = fields[1], fields[2], fields[10]
        elif kind == b"?":
            status, submodule, path = b"??", b"N...", entry[2:]
        else:
            continue
        changes.append(
            Change(
                path=os.fsdecode(path),
                status=_text(status).replace(".", ""),
                submodule=_text(submodule),
            )
        )
    return changes


def find_repo(start: Path) -> tuple[Repo | None, str | None]:
    """The repository whose working tree contains ``start``, or the reason there is none."""
    if shutil.which("git") is None:
        return None, "git is not installed"
    try:
        proc = _run(["rev-parse", "--show-toplevel"], start)
    except GitError as error:
        return None, str(error)
    if proc.returncode != 0:
        reason = _first_line(proc.stderr, "not a git repository").removeprefix("fatal: ")
        # git refuses a repository that belongs to another user, which is the
        # usual state of a bind mount in a container. Pass its remedy along.
        remedy = [
            line.strip()
            for line in _text(proc.stderr).splitlines()
            if line.strip().startswith("git config ") and "safe.directory" in line
        ]
        if remedy:
            reason += (
                ". git does not trust a repository owned by another user; "
                f"to allow it, run: {remedy[0]}"
            )
        return None, reason
    top = os.fsdecode(proc.stdout)
    if top.endswith("\n"):
        top = top[:-1]
    if not top:
        return None, "git reported no working tree"
    return Repo(Path(top)), None


def _lfs_in(folder: str) -> tuple[str, ...]:
    """A setting for git commands that read files but should not leave anything behind.

    git runs the filter of Git LFS on a file that it adds, and git status does so on one that
    has changed. The filter keeps a copy of each such file, by default in the repository.
    """
    return (f"lfs.storage={folder}",)


class Repo:
    """A git working tree."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def git(
        self,
        *args: str,
        extra: Mapping[str, str | None] | None = None,
        stdin: bytes | None = None,
        check: bool = True,
        config: Iterable[str] = (),
    ) -> subprocess.CompletedProcess[bytes]:
        proc = _run(list(args), self.root, extra, stdin, config)
        if check and proc.returncode != 0:
            shown = " ".join(args[:2])
            raise GitError(f"git {shown} failed: {_first_line(proc.stderr, 'no message')}")
        return proc

    def _rev(self, expression: str) -> str | None:
        proc = self.git("rev-parse", "--verify", "-q", expression, check=False)
        value = _text(proc.stdout).strip()
        return value if proc.returncode == 0 and _HASH.fullmatch(value) else None

    @cached_property
    def _composes(self) -> bool:
        try:
            setting = self.git("config", "--type=bool", "core.precomposeunicode", check=False)
        except GitError:  # it cannot be started any more
            return False
        return setting.stdout.strip() == b"true"

    def spelled(self, paths: Iterable[str]) -> list[str]:
        """These paths, which are from the disk or typed by the user, as git writes them.

        A file name on macOS can have a letter and its accent apart. git joins them in the
        names that it lists, and by the same rules in its arguments, so it can be asked.
        """
        result = list(paths)
        odd = [i for i, path in enumerate(result) if not path.isascii() and len(path) <= 1024]
        if not odd or not self._composes:
            return result
        for start in range(0, len(odd), 200):
            batch = odd[start : start + 200]
            # A line between every two paths. It cannot be part of a path.
            arguments = [part for i in batch for part in (result[i], "//")]
            joined, answers = ["core.precomposeunicode=true"], []
            with contextlib.suppress(GitError):
                proc = self.git("rev-parse", "--", *arguments, config=joined)
                answers = os.fsdecode(proc.stdout).removeprefix("--\n").split("\n//\n")[:-1]
            if len(answers) != len(batch):
                # The command of a run can have broken git, and its receipt is still due. This
                # form differs from the one of git in a few rare characters.
                answers = [unicodedata.normalize("NFC", result[i]) for i in batch]
            for i, answer in zip(batch, answers, strict=True):
                result[i] = answer
        return result

    def head(self) -> str | None:
        return self._rev("HEAD^{commit}")

    def branch(self) -> str | None:
        proc = self.git("symbolic-ref", "-q", "--short", "HEAD", check=False)
        value = _text(proc.stdout).strip()
        return value if proc.returncode == 0 and value else None

    def cut_off(self, state: dict[str, Any]) -> bool:
        """Is the code of a run missing only because this is a shallow clone?

        CI services make one, which has the newest commit alone. ``state`` is what a receipt
        says about git. A run on a clean checkout used the tree of its commit, so the rest of
        the history is all that it takes.
        """
        commit = state.get("commit")
        if state["dirty"] or not commit or self.resolve_commit(commit):
            return False
        return self.git("rev-parse", "--is-shallow-repository").stdout.strip() == b"true"

    def ignored(self, paths: list[str]) -> list[tuple[str, str, str]]:
        """The files that git ignores: each with the pattern that says so, and its file.

        A negated pattern keeps a file. git names the file of the pattern as it is configured.
        """
        listing = self.git(
            *("check-ignore", "-v", "-z", "--stdin"),
            stdin=b"\0".join(os.fsencode(path) for path in paths),
            check=False,
        ).stdout
        parts = [os.fsdecode(part) for part in listing.split(b"\0")]
        found = zip(parts[0::4], parts[2::4], parts[3::4], strict=False)
        return [(path, pattern, source) for source, pattern, path in found if pattern[:1] != "!"]

    def resolve_commit(self, rev: str) -> str | None:
        return self._rev(f"{rev}^{{commit}}") if _may_be_revision(rev) else None

    def resolve_tree(self, rev: str) -> str | None:
        return self._rev(f"{rev}^{{tree}}") if _may_be_revision(rev) else None

    def git_path(self, name: str) -> str:
        raw = os.fsdecode(self.git("rev-parse", "--git-path", name).stdout)
        if raw.endswith("\n"):
            raw = raw[:-1]
        return raw if os.path.isabs(raw) else os.path.join(self.root, raw)

    def temporary_folder(self) -> str:
        """Make a folder for temporary files.

        It is where other programs have theirs as well. If that is in the working tree, git
        would take ours for code, so it is in git's own directory then.
        """
        if not os.path.isdir(tempfile.gettempdir()):
            tempfile.tempdir = None  # it was there before a long run, so Python looks again
        usual = Path(os.path.realpath(tempfile.gettempdir()))
        place = None
        # A Mac takes a folder in other letters for the same one, so the names do not tell.
        if any(os.path.samefile(self.root, above) for above in (usual, *usual.parents)):
            place = os.fsdecode(self.git("rev-parse", "--absolute-git-dir").stdout).rstrip("\n")
        # TMPDIR can be a relative path, and git is started in another folder.
        place = os.path.abspath(place or tempfile.gettempdir())
        folder = os.path.join(place, f"proofofrun-{secrets.token_hex(8)}")
        _FOLDERS.paths.append(folder)  # before it is there: a stop signal can come at any moment
        os.mkdir(folder, 0o700)
        return folder

    @contextlib.contextmanager
    def _temporary(self) -> Iterator[str]:
        folder = self.temporary_folder()
        try:
            yield folder
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    def ignored_submodules(self) -> list[str]:
        """The folders of the submodules that git is told to ignore completely."""
        if not os.path.isfile(self.root / ".gitmodules"):
            return []
        submodules: dict[str, dict[str, str]] = {}
        wanted = ("-z", "--get-regexp", r"^submodule\..*\.(path|ignore)$")
        for place in (("-f", ".gitmodules"), ()):  # the second one is what the user has set
            listed = os.fsdecode(self.git("config", *place, *wanted, check=False).stdout)
            for entry in listed.split("\0"):
                key, _, value = entry.partition("\n")
                name, _, setting = key.rpartition(".")
                submodules.setdefault(name, {})[setting] = value
        return [
            settings["path"]
            for settings in submodules.values()
            if settings.get("ignore") == "all" and settings.get("path")
        ]

    def commit_in(self, folder: str) -> str | None:
        """The commit that is checked out in a repository inside this one, if one is there."""
        if not os.path.lexists(self.root / folder / ".git"):
            return None
        apart = dict.fromkeys(_ABOUT_ONE_REPOSITORY)
        inside = Repo(self.root / folder)
        head = inside.git("rev-parse", "-q", "--verify", "HEAD^{commit}", extra=apart, check=False)
        return _text(head.stdout).strip() or None

    def changes(self, excludes: Excludes) -> list[Change]:
        """What differs between HEAD and the working tree, untracked files included."""
        return self.split_changes(excludes)[0]

    def split_changes(self, excludes: Excludes) -> tuple[list[Change], list[Change]]:
        """The changes, and apart from them the tracked files that the ignore patterns hide.

        A tracked file that differs from HEAD and that an ignore pattern covers is
        an edit the tree hash does not show. Run and check warn about those.
        """
        with self._temporary() as folder:
            extra: dict[str, str] = {}
            if self.skipped():
                # git status does not look at these files. Ask it with the flags cleared.
                index = os.path.join(folder, "index")
                shutil.copy2(self.git_path("index"), index)
                self.unflag(index)
                extra = {"GIT_INDEX_FILE": index}
            found = self._status([".", *excludes.exclude_specs()], extra, folder)
            if excludes.kept:
                # git cannot leave out a directory except for some of the files in it.
                holders = [f":(literal){path}" for path in excludes.paths]
                found += [
                    item
                    for item in self._status(holders, extra, folder)
                    if item.path.rstrip("/") in excludes.kept
                ]
        seen: list[Change] = []
        hidden: list[Change] = []
        for item in found:
            if not is_ignored(item.path, excludes.ignore):
                seen.append(item)
            elif not item.untracked:
                hidden.append(item)
        return seen, hidden

    def _status(self, specs: list[str], extra: dict[str, str], folder: str) -> list[Change]:
        # .gitmodules can tell git to ignore changes in a submodule. They count all the same.
        command = ("status", "--porcelain=v2", "-z", "--untracked-files=all")
        command += ("--ignore-submodules=none", "--", *specs)
        return parse_status(self.git(*command, extra=extra, config=_lfs_in(folder)).stdout)

    def nested_edits(self, changes: Iterable[Change], excludes: Excludes) -> list[str]:
        """Files with uncommitted changes in the repositories inside this one.

        A tree has a submodule, or a clone, only as the commit that is checked out in it,
        so it does not show these. In a directory that a run declared as output, new files
        that are not code by their name are outputs.
        """
        found: list[str] = []
        for item in changes:
            if not (item.nested or item.dirty_submodule):
                continue
            folder = item.path.rstrip("/")
            try:
                inside = Repo(self.root / folder)._status_of_stranger()
            except GitError:
                found.append(folder)  # git cannot say what differs in there
                continue
            for inner in inside:
                path = f"{folder}/{inner.path}"
                output = inner.untracked and covered(path, excludes.paths) and not is_source(path)
                if not (output or excludes.leaves_out(path) or is_junk(path)):
                    found.append(path)
        return sorted(found)

    def _status_of_stranger(self) -> list[Change]:
        """``git status`` in a repository that can come from anywhere.

        Its settings can name programs that git status starts: filters for the content of
        files, and commands that fetch what a partial clone does not have. The filters are
        set to nothing and fetching is not allowed. The repositories inside this one are
        compared by their commit only, because these settings do not reach them.
        """
        apart = dict.fromkeys(_ABOUT_ONE_REPOSITORY)
        settings = ("config", "--show-scope", "-z", "--get-regexp", r"^filter\.")
        answer = self.git(*settings, check=False, extra=apart)
        if answer.returncode > 1:  # 1 says that there are none
            raise GitError("git cannot list the filters of a repository")
        listed = os.fsdecode(answer.stdout).split("\0")
        own = {
            entry.partition("\n")[0].rpartition(".")[0]
            for scope, entry in zip(listed[::2], listed[1::2], strict=False)
            if scope in ("local", "worktree")
        }
        if any("=" in name for name in own):
            raise GitError("a filter with such a name cannot be set to nothing")
        off = [
            f"{name}.{part}" for name in own for part in ("clean=", "process=", "required=false")
        ]
        command = ("status", "--porcelain=v2", "-z", "--untracked-files=all")
        with self._temporary() as folder:
            status = self.git(
                *command,
                "--ignore-submodules=dirty",
                extra={**apart, "GIT_ALLOW_PROTOCOL": ""},
                config=[*off, *_lfs_in(folder)],
            )
        return parse_status(status.stdout)

    def on_disk(self, paths: Iterable[str]) -> set[str]:
        """Those of ``paths`` that are there as git sees it. It does not look behind a link."""
        linked: dict[str, bool] = {"": False}

        def behind_link(folder: str) -> bool:
            if folder not in linked:
                above = folder.rpartition("/")[0]
                linked[folder] = behind_link(above) or os.path.islink(self.root / folder)
            return linked[folder]

        return {
            path
            for path in paths
            if os.path.lexists(self.root / path) and not behind_link(path.rpartition("/")[0])
        }

    def listed(self, places: Iterable[str]) -> Listing:
        """What is at or under these paths.

        A tracked file that a sparse checkout leaves off the disk is not in it.
        """
        wanted = list(places)
        tracked: set[str] = set()
        new: set[str] = set()
        for start in range(0, len(wanted), _BATCH):
            specs = [f":(literal){place}" for place in wanted[start : start + _BATCH]]
            for entry in self.git("ls-files", "-v", "-z", "--", *specs).stdout.split(b"\0"):
                if entry and not self.off_disk(entry[:1], entry[2:]):
                    tracked.add(os.fsdecode(entry[2:]))
            command = ("ls-files", "-z", "--others", "--exclude-standard", "--", *specs)
            found = self.git(*command).stdout.split(b"\0")
            new.update(os.fsdecode(path) for path in found if path)
        files = {path for path in new if not path.endswith("/")}
        return Listing(tracked, files, {path.rstrip("/") for path in new - files})

    def in_commit(self, commit: str | None, path: str) -> bool:
        """Does ``commit`` have this file?"""
        if not commit:
            return False
        return self.git("cat-file", "-e", f"{commit}:{path}", check=False).returncode == 0

    @cached_property
    def ignores_case(self) -> bool:
        """Does git take two names for the same file if only their case differs?"""
        setting = self.git("config", "--type=bool", "core.ignorecase", check=False)
        return setting.stdout.strip() == b"true"

    @cached_property
    def sparse(self) -> bool:
        """Is this a sparse checkout, which has only some of the tracked files on disk?"""
        setting = self.git("config", "--type=bool", "core.sparseCheckout", check=False)
        return setting.stdout.strip() == b"true"

    def off_disk(self, tag: bytes, path: bytes) -> bool:
        """Is this a file that a sparse checkout keeps off the disk? ``tag`` is from ls-files.

        git marks such files with the flag that --skip-worktree sets as well. Without a sparse
        checkout somebody has set it by hand, and a file that is gone was deleted.
        """
        if tag not in (b"S", b"s") or os.path.lexists(self.root / os.fsdecode(path)):
            return False
        return self.sparse

    def skipped(self) -> list[str]:
        """Files whose index entry tells git to skip them, also if they are gone.

        ``git update-index --assume-unchanged`` and ``--skip-worktree`` make git
        status and git add pass over a file, so an edit to it would not show.
        """
        entries = _flagged(self.git("ls-files", "-v", "-s", "-z").stdout, self.off_disk)
        return sorted({os.fsdecode(entry.partition(b"\t")[2]) for entry in entries})

    def unflag(self, index: str, extra: dict[str, str] | None = None) -> None:
        """Clear those flags in a private index, so git reads the files on disk.

        The entries are made anew, without time stamps. git did not look at these files when it
        noted the ones they have, so an edit made in the second of the commit can have the same.
        """
        env = {**(extra or {}), "GIT_INDEX_FILE": index}
        listing = self.git("ls-files", "-v", "-s", "-z", extra=env).stdout
        entries = _flagged(listing, self.off_disk)
        if entries:
            stdin = b"\0".join(entries) + b"\0"
            self.git("update-index", "-z", "--index-info", extra=env, stdin=stdin)

    def missing_blobs(self, tree: str) -> int | None:
        """How many file contents of ``tree`` are gone, or None if the tree itself is."""
        listing = self.git("ls-tree", "-r", "-z", _object(tree), check=False)
        if listing.returncode != 0:
            return None
        blobs = []
        for entry in listing.stdout.split(b"\0"):
            if not entry:
                continue
            meta = entry.split(b"\t", 1)[0].split(b" ")
            if len(meta) == 3 and meta[1] == b"blob":
                blobs.append(meta[2])
        if not blobs:
            return 0
        checked = self.git("cat-file", "--batch-check", stdin=b"\n".join(blobs) + b"\n")
        return sum(1 for line in checked.stdout.splitlines() if line.endswith(b" missing"))

    def keep(self, tree: str) -> bool:
        """Point a ref at ``tree`` so ``git gc`` never prunes it. Returns whether that worked."""
        with contextlib.suppress(GitError):  # the command can have replaced or removed git
            proc = self.git("update-ref", f"{REF_PREFIX}{tree}", tree, check=False)
            return proc.returncode == 0
        return False

    def scratch(self, store: bool) -> Scratch:
        return Scratch(self, store)


def _quote_alternate(path: str) -> str:
    """Quote a path for GIT_ALTERNATE_OBJECT_DIRECTORIES when it needs it."""
    if not any(char in path for char in (os.pathsep, '"', "\n")) and not path.startswith('"'):
        return path
    return '"' + path.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'


class Snapshot(NamedTuple):
    """The working tree as a git tree."""

    tree: str
    errors: Errors  # as git add gave them; Scratch.errors() finds all the names
    hashed: list[str]  # files the tree has only a placeholder for


class Scratch:
    """A private index for hashing trees without touching the user's index.

    With ``store=False`` new objects also go to a private directory that is
    deleted afterwards, so nothing at all is written to the repository. That directory
    then takes up as much space as the files that differ from what git has.
    """

    def __init__(self, repo: Repo, store: bool) -> None:
        self.repo = repo
        self.store = store
        self._dir: str | None = None
        self._extra: dict[str, str] = {}
        self._trees: dict[tuple[str, Excludes, bool], str | None] = {}
        self._listings: dict[str, dict[str, str]] = {}
        self._counter = 0

    def __enter__(self) -> Scratch:
        self._open()
        return self

    def _open(self) -> None:
        self._dir = self.repo.temporary_folder()
        self._extra = {}
        if not self.store:
            objects = os.path.join(self._dir, "objects")
            os.makedirs(objects)
            self._extra = self._writing_to(objects)

    def _folder(self) -> str:
        """The folder for our files. Many systems delete old ones, and a run can take days."""
        if self._dir is None:
            raise RuntimeError("Scratch used outside its with-block")
        if not os.path.isdir(self._dir):
            self._open()
        return self._dir

    def __exit__(self, *exc_info: object) -> None:
        if self._dir is not None:
            shutil.rmtree(self._dir, ignore_errors=True)
            self._dir = None

    def _writing_to(self, objects: str) -> dict[str, str]:
        """Variables that send new objects to ``objects`` and leave the others readable."""
        current = self._extra.get("GIT_OBJECT_DIRECTORY") or self.repo.git_path("objects")
        alternates = [_quote_alternate(current)]
        name = "GIT_ALTERNATE_OBJECT_DIRECTORIES"
        inherited = self._extra.get(name) or os.environ.get(name)
        if inherited:
            alternates.append(inherited)
        return {"GIT_OBJECT_DIRECTORY": objects, name: os.pathsep.join(alternates)}

    @contextlib.contextmanager
    def _not_stored(self) -> Iterator[dict[str, str]]:
        """Variables that send new objects to a directory of their own, deleted afterwards."""
        objects = self._path("hashed-objects")
        os.makedirs(objects, exist_ok=True)
        try:
            yield self._writing_to(objects)
        finally:
            shutil.rmtree(objects, ignore_errors=True)

    def _git(
        self,
        *args: str,
        index: str | None = None,
        check: bool = True,
        stdin: bytes | None = None,
        extra: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[bytes]:
        self._folder()
        env = {**self._extra, **(extra or {})}
        config: tuple[str, ...] = ()
        if "GIT_OBJECT_DIRECTORY" in env:
            config = (*_NOT_COMPRESSED, *_lfs_in(self._path("lfs")))
        if index is not None:
            env["GIT_INDEX_FILE"] = index
        return self.repo.git(*args, extra=env, check=check, stdin=stdin, config=config)

    def _path(self, name: str) -> str:
        return os.path.join(self._folder(), name)

    @contextlib.contextmanager
    def _temporary_index(self) -> Iterator[str]:
        self._counter += 1
        index = self._path(f"tree-index-{self._counter}")
        try:
            yield index
        finally:
            if os.path.exists(index):
                os.unlink(index)

    def _write_tree(self, index: str, *options: str) -> str:
        tree = _text(self._git("write-tree", *options, index=index).stdout).strip()
        if not _HASH.fullmatch(tree):
            raise GitError(f"git write-tree gave no hash: {tree[:80]!r}")
        return tree

    def snapshot(self, excludes: Excludes) -> Snapshot:
        """The working tree as it is now."""
        index = self._path("worktree-index")
        if not os.path.exists(index):
            real = self.repo.git_path("index")
            if os.path.isfile(real):
                # copy2 keeps the modification time, which git uses to decide
                # which cached entries it has to re-read.
                shutil.copy2(real, index)
                self.repo.unflag(index, self._extra)
        else:
            self._forget_clones(index)
            self._remember_tracked(index)
        errors = self._add([".", *excludes.add_specs()], index)
        self._add_ignored_submodules(index)
        errors += self._add_files(
            [path for path in excludes.kept if not excludes.hashes_only(path)], index
        )
        errors += self._add_hashed(index, excludes)
        # Entries are taken out of a copy. If this index lost the entry of a tracked
        # file that .gitignore also covers, the next snapshot would leave the file out.
        with self._temporary_index() as copy:
            if os.path.exists(index):
                shutil.copyfile(index, copy)
            hashed = self._leave_out(copy, excludes)
            return Snapshot(self._write_tree(copy), errors, hashed)

    def find(self, tree: str, paths: Iterable[str]) -> set[str]:
        """Those of ``paths``, which are from git status, that ``tree`` has.

        On a disk that takes ``src`` and ``Src`` for the same folder, git status names a new file
        as the disk does, and git add stores it in the folder that git tracks already.
        """
        wanted = {path: path.rstrip("/") for path in paths}
        there = self.blobs(tree) if wanted else {}
        found = {path for path, name in wanted.items() if name in there}
        if len(found) < len(wanted) and self.repo.ignores_case:
            spelled = {name.casefold() for name in there}
            found.update(path for path, name in wanted.items() if name.casefold() in spelled)
        return found

    def errors(
        self, snapshot: Snapshot, changes: Iterable[Change], ignore: Collection[str]
    ) -> Errors:
        """What a snapshot does not have as it is on disk, and why.

        git add passes over what it cannot read, and over what it refuses, such as a repository
        without a commit. ``changes`` has their names, because git status lists them. In a
        message of git a control character in a name is a question mark. What the project's
        ``ignore`` patterns cover does not count.
        """
        here = self.repo.on_disk(item.path for item in changes)
        found = self.find(snapshot.tree, here)
        names = {
            path
            for path in here
            if (not self._can_read(path) if path in found else not self._made_a_folder(path))
        }
        names.update(snapshot.errors.names)

        def matters(line: str) -> bool:
            subject = _SUBJECT.match(line)
            return not subject or not is_ignored(subject[subject.lastindex or 0], ignore)

        # Of a tracked file in a locked folder the tree has the old version.
        lines = [line for line in snapshot.errors.other if line.endswith(_NO_ACCESS)]
        about = {line: line.rpartition(": ")[0] for line in lines}
        old = self.find(snapshot.tree, about.values())
        files = [line for line in lines if about[line] in old]
        names.update(about[line] for line in files)
        return Errors(
            [line for line in snapshot.errors.files + files if matters(line)],
            sorted(name for name in names if not is_ignored(name, ignore)),
            [line for line in snapshot.errors.other if line not in files],
            [line for line in snapshot.errors.rules if matters(line)],
        )

    def _can_read(self, path: str) -> bool:
        """Can git read this file? Of a pipe that has taken its place it keeps the old version."""
        there = self.repo.root / path
        if os.path.islink(there) or os.path.isdir(there):
            return True
        return os.path.isfile(there) and os.access(there, os.R_OK)

    def _made_a_folder(self, path: str) -> bool:
        """Is there a folder now in the place of a file? git status lists its files as well."""
        there = self.repo.root / path
        return not path.endswith("/") and os.path.isdir(there) and not os.path.islink(there)

    def _forget_clones(self, index: str) -> None:
        """Take out the repositories that an earlier snapshot added. git add finds them again.

        For each repository that is in the index already, git add runs git status in it, and
        the settings of that repository can name programs that this starts. The submodules
        that git tracks stay: the user's own git status does the same in those.
        """

        def repositories(listing: bytes) -> set[bytes]:
            entries = [entry.split(b"\t", 1) for entry in listing.split(b"\0") if entry]
            return {raw for meta, raw in entries if meta.startswith(b"160000 ")}

        added = repositories(self._git("ls-files", "-s", "-z", index=index).stdout)
        if added:
            added -= repositories(self.repo.git("ls-files", "-s", "-z").stdout)
            self._remove(index, sorted(added))

    def _remember_tracked(self, index: str) -> None:
        """Enter tracked files again that were not on disk for an earlier snapshot.

        If such a file is back and .gitignore covers it, git add would leave it out.
        """
        tracked = set(self.repo.git("ls-files", "-z").stdout.split(b"\0"))
        gone = tracked.difference(self._git("ls-files", "-z", index=index).stdout.split(b"\0"))
        if gone:
            entries = [
                entry.split(b"\t", 1)
                for entry in self.repo.git("ls-files", "-s", "-z").stdout.split(b"\0")
                if entry
            ]
            merged = [(meta, raw) for meta, raw in entries if raw in gone and meta.endswith(b" 0")]
            self._put(index, [meta + b"\t" + raw for meta, raw in merged])

    def _add(
        self, specs: list[str], index: str, extra: dict[str, str] | None = None, *options: str
    ) -> Errors:
        """``git add -A`` into a private index. Returns what it reported.

        It goes on after a file that it cannot read or refuses to add. If git could not store
        one, the index still has what was there before, so that is a GitError.
        """
        options = ("--ignore-errors", *options)
        # git add leaves out what is on disk outside of a sparse checkout, unless it is told
        # that this is meant. About an edited file it does not even say so.
        sparse = ("--sparse",) if self.repo.sparse else ()
        for _ in range(_TRIES):
            command = ("add", "-A", *options, *sparse, "--", *specs)
            added = self._git(*command, index=index, check=False, extra=extra)
            if added.returncode == 0:
                break
            if sparse and added.returncode == 129:
                # Before version 2.34, git had no such option, and left nothing out.
                sparse = ()
            elif not sparse and b"sparse-checkout" in added.stderr:
                # It became one during the run.
                sparse = ("--sparse",)
            elif b"No such file" not in added.stderr and b"short read" not in added.stderr:
                # Otherwise another program took a file away, or emptied it, while git was
                # looking at it.
                break
        errors, lost = _read_errors(added.stderr)
        if added.returncode and (added.returncode >= 128 or lost or not errors.files):
            lines = [line.strip() for line in _text(added.stderr).splitlines() if line.strip()]
            lines = [line.removeprefix("error: ") for line in lines if line[:5] != "hint:"]
            # The first line often has the cause, and the last one what git could not do.
            detail = lost or "; ".join(dict.fromkeys(lines[:1] + lines[-1:])) or "no message"
            raise GitError(f"git add failed while hashing the working tree: {detail}")
        errors.files = [line for line in errors.files if not line.endswith(_GONE)]
        return errors

    def _add_ignored_submodules(self, index: str) -> None:
        """Put the commit of each submodule that git is told to ignore into a private index.

        Newer versions of git leave such submodules out of ``git add -A``.
        """
        paths = self.repo.ignored_submodules()
        if not paths:
            return
        specs = [f":(literal){path}" for path in paths]
        tracked = {raw for mode, _, raw in self._entries(index, specs, True) if mode == "160000"}
        found = {os.fsencode(path): self.repo.commit_in(path) for path in paths}
        self._put(
            index,
            [f"160000 {found[raw]}\t".encode() + raw for raw in sorted(tracked) if found.get(raw)],
        )

    def _add_files(
        self, paths: list[str], index: str, extra: dict[str, str] | None = None
    ) -> Errors:
        """Make a private index agree with the working tree for exactly these files."""
        on_disk = self.repo.on_disk(paths)
        there = sorted(on_disk)
        # git add fails on a path that is neither on disk nor in the index, and on one that
        # is behind a symbolic link.
        self._remove(index, [os.fsencode(path) for path in sorted(set(paths) - on_disk)])
        errors = Errors()
        for start in range(0, len(there), _BATCH):
            specs = [f":(literal){path}" for path in there[start : start + _BATCH]]
            # Forced, because git refuses the name of a tracked file that .gitignore covers.
            errors += self._add(specs, index, extra, "--force")
        return errors

    def _remove(self, index: str, paths: list[bytes]) -> None:
        """Take paths out of a private index, whether or not it has them."""
        if paths:
            stdin = b"\0".join(paths) + b"\0"
            self._git("update-index", "--force-remove", "-z", "--stdin", index=index, stdin=stdin)

    def _add_hashed(self, index: str, excludes: Excludes) -> Errors:
        """Add the files that match ``excludes.hashed`` without storing their content.

        git stores what it hashes. The objects of these files go to a directory of
        their own, which is deleted at once.
        """
        if not excludes.hashed:
            return Errors()
        listed = self._git(
            "ls-files",
            "-v",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
            "--",
            *(f":(glob){pattern}" for pattern in excludes.hashed),
            *excludes.path_specs(),
            index=index,
        ).stdout
        # By name, because in a sparse checkout git add fails on a pattern that matches only
        # files outside of it, also if one of them is on disk.
        paths = {
            os.fsdecode(entry[2:])
            for entry in listed.split(b"\0")
            if entry and not self.repo.off_disk(entry[:1], entry[2:])
        }
        paths.update(path for path in excludes.kept if excludes.hashes_only(path))
        if not paths:
            return Errors()
        with self._not_stored() as apart:
            return self._add_files(sorted(paths), index, apart)

    def ids_of(self, paths: Iterable[str]) -> dict[str, str]:
        """The id that git gives each of these files as it is on disk. Nothing is stored.

        A repository has the id of the commit that is checked out in it. A file that git
        cannot add, such as one in a submodule, is left out.
        """
        there = sorted(self.repo.on_disk(paths))
        if not there:
            return {}
        with (
            self._temporary_index() as index,
            self._not_stored() as apart,
            contextlib.suppress(GitError),
        ):
            self._add_files(there, index, apart)
            entries = self._entries(index, ["."], submodules=True)
            return {os.fsdecode(raw): blob for _, blob, raw in entries}
        # One of them is enough to make git refuse them all.
        half = len(there) // 2
        return {**self.ids_of(there[:half]), **self.ids_of(there[half:])} if half else {}

    def _leave_out(self, index: str, excludes: Excludes, recorded: bool = False) -> list[str]:
        """Take the excluded paths out of a private index, and the content of hashed files.

        Files on disk are not touched. Returns the files that only have a placeholder.
        The tree of a run, which ``recorded`` says this is, has placeholders already, and
        they are kept. Anywhere else, what is in that folder came from a tree that somebody
        restored, and says nothing about the files here.
        """
        kept = self._kept_lines(index, excludes)
        if not excludes.hashed:
            self._drop(index, excludes)
            self._put(index, kept)
            return []
        folder = HASHED_DIR.encode()
        placeholders: dict[bytes, str] = {}
        if recorded:
            for _, blob, raw in self._entries(index, [f":(literal){HASHED_DIR.rstrip('/')}"]):
                if not excludes.leaves_out(_real(os.fsdecode(raw))):
                    placeholders[raw] = blob
        self._drop(index, excludes)
        self._put(index, kept)
        entries = [
            entry
            for entry in self._entries(index, [f":(glob){name}" for name in excludes.hashed])
            if not entry[2].startswith(folder)
        ]
        lines = []
        for (_, content, raw), blob in zip(entries, self._write_placeholders(entries), strict=True):
            lines.append(f"0 {'0' * len(content)}\t".encode() + raw)  # takes the file itself out
            placeholders[folder + raw] = blob
        lines += [f"100644 {blob}\t".encode() + raw for raw, blob in placeholders.items()]
        self._put(index, lines)
        return sorted(_real(os.fsdecode(raw)) for raw in placeholders)

    def _put(self, index: str, lines: list[bytes]) -> None:
        """Write entries, each ``mode blob TAB path``, into a private index."""
        if lines:
            stdin = b"".join(line + b"\0" for line in lines)
            self._git("update-index", "-z", "--index-info", index=index, stdin=stdin)

    def _kept_lines(self, index: str, excludes: Excludes) -> list[bytes]:
        """The entries of the files that stay although one of the excluded paths covers them."""
        kept = {
            os.fsencode(path) for path in excludes.kept if not is_ignored(path, excludes.ignore)
        }
        if not kept:
            return []
        specs = [f":(literal){path}" for path in excludes.paths]
        under = self._entries(index, specs, submodules=True)
        return [f"{mode} {blob}\t".encode() + raw for mode, blob, raw in under if raw in kept]

    def _entries(
        self, index: str, specs: list[str], submodules: bool = False
    ) -> list[tuple[str, str, bytes]]:
        """(mode, blob, path) of the files in an index that match. Submodules only on request."""
        found = []
        for entry in self._git("ls-files", "-s", "-z", "--", *specs, index=index).stdout.split(
            b"\0"
        ):
            if not entry or b"\t" not in entry:
                continue
            meta, raw = entry.split(b"\t", 1)
            mode, blob, stage = _text(meta).split(" ")
            if stage == "0" and (submodules or mode != "160000"):
                found.append((mode, blob, raw))
        return found

    def _write_placeholders(self, entries: list[tuple[str, str, bytes]]) -> list[str]:
        """Store a placeholder for each entry and return their blob ids."""
        if not entries:
            return []
        names = []
        for number, (mode, blob, _) in enumerate(entries):
            name = self._path(f"placeholder-{number}")
            with open(name, "w", encoding="utf-8") as handle:
                handle.write(
                    "proofofrun: the content of this file is not stored, because its name looks "
                    f"like that of a secret.\nmode {mode}\nblob {blob}\n"
                )
            names.append(name)
        stdin = "".join(f"{name}\n" for name in names).encode()
        written = self._git("hash-object", "-w", "--no-filters", "--stdin-paths", stdin=stdin)
        for name in names:
            os.unlink(name)
        return _text(written.stdout).split()

    def _drop(self, index: str, excludes: Excludes) -> None:
        """Take what matches out of a private index. git rm would refuse in a sparse checkout."""
        listed: list[bytes] = []
        specs = excludes.match_specs()
        if specs:
            listed = self._git("ls-files", "-z", "--", *specs, index=index).stdout.split(b"\0")
        if excludes.ignore:
            everything = self._git("ls-files", "-z", index=index).stdout.split(b"\0")
            listed += [raw for raw in everything if is_ignored(os.fsdecode(raw), excludes.ignore)]
        self._remove(index, sorted({raw for raw in listed if raw}))

    def tree_without(self, treeish: str, excludes: Excludes, recorded: bool = False) -> str | None:
        """``treeish`` with the excluded paths removed, or None if it is not available.

        ``recorded`` says that it is the tree of a run.
        """
        key = (treeish, excludes, recorded)
        if key not in self._trees:
            result: str | None = None
            with self._temporary_index() as index:
                read = self._git("read-tree", _object(treeish), index=index, check=False)
                if read.returncode == 0:
                    self._leave_out(index, excludes, recorded)
                    with contextlib.suppress(GitError):
                        result = self._write_tree(index, "--missing-ok")
            self._trees[key] = result
        return self._trees[key]

    def has_tree(self, tree: str) -> bool:
        name = f"{_object(tree)}^{{tree}}"
        return self._git("cat-file", "-e", name, check=False).returncode == 0

    def graft(self, base: str, source: str, paths: Iterable[str]) -> str:
        """``base`` with what ``source`` has at or under ``paths`` and ``base`` does not.

        A run uses this to put back what it declared as output and did not write: such a
        file is part of the code, and it did not change during the run.
        """
        wanted = {path for path in paths if path}
        if not wanted:
            return base
        there = self.blobs(base)
        listing = self._git("ls-tree", "-r", "-z", source).stdout
        entries = []
        for entry in listing.split(b"\0"):
            if not entry or b"\t" not in entry:
                continue
            name = _real(os.fsdecode(entry.split(b"\t", 1)[1]))
            if name not in there and covered(name, wanted):
                entries.append(entry)
        if not entries:
            return base
        with self._temporary_index() as index:
            self._git("read-tree", base, index=index)
            self._git(
                "update-index", "-z", "--index-info", index=index, stdin=b"\0".join(entries) + b"\0"
            )
            return self._write_tree(index)

    def versions(self, old: str, new: str) -> dict[str, tuple[str | None, str | None]]:
        """The files that differ between two trees, each with its id in both.

        None stands for no such file. A placeholder counts as its file, and a repository
        as a file whose id is its commit.
        """
        options = ("-r", "-z", "--no-abbrev", "--no-renames", "--ignore-submodules=none")
        proc = self._git("diff-tree", *options, _object(old), _object(new))
        found: dict[str, tuple[str | None, str | None]] = {}
        # Each file has a line ":mode mode id id status", and then one with its path.
        parts = proc.stdout.split(b"\0")
        for line, raw in zip(parts[::2], parts[1::2], strict=False):
            ids = [None if not id_.strip("0") else id_ for id_ in _text(line).split(" ")[2:4]]
            path = _real(os.fsdecode(raw))
            was, now = found.get(path, (None, None))
            # A file can take the place of its placeholder. Then it has two lines.
            found[path] = (ids[0] or was, ids[1] or now)
        return found

    def diff(self, old: str, new: str) -> list[str]:
        """Files that differ between two trees. A placeholder counts as its file."""
        return sorted(self.versions(old, new))

    def blobs(self, tree: str) -> dict[str, str]:
        """The git blob id of every file in a tree. A placeholder counts as its file."""
        if tree not in self._listings:
            listing = self._git("ls-tree", "-r", "-z", "--full-tree", _object(tree)).stdout
            entries = [entry.split(b"\t", 1) for entry in listing.split(b"\0") if entry]
            self._listings[tree] = {
                _real(os.fsdecode(raw)): _text(meta).split(" ")[2] for meta, raw in entries
            }
        return self._listings[tree]
