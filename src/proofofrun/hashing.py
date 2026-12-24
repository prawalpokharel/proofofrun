"""SHA-256 of declared files and directories, and a cheap test for "was this rewritten"."""

from __future__ import annotations

import contextlib
import hashlib
import os
import stat
import sys
import unicodedata
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

from .receipts import STORE_DIRNAME

_CHUNK = 1 << 20

# What identifies one version of a file without reading it: size, modification time,
# change time and inode.
Stamp = tuple[int, int, int, int]

# One file of a directory: "file" or "link", its path from there with forward slashes, and its
# SHA-256 or the target of the link.
Entry = tuple[str, str, str]

# Folders that no hash of a directory covers. git writes to its own whenever it is used, and
# proofofrun does so in every run. What they keep there says nothing about the files that a
# run reads.
_SKIPPED = ("__pycache__", ".git", STORE_DIRNAME)


def is_junk(path: str) -> bool:
    """Is ``path`` something Python or macOS leaves behind: compiled Python or .DS_Store?

    Importing a module writes these next to it. They are never source, and a run that
    writes nothing else in a directory has not written an output there.
    """
    parts = path.split("/")
    return (
        "__pycache__" in parts[:-1] or path.endswith((".pyc", ".pyo")) or parts[-1] == ".DS_Store"
    )


def sha256_file(path: str | os.PathLike[str]) -> tuple[str, int]:
    """The hex digest and size of one file, read in chunks."""
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _refuse(error: OSError) -> None:
    """A folder that cannot be listed. One that went away meanwhile does not matter."""
    if not isinstance(error, (FileNotFoundError, NotADirectoryError)):
        raise error


def one_form(path: str) -> str:
    """``path`` in the form in which two names that a Mac takes for the same are equal.

    An accent can be part of its letter or a character of its own.
    """
    return unicodedata.normalize("NFC", path) if sys.platform == "darwin" else path


def _files_in(
    root: Path, without: Iterable[str], onerror: Callable[[OSError], None] | None = None
) -> Iterator[tuple[str, str]]:
    """(path from ``root``, full path) of each file and symbolic link.

    Junk, what git keeps about a repository, the receipts of runs and the files and folders in
    ``without`` are left out. Links are not followed. The path from ``root`` has forward
    slashes, and so do those in ``without``. ``onerror`` is told about a folder that cannot be
    listed, and without one it is taken for an empty folder.
    """
    left_out = {one_form(path) for path in without}

    def counts(path: str) -> bool:
        return not left_out or one_form(path) not in left_out

    for current, dirnames, filenames in os.walk(root, onerror=onerror, followlinks=False):
        relative_dir = os.path.relpath(current, root)
        prefix = "" if relative_dir == "." else relative_dir.replace(os.sep, "/") + "/"
        dirnames[:] = [name for name in dirnames if name not in _SKIPPED and counts(prefix + name)]
        links = [name for name in dirnames if os.path.islink(os.path.join(current, name))]
        for name in filenames + links:
            if not is_junk(name) and name not in _SKIPPED and counts(prefix + name):
                yield prefix + name, os.path.join(current, name)


def _read(relative: str, full: str) -> tuple[Entry | None, int]:
    """One file of a directory and how many bytes it has. None if it is no file and no link.

    A symbolic link is recorded by its target and is not followed.
    """
    if os.path.islink(full):
        return ("link", relative, os.readlink(full)), 0
    if not os.path.isfile(full):
        return None, 0
    sha256, size = sha256_file(full)
    return ("file", relative, sha256), size


def _read_dir(root: Path, without: Iterable[str]) -> tuple[list[Entry], int]:
    """The files of a directory with their digests, and how many bytes they have.

    Junk is left out, or importing from a declared directory would change it. So are ``.git``,
    or git status in a clone would, and ``.proofofrun``, or the receipt of the run itself would.
    """
    entries: list[Entry] = []
    total = 0
    for relative, full in _files_in(root, without, _refuse):
        entry, size = _read(relative, full)
        if entry is not None:
            entries.append(entry)
            total += size
    return entries, total


def hash_of(entries: Iterable[Entry]) -> str:
    """The hash of a directory with these files, in whatever order they come.

    Each one is hashed as ``kind NUL path NUL value NEWLINE``, sorted by the path.
    """
    digest = hashlib.sha256()
    for kind, relative, value in sorted(
        entries, key=lambda entry: entry[1].encode("utf-8", "surrogatepass")
    ):
        digest.update(f"{kind}\0{relative}\0{value}\n".encode("utf-8", "surrogatepass"))
    return digest.hexdigest()


def version_of(entry: Entry) -> str:
    """What tells one version of a file in a directory from another: the start of its hash."""
    kind, _, value = entry
    if kind == "file":
        return value[:16]
    return f"{kind} " + hashlib.sha256(value.encode("utf-8", "surrogatepass")).hexdigest()[:16]


def version_in(root: Path, relative: str) -> str | None:
    """The version of one file in a directory right now. None if it is gone or unreadable."""
    try:
        entry, _ = _read(relative, os.path.join(root, relative))
    except OSError:
        return None
    return None if entry is None else version_of(entry)


def look(path: Path, without: Iterable[str] = ()) -> tuple[dict[str, Any], list[Entry]]:
    """What a declared path is right now: its kind, hash and size, and the files in a directory.

    The hash of a directory does not cover the paths in ``without``, which start from there.
    """
    try:
        info = os.stat(path)
    except PermissionError:
        return {"kind": "unreadable"}, []
    except OSError:
        return {"kind": "missing"}, []
    try:
        if stat.S_ISDIR(info.st_mode):
            entries, size = _read_dir(path, without)
            count = sum(kind == "file" for kind, _, _ in entries)
            about = {"kind": "dir", "sha256": hash_of(entries), "bytes": size, "files": count}
            return about, entries
        if stat.S_ISREG(info.st_mode):
            sha256, size = sha256_file(path)
            return {"kind": "file", "sha256": sha256, "bytes": size}, []
    except OSError:
        return {"kind": "unreadable"}, []
    return {"kind": "special"}, []


def describe(path: Path, without: Iterable[str] = ()) -> dict[str, Any]:
    """The kind, hash and size of a declared path right now."""
    return look(path, without)[0]


def _stamp(info: os.stat_result) -> Stamp:
    return (info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino)


def signature(path: Path, without: Iterable[str] = ()) -> dict[str, Stamp] | None:
    """A stamp for a file, or for each file in a directory, that changes when it is written.

    The stamp of a file that was declared itself has the empty name. Those in a
    directory have their path from there, with forward slashes. No content is read,
    and nothing depends on the clock. Junk, ``.git``, ``.proofofrun`` and the paths in
    ``without`` are left out.
    """
    try:
        info = os.stat(path)
    except OSError:
        return None
    if not stat.S_ISDIR(info.st_mode):
        return {"": _stamp(info)}
    stamps: dict[str, Stamp] = {}
    for relative, full in _files_in(path, without):
        with contextlib.suppress(OSError):
            stamps[relative] = _stamp(os.lstat(full))
    return stamps
