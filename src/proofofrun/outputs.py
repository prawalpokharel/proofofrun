"""Which files in the project runs wrote, as their receipts say."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from functools import cached_property
from typing import Any, NamedTuple

from .gitstate import covered
from .hashing import Entry, Stamp, one_form, version_of
from .receipts import is_absolute

# A receipt lists the files that its run wrote in a declared directory, up to this many.
MAX_WROTE = 10_000
# And the files that it left alone there, and those of an input directory, if there are no more.
MAX_OTHERS = 1000


def changed_files(before: dict[str, Stamp] | None, after: dict[str, Stamp] | None) -> list[str]:
    """The files that were created, changed or deleted between two signatures.

    The empty name is that of a file that was declared itself.
    """
    old, new = before or {}, after or {}
    return sorted(name for name in old.keys() | new.keys() if old.get(name) != new.get(name))


def listing(
    entries: list[Entry], spelled: Callable[[Iterable[str]], list[str]]
) -> dict[str, str] | None:
    """The files in a directory, each with its version. None if a receipt would get too long.

    ``spelled`` gives names as git writes them.
    """
    if len(entries) > MAX_OTHERS:
        return None
    names = spelled(path for _, path, _ in entries)
    return {name: version_of(entry) for name, entry in zip(names, entries, strict=True)}


def files_left(
    before: dict[str, Stamp] | None,
    after: dict[str, Stamp],
    entries: list[Entry],
    spelled: Callable[[Iterable[str]], list[str]],
) -> tuple[dict[str, Any] | None, dict[str, str] | None]:
    """The files that a run wrote in a directory, and those that it left alone there.

    ``before`` and ``after`` are signatures, and ``entries`` are the files after the run. Each
    file is listed with its version, or with None if the directory could not be read, and the
    deleted ones only by their names. A list is None if it would be too long for a receipt, and
    the second one is as well if the first one is. ``spelled`` gives names as git writes them.
    """
    old = before or {}
    names = [name for name in changed_files(before, after) if name]
    if len(names) > MAX_WROTE:
        return None, None
    found = zip(spelled(path for _, path, _ in entries), entries, strict=True)
    others = {name: version_of(entry) for name, entry in found}
    wrote = {
        "created": {name: others.pop(name, None) for name in names if name not in old},
        "changed": {
            name: others.pop(name, None) for name in names if name in old and name in after
        },
        "deleted": [name for name in names if name not in after],
    }
    return wrote, others if len(others) <= MAX_OTHERS else None


def files_written(entry: dict[str, Any]) -> dict[str, str | None] | None:
    """The files that a run wrote in a directory, each with its version after the run.

    One that it deleted has none. The result is None if the receipt does not list them.
    """
    wrote = entry.get("wrote")
    if wrote is None:
        return None
    return {**wrote["created"], **wrote["changed"], **dict.fromkeys(wrote["deleted"])}


def recorded_at(receipt: dict[str, Any]) -> str:
    """When the run had looked again at its inputs, its numbers and the code.

    Its command had ended before that. What a run that started later has changed, this one
    cannot have seen there.
    """
    return receipt.get("recorded_at") or receipt["ended_at"]


def written_paths(receipt: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    """The paths in the project that a run declared as output or results and wrote."""
    for group in ("outputs", "metrics"):
        for entry in receipt[group]:
            path = entry["path"]
            if entry["written_by_run"] and path not in ("", ".") and not is_absolute(path):
                yield path, entry


def results_written(receipt: dict[str, Any]) -> dict[str, str]:
    """The results files that a run wrote, each with the hash of its content."""
    return {
        entry["path"]: entry["sha256"]
        for entry in receipt["metrics"]
        if entry["written_by_run"] and entry["kind"] == "file"
    }


def _root_of(receipt: dict[str, Any]) -> str | None:
    """The folder of the project, if the receipt says where the run was."""
    cwd, inside = receipt.get("cwd"), receipt.get("cwd_in_project")
    if cwd is None or inside is None:
        return None
    return cwd if inside == "." else cwd.removesuffix(f"/{inside}")


def could_mix(one: dict[str, Any], other: dict[str, Any]) -> bool:
    """Can one of two runs have read the results of the other from a file that both wrote?

    Only if both were going on at the same time, in the same folder. A run that was started
    by the other one is a part of it. Two runs of the same command on the same code cannot
    be told apart in any case, and one of them often does the work for both, as with MPI.
    """
    if one["started_at"] > recorded_at(other) or other["started_at"] > recorded_at(one):
        return False
    roots = {_root_of(one), _root_of(other)} - {None}
    if len(roots) > 1:
        return False
    marks = [receipt.get("nesting") or "" for receipt in (one, other)]
    if all(marks) and (marks[0].startswith(marks[1]) or marks[1].startswith(marks[0])):
        return False
    trees = [(receipt.get("git") or {}).get("tree") for receipt in (one, other)]
    return one["argv"] != other["argv"] or trees[0] != trees[1]


def shared_results(receipts: Iterable[dict[str, Any]]) -> dict[tuple[str, str], str]:
    """The results files that two runs left with the same content while both were going on.

    One of the two then has the numbers of the other, unless both came to the same ones. The
    key is the id of a run and the path of the file, and the value is the id of the other.
    """
    alike: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for receipt in receipts:
        for content in results_written(receipt).items():
            alike.setdefault(content, []).append(receipt)
    found: dict[tuple[str, str], str] = {}
    for (path, _), group in alike.items():
        going_on: list[dict[str, Any]] = []
        for receipt in sorted(group, key=lambda each: each["started_at"]):
            going_on = [each for each in going_on if recorded_at(each) >= receipt["started_at"]]
            for other in going_on:
                if could_mix(receipt, other):
                    found.setdefault((receipt["id"], path), other["id"])
                    found.setdefault((other["id"], path), receipt["id"])
            going_on.append(receipt)
    return found


@dataclass(frozen=True)
class _Left:
    """How a run left a file or directory that it wrote."""

    run: str
    started: str
    ended: str
    version: str | None  # None if it deleted the file
    new: bool  # it was not there when the run started


class _Index(NamedTuple):
    """How runs left what they wrote, by where it is."""

    files: dict[str, list[_Left]]  # declared themselves, or in a directory that was
    folders: dict[str, list[_Left]]  # the declared directories
    # What can be a directory whose files the receipt does not list. The run wrote too many
    # there, or it deleted all of it.
    unlisted: dict[str, list[_Left]]


def _later(lefts: Iterable[_Left], since: str, but: str) -> list[_Left]:
    """What the runs that ended after ``since`` did, the first one first, without one run."""
    found = (left for left in lefts if left.run != but and left.ended > since)
    return sorted(found, key=lambda left: left.ended)


def _made(lefts: list[_Left], since: str) -> bool | None:
    """Did these runs, which ended after ``since``, make a file that was not there then?

    The one that started first found the file as it was before them all. The answer is None if
    that was before ``since``, because it can have made the file before that as well.
    """
    first = min(lefts, key=lambda left: left.started, default=None)
    if first is None or not first.new:
        return False
    return True if first.started >= since else None


class History:
    """What runs left on disk. It tells their work from that of somebody else.

    ``place`` says where a path in a receipt really is. A folder of results is often a link to
    another disk, and one run declares the link and the next one a file behind it.
    """

    def __init__(self, receipts: Iterable[dict[str, Any]], place: Callable[[str], str]) -> None:
        self._receipts = list(receipts)
        self._place = place

    @cached_property
    def _index(self) -> _Index:
        index = _Index({}, {}, {})
        for receipt in self._receipts:
            when = receipt["id"], receipt["started_at"], receipt["ended_at"]
            for entry in [*receipt["outputs"], *receipt["metrics"]]:
                deleted = entry.get("deleted_by_run", False)
                there = entry["kind"] in ("file", "dir")
                if not deleted and not (there and entry["written_by_run"]):
                    continue
                at, new = self._place(entry["path"]), entry.get("created_by_run", False)
                left = _Left(*when, None if deleted else entry["sha256"][:16], new)
                kind = index.folders if entry["kind"] == "dir" else index.files
                kind.setdefault(at, []).append(left)
                files = files_written(entry)
                if files is None and entry["kind"] != "file":
                    index.unlisted.setdefault(at, []).append(left)
                for name, version in (files or {}).items():
                    left = _Left(*when, version, name in entry["wrote"]["created"])
                    index.files.setdefault(one_form(f"{at}/{name}"), []).append(left)
        return index

    def writer(self, place: str, version: str | None, since: str, but: str) -> str | None:
        """The last run that ended after ``since``, wrote this file and left it as it is now.

        ``place`` can also be a declared directory. ``version`` says how it is now, and is None
        if it is gone. If no receipt lists the file, a run that wrote too many files for its
        receipt counts for all in that directory, and one that deleted a directory for all that
        are gone from there. ``but`` is the run that is looked at.
        """
        place, index = one_form(place), self._index
        lefts = [*index.files.get(place, []), *index.folders.get(place, [])]
        lefts = _later((left for left in lefts if left.version == version), since, but)
        if index.unlisted and not lefts:
            parts = place.split("/")
            folders = ("/".join(parts[:end]) for end in range(1, len(parts)))
            lefts = [left for folder in folders for left in index.unlisted.get(folder, [])]
            gone = version is None
            lefts = _later((left for left in lefts if gone or left.version is not None), since, but)
        return lefts[-1].run if lefts else None

    def made(self, place: str, since: str, but: str, until: str | None = None) -> bool | None:
        """Did runs that ended after ``since`` make this file? None if they can have made it before.

        ``place`` and ``but`` are as for ``writer``. Runs that started after ``until`` do not
        count if it is given.
        """
        lefts = _later(self._index.files.get(one_form(place), []), since, but)
        return _made([left for left in lefts if until is None or left.started <= until], since)

    def replaced(self, place: str, since: str, but: str) -> bool:
        """Can a run that ended after ``since`` have changed or deleted a file that was in this
        directory then?"""
        files, _, unlisted = self._index
        for at, lefts in unlisted.items():
            if (covered(at, [place]) or covered(place, [at])) and _later(lefts, since, but):
                return True
        below = (lefts for at, lefts in files.items() if at.startswith(f"{place}/"))
        later = (_later(lefts, since, but) for lefts in below)
        return any(lefts and _made(lefts, since) is not True for lefts in later)


@dataclass(frozen=True)
class Writer:
    """A run that declared a path as output or results and wrote it."""

    receipt: str
    started: str
    ended: str
    numbers: bool  # the path is a results file, and the run read numbers from it
    # What the run wrote if the path is a directory. None if the receipt does not say.
    # Then all of the directory counts as written.
    files: frozenset[str] | None
    kept: frozenset[str]  # files in the places it declared that are code all the same
    versions: frozenset[str]  # files of which the receipt says which version the run left
    found: frozenset[str]  # files that were there already when it started, and that it changed


class Outputs:
    """What the runs of these receipts wrote."""

    def __init__(self, receipts: Iterable[dict[str, Any]]) -> None:
        self._writers: dict[str, list[Writer]] = {}  # by declared path
        # Versions of files that runs left, each a path and the id of its content.
        self._left: set[tuple[str, str | None]] = set()
        self._code: set[str] = set()
        steps: list[tuple[str, str, str, str | None, str]] = []
        for receipt in receipts:
            git = receipt.get("git") or {}
            kept = frozenset(git.get("kept", []))
            changed = git.get("changed_outputs", [])
            self._left.update((entry["path"], entry["blob"]) for entry in changed)
            versions = frozenset(entry["path"] for entry in changed)
            for path, entry in written_paths(receipt):
                files = files_written(entry)
                found = {f"{path}/{name}" for name in (entry.get("wrote") or {}).get("changed", ())}
                if entry["kind"] == "file" and not entry.get("created_by_run"):
                    found.add(path)
                writer = Writer(
                    receipt=receipt["id"],
                    started=receipt["started_at"],
                    ended=receipt["ended_at"],
                    numbers=bool(entry.get("values")),
                    files=None if files is None else frozenset(files),
                    kept=kept,
                    versions=versions,
                    found=frozenset(found),
                )
                self._writers.setdefault(path, []).append(writer)
            for entry in git.get("generated", []):
                path = entry["path"]
                self._code.add(path)
                when = receipt["started_at"], receipt["ended_at"]
                steps.append((*when, path, entry.get("was"), entry["blob"]))
        # The versions of the code that runs made from nothing, and when the first of these runs
        # started. For the others, the version that somebody had written and that runs made it
        # from. And when each run that left it like this started and ended.
        self._made: dict[tuple[str, str | None], str] = {}
        self._origin: dict[tuple[str, str | None], str] = {}
        self._times: dict[tuple[str, str | None], list[tuple[str, str]]] = {}
        by_hand: set[tuple[str, str | None]] = set()
        for started, ended, path, was, now in sorted(steps, key=lambda step: step[0]):
            found, left = (path, was), (path, now)
            if was is not None and found not in self._made and found not in self._origin:
                by_hand.add(found)  # no run had left it like this, so somebody wrote it
            if left in by_hand:
                continue  # that does not change if a run puts it back
            if was is None or found in self._made:
                self._made.setdefault(left, started)
                self._origin.pop(left, None)
            elif left not in self._made:
                self._origin.setdefault(left, self._origin.get(found, was))
            self._times.setdefault(left, []).append((started, ended))

    def writers_of(self, path: str) -> list[Writer]:
        """The runs that wrote ``path``, declared by its own name or through a directory."""
        found = list(self._writers.get(path, []))
        parts = path.split("/")
        for end in range(1, len(parts)):
            name = "/".join(parts[end:])
            for writer in self._writers.get("/".join(parts[:end]), []):
                if path not in writer.kept and (writer.files is None or name in writer.files):
                    found.append(writer)
        return found

    def has_code(self, path: str) -> bool:
        """Did a run write this file, or make this repository, as code?"""
        return path in self._code

    def left(self, path: str, version: str | None) -> bool:
        """Was this file like this when a run ended that had written it?"""
        return (path, version) in self._left

    def generated(self, path: str, version: str | None, by: str | None = None) -> bool:
        """Had runs made this version of the code from nothing, by this time if one is given?

        None stands for no such file.
        """
        made = self._made.get((path, version))
        return version is None or (made is not None and (by is None or made <= by))

    def remade(
        self, path: str, one: str | None, other: str | None, since: str, until: str | None
    ) -> bool:
        """Did runs make both of these from one version that somebody wrote, and the other later?

        The one is how the file was for a run that started at ``since``. So the work of a run
        that started after that cannot be the reason for it. The other has to be the work of a
        run that was going on after that, and that had started by ``until`` if that is given.
        """
        first, second = (path, one), (path, other)
        if first not in self._origin or self._origin[first] != self._origin.get(second):
            return False
        return any(started <= since for started, _ in self._times[first]) and any(
            ended >= since and (until is None or started <= until)
            for started, ended in self._times[second]
        )
