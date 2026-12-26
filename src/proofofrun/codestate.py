"""The code of a run: as it was when the command started, and what became of it.

A receipt has two git trees, one of the code before the command and one of the same code
after it. What the run declared as output is left out of both, except for code that was in
a declared place already. That is every repository there, every declared input, and every
file that git tracks or whose name says that it is code. Such a file only leaves the trees
again if it turns out to be an output of this run.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import stat
from collections.abc import Callable, Iterable, Iterator
from functools import cached_property
from pathlib import Path
from typing import Any

from .gitstate import (
    EMPTY_TREES,
    JUNK_PATTERNS,
    REF_PREFIX,
    SECRET_PATTERNS,
    Change,
    Errors,
    Excludes,
    GitError,
    Repo,
    Scratch,
    Snapshot,
    covered,
    ignored_by,
    is_ignored,
    is_source,
)
from .hashing import Stamp
from .outputs import MAX_WROTE, Outputs
from .receipts import STORE_DIRNAME, Store, listed, short

MAX_LISTED = 50
# Of how many files that changed during a run the receipt has both versions. A clone does not
# have the trees of the run, and check needs to know there who changed them.
MAX_VERSIONS = 1000
# How many of the untracked files in a stored snapshot run names, and how many of those that
# git could not hash.
MAX_NAMED = 20
# A changed file this large in a stored snapshot gets a warning: .git keeps a
# copy of every version a run sees.
LARGE_FILE = 10 * 1024 * 1024
# In a declared directory, tracked files up to this size are compared by their content. That
# covers settings. Larger ones are compared by their time stamps, so that neither .git nor
# Git LFS gets a copy of every checkpoint.
SMALL_FILE = 1024 * 1024
BY_ITS_OWN_NAME = (
    ". Code that was in a declared directory before the run has to be declared by its own name"
)
LARGE_FILE_ADVICE = (
    "put large files in .gitignore; declare those the run reads with --input, which still "
    "records their hash, and those it writes with --output"
)

# By declared path: the time stamp of each file there, or None if there is nothing.
Signatures = dict[str, dict[str, Stamp] | None]


def _listed(paths: list[str], limit: int = 5) -> str:
    return listed(paths, limit)


def hidden_edits(hidden: list[Change], patterns: list[str]) -> str:
    """The tracked files that differ from HEAD but that ignore patterns hide, with the pattern."""
    return _listed([f"{item.path} (pattern {ignored_by(item.path, patterns)})" for item in hidden])


def outside(paths: Iterable[str], places: Iterable[str]) -> list[str]:
    """Those of ``paths`` that are not in one of these files, folders and repositories."""
    names = {place.rstrip("/") for place in places}
    return [path for path in paths if not covered(path, names)]


def about_errors(errors: Errors, effect: str, doubt: str) -> list[str]:
    """What to say about the files that git could not hash, and about its other errors."""

    def told(lines: list[str]) -> str:
        return listed(list(dict.fromkeys(lines)), 3, "; ")

    said = []
    if errors.names or errors.files:
        text = f"git could not hash some files, so {effect}"
        text += f": {listed(errors.names, MAX_NAMED)}" if errors.names else ""
        said.append(f"{text}. git says: {told(errors.files)}" if errors.files else text)
    if errors.other:
        said.append(
            f"git reported errors while it hashed the code, so {doubt}: {told(errors.other)}"
        )
    if errors.rules:
        said.append(f"git hashed the code without some of its rules: {told(errors.rules)}")
    return said


def _megabytes(count: int) -> str:
    """Rounded up to one decimal, so that a size over the limit never looks like the limit."""
    tenths = -(-count * 10 // (1024 * 1024))
    return f"{tenths / 10:.1f}".removesuffix(".0") + " MB"


def _new_bytes(root: Path, changes: list[Change], excludes: Excludes) -> int:
    """Bytes git would have to store to keep the working tree's uncommitted content."""
    total = 0
    for change in changes:
        if excludes.hashes_only(change.path):
            continue
        try:
            info = os.lstat(root / change.path)
        except OSError:
            continue
        if os.path.isfile(root / change.path) and not os.path.islink(root / change.path):
            total += info.st_size
    return total


def _large(root: Path, paths: Iterable[str], excludes: Excludes) -> list[str]:
    """Files of LARGE_FILE bytes or more that a snapshot stores among ``paths``, with their size."""
    found = []
    for path in sorted(set(paths)):
        if excludes.hashes_only(path):
            continue
        target = root / path
        try:
            info = os.lstat(target)
        except OSError:
            continue
        if os.path.isfile(target) and not os.path.islink(target) and info.st_size >= LARGE_FILE:
            found.append(f"{path} ({_megabytes(info.st_size)})")
    return found


def _change_list(changes: list[Change]) -> dict[str, Any]:
    """The part of a receipt that says how the code differed from the commit."""
    return {
        "dirty": bool(changes),
        "changes": [{"path": item.path, "status": item.status} for item in changes[:MAX_LISTED]],
        "changes_omitted": max(0, len(changes) - MAX_LISTED),
    }


def _version_list(
    versions: dict[str, tuple[str | None, str | None]],
) -> list[dict[str, str | None]]:
    """Files that changed during a run, each with the git ids of its content before and after."""
    return [
        {"path": path, "was": was, "blob": now} for path, (was, now) in sorted(versions.items())
    ]


def _stored_note(stored: list[str], head: str | None, tree: str) -> str:
    """Names the untracked files in a stored snapshot, which a push would share."""
    plural = "" if len(stored) == 1 else "s"
    note = f"the stored code snapshot includes {len(stored)} untracked file{plural}: "
    note += _listed(stored, MAX_NAMED)
    if len(stored) > MAX_NAMED:
        ref = REF_PREFIX + tree
        listing = (
            f"git diff --name-only --no-renames --diff-filter=A {head[:12]} {ref}"
            if head
            else f"git ls-tree -r --name-only {ref}"
        )
        note += f". To list them all: {listing}"
    return note


def _upwards(path: str) -> Iterator[str]:
    """The path itself and each folder above it, the nearest first."""
    parts = path.split("/")
    for end in range(len(parts), 0, -1):
        yield "/".join(parts[:end])


def _by_path(signatures: Signatures) -> dict[str, Stamp]:
    """The time stamps of all files in the declared directories, by their path in the project."""
    return {
        f"{place}/{name}": stamp
        for place, stamps in signatures.items()
        for name, stamp in (stamps or {}).items()
        if name
    }


class Declared:
    """The paths in the project that a run declared. ``outputs`` includes the results files."""

    def __init__(self, outputs: Iterable[str], inputs: Iterable[str]) -> None:
        self.outputs = tuple(outputs)
        self._outputs = frozenset(self.outputs)
        self._inputs = frozenset(inputs)

    def output_over(self, path: str) -> str | None:
        """The output that covers ``path``: the path itself, or else the nearest directory."""
        return next((name for name in _upwards(path) if name in self._outputs), None)

    def is_input(self, path: str) -> bool:
        """Is the nearest declaration that covers ``path`` one of an input?"""
        for name in _upwards(path):
            if name in self._outputs:
                return False
            if name in self._inputs:
                return True
        return False


class CodeState:
    """The ``git`` part of a receipt. It is made in two steps, around the command."""

    def __init__(
        self,
        repo: Repo,
        store: Store,
        declared: Declared,
        ignore: Iterable[str],
        limit: int | None,
        stack: contextlib.ExitStack[Any],
    ) -> None:
        self.repo = repo
        self.store = store
        self.declared = declared
        self.limit = limit  # how many bytes may be stored, or None if nothing is to be
        self.stack = stack
        self.excludes = Excludes(
            paths=(STORE_DIRNAME, *declared.outputs),
            patterns=JUNK_PATTERNS,
            ignore=tuple(ignore),
            hashed=SECRET_PATTERNS,
        )
        self.info: dict[str, Any] | None = None
        self.notes: list[str] = []
        self._warnings: list[str] = []
        self._head: str | None = None
        self._repositories: set[str] = set()  # those in declared directories
        self._changes: list[Change] = []  # what differs from HEAD in the first tree
        self._late: list[Change] = []  # and in the second
        self._stored: set[str] = set()  # files that the trees may have stored
        self._after_stored = False
        self._errors = Errors()  # about the files that git could not hash, for example

    @cached_property
    def _earlier(self) -> Outputs:
        """What other runs wrote. It is read after the command, which can take a long time."""
        return Outputs(self.store.load_all()[0])

    def before(self) -> list[str]:
        """Record the code as it is now. The command starts after this.

        Returns what the user should be warned about.
        """
        try:
            self._record()
        except GitError as error:
            self.info = None
            self._warnings.append(f"the code state is not recorded: {error}")
        warnings, self._warnings = self._warnings, []
        return warnings

    def after(
        self,
        old: Signatures,
        new: Signatures,
        sign: Callable[[Iterable[str]], Signatures],
    ) -> list[str]:
        """Compare the code with what the command left behind.

        ``old`` and ``new`` are the signatures of the declared outputs before and after the
        command, and ``sign`` takes those of some of them once more. Returns what the user
        should be warned about.
        """
        info = self.info
        if info is None:
            return []
        failed = ""
        try:
            self._compare(old, new, sign)
        except (GitError, OSError) as error:  # such as a disk that is full by now
            failed = str(error)
        except ValueError:  # the command has put another program in its place
            failed = "git gave an odd answer"
        if failed:
            self._warnings.append(f"the working tree could not be hashed after the run: {failed}")
            self._go_by_stamps(old, new)
        head = self._head
        with contextlib.suppress(GitError):  # if it cannot be started, the warning above says so
            head = self.repo.head()
        # There is no commit in a repository that git cannot read any more either.
        if head != self._head and not (failed and head is None):
            old_head, new_head = (short(commit) or "no commit" for commit in (self._head, head))
            self._warnings.append(f"HEAD moved during the run, from {old_head} to {new_head}")
        if info["tree"] in EMPTY_TREES and not self._errors.names:
            self._warnings.append(
                "the code tree is empty, because there are no files here but ignored ones "
                "(.gitignore, .proofofrun/ignore) and declared outputs. So the receipt does not "
                "show what code ran"
            )
        if info["tree_stored"]:
            self._keep_trees(info)
        return self._warnings

    def holds(self, paths: Iterable[str]) -> set[str] | None:
        """Those of these files that the code tree has. None if nobody can tell."""
        if self.info is not None:
            with contextlib.suppress(GitError):
                return self._reader.find(self.info["tree"], paths)
        return None

    def _is_code(self, path: str) -> bool:
        """Is this file in a declared place code by its name, or by how it was declared?"""
        return is_source(path) or path in self._repositories or self.declared.is_input(path)

    def _code_in_outputs(self) -> frozenset[str]:
        """The code that is in the declared outputs before the run, as far as it is known.

        A file that was declared by its own name is an output, unless its name says that it
        is code. Tracked files that are larger than SMALL_FILE are added after the run.
        """
        here = self.repo.listed(self.declared.outputs)
        self._repositories = set(here.repositories)
        found: set[str] = set()
        for path in here.tracked:
            try:
                info = os.lstat(self.repo.root / path)
            except OSError:
                found.add(path)  # gone, and that is a change
                continue
            if stat.S_ISDIR(info.st_mode):  # a submodule
                self._repositories.add(path)
            if info.st_size <= SMALL_FILE or self._is_code(path):
                found.add(path)
        found |= here.repositories | {path for path in here.files if self._is_code(path)}
        found -= {
            path
            for path in found.intersection(self.declared.outputs)
            if not is_source(path) and path not in self._repositories
        }
        return frozenset(path for path in found if not is_ignored(path, self.excludes.ignore))

    def _snapshot(self, hasher: Scratch, excludes: Excludes) -> tuple[Scratch, Snapshot]:
        """Hash the code. If git cannot store it in the repository, only the hash is kept.

        That happens when some of the folders in .git belong to another user, or the disk is
        full. Returns the snapshot and what made it.
        """
        try:
            return hasher, hasher.snapshot(excludes)
        except GitError as error:
            if not hasher.store:
                raise
            failure = error
        apart = self.stack.enter_context(self.repo.scratch(store=False))
        snapshot = apart.snapshot(excludes)
        self._warnings.append(
            f"{failure}. So the tree hash is recorded, but the content of that tree is not stored"
        )
        return apart, snapshot

    def _record(self) -> None:
        repo, limit = self.repo, self.limit
        self._head = repo.head()
        self.excludes = dataclasses.replace(self.excludes, kept=self._code_in_outputs())
        excludes = self.excludes
        changes, hidden = repo.split_changes(excludes)
        self._changes = changes
        if hidden:
            self._warnings.append(
                "tracked files that differ from HEAD are left out of the tree hash by "
                f".proofofrun/ignore: {hidden_edits(hidden, list(excludes.ignore))}. "
                "The receipt does not show these edits"
            )
        pending = _new_bytes(repo.root, changes, excludes)
        keep = limit is not None and pending <= limit
        hasher = self.stack.enter_context(repo.scratch(store=keep))
        self.scratch, snapshot = self._snapshot(hasher, excludes)
        self._reader = self.scratch  # it can find the code tree of the receipt
        tree = snapshot.tree
        self._errors = self.scratch.errors(snapshot, changes, excludes.ignore)
        left_out = self._errors.names
        if limit is not None and not keep:
            self._warnings.append(
                f"{_megabytes(pending)} of uncommitted files is over the snapshot limit "
                f"of {_megabytes(limit)}, so the tree hash is recorded "
                f"but its content is not stored. To get under it, {LARGE_FILE_ADVICE}"
            )
        # The commit has the content of the others.
        edited = {item.path for item in changes}.difference(left_out)
        self._stored = set(edited)
        secret = [path for path in snapshot.hashed if path in edited]
        if secret and self.scratch.store:
            self._warnings.append(
                "the code snapshot does not store files whose names look like secrets. "
                f"It has only a hash of each: {_listed(secret)}"
            )
        skipped = set(repo.skipped())
        flagged = sorted(skipped & edited)
        if flagged:
            self._warnings.append(
                "git is set to skip these files (skip-worktree or assume-unchanged), "
                "but they differ from HEAD. The tree hash has them as they are on "
                f"disk: {_listed(flagged)}"
            )
        self._tell_errors(self._errors, "the tree hash")
        nested = outside(repo.nested_edits(changes, excludes), left_out)
        if nested:
            self._warnings.append(
                "a git repository inside this one is recorded by its commit only, so the "
                f"receipt does not show these uncommitted changes in one: {_listed(nested)}"
            )
        self.info = {
            "commit": self._head,
            "branch": repo.branch(),
            "tree": tree,
            "tree_stored": self.scratch.store,
            **_change_list(changes),
            "excluded": list(excludes.paths),
            "excluded_patterns": list(excludes.patterns),
            "kept": sorted(excludes.kept),
            "generated": [],
            "changed_outputs": [],
            "hashed_patterns": list(excludes.hashed),
            "ignored": list(excludes.ignore),
            "ignored_edits": sorted(item.path for item in hidden)[:MAX_LISTED],
            "nested_edits": nested[:MAX_LISTED],
            "left_out": left_out[:MAX_VERSIONS],
            "tree_after": tree,
            "changed_during_run": [],
            "changed_during_run_omitted": 0,
            "changed_during_run_versions": [],
        }

    def _tell_errors(self, errors: Errors, what: str) -> None:
        effect, doubt = f"{what} does not cover them", f"{what} can be wrong"
        self._warnings += about_errors(errors, effect, doubt)

    def _compare(
        self,
        old: Signatures,
        new: Signatures,
        sign: Callable[[Iterable[str]], Signatures],
    ) -> None:
        info, repo, declared = self.info, self.repo, self.declared
        assert info is not None
        ignore = self.excludes.ignore
        before, after = _by_path(old), _by_path(new)
        # What the run left alone is part of the code, so it goes back into the trees.
        touched = {place for place in declared.outputs if old[place] != new[place]}
        untouched = [place for place in declared.outputs if place not in touched]

        def wrote_to(path: str) -> bool:
            return declared.output_over(path) in touched

        here = repo.listed(sorted(touched))
        everything = {
            path
            for path in here.tracked | here.files | here.repositories
            if not is_ignored(path, ignore)
        }
        early = {path for path in self.excludes.kept if wrote_to(path)}
        # In a directory that the run wrote to, what it declared as well and did not write.
        spared = {path for path in everything if not wrote_to(path)}
        # The large tracked files.
        rest = (everything & here.tracked) - early - spared - touched
        rest = {path for path in rest if not self._is_code(path)}
        same = {path for path in rest if before.get(path) == after.get(path)}
        final = dataclasses.replace(
            self.excludes,
            paths=(STORE_DIRNAME, *(place for place in declared.outputs if place in touched)),
            kept=frozenset(early | spared | same),
        )

        self._late = repo.changes(final)
        self._after_stored = info["tree_stored"]
        hasher = self.scratch
        if self._after_stored and self.limit is not None:
            # The limit covers what the run wrote as well: a tree that is kept keeps every
            # file in it, and git stores a file as soon as it hashes it.
            grown = _new_bytes(repo.root, self._late, final)
            if grown > self.limit:
                self._after_stored = False
                hasher = self.stack.enter_context(repo.scratch(store=False))
                self._warnings.append(
                    f"{_megabytes(grown)} of uncommitted files after the run is over the "
                    f"snapshot limit of {_megabytes(self.limit)}, so the tree "
                    "after the run is recorded by its hash only. To get under it, "
                    f"{LARGE_FILE_ADVICE}"
                )
        hasher, snapshot = self._snapshot(hasher, final)
        tree_after = snapshot.tree
        self._after_stored = hasher.store
        # What was so before the run is not told once more.
        errors = hasher.errors(snapshot, self._late, final.ignore).beyond(self._errors)
        self._tell_errors(errors, "the tree hash after the run")
        self._errors += errors
        # Somebody can have edited one of these since the command ended. It is not put back
        # then, and shows as a change during the run.
        once_more = sign([*untouched, *(touched if same else ())])
        stamps = _by_path(once_more)
        back = [place for place in untouched if once_more[place] == new[place]]
        back += [path for path in same if stamps.get(path) == after.get(path)]
        first = info["tree"]
        tree = hasher.graft(first, tree_after, back)
        grafted = tree != first

        moved = hasher.versions(tree, tree_after)
        if self._after_stored:
            self._stored.update(moved)
        changed: list[str] = []
        output: set[str] = set()
        again: list[str] = []  # code that runs made, and that this run wrote once more
        # Tracked files in the directories that changed. Nobody can tell whether the run wrote
        # them, or somebody edited them meanwhile.
        data = {path for path in rest - same if path in before}
        versions: dict[str, tuple[str | None, str | None]] = {}  # of the code
        replaced: dict[str, tuple[str | None, str | None]] = {}  # and of the small ones of those
        for path, (was, now) in moved.items():
            place = declared.output_over(path)
            code = is_source(path) or path in self._repositories
            if place not in touched or path in same:
                changed.append(path)
                continue
            if was is None:
                output.add(path)
            elif code and not declared.is_input(path) and self._made_by_runs(path, was):
                output.add(path)
                if path != place:
                    again.append(path)
            elif path == place:
                # Code that was declared by its own name. The first tree has it as it was,
                # and the second as the run left it.
                if now is None:
                    output.add(path)
            elif code or declared.is_input(path):
                # Code that was there before the run stays code, whoever changed it.
                changed.append(path)
                continue
            else:
                output.add(path)
                data.add(path)
            if not code:
                replaced[path] = (was, now)
            elif now is not None:
                versions[path] = (was, now)
        if output:
            final = dataclasses.replace(final, kept=final.kept - output)
            tree = self._without(hasher if grafted else self.scratch, tree, final)
            tree_after = self._without(hasher, tree_after, final)

        # Code that was not there before: a script the run wrote, or a clone it made.
        fresh = {
            path
            for path in everything - self.excludes.kept
            if wrote_to(path) and (is_source(path) or path in here.repositories)
        }
        versions.update({path: (None, now) for path, now in hasher.ids_of(fresh).items()})

        known = {item.path for item in self._changes}
        self._late = [item for item in self._late if item.path.rstrip("/") not in output]
        self._changes = sorted(
            [item for item in self._changes if item.path.rstrip("/") not in output]
            + [item for item in self._late if item.path not in known and covered(item.path, back)],
            key=lambda item: item.path,
        )
        changed.sort()
        info.update(_change_list(self._changes))
        info.update(
            {
                "tree": tree,
                "excluded": list(final.paths),
                "kept": sorted(final.kept),
                "generated": _version_list(versions),
                "changed_outputs": _version_list(replaced) if len(replaced) <= MAX_WROTE else [],
                "tree_after": tree_after,
                "changed_during_run": changed[:MAX_LISTED],
                "changed_during_run_omitted": max(0, len(changed) - MAX_LISTED),
                "changed_during_run_versions": _version_list(
                    {path: moved[path] for path in changed[:MAX_VERSIONS]}
                ),
            }
        )
        self._reader = hasher
        if hasher is not self.scratch and grafted:
            # It has entries from the tree after the run, whose content is not stored, so it
            # cannot be stored either.
            info["tree_stored"] = False
        if changed:
            self._warnings.append(
                f"the working tree changed while the command ran ({_listed(changed)}); "
                "check flags such a receipt, unless other recorded runs made these files. "
                "Declare what this run writes with --output or --metrics, or list it in "
                ".proofofrun/ignore"
                + (BY_ITS_OWN_NAME if self.excludes.kept.intersection(changed) else "")
            )
        loose = {
            path
            for path in (everything & here.files) - self.excludes.kept - fresh - touched
            if wrote_to(path) and before.get(path) == after.get(path)
        }
        stay = repo.on_disk(path for path in final.kept - set(changed) if wrote_to(path))
        self._explain(stay - touched - set(self._errors.names), data, loose, sorted(again))

    def _made_by_runs(self, path: str, version: str) -> bool:
        """Is this version of the code one that runs made from nothing, and nobody edited?"""
        return self._earlier.generated(path, version)

    def _without(self, scratch: Scratch, tree: str, excludes: Excludes) -> str:
        """``tree`` without what turned out to be an output of this run."""
        result = scratch.tree_without(tree, excludes, recorded=True)
        if result is None:
            raise GitError(f"the outputs could not be taken out of tree {tree[:10]}")
        return result

    def _explain(self, stay: set[str], data: set[str], loose: set[str], again: list[str]) -> None:
        """Say how the files that were in the declared directories before the run count."""
        # Those that an earlier run wrote are outputs, and nobody has to think about them.
        loose = {path for path in loose if not self._earlier.writers_of(path)}
        for place in self.declared.outputs:
            inside = [
                sorted(path for path in paths if self.declared.output_over(path) == place)
                for paths in (stay, data, loose)
            ]
            if inside[0]:
                self.notes.append(
                    f"output {place} has files that this run did not change, and they "
                    f"stay part of the code: {_listed(inside[0])}"
                )
            if inside[1]:
                self.notes.append(
                    f"output {place} has files that git tracks and that changed during the run: "
                    f"{_listed(inside[1])}. They count as its output, although somebody can have "
                    "edited them meanwhile. Declare each by its own name, with --input if a "
                    "command reads it or with --output if this one writes it"
                )
            if inside[2]:
                self.notes.append(
                    f"output {place} has files that no recorded run wrote and git does "
                    f"not track: {_listed(inside[2])}. They are left out of the code. "
                    "Declare with --input those that the command reads"
                )
        if again:
            self.notes.append(
                "an earlier run wrote these files, so they count as output of this one "
                f"too, although they look like code: {_listed(again)}"
            )

    def _go_by_stamps(self, old: Signatures, new: Signatures) -> None:
        """Make do without the second tree. Then only time stamps say what the run wrote."""
        assert self.info is not None
        self.info["tree_after"] = None
        self._after_stored = False
        before, after = _by_path(old), _by_path(new)
        output = {
            path
            for path in self.excludes.kept
            if before.get(path) != after.get(path) and not self._is_code(path)
        }
        if not output:
            return
        excludes = dataclasses.replace(self.excludes, kept=self.excludes.kept - output)
        with contextlib.suppress(GitError, OSError):
            self.info["tree"] = self._without(self.scratch, self.info["tree"], excludes)
            self.info["kept"] = sorted(excludes.kept)
            self._changes = [item for item in self._changes if item.path not in output]
            self.info.update(_change_list(self._changes))

    def _keep_trees(self, info: dict[str, Any]) -> None:
        """Keep the stored trees from being pruned, and say what is in them."""
        refs = [info["tree"]]
        if self._after_stored and info["tree_after"] not in (None, info["tree"]):
            refs.append(info["tree_after"])
        kept = [ref for ref in refs if self.repo.keep(ref)]
        if len(kept) < len(refs):
            self._warnings.append("git refused to keep a ref to the code tree; it may be pruned")
        info["tree_stored"] = len(kept) == len(refs)

        def stored(paths: set[str]) -> set[str]:
            """git status and _stored can name a file that git could not store."""
            with contextlib.suppress(GitError):
                return {path for ref in kept for path in self.scratch.find(ref, paths)}
            return set()

        # What the run wrote is stored too, when the tree after it is.
        untracked = stored(
            {
                item.path
                for item in self._changes + (self._late if self._after_stored else [])
                if item.untracked and not self.excludes.hashes_only(item.path)
            }
        )
        files = sorted(path for path in untracked if not path.endswith("/"))
        if files:
            self.notes.append(_stored_note(files, self._head, kept[-1]))
        clones = sorted(path.rstrip("/") for path in untracked if path.endswith("/"))
        if clones:
            self.notes.append(
                "the snapshot has only the commit of a git repository inside this one, "
                f"and none of its files: {_listed(clones)}"
            )
        self._stored.update(item.path for item in self._changes)
        self._stored.difference_update(self._errors.names)
        large = _large(self.repo.root, stored(self._stored), self.excludes)
        if large:
            self._warnings.append(
                "the stored code snapshot includes large files that git does not have "
                f"yet: {_listed(large)}. Every version a run sees is kept in .git. To "
                f"avoid that, {LARGE_FILE_ADVICE}"
            )
