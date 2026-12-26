"""Verify a receipt against what is on disk now.

A receipt fails verification when the receipt file itself was edited, when an
input, output or log no longer has the hash that was recorded, or when the code
tree it names is gone from the repository.
"""

from __future__ import annotations

import os
import socket
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import cache, partial
from pathlib import Path
from typing import Any

from .codestate import about_errors
from .envinfo import environment_description, is_python_name, probe_python
from .gitstate import Excludes, GitError, covered, recorded_excludes
from .hashing import Entry, hash_of, look, one_form, sha256_file, version_of
from .metrics import load_metrics
from .outputs import History, files_written, recorded_at
from .receipts import STORE_DIRNAME, ReceiptError, digest, listed, short
from .record import Project, hashed, link_of, place_of, resolve_stored


@dataclass
class Line:
    status: str  # "ok", "fail" or "note"
    text: str


@dataclass
class Verification:
    reference: str
    receipt: dict[str, Any] | None = None
    lines: list[Line] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not any(line.status == "fail" for line in self.lines)

    def add(self, status: str, text: str) -> None:
        self.lines.append(Line(status, text))


class Known:
    """What verify finds out once for all the receipts it looks at.

    ``receipts`` are all in the store. They tell an output that a later recorded run rewrote
    from one that was edited by hand.
    """

    def __init__(self, receipts: Iterable[dict[str, Any]], project: Project) -> None:
        self.project = project
        self.place = cache(partial(place_of, root=project.root))
        self.link = cache(partial(link_of, root=project.root))
        self.history = History(receipts, self.place)
        self.look = cache(self._look)
        self.probe = cache(probe_python)

    def _look(
        self, stored: str, without: tuple[str, ...]
    ) -> tuple[dict[str, Any], dict[str, Entry], dict[str, str]]:
        """What a declared path is now, and the files in a directory with the version of each."""
        about, files = look(resolve_stored(stored, self.project.root), without)
        names = self.project.spelled(name for _, name, _ in files)
        found = dict(zip(names, files, strict=True))
        return about, found, {name: version_of(file) for name, file in found.items()}


class _Folder:
    """The files that are in a declared directory now, by their path from there.

    ``since`` is when ``run`` read the directory or left it.
    """

    def __init__(
        self,
        stored: str,
        files: dict[str, Entry],
        versions: dict[str, str],
        known: Known,
        since: str,
        run: str,
    ) -> None:
        self.stored, self.files, self.versions = stored, files, versions
        self._place, self._history = known.place(stored), known.history
        self._since, self._run = since, run

    def _writer(self, name: str) -> str | None:
        """The later run that left this file as it is now, or gone."""
        path, version = f"{self._place}/{name}", self.versions.get(name)
        return self._history.writer(path, version, self._since, self._run)

    def changed(self, before: dict[str, str | None]) -> dict[str, str | None]:
        """The files that are not as in ``before``, each with the later run that did it."""
        now = self.versions
        names = sorted(before.keys() | now.keys())
        return {name: self._writer(name) for name in names if before.get(name) != now.get(name)}

    def by_later_runs(self) -> dict[str, str | None]:
        """The files that later runs left as they are now, each with its run."""
        found = {name: self._writer(name) for name in sorted(self.versions)}
        return {name: run for name, run in found.items() if run is not None}

    def added(self, names: dict[str, str | None], sha256: str) -> dict[str, str | None] | None:
        """Which of these files were not there then, if the others have the hash from then.

        Later runs can also have written a file again as it was. Their receipts say which files
        they made, and the hash shows whether that is all.
        """
        new = {name: run for name, run in names.items() if self.made(name) is not False}
        for some in ({}, new, names):
            left = (file for name, file in self.files.items() if name not in some)
            if hash_of(left) == sha256:
                return some
        return None

    def made(self, name: str, until: str | None = None) -> bool | None:
        """Did later runs make this file? None if it can have been there already.

        If ``until`` is given, only those that had started by then.
        """
        return self._history.made(f"{self._place}/{name}", self._since, self._run, until)

    def replaced(self) -> bool:
        """Can later runs have changed or deleted a file that was there then?"""
        return self._history.replaced(self._place, self._since, self._run)

    def shown(self, names: dict[str, str | None]) -> str:
        return listed(
            [
                f"{self.stored}/{name}" + (f" (run {short(run)})" if run else "")
                for name, run in names.items()
            ]
        )


def _output_over(receipt: dict[str, Any], stored: str, known: Known) -> dict[str, Any] | None:
    """The nearest output that the run declared and wrote to, and that ``stored`` is or is in."""
    places = known.place(stored), known.link(stored)
    written = [
        entry
        for entry in [*receipt["outputs"], *receipt["metrics"]]
        if (entry["written_by_run"] or entry.get("deleted_by_run"))
        and any(covered(place, [known.place(entry["path"])]) for place in places)
    ]
    return max(written, key=lambda entry: len(known.place(entry["path"])), default=None)


def _changed_input(
    receipt: dict[str, Any],
    entry: dict[str, Any],
    folder: _Folder | None,
    writer: str | None,
    hashes: str,
    known: Known,
) -> tuple[str, str]:
    """What to say about an input that is not, or was not always, what it was at the start.

    ``folder`` is there if it was a directory, and ``writer`` is the later run that left all of
    it as it is now.
    """
    stored = entry["path"]
    since = f"input {stored} has changed since the run started"
    by = f"; run {short(writer)} rewrote it" if writer is not None else ""
    listing = entry.get("listing")
    if entry.get("written_by_run"):
        note = (
            f"input {stored} is not what it was when the run started, because the run wrote to it"
        )
        own = _output_over(receipt, stored, known)
        if own is None:  # it was a link into an output of the run, and leads elsewhere now
            return "note", note
        note += f" (output {own['path']})"
        if folder is None or own.get("deleted_by_run"):
            return "note", note
        wrote, others = files_written(own), own.get("others")
        there = known.place(own["path"])
        if known.link(stored) in {one_form(f"{there}/{name}") for name in wrote or ()}:
            return "note", note  # the run pointed the link elsewhere, as with ckpt/latest
        if wrote is None or (listing is None and others is None):
            return "note", f"{note}. The receipt does not say which files the run left alone"
        above = known.place(stored).removeprefix(there).removeprefix("/")
        prefix = f"{above}/" if above else ""
        wrote = _below(prefix, wrote)
        # The files that the run did not write were at its start what they are at its end.
        others = _below(prefix, others) if listing is None else listing
        without = entry.get("without", [])
        changed = {
            name: run
            for name, run in folder.changed({**others, **wrote}).items()
            if name not in wrote and not covered(name, without)
        }
        # A file that a later run has added is none that this run read.
        lost = {name: run for name, run in changed.items() if run is None or name in others}
        if lost:
            return "fail", f"{since}: {folder.shown(lost)}"
        if changed:
            note += f". Later runs added files: {folder.shown(changed)}"
        return "note", note
    # Whatever is there now, the run can have read what was there meanwhile. It could not miss a
    # file that was not there when it started, if that is the work of another run.
    added_meanwhile = entry.get("added_during_run", [])
    until = recorded_at(receipt)
    meanwhile = entry.get("changed_during_run", []) + [
        path
        for path in added_meanwhile
        if folder is None or folder.made(path.removeprefix(f"{stored}/"), until) is False
    ]
    if meanwhile:
        what = by if meanwhile == [stored] else f": {listed(sorted(meanwhile))}"
        return "fail", f"input {stored} changed while the command ran{what}"
    if folder is None:
        return "fail", f"{since}{by} ({hashes})"
    if listing is not None:
        added = folder.changed(listing)
        lost = {name: run for name, run in added.items() if run is None or name in listing}
        if lost:
            return "fail", f"{since}: {folder.shown(lost)}"
    else:
        later = folder.by_later_runs()
        found = folder.added(later, entry["sha256"])
        if found is None:
            return "fail", f"{since} ({hashes}){_by_later_runs(folder, later)}"
        added = found
    same = f"input {stored} is what it was when the run started"
    if added:
        return "note", f"{same}, except for files that other runs added: {folder.shown(added)}"
    if added_meanwhile:
        return "note", f"{same}. Other runs added files meanwhile, and these are gone again"
    return "ok", f"input {stored}"  # an accent in a name can have another form in another copy


def _below(prefix: str, names: dict[str, Any]) -> dict[str, Any]:
    """Those of these files that are in one folder, by their path from there."""
    return {
        name.removeprefix(prefix): about for name, about in names.items() if name.startswith(prefix)
    }


def _by_later_runs(folder: _Folder, later: dict[str, str | None]) -> str:
    """What later runs did to an input, if its receipt does not list what was there before."""
    if not later:
        return ""
    changed = {name: run for name, run in later.items() if not folder.made(name)}
    if changed or folder.replaced():
        return f". Later runs wrote to it: {folder.shown(changed or later)}"
    added = folder.shown(later)
    return f". Later runs added files ({added}), and without them the hash differs as well"


def _changed_output(
    label: str,
    entry: dict[str, Any],
    folder: _Folder | None,
    writer: str | None,
    hashes: str,
    gone: bool,
) -> tuple[str, str]:
    """What to say about an output or a results file that is not as the run left it.

    A change by a later run is only a note. The receipt still has the numbers of this one.
    ``folder`` and ``writer`` are as for an input, and ``gone`` says that nothing is there now.
    """
    stored = entry["path"]
    since = f"{label} {stored} has changed since the run"
    if folder is None or (gone and writer is not None):
        if writer is None:
            return "fail", f"{since} ({hashes})"
        did = "deleted" if gone else "rewritten"
        return "note", f"{label} {stored} was {did} by later run {short(writer)}"
    others = entry.get("others")
    before = {**(others or {}), **(files_written(entry) or {})}
    changed = folder.changed(before)
    # A file that the receipt does not list can have been there all the time.
    by_hand = {
        name: run
        for name, run in changed.items()
        if run is None and (others is not None or name in before)
    }
    if by_hand:
        return "fail", f"{since}: {folder.shown(by_hand)}"
    changed = {name: run for name, run in changed.items() if run is not None}
    text = f"{label} {stored} is not as the run left it, because later runs wrote to it"
    if others is None:
        # Without the files that later runs made, the hash has to be the same.
        there = {name: run for name, run in changed.items() if name in folder.files}
        added = folder.added(there, entry["sha256"])
        if added is not None:
            changed = added
        elif not folder.replaced():
            return "fail", f"{since} ({hashes})"
        else:
            which = f": {folder.shown(changed)}" if changed else ""
            return "note", (
                f"{text}{which}. The receipt does not list every file there, so a change to "
                "another one would not show"
            )
    if not changed:  # an accent in a name can have another form in another copy
        return "ok", f"{label} {stored}"
    return "note", f"{text}: {folder.shown(changed)}"


def _verify_files(result: Verification, receipt: dict[str, Any], known: Known) -> None:
    for label, group in (("input", "inputs"), ("output", "outputs"), ("results file", "metrics")):
        for entry in receipt[group]:
            _verify_file(result, receipt, label, entry, known)


def _verify_file(
    result: Verification, receipt: dict[str, Any], label: str, entry: dict[str, Any], known: Known
) -> None:
    stored = entry["path"]
    # An input is looked at before the command, and the other files after it.
    when = "started" if label == "input" else "ended"
    if entry["kind"] not in ("file", "dir"):
        result.add("note", f"{label} {stored} was {entry['kind']} when the run {when}")
        return
    now, files, versions = known.look(stored, tuple(entry.get("without", ())))
    gone = now["kind"] == "missing"
    if now["kind"] not in ("file", "dir") and not gone:
        result.add("fail", f"{label} {stored} is {now['kind']}")
        return
    meanwhile = entry.get("changed_during_run") or entry.get("added_during_run")
    if now.get("sha256") == entry["sha256"] and not meanwhile:
        if label == "results file" and now["kind"] == "file":
            _verify_values(result, entry, resolve_stored(stored, known.project.root))
        else:
            result.add("ok", f"{label} {stored}")
        return
    run, since = receipt["id"], entry.get("read_at") or receipt[f"{when}_at"]
    folder = None
    if entry["kind"] == "dir" and now["kind"] != "file":
        folder = _Folder(stored, files, versions, known, since, run)
    version = None if gone else now["sha256"][:16]
    writer = known.history.writer(known.place(stored), version, since, run)
    hashes = "" if gone else f"sha256 was {short(entry['sha256'])}, is now {short(now['sha256'])}"
    if label == "input":
        status, text = _changed_input(receipt, entry, folder, writer, hashes, known)
    else:
        status, text = _changed_output(label, entry, folder, writer, hashes, gone)
    if gone and status != "note":
        status, text = "fail", f"{label} {stored} is missing"
    result.add(status, text)


def _verify_values(result: Verification, entry: dict[str, Any], path: Path) -> None:
    """Read the results file again and compare its numbers with the receipt's.

    The file has the hash the receipt recorded, so the numbers have to agree.
    If they do not, the receipt was rewritten and its id computed again.
    """
    stored = entry["path"]
    values, notes = load_metrics(path)
    recorded = entry.get("values") or {}
    if entry.get("error") and not recorded:
        # The run could not read it. Whether Python can, and how it words the error, can
        # change from one version to the next, so neither is compared.
        if values is None:
            result.add("ok", f"results file {stored}")
        else:
            result.add(
                "note",
                f"results file {stored} is as the run left it, but the receipt has none of its "
                f"numbers: {entry['error']}",
            )
        return
    if values is None:
        result.add("fail", f"results file {stored} cannot be read now: {notes[0]}")
        return
    found = values
    differing = [
        f"{key} is {recorded.get(key, 'missing')} in the receipt, {found.get(key, 'missing')} "
        "in the file"
        for key in sorted(set(recorded) | set(found))
        if recorded.get(key) != found.get(key)
    ]
    if differing:
        result.add(
            "fail",
            f"results file {stored} has the recorded hash, but the receipt lists other numbers: "
            + listed(differing, 3),
        )
        return
    result.add("ok", f"results file {stored}")


def _verify_tree(result: Verification, receipt: dict[str, Any], project: Project) -> None:
    git = receipt.get("git")
    if not git:
        result.add("note", "the run recorded no code tree")
        return
    tree = git["tree"]
    name = tree[:10]
    repo = project.repo
    if repo is None:
        result.add("fail", f"code tree {name} cannot be looked up: {project.why_no_repo()}")
        return
    excludes = recorded_excludes(git)
    commit = git.get("commit")
    try:
        with repo.scratch(store=False) as scratch:
            everything = Excludes(paths=(STORE_DIRNAME,))
            snapshot = scratch.snapshot(everything)
            current = scratch.tree_without(snapshot.tree, excludes)
            missing = repo.missing_blobs(tree)
            rebuilt = False
            if missing is None and commit and repo.resolve_commit(commit):
                rebuilt = scratch.tree_without(commit, excludes) == tree
            if missing == 0:
                result.add("ok", f"code tree {name} is stored in this repository")
            elif missing:
                result.add("fail", f"code tree {name} is incomplete: {missing} file(s) are gone")
            elif rebuilt:
                result.add("ok", f"code tree {name} is the tree of commit {commit[:10]}")
            elif current == tree:
                result.add("ok", f"code tree {name} is the working tree as it is now")
            else:
                if repo.cut_off(git):
                    reason = (
                        f"nor is its commit {git['commit'][:10]}, because this is a shallow clone; "
                        "git fetch --unshallow gets both"
                    )
                elif git.get("tree_stored"):
                    reason = (
                        "it was stored where the run happened; fetch refs/proofofrun/* from there"
                    )
                else:
                    reason = "its content was never stored"
                result.add("fail", f"code tree {name} is not in this repository ({reason})")
            if current == tree:
                result.add("note", "the working tree still matches that code tree")
            elif missing == 0 or rebuilt:
                changed = scratch.diff(tree, current) if current else []
                result.add("note", f"the working tree has changed since: {listed(changed)}")
            else:
                result.add("note", "the working tree no longer matches that code tree")
            if snapshot.errors:
                errors = scratch.errors(snapshot, repo.changes(everything), excludes.ignore)
                effect, doubt = "an edit to one does not show", "the comparison can be wrong"
                for text in about_errors(errors, effect, doubt):
                    result.add("note", text)
    except GitError as error:
        result.add("fail", f"code tree {name} could not be checked: {error}")
        return
    if commit and not repo.resolve_commit(commit):
        result.add("note", f"commit {commit[:10]} is not in this repository")


def _verify_environment(
    result: Verification, receipt: dict[str, Any], project: Project, known: Known
) -> None:
    environment = receipt.get("environment")
    if not environment:
        result.add("note", "the run recorded no Python environment")
        return
    recorded = project.store.read_env(environment["hash"])
    if recorded is None:
        if project.store.env_path(environment["hash"]).exists():
            result.add("fail", "the stored package list no longer matches the environment hash")
            return
        result.add("note", "the package list for the recorded environment is not in the store")
    # The interpreter's path comes from the receipt, and a receipt can come from
    # someone else. Start it only for a run that was recorded on this machine,
    # and only if the file is named like a Python interpreter.
    here = socket.gethostname()
    if (receipt.get("host") or {}).get("hostname") not in (here, hashed(here)):
        result.add(
            "note",
            "the run was recorded under another host name, so the Python environment "
            "was not compared",
        )
        return
    executable = environment.get("executable", "")
    if not os.path.isabs(executable) or not os.path.exists(executable):
        return
    if not is_python_name(executable):
        return
    probe = known.probe(executable)
    if probe is None:
        return
    now = environment_description(probe)
    if digest(now) == environment["hash"]:
        result.add("note", "the Python environment still matches the one recorded")
        return
    detail = ""
    if recorded is not None:
        before = set(recorded.get("packages", []))
        after = set(now["packages"])
        changed = sorted(before ^ after)
        if recorded.get("version") != now["version"]:
            changed.insert(0, f"python {recorded.get('version')} -> {now['version']}")
        if changed:
            detail = f": {listed(changed)}"
    result.add("note", f"the Python environment has changed since the run{detail}")


def verify(reference: str, project: Project, known: Known, cwd: Path | None = None) -> Verification:
    """Re-check one receipt, given by id, id prefix or file path.

    A relative file path is taken from ``cwd``.
    """
    result = Verification(reference)
    try:
        receipt = project.store.resolve(reference, cwd)
    except ReceiptError as error:
        result.add("fail", str(error))
        return result
    result.receipt = receipt
    result.add("ok", "the receipt matches its id")

    log = receipt.get("log") or {}
    log_path = project.store.log_path(str(log.get("sha256")))
    try:
        if sha256_file(log_path)[0] == log.get("sha256"):
            result.add("ok", f"log ({log.get('bytes')} bytes)")
        else:
            result.add("fail", "the log has changed since the run")
    except FileNotFoundError:
        result.add("fail", "the log is missing from the store")
    except OSError as error:
        result.add("fail", f"the log cannot be read: {error.strerror or error}")

    _verify_files(result, receipt, known)
    _verify_tree(result, receipt, project)
    _verify_environment(result, receipt, project, known)
    return result
