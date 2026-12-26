"""What run, check and verify say has to match what is stored.

A file that git could not hash is named in a warning, and no note says that it was stored.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from conftest import PY, TRAIN_COMMAND, WRITES_MODEL, Sandbox, names
from proofofrun.codestate import _megabytes
from proofofrun.gitstate import _SUBJECT, Errors, GitError, Repo, Scratch, _read_errors

NOT_HASHED = "git could not hash some files, so the tree hash does not cover them: "
REPORT = "Accuracy is 0.8125 {}.\n"

not_root = pytest.mark.skipif(os.geteuid() == 0, reason="root can read any file")


def strict(sandbox: Sandbox, receipt: dict[str, Any], suffix: str = "") -> list[str]:
    """What ``check --strict`` could not do. It has to fail for that, and for nothing else."""
    report = REPORT.format(sandbox.tag(receipt, suffix))
    code, out = sandbox.check(report)
    assert code == 0 and "NOT CHECKED" not in out, out
    code, out = sandbox.check(report, "--strict")
    assert code == 1 and "1 number checked against " in out and "0 with a problem" in out, out
    start = "NOT CHECKED  "
    return [line.removeprefix(start) for line in out.splitlines() if line.startswith(start)]


def test_a_name_that_git_refuses(sandbox: Sandbox) -> None:
    """A note said that the snapshot includes such a file, and the warning had git's words."""
    sandbox.write("helper.py", "x = 1\n")
    sandbox.write("git~1/b.py", "y = 1\n")
    recorded = sandbox.run(*TRAIN_COMMAND)
    receipt, name = recorded.receipt, recorded.receipt["id"][:12]
    said = "git~1/b.py. git says: invalid path 'git~1/b.py'"
    assert receipt["warnings"] == [NOT_HASHED + said]
    assert "note: the stored code snapshot includes 1 untracked file: helper.py\n" in recorded.err
    assert names(sandbox, receipt["git"]["tree"]) == ["emit.py", "helper.py", "train.py"]
    assert receipt["git"]["left_out"] == ["git~1/b.py"]

    not_seen = f"git could not hash some files, so check does not see an edit to one: {said}"
    assert strict(sandbox, receipt) == [not_seen]
    _, out, _ = sandbox.cli("check", "report.md")
    assert f"note: {not_seen}\n" in out
    assert (
        f"note: run {name}: git could not hash some files before the run: git~1/b.py. The code "
        "tree has each as git saw it last, or not at all\n"
    ) in out
    code, out, _ = sandbox.cli("verify")
    assert code == 0
    assert f"git could not hash some files, so an edit to one does not show: {said}\n" in out
    # The next check is on another computer, where the file never was.
    (sandbox.path / "git~1" / "b.py").unlink()
    code, out, _ = sandbox.cli("check", "--strict", "report.md")
    assert code == 0 and f"note: run {name}: git could not hash some files before" in out, out


@not_root
def test_names_with_control_characters_that_git_cannot_read(sandbox: Sandbox) -> None:
    """git prints a question mark for one. The warning named only the file without any."""
    odd = ["esc\x1bname.txt", "line\nbreak.txt", "plain.txt"]
    for name in odd:
        sandbox.write(name, "x\n").chmod(0)
    sandbox.write("new.py", "x = 1\n")
    recorded = sandbox.run(*TRAIN_COMMAND)
    assert f"warning: {NOT_HASHED}esc\\x1bname.txt, line\\nbreak.txt, plain.txt. git says: " in (
        recorded.err
    )
    assert "note: the stored code snapshot includes 1 untracked file: new.py\n" in recorded.err
    assert recorded.receipt["git"]["left_out"] == odd
    assert names(sandbox, recorded.receipt["git"]["tree"]) == ["emit.py", "new.py", "train.py"]


@not_root
def test_only_a_name_with_a_line_break_that_git_cannot_read(sandbox: Sandbox) -> None:
    """The run had no code tree then."""
    sandbox.write("line\nbreak.txt", "x\n").chmod(0)
    receipt = sandbox.train()
    assert receipt["git"] is not None, receipt["warnings"]
    assert receipt["git"]["left_out"] == ["line\nbreak.txt"]


@not_root
def test_a_folder_that_git_cannot_open(sandbox: Sandbox) -> None:
    """git add warns about it and goes on. It keeps the old version of a tracked file in it."""
    old = sandbox.write("locked/old.py", "x = 1\n")
    sandbox.commit("a folder")
    old.write_text("x = 2\n")
    sandbox.write("locked/new.py", "x = 1\n")
    (sandbox.path / "locked").chmod(0)
    try:
        receipt = sandbox.train()
        unchecked = strict(sandbox, receipt)
    finally:
        (sandbox.path / "locked").chmod(0o755)
    said = (
        "locked/, locked/old.py. git says: could not open directory 'locked/': Permission "
        "denied; locked/old.py: Permission denied"
    )
    assert receipt["warnings"] == [NOT_HASHED + said]
    assert receipt["git"]["left_out"] == ["locked/", "locked/old.py"]
    assert len(unchecked) == 1 and unchecked[0].endswith(said)
    (sandbox.path / "report.md").unlink()
    code, out = sandbox.check(REPORT.format(sandbox.tag(receipt)))
    assert code == 1 and f"run {receipt['id'][:12]}: locked/new.py, locked/old.py\n" in out, out


@not_root
def test_files_that_only_other_warnings_would_name(experiment: Sandbox) -> None:
    """A large file, a secret, one with a flag and one in an output. All were said to be stored."""
    experiment.write(".env", "KEY=a\n")
    experiment.write("lib.py", "x = 1\n")
    experiment.commit("more")
    experiment.git("update-index", "--assume-unchanged", "lib.py")
    (experiment.path / "big.bin").write_bytes(b"\0" * (10 * 1024 * 1024))
    left_out = [".env", "big.bin", "exp/new.py", "lib.py"]
    for name in (".env", "exp/new.py", "lib.py"):
        experiment.write(name, "x = 2\n")
    for name in left_out:
        (experiment.path / name).chmod(0)
    recorded = experiment.run("--output", "exp", *WRITES_MODEL, "exp/w.bin=w")
    first, second = recorded.receipt["warnings"]
    assert first.startswith(f"{NOT_HASHED}.env, big.bin, exp/new.py, lib.py. git says: ")
    assert second == "output exp is unreadable after the run"
    assert recorded.receipt["git"]["left_out"] == left_out
    assert "untracked file" not in recorded.err
    assert "stay part of the code: exp/data.csv, exp/train.py\n" in recorded.err


def test_a_repository_inside_that_has_no_commit(sandbox: Sandbox) -> None:
    """Its commit was said to be recorded, although it has none."""
    sandbox.write("scratch/a.py", "x = 1\n")
    sandbox.git("init", "-q", "-b", "main", cwd=sandbox.path / "scratch")
    recorded = sandbox.run(*TRAIN_COMMAND)
    receipt = recorded.receipt
    says = "scratch/. git says: 'scratch/' does not have a commit checked out"
    assert receipt["warnings"] == [NOT_HASHED + says]
    assert receipt["git"]["left_out"] == ["scratch/"] and receipt["git"]["nested_edits"] == []
    assert names(sandbox, receipt["git"]["tree"]) == ["emit.py", "train.py"]
    assert "note:" not in recorded.err
    _, out = sandbox.check(REPORT.format(sandbox.tag(receipt)))
    assert says in out and "only its commit" not in out and "only the commit" not in out, out


def test_a_pipe_in_the_place_of_a_tracked_file(sandbox: Sandbox) -> None:
    sandbox.write("lib.py", "x = 1\n")
    sandbox.commit("a library")
    (sandbox.path / "lib.py").unlink()
    os.mkfifo(sandbox.path / "lib.py")
    receipt = sandbox.train()
    assert receipt["warnings"][0].startswith(f"{NOT_HASHED}lib.py. git says: lib.py: can only add")


@not_root
def test_a_file_that_the_run_makes_unreadable(sandbox: Sandbox) -> None:
    """The first tree has it as it was, and the second one too, although it can differ by now."""
    sandbox.write("notes.txt", "x\n")
    code = "import os; os.chmod('notes.txt', 0); os.close(os.open('late.txt', os.O_CREAT, 0))"
    recorded = sandbox.run("--", PY, "-c", code)
    (warning,) = recorded.receipt["warnings"]
    assert warning.startswith(
        "git could not hash some files, so the tree hash after the run does not cover them: "
        "late.txt, notes.txt. git says: "
    )
    assert "note: the stored code snapshot includes 1 untracked file: notes.txt\n" in recorded.err
    assert recorded.receipt["git"]["left_out"] == []


def test_a_file_that_is_a_folder_now(sandbox: Sandbox) -> None:
    """git status names the file too. The folder has taken its place, so nothing is missing."""
    sandbox.write("lib", "x\n")
    sandbox.commit("a file")
    (sandbox.path / "lib").unlink()
    sandbox.write("lib/a.py", "x = 1\n")
    recorded = sandbox.run(*TRAIN_COMMAND)
    assert recorded.receipt["warnings"] == []
    assert "includes 1 untracked file: lib/a.py\n" in recorded.err


def test_a_folder_that_the_disk_spells_in_another_way(sandbox: Sandbox) -> None:
    """git stores a new file in the folder that it tracks, and git status names it otherwise."""
    sandbox.write("Src/a.py", "x = 1\n")
    sandbox.commit("a folder")
    (sandbox.path / "Src").rename(sandbox.path / "src")
    if not (sandbox.path / "SRC").exists():
        pytest.skip("to this disk these are two folders")
    sandbox.write("src/b.py", "x = 1\n")
    recorded = sandbox.run(*TRAIN_COMMAND)
    assert "Src/b.py" in names(sandbox, recorded.receipt["git"]["tree"])
    assert recorded.receipt["warnings"] == []
    assert "includes 1 untracked file: src/b.py\n" in recorded.err


def test_no_note_about_a_snapshot_that_is_not_kept(
    sandbox: Sandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    sandbox.write("new.py", "x = 1\n")
    monkeypatch.setattr(Repo, "keep", lambda self, tree: False)
    recorded = sandbox.run(*TRAIN_COMMAND)
    assert "warning: git refused to keep a ref to the code tree" in recorded.err
    assert "the stored code snapshot includes" not in recorded.err
    assert recorded.receipt["git"]["tree_stored"] is False


def test_no_word_about_the_secrets_in_a_snapshot_that_is_not_made(sandbox: Sandbox) -> None:
    sandbox.write(".env", "KEY=a\n")
    assert len(sandbox.train()["warnings"]) == 1
    recorded = sandbox.run("--no-snapshot", *TRAIN_COMMAND)
    assert recorded.receipt["warnings"] == [] and "code snapshot" not in recorded.err


def test_a_secret_file_on_disk_outside_of_a_sparse_checkout(experiment: Sandbox) -> None:
    """git add failed on the pattern for such files. The run had no code tree, and check passed."""
    experiment.write("conf/.env", "KEY=a\n")
    experiment.write("src/a.py", "x = 1\n")
    experiment.commit("more")
    experiment.git("sparse-checkout", "set", "src")
    assert not (experiment.path / "conf").exists()
    before = experiment.run(*WRITES_MODEL).receipt
    experiment.write("conf/.env", "KEY=a\n")
    receipt = experiment.run(*WRITES_MODEL).receipt
    assert receipt["warnings"] == [] and receipt["git"]["dirty"] is False
    assert ".proofofrun/hashed/conf/.env" in names(experiment, receipt["git"]["tree"])
    # Off the disk, it counts as it is in the commit.
    assert before["git"]["tree"] == receipt["git"]["tree"]
    report = f"Accuracy is 0.5 {experiment.tag(receipt)}.\n"
    assert experiment.check(report, "--strict")[0] == 0
    experiment.write("conf/.env", "KEY=b\n")
    experiment.write("write.py", "raise SystemExit('broken')\n")
    code, out = experiment.check(report, "--strict")
    assert code == 1 and "  STALE  " in out and ": conf/.env, write.py\n" in out, out


def test_a_filter_that_fails(sandbox: Sandbox) -> None:
    """git add takes the file as it is on disk then, and succeeds. run said nothing."""
    sandbox.write(".gitattributes", "*.dat filter=broken\n")
    sandbox.commit("a filter")
    sandbox.git("config", "filter.broken.clean", "false")
    sandbox.write("a.dat", "raw\n")
    receipt = sandbox.train()
    failed = "external filter 'false' failed"
    (warning,) = receipt["warnings"]
    assert warning.startswith(
        f"git reported errors while it hashed the code, so the tree hash can be wrong: {failed}"
    )
    assert sandbox.git("show", f"{receipt['git']['tree']}:a.dat") == "raw"
    (unchecked,) = strict(sandbox, receipt)
    assert unchecked.startswith(
        "git reported errors while it hashed the code, so check can compare it wrongly: "
    )
    assert f"so the comparison can be wrong: {failed}" in sandbox.cli("verify")[1]


def test_a_filter_that_cannot_be_started(sandbox: Sandbox) -> None:
    """The system says "Permission denied" as for a file in a locked folder. It was named as one."""
    sandbox.write("clean.sh", "#!/bin/sh\ncat\n")
    sandbox.write(".gitattributes", "*.dat filter=broken\n")
    sandbox.commit("a filter")
    sandbox.git("config", "filter.broken.clean", "./clean.sh")
    sandbox.write("a.dat", "raw\n")
    receipt = sandbox.train()
    assert receipt["warnings"] == [
        "git reported errors while it hashed the code, so the tree hash can be wrong: cannot exec "
        "'./clean.sh': Permission denied; cannot fork to run external filter './clean.sh'; "
        "external filter './clean.sh' failed"
    ]
    assert receipt["git"]["left_out"] == []


@not_root
def test_a_file_of_rules_that_git_cannot_read(sandbox: Sandbox) -> None:
    """git goes on without the rules. It named a file that is in .git, or that does not exist."""
    exclude = sandbox.path / ".git" / "info" / "exclude"
    exclude.parent.mkdir(exist_ok=True)
    exclude.write_text("*.log\n")
    sandbox.write("a.log", "x\n")
    exclude.chmod(0)
    recorded = sandbox.run(*TRAIN_COMMAND)
    exclude.chmod(0o644)
    start = "git hashed the code without some of its rules: "
    says = "unable to access '.git/info/exclude': Permission denied"
    assert recorded.receipt["warnings"] == [start + says]
    assert "note: the stored code snapshot includes 1 untracked file: a.log\n" in recorded.err

    # Nobody can see whether a folder without the x bit has a .gitignore.
    folder = sandbox.path / "locked"
    sandbox.write("locked/a.log", "x\n")
    folder.chmod(0o444)
    try:
        receipt = sandbox.train()
        sandbox.write(".proofofrun/ignore", "locked/\n*.md\n")
        code, out = sandbox.check(REPORT.format(sandbox.tag(receipt)), "--strict")
    finally:
        folder.chmod(0o755)
    says = "unable to access 'locked/.gitignore': Permission denied"
    assert receipt["warnings"] == [start + says] and receipt["git"]["left_out"] == []
    assert code == 0 and "some of its rules" not in out, out


@pytest.mark.parametrize("name", [".gitignore", ".gitattributes"])
def test_a_file_of_rules_that_is_a_link(sandbox: Sandbox, name: str) -> None:
    """git does not follow it, and says so each time. The tree still has every file."""
    sandbox.write("rules.txt", "*.log\n")
    (sandbox.path / name).symlink_to("rules.txt")
    sandbox.write("a.log", "x\n")
    recorded = sandbox.run(*TRAIN_COMMAND)
    said = f"git hashed the code without some of its rules: unable to access '{name}': "
    (warning,) = recorded.receipt["warnings"]
    assert warning.startswith(said) and recorded.receipt["git"]["left_out"] == []
    assert "a.log" in names(sandbox, recorded.receipt["git"]["tree"])
    code, out = sandbox.check(REPORT.format(sandbox.tag(recorded.receipt)), "--strict")
    assert code == 0 and f"note: {said}" in out, out
    code, out, _ = sandbox.cli("verify")
    assert code == 0 and f"  note  {said}" in out, out
    sandbox.write("a.log", "y\n")
    assert "  STALE  " in sandbox.cli("check", "--strict", "report.md")[1]


@not_root
def test_a_tracked_file_in_a_locked_folder_that_git_ignores(sandbox: Sandbox) -> None:
    """git status does not list it, and git add says nothing about the folder."""
    sandbox.write("data/a.py", "x = 1\n")
    sandbox.commit("data")
    sandbox.write(".gitignore", "data/\n")
    sandbox.commit("ignored now")
    (sandbox.path / "data").chmod(0)
    try:
        receipt = sandbox.train()
    finally:
        (sandbox.path / "data").chmod(0o755)
    says = "data/a.py. git says: data/a.py: Permission denied"
    assert receipt["warnings"] == [NOT_HASHED + says]


NOT_WRITTEN = "was not written by this run"
IS_CODE = ", so it counts as code: a later change to it makes this run's numbers stale"
PART_IS_CODE = (
    ", so what the code tree has of it counts as code: a later change to that makes this run's "
    "numbers stale"
)
NOT_THERE = ", and the code tree does not have its content"
CKPT = ("ckpt/w.pt", "ckpt/a.yaml")


@pytest.mark.parametrize(
    ("output", "files", "ignore", "says", "stale"),
    [
        ("old.txt", ["old.txt"], {}, IS_CODE, True),
        ("old.txt", ["old.txt"], {".gitignore": "*.txt"}, NOT_THERE, False),
        ("old.txt", ["old.txt"], {".proofofrun/ignore": "*.txt"}, NOT_THERE, False),
        ("ckpt", CKPT, {}, IS_CODE, True),
        ("ckpt", CKPT, {".gitignore": "ckpt/"}, NOT_THERE, False),
        ("ckpt", CKPT, {".gitignore": "*.pt"}, PART_IS_CODE, False),
        ("ckpt", CKPT, {".gitignore": "*.yaml"}, PART_IS_CODE, True),
        (".env", [".env"], {}, IS_CODE, True),
        # A tree has a link, and not what it leads to.
        ("latest", ["w.pt"], {}, IS_CODE, True),
        ("latest", ["w.pt"], {".gitignore": "w.pt"}, NOT_THERE, False),
        ("latest", ["ckpt/w.pt"], {".gitignore": "ckpt/"}, NOT_THERE, False),
        ("../data", ["../data/w.pt"], {}, NOT_THERE, False),
    ],
)
def test_an_output_that_the_run_did_not_write(
    experiment: Sandbox,
    output: str,
    files: Sequence[str],
    ignore: dict[str, str],
    says: str,
    stale: bool,
) -> None:
    """run said of each that a later change makes the numbers stale. Change the first file."""
    for file in (*files, "notes.txt"):
        experiment.write(file, "old\n")
    if output == "latest":
        (experiment.path / output).symlink_to(files[0].rpartition("/")[0] or files[0])
    for name, pattern in ignore.items():
        experiment.write(name, f"{pattern}\n")
    experiment.commit("before")
    recorded = experiment.run("--output", output, *WRITES_MODEL)
    name = str((experiment.path / output).resolve()) if output == "../data" else output
    assert f"warning: output {name} {NOT_WRITTEN}{says}\n" in recorded.err
    experiment.write(files[0], "new\n")
    out = experiment.check(f"Accuracy is 0.5 {experiment.tag(recorded.receipt)}.\n")[1]
    assert ("  STALE  " in out) == stale, out


def test_an_output_that_the_run_did_not_write_and_an_odd_tree(
    experiment: Sandbox, plain: Sandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    experiment.write("old.txt", "old\n")
    recorded = experiment.run("--no-snapshot", "--output", "old.txt", *WRITES_MODEL)
    assert f"warning: output old.txt {NOT_WRITTEN}{IS_CODE}\n" in recorded.err
    (experiment.path / "empty").mkdir()
    recorded = experiment.run("--output", "empty", *WRITES_MODEL)
    assert f"warning: output empty {NOT_WRITTEN}\n" in recorded.err

    # Without the second tree, a file that is not code by its name does not go back.
    snapshot = Scratch.snapshot
    calls: list[Any] = []

    def fail_after_the_run(self: Scratch, excludes: Any) -> Any:
        calls.append(excludes)
        if len(calls) > 1:
            raise GitError("no luck")
        return snapshot(self, excludes)

    with monkeypatch.context() as patch:
        patch.setattr(Scratch, "snapshot", fail_after_the_run)
        recorded = experiment.run("--output", "old.txt", *WRITES_MODEL)
    assert f"warning: output old.txt {NOT_WRITTEN}{NOT_THERE}\n" in recorded.err
    experiment.write("old.txt", "new\n")
    code, out = experiment.check(f"Accuracy is 0.5 {experiment.tag(recorded.receipt)}.\n")
    assert code == 0, out

    # The second tree is over the limit, so its files are not in the repository.
    big = "open('big.bin', 'wb').write(bytes(1_100_000))"
    limit = ("--snapshot-limit-mb", "1")
    recorded = experiment.run(*limit, "--output", "old.txt", "--", PY, "-c", big)
    assert "so the tree after the run is recorded by its hash only" in recorded.err
    assert f"warning: output old.txt {NOT_WRITTEN}{IS_CODE}\n" in recorded.err

    plain.write("old.txt", "old\n")
    recorded = plain.run("--output", "old.txt", *TRAIN_COMMAND)
    assert f"warning: output old.txt {NOT_WRITTEN}\n" in recorded.err


def test_strict_needs_code_to_compare(sandbox: Sandbox, plain: Sandbox) -> None:
    """It passed such numbers with a note, so a change of the code went through."""
    unchecked = "so code changes since the run are unchecked"
    outside = plain.train()
    assert strict(plain, outside) == [f"this is not a git repository, {unchecked}"]
    plain.git("init", "-q", "-b", "main")
    plain.commit("initial")
    name = outside["id"][:12]
    assert strict(plain, outside) == [f"run {name} recorded no code tree, {unchecked}"]

    # A run on uncommitted code whose snapshot is not here, and whose content was never stored.
    sandbox.write("train.py", (sandbox.path / "train.py").read_text() + "# better\n")
    for options in ((), ("--no-snapshot",)):
        receipt = sandbox.train(*options)
        name, tree = receipt["id"][:12], receipt["git"]["tree"]
        ref = f"refs/proofofrun/trees/{tree}"
        if not options:
            sandbox.git("update-ref", "-d", ref)
            sandbox.git("gc", "-q", "--prune=now")
        said = f"run {name} was made from tree {tree[:10]}, which is not stored in this repository"
        remedy = f"; git fetch origin {ref}:{ref} gets it if the snapshot was pushed"
        assert strict(sandbox, receipt) == [f"{said}, {unchecked}{'' if options else remedy}"]
        (sandbox.path / "report.md").unlink()

    # A run on a commit that is not here.
    commit = sandbox.commit("better")
    receipt = sandbox.train()
    sandbox.git("update-ref", "-d", f"refs/proofofrun/trees/{receipt['git']['tree']}")
    sandbox.git("reset", "-q", "--hard", "HEAD~")
    sandbox.git("reflog", "expire", "--expire=now", "--all")
    sandbox.git("gc", "-q", "--prune=now")
    (said,) = strict(sandbox, receipt)
    assert said.endswith(f"; git fetch origin {commit} gets it if the remote has that commit")


@not_root
@pytest.mark.parametrize("place", [".gitignore", ".proofofrun/ignore"])
def test_a_pattern_for_what_git_cannot_hash(sandbox: Sandbox, place: str) -> None:
    """The remedy in the reference. check --strict failed with a pattern in .proofofrun/ignore."""
    for name in ("a.txt", "odd1.txt", "locked/a.py", "scratch/a.py", "git~1/a.py", "lib.py"):
        sandbox.write(name, "x = 1\n")
    sandbox.git("init", "-q", cwd=sandbox.path / "scratch")
    locked = [sandbox.path / name for name in ("a.txt", "odd1.txt", "locked")]
    for path in locked:
        path.chmod(0)
    try:
        assert sandbox.train()["git"]["left_out"] == [
            "a.txt", "git~1/a.py", "locked/", "odd1.txt", "scratch/"
        ]  # fmt: skip
        # git and proofofrun can read a pattern with a question mark in two ways, so run does
        # not tell git add about it.
        sandbox.write(place, "a.txt\nodd?.txt\nlocked/\nscratch/\ngit~1/\n*.md\n")
        receipt = sandbox.train()
        code, out = sandbox.check(REPORT.format(sandbox.tag(receipt)), "--strict")
        verified = sandbox.cli("verify", receipt["id"])[1]
        # One that no pattern covers is named without the others.
        (sandbox.path / "lib.py").chmod(0)
        warnings = sandbox.train()["warnings"]
    finally:
        for path in locked:
            path.chmod(0o755)
    assert receipt["warnings"] == [] and receipt["git"]["left_out"] == []
    assert code == 0 and "could not hash" not in out + verified, out + verified
    says = 'lib.py. git says: open("lib.py"): Permission denied'
    assert warnings == [NOT_HASHED + says]


@not_root
def test_a_project_whose_only_files_cannot_be_read(sandbox: Sandbox) -> None:
    """The tree is empty, but not because the files are ignored."""
    shutil.rmtree(sandbox.path / ".git")
    sandbox.git("init", "-q", "-b", "main")
    for name in ("emit.py", "train.py"):
        (sandbox.path / name).chmod(0)
    recorded = sandbox.run("--", PY, "-c", "pass")
    (warning,) = recorded.receipt["warnings"]
    assert warning.startswith(f"{NOT_HASHED}emit.py, train.py. git says: ")
    assert "  tree 4b825dc642 dirty  " in recorded.err


@pytest.mark.parametrize("place", [".gitignore", ".proofofrun/ignore"])
def test_a_project_where_every_file_is_ignored(sandbox: Sandbox, place: str) -> None:
    """The line about the run had the hash of git's empty tree, and nothing said why."""
    said = (
        "warning: the code tree is empty, because there are no files here but ignored ones "
        "(.gitignore, .proofofrun/ignore) and declared outputs. So the receipt does not show "
        "what code ran\n"
    )
    assert "the code tree is empty" not in sandbox.run(*TRAIN_COMMAND).err
    shutil.rmtree(sandbox.path / ".git")
    sandbox.git("init", "-q", "-b", "main")
    sandbox.write(place, "*\n")
    recorded = sandbox.run(*TRAIN_COMMAND)
    assert said in recorded.err and "  tree 4b825dc642 clean  " in recorded.err
    name = recorded.receipt["id"][:12]
    empty = f"the code tree of run {name} is empty, so code changes since the run are unchecked"
    assert strict(sandbox, recorded.receipt) == [empty]


def test_the_size_in_a_warning_about_the_limit(sandbox: Sandbox) -> None:
    """It said that 1 MB is over the limit of 1 MB."""
    (sandbox.path / "big.bin").write_bytes(b"\0" * 1_100_000)
    (warning,) = sandbox.train("--snapshot-limit-mb", "1")["warnings"]
    assert warning.startswith("1.1 MB of uncommitted files is over the snapshot limit of 1 MB, ")
    mega = 1024 * 1024
    sizes = {mega: "1 MB", mega + 1: "1.1 MB", 10 * mega: "10 MB", 1234 * mega + 5: "1234.1 MB"}
    assert {size: _megabytes(size) for size in sizes} == sizes


DENIED = "Permission denied"


@pytest.mark.parametrize(
    ("printed", "expected", "lost"),
    [
        (f'error: open("a.py"): {DENIED}\nerror: unable to index file \'a.py\'\n',
         Errors([f'open("a.py"): {DENIED}']), ""),
        (f'error: open("a\nb"): {DENIED}\nerror: unable to index file \'a\nb\'\nerror: x failed\n',
         Errors([f'open("a\nb"): {DENIED}'], [], ["x failed"]), ""),
        ("error: invalid path 'git~1/b.py'\nerror: unable to add 'git~1/b.py' to index\n",
         Errors(["invalid path 'git~1/b.py'"]), ""),
        ("error: unable to add 'odd' to index\n", Errors(["unable to add 'odd' to index"]), ""),
        ("error: 'sub/' does not have a commit checked out\n",
         Errors(["'sub/' does not have a commit checked out"]), ""),
        ("error: 'sub/' does not have a commit checked out\nerror: unable to index file 'sub/'\n",
         Errors(["'sub/' does not have a commit checked out"]), ""),
        ("error: cannot add a submodule of a different hash algorithm\n"
         "error: unable to index file 'sub/'\n",
         Errors(["sub/: cannot add a submodule of a different hash algorithm"]), ""),
        ("error: a.py: can only add regular files, symbolic links or git-directories\n",
         Errors(["a.py: can only add regular files, symbolic links or git-directories"]), ""),
        (f"warning: could not open directory 'data/': {DENIED}\ndata/x.py: {DENIED}\n",
         Errors([f"could not open directory 'data/': {DENIED}"], ["data/"],
                [f"data/x.py: {DENIED}"]), ""),
        (f"data/x.py: {DENIED}\n", Errors([], [], [f"data/x.py: {DENIED}"]), ""),
        ("error: external filter 'f' failed 1\nerror: external filter 'f' failed\n",
         Errors([], [], ["external filter 'f' failed 1", "external filter 'f' failed"]), ""),
        (f"fatal: cannot exec './f': {DENIED}\nerror: external filter './f' failed\n",
         Errors([], [], [f"cannot exec './f': {DENIED}", "external filter './f' failed"]), ""),
        (f"warning: unable to access '.git/info/exclude': {DENIED}\n",
         Errors(rules=[f"unable to access '.git/info/exclude': {DENIED}"]), ""),
        # Another program took these away while git was looking.
        ("warning: could not open directory 'a/': No such file or directory\n", Errors(), ""),
        # git goes on after these, and none of them is about the code.
        (f"warning: unable to access '/root/.config/git/ignore': {DENIED}\n", Errors(), ""),
        ("warning: adding embedded git repository: x\nhint: You've added another one.\nhint:\n",
         Errors(), ""),
        # It could not store a file that it could read, so the index still has the old version.
        ("error: unable to write file .git/objects/1: No space left on device\n"
         "error: a.py: failed to insert into database\nerror: unable to index file 'a.py'\n",
         Errors(), "unable to write file .git/objects/1: No space left on device"),
        ("error: a.py: failed to insert into database\nerror: unable to index file 'a.py'\n",
         Errors(), "a.py: failed to insert into database"),
        ("error: unable to index file 'a.py'\n", Errors(), "unable to index file 'a.py'"),
    ],
)  # fmt: skip
def test_the_words_of_git_add(printed: str, expected: Errors, lost: str) -> None:
    errors, reason = _read_errors(printed.encode())
    assert (errors, reason) == (expected, lost)
    # The name in each line, which an ignore pattern can cover.
    found = {match and match[match.lastindex or 0] for match in map(_SUBJECT.match, errors.files)}
    assert found <= {"a.py", "a\nb", "git~1/b.py", "odd", "sub/", "data/", "data/x.py"}


@not_root
def test_settings_that_git_cannot_read(
    sandbox: Sandbox, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In a container the home folder can belong to somebody else. That is not about the code."""
    settings = tmp_path / "home" / ".config" / "git"
    settings.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    settings.chmod(0)
    status = ["git", "status"]
    try:
        warned = subprocess.run(status, cwd=sandbox.path, capture_output=True, text=True).stderr
        receipt = sandbox.train()
    finally:
        settings.chmod(0o755)
    assert "warning: unable to access '" in warned
    assert receipt["warnings"] == []
