"""The code in a receipt is the code that was there when the command started."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unicodedata
from pathlib import Path
from typing import Any

import pytest

from conftest import (
    PY,
    TRAIN_COMMAND,
    WRITES_MODEL,
    Recorded,
    Sandbox,
    generated,
    library,
    names,
)
from proofofrun import record
from proofofrun.gitstate import GitError, Repo, Scratch, Snapshot
from proofofrun.outputs import files_written

# A run that writes a file to exp, the results, and whatever comes after it.
WRITES_EXP = ("--output", "exp", *WRITES_MODEL, "exp/w.bin=w")
# The end of a script that does the same.
SAVE = "open('exp/w.bin', 'w').write('w'); open('r.json', 'w').write('{\"acc\": 0.5}')"


def edit(sandbox: Sandbox, *paths: str) -> None:
    for path in paths:
        with open(sandbox.path / path, "a") as handle:
            handle.write("# edited\n")


def traced(sandbox: Sandbox, receipt: dict[str, Any], suffix: str = "") -> str:
    """Check the number of this run. It has to pass. Returns what check prints."""
    code, out = sandbox.check(f"Accuracy 0.5 {sandbox.tag(receipt, suffix)}.\n", "--strict")
    assert code == 0, out
    return out


def stale(sandbox: Sandbox, receipt: dict[str, Any], suffix: str = "") -> str:
    """Check the number of this run. It has to fail. Returns the files that check names."""
    code, out = sandbox.check(f"Accuracy 0.5 {sandbox.tag(receipt, suffix)}.\n")
    (finding,) = (line for line in out.splitlines() if line.startswith("report.md:"))
    assert code == 1 and ("  WRONG CODE  " if suffix else "  STALE  ") in finding, out
    start = f"differs from {suffix[1:]} in " if suffix else f"after run {receipt['id'][:12]}: "
    return finding.split(start)[1].split("; run ")[0]


def run_script(sandbox: Sandbox, script: str) -> Recorded:
    """Record a run of this Python code, and then SAVE, that declares exp as its output."""
    command = ("--output", "exp", "--metrics", "r.json", "--", PY, "-c", f"{script}; {SAVE}")
    return sandbox.run(*command)


@pytest.mark.parametrize(
    "act",
    [
        "t = open(name).read(); open(name, 'w').write(t)",
        "t = open(name).read(); open('exp/new', 'w').write(t); os.replace('exp/new', name)",
        "os.link(name, 'exp/1.yaml')",
        "os.chmod(name, 0o600)",
    ],
    ids=["saved again", "replaced", "linked", "protected"],
)
def test_a_config_that_a_run_leaves_as_it_was(experiment: Sandbox, act: str) -> None:
    """Its time stamp changed, so it left the tree, and later edits to it did not count."""
    experiment.write("exp/config.yaml", "lr: 0.1\n")
    experiment.commit("config")
    recorded = run_script(experiment, f"import os; name = 'exp/config.yaml'; {act}")
    git = recorded.receipt["git"]
    assert "exp/config.yaml" in git["kept"] and "exp/config.yaml" in names(experiment, git["tree"])
    assert "count as its output" not in recorded.err
    traced(experiment, recorded.receipt)
    edit(experiment, "exp/config.yaml")
    assert stale(experiment, recorded.receipt) == "exp/config.yaml"


DOUBT = "exp has files that git tracks and that changed during the run: "
NOT_COUNTED = "are not counted, because each counts as output of a recorded run. "


@pytest.mark.parametrize("name", ["exp/config.yaml", "exp/.env"])
def test_a_tracked_file_that_changes_in_a_declared_directory(
    experiment: Sandbox, name: str
) -> None:
    """The run can have written it, or somebody edited it meanwhile. No edit to it counted then."""
    old, new = "lr: 0.1\n", "lr: 0.2\n"
    experiment.write(name, old)
    experiment.commit("settings")
    before = experiment.run(*WRITES_EXP).receipt
    during = experiment.run(*WRITES_EXP, f"{name}={new}")
    after = experiment.run(*WRITES_EXP).receipt
    assert (
        f"note: output {DOUBT}{name}. They count as its output, although somebody can have "
        "edited them meanwhile. Declare each by its own name, with --input if a command reads "
        "it or with --output if this one writes it\n"
    ) in during.err
    git = during.receipt["git"]
    assert name not in git["kept"] and git["dirty"] is False and git["generated"] == []
    assert [entry["path"] for entry in git["changed_outputs"]] == [name]
    assert name in before["git"]["kept"] and after["git"]["changed_outputs"] == []

    # The file is as the run left it, so nobody can tell. Two runs started with another version.
    note = f"changes to {name} {NOT_COUNTED}If one of these runs read such a file, declare it "
    for receipt in (before, during.receipt):
        shown = traced(experiment, receipt)
        assert f"note: run {receipt['id'][:12]}: {note}with --input and run it again\n" in shown
    assert NOT_COUNTED not in traced(experiment, after)
    # This is another version, so somebody has edited it.
    experiment.write(name, "lr: 0.3\n")
    assert stale(experiment, before) == stale(experiment, after) == name
    assert note in traced(experiment, during.receipt)
    # It is as it was before that run.
    experiment.write(name, old)
    assert NOT_COUNTED not in traced(experiment, before) + traced(experiment, during.receipt)
    assert stale(experiment, after) == name


def test_a_tracked_file_in_a_declared_directory_that_is_declared_as_well(
    experiment: Sandbox,
) -> None:
    """What the note says to do: then it is known whether the file is code or an output."""
    name = "exp/state.json"
    experiment.write(name, "1")
    experiment.commit("state")
    as_output = experiment.run("--output", name, *WRITES_EXP, f"{name}=2")
    other = experiment.run(*WRITES_EXP).receipt
    as_input = experiment.run("--input", name, *WRITES_EXP)
    assert DOUBT not in as_output.err + as_input.err
    assert as_output.receipt["git"]["changed_outputs"] == []
    experiment.write(name, "3")
    for receipt in (as_output.receipt, other):
        assert NOT_COUNTED not in traced(experiment, receipt)
    assert stale(experiment, as_input.receipt) == name
    changed = experiment.run("--input", name, *WRITES_EXP, f"{name}=4")
    assert "the working tree changed while the command ran (exp/state.json)" in changed.err


def test_no_note_about_a_write_up_or_an_ignored_file(experiment: Sandbox) -> None:
    """There is no doubt about those. They cannot affect a result."""
    for name in ("exp/report.md", "exp/progress.txt"):
        experiment.write(name, "one\n")
    experiment.commit("notes")
    before = experiment.run(*WRITES_EXP).receipt
    during = experiment.run(*WRITES_EXP, "exp/report.md=two", "exp/progress.txt=two").receipt
    assert len(during["git"]["changed_outputs"]) == 2
    for receipt in (before, during):
        text = f"Accuracy 0.5 {experiment.tag(receipt)}.\n"
        code, out = experiment.check(text, name="exp/report.md")
        assert code == 0 and f"changes to exp/progress.txt {NOT_COUNTED}" in out, out
        code, out = experiment.check(text, "--ignore", "*/progress.txt", name="exp/report.md")
        assert code == 0 and NOT_COUNTED not in out, out


def test_a_tracked_file_that_a_run_deletes_in_a_declared_directory(experiment: Sandbox) -> None:
    before = experiment.run(*WRITES_EXP).receipt
    deletes = run_script(experiment, "import os; os.unlink('exp/data.csv')").receipt
    (entry,) = deletes["git"]["changed_outputs"]
    assert entry["path"] == "exp/data.csv" and entry["was"] and entry["blob"] is None
    for receipt in (before, deletes):
        assert f"changes to exp/data.csv {NOT_COUNTED}" in traced(experiment, receipt)
    experiment.write("exp/data.csv", "a,b\n1,3\n")
    assert stale(experiment, before) == "exp/data.csv"
    # A run that starts without the file cannot have read another version of it.
    (experiment.path / "exp" / "data.csv").unlink()
    makes = experiment.run(*WRITES_EXP, "exp/data.csv=a\n").receipt
    assert makes["git"]["changed_outputs"] == [generated(experiment, "exp/data.csv")]
    assert NOT_COUNTED not in traced(experiment, makes)


def test_a_large_tracked_file_goes_by_its_time_stamp(experiment: Sandbox) -> None:
    """Its content would otherwise go into .git, or into the store of Git LFS, with every run."""
    for name in ("same", "saved"):
        experiment.write(f"exp/{name}.bin", "x" * (1 << 20) + "y")
    experiment.commit("large files")
    edit(experiment, "exp/same.bin")
    recorded = run_script(
        experiment, "t = open('exp/saved.bin').read(); open('exp/saved.bin', 'w').write(t)"
    )
    git = recorded.receipt["git"]
    assert git["kept"] == ["exp/data.csv", "exp/same.bin", "exp/train.py"]
    assert git["changes"] == [{"path": "exp/same.bin", "status": "M"}]
    assert git["changed_during_run"] == []
    assert f"{DOUBT}exp/saved.bin. They count as its output" in recorded.err
    assert git["changed_outputs"] == []
    traced(experiment, recorded.receipt)
    edit(experiment, "exp/same.bin")
    assert stale(experiment, recorded.receipt) == "exp/same.bin"


def test_a_notebook_that_is_executed_in_place(experiment: Sandbox) -> None:
    """With an edit that was not committed, the receipt said that the code was clean."""
    experiment.write("nb.ipynb", "lr = 0.1")
    base = experiment.commit("notebook")
    execute = ("--output", "nb.ipynb", *WRITES_MODEL)
    clean = experiment.run(*execute, "nb.ipynb=lr = 0.1, with its output").receipt
    assert clean["git"]["dirty"] is False
    traced(experiment, clean, f"@{base[:10]}")

    experiment.write("nb.ipynb", "lr = 0.2")
    patched = experiment.run(*execute, "nb.ipynb=lr = 0.2, with its output").receipt
    assert {"path": "nb.ipynb", "status": "M"} in patched["git"]["changes"]
    assert patched["git"]["generated"] == [generated(experiment, "nb.ipynb", "lr = 0.2")]
    traced(experiment, patched)
    assert stale(experiment, patched, f"@{base[:10]}") == "nb.ipynb"
    head = experiment.commit("with its output")
    traced(experiment, patched, f"@{head[:10]}")
    # An edit after the run is one, also to the file that the run wrote itself.
    edit(experiment, "nb.ipynb")
    assert stale(experiment, patched) == "nb.ipynb"


def test_two_notebooks_that_are_executed_in_place(experiment: Sandbox) -> None:
    """Each run rewrote code of the other, so one of the two was stale for ever."""
    for name in ("one", "two"):
        experiment.write(f"{name}.ipynb", f"{name} = 1")
    experiment.commit("notebooks")
    runs = iter(range(9))

    def execute(name: str) -> dict[str, Any]:
        wrote = f"{name}.ipynb={name} = 1, execution {next(runs)}"
        options = ("--output", f"{name}.ipynb", *WRITES_MODEL)
        return experiment.run(*options, wrote).receipt

    one, two = execute("one"), execute("two")
    traced(experiment, two)
    # The second run rewrote a notebook that somebody had written. To the first it is code.
    assert stale(experiment, one) == "two.ipynb"
    one = execute("one")
    for _ in range(2):
        traced(experiment, one)
        traced(experiment, two)
        two = execute("two")
    edit(experiment, "two.ipynb")
    assert stale(experiment, one) == stale(experiment, two) == "two.ipynb"


def test_an_edit_while_the_outputs_are_hashed(
    experiment: Sandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The command has ended, and the user goes on. The edit went into the receipt as the code."""
    experiment.write("lib/model.py", "bias = 0\n")
    experiment.write("lib/vocab.txt", "a b\n")  # not committed
    edited = ("exp/data.csv", "exp/train.py", "lib/model.py", "lib/vocab.txt", "write.py")
    look = record.look

    def hash_slowly(path: Path) -> Any:
        if path.name == "exp":
            edit(experiment, *edited)
        return look(path)

    monkeypatch.setattr(record, "look", hash_slowly)
    receipt = experiment.run("--output", "lib", *WRITES_EXP).receipt
    assert receipt["git"]["changed_during_run"] == []
    for name in edited:
        assert "# edited" not in experiment.git("show", f"{receipt['git']['tree']}:{name}")
    assert stale(experiment, receipt) == f"{', '.join(edited[:4])} and 1 more"


def test_an_edit_just_before_the_second_tree(
    experiment: Sandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What the run declared and did not write is put back, unless somebody just edited it."""
    experiment.write("exp/large.csv", "x" * (1 << 20) + "y")
    experiment.commit("a large file")
    experiment.write("lib/vocab.txt", "a b\n")
    changes = Repo.changes

    def late(self: Repo, excludes: Any) -> Any:
        edit(experiment, "exp/large.csv", "lib/vocab.txt")
        return changes(self, excludes)

    monkeypatch.setattr(Repo, "changes", late)
    recorded = experiment.run("--output", "lib", *WRITES_EXP)
    assert recorded.receipt["git"]["changed_during_run"] == ["exp/large.csv", "lib/vocab.txt"]
    assert "changed while the command ran (exp/large.csv, lib/vocab.txt)" in recorded.err


@pytest.mark.parametrize(
    "error", [GitError("git add failed: no luck"), OSError(28, "No space left on device")]
)
def test_a_tree_that_cannot_be_hashed_after_the_run(
    experiment: Sandbox, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    """check passed such a receipt, and nothing said that an edit meanwhile would not show."""
    experiment.write("exp/table.csv", "0\n")
    experiment.commit("a table that the run writes")
    snapshot = Scratch.snapshot
    calls: list[Any] = []
    # If git fails to store the tree, it is asked once more for the hash alone.
    last = 3 if isinstance(error, GitError) else 2

    def fail_after_the_run(self: Scratch, excludes: Any) -> Snapshot:
        calls.append(excludes)
        if 2 <= len(calls) <= last:
            raise error
        return snapshot(self, excludes)

    monkeypatch.setattr(Scratch, "snapshot", fail_after_the_run)
    recorded = experiment.run(*WRITES_EXP, "exp/table.csv=1")
    warning = f"warning: the working tree could not be hashed after the run: {error}\n"
    assert warning in recorded.err
    receipt = recorded.receipt
    assert receipt["git"]["tree_after"] is None and receipt["git"]["tree_stored"] is True
    assert receipt["git"]["changed_during_run"] == []
    assert receipt["git"]["kept"] == ["exp/data.csv", "exp/train.py"]
    note = (
        "the working tree could not be hashed after the run, so an edit made while it was in "
        "progress would not show\n"
    )
    assert f"note: run {receipt['id'][:12]}: {note}" in traced(experiment, receipt)
    assert experiment.cli("verify")[0] == 0
    edit(experiment, "exp/train.py")
    assert stale(experiment, receipt) == "exp/train.py"
    # check gave only the first of two reasons why it cannot tell.
    calls.clear()
    last = 2  # nothing is stored, so git is asked once
    receipt = experiment.run("--no-snapshot", *WRITES_EXP, "exp/table.csv=2").receipt
    code, out = experiment.check(f"Accuracy 0.5 {experiment.tag(receipt)}.\n")
    assert code == 0 and f"note: run {receipt['id'][:12]}: {note}" in out, out
    assert "which is not stored in this repository, so code changes since the run are unch" in out


@pytest.mark.parametrize("snapshot", [True, False])
@pytest.mark.parametrize("gone", ["files", "in our folder", "folders", "all"])
def test_temporary_files_that_are_deleted_during_the_run(
    experiment: Sandbox, temporary_folder: Path, gone: str, snapshot: bool
) -> None:
    """Many systems do that after some days, and a long run was left without a receipt."""
    edit(experiment, "exp/train.py")
    find = ["find", str(temporary_folder)]
    find += {
        "files": ["-type", "f"],
        "in our folder": ["-mindepth", "2"],
        "folders": ["-mindepth", "1"],
        "all": [],
    }[gone]
    clean = f"import subprocess; subprocess.run({[*find, '-delete']}, check=True)"
    write = "open('new.py', 'w').write('x = 1')"
    options = () if snapshot else ("--no-snapshot",)
    command = ("--output", "exp", "--metrics", "r.json", "--", PY, "-c")
    recorded = experiment.run(*options, *command, f"{clean}; {write}; {SAVE}")
    assert temporary_folder.exists() == (gone != "all")
    git = recorded.receipt["git"]
    assert git["tree_stored"] is snapshot and git["changes"] == [
        {"path": "exp/train.py", "status": "M"}
    ]
    (experiment.path / "new.py").unlink()
    if snapshot:
        assert git["changed_during_run"] == ["new.py"]
        return
    # The objects of the tree before the run are gone, so the two cannot be compared.
    assert "warning: the working tree could not be hashed after the run: git " in recorded.err
    assert git["tree_after"] is None
    assert experiment.check(f"Accuracy 0.5 {experiment.tag(recorded.receipt)}.\n")[0] == 0


@pytest.mark.parametrize("letter", ["e", "e\N{COMBINING ACUTE ACCENT}"], ids=["e", "accent"])
@pytest.mark.parametrize(
    "how", ["no folder", "a bad config", "no program", "a silent program", "another program"]
)
def test_a_command_that_breaks_git(
    sandbox: Sandbox, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str, letter: str
) -> None:
    """Such a run was left without a receipt if git was gone, or a file name had an accent."""
    git = tmp_path / "programs" / "git"
    git.parent.mkdir()
    git.write_text(f'#!/bin/sh\nexec "{shutil.which("git")}" "$@"\n', encoding="utf-8")
    git.chmod(0o755)
    sandbox.write(f"exp/{letter}.txt", "there\n")
    folder = sandbox.path / ".git"
    config = (folder / "config").read_text(encoding="utf-8")
    breaks = {
        "no folder": "os.rename('.git', 'away')",
        "a bad config": "open('.git/config', 'w').write('[broken')",
        "no program": f"os.unlink({str(git)!r})",
        "a silent program": f"open({str(git)!r}, 'w').write('#!/bin/sh\\ntrue')",
        "another program": f"open({str(git)!r}, 'w').write('#!/bin/sh\\necho hello')",
    }[how]
    code = f"import os, sys; open('exp/{letter}2.txt', 'w'); {SAVE}; {breaks}; sys.exit(3)"
    with monkeypatch.context() as patch:
        patch.setenv("PATH", str(git.parent))
        recorded = sandbox.run("--output", "exp", "--metrics", "r.json", "--", PY, "-c", code)
    assert recorded.code == 3
    assert "the working tree could not be hashed after the run: git " in recorded.err
    assert "HEAD moved" not in recorded.err  # it said so if there was no repository any more
    if how == "no folder":
        (sandbox.path / "away").rename(folder)
    (folder / "config").write_text(config, encoding="utf-8")
    written = files_written(recorded.receipt["outputs"][0]) or {}
    assert {unicodedata.normalize("NFC", name) for name in written} == {
        unicodedata.normalize("NFC", f"{letter}2.txt"),
        "w.bin",
    }
    code, out, _ = sandbox.cli("verify")
    assert code == 0, out


@pytest.mark.parametrize(("failures", "tried"), [(3, 3), (99, 20)])
def test_a_file_that_goes_away_while_git_looks_at_it(
    sandbox: Sandbox, monkeypatch: pytest.MonkeyPatch, failures: int, tried: int
) -> None:
    """A job in parallel renames its temporary files all the time, and then git add gives up."""
    whole = Repo.git
    tries: list[str] = []

    def git(self: Repo, *args: str, **options: Any) -> subprocess.CompletedProcess[bytes]:
        if args[0] == "add" and len(tries) < failures:
            tries.append(args[0])
            error = b"fatal: unable to stat 'step1.txt.tmp': No such file or directory\n"
            return subprocess.CompletedProcess(args, 128, b"", error)
        return whole(self, *args, **options)

    monkeypatch.setattr(Repo, "git", git)
    receipt = sandbox.train()
    # Ten times to store the tree, and then ten times for the hash alone.
    assert (receipt["git"] is None) is (failures == 99) and len(tries) == tried
    if failures == 99:
        assert "unable to stat 'step1.txt.tmp'" in receipt["warnings"][0]


def test_a_file_that_is_gone_again_is_not_unreadable(
    sandbox: Sandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other way in which git says that a file went away."""
    whole = Repo.git

    def git(self: Repo, *args: str, **options: Any) -> subprocess.CompletedProcess[bytes]:
        proc = whole(self, *args, **options)
        if args[0] == "add":
            proc.returncode = 1
            proc.stderr = b'error: open("a.tmp"): No such file or directory\n'
            proc.stderr += b"error: unable to index file 'a.tmp'\n"
        return proc

    monkeypatch.setattr(Repo, "git", git)
    assert sandbox.train()["warnings"] == []


@pytest.mark.parametrize(
    ("first", "told"),
    [
        (
            "error: 'scratch/' does not have a commit checked out\n",
            "'scratch/' does not have a commit checked out",
        ),
        (
            "error: cannot add a submodule of a different hash algorithm\n",
            "scratch/: cannot add a submodule of a different hash algorithm",
        ),
        ("warning: something else\n", "unable to index file 'scratch/'"),
    ],
)
def test_a_repository_that_git_refuses_in_the_words_of_version_2_53(
    sandbox: Sandbox, monkeypatch: pytest.MonkeyPatch, first: str, told: str
) -> None:
    """It names the repository in a second line, as if it were a file. There was no code tree."""
    whole = Repo.git

    def git(self: Repo, *args: str, **options: Any) -> subprocess.CompletedProcess[bytes]:
        proc = whole(self, *args, **options)
        if args[0] == "add" and proc.returncode == 1:
            proc.stderr = f"{first}error: unable to index file 'scratch/'\n".encode()
        return proc

    sandbox.write("scratch/a.py", "x = 1\n")
    sandbox.git("init", "-q", cwd=sandbox.path / "scratch")
    monkeypatch.setattr(Repo, "git", git)
    receipt = sandbox.train()
    assert receipt["git"] is not None, receipt["warnings"]
    assert names(sandbox, receipt["git"]["tree"]) == ["emit.py", "train.py"]
    (warning,) = receipt["warnings"]
    assert warning.endswith(f"does not cover them: scratch/. git says: {told}"), warning


def test_a_tracked_folder_that_is_a_link_now(experiment: Sandbox) -> None:
    """git add refuses a file behind a link, so the receipt had no code tree at all."""
    experiment.write("exp/sub/helper.py", "x = 1\n")
    experiment.commit("a folder")
    elsewhere = experiment.path.parent / "another-disk"
    shutil.move(experiment.path / "exp" / "sub", elsewhere)
    (experiment.path / "exp" / "sub").symlink_to(elsewhere)

    recorded = experiment.run(*WRITES_EXP)
    git = recorded.receipt["git"]
    assert git is not None, recorded.err
    assert {"path": "exp/sub/helper.py", "status": "D"} in git["changes"]
    assert "exp/sub/helper.py" not in names(experiment, git["tree"])
    traced(experiment, recorded.receipt)
    edit(experiment, "train.py")
    assert stale(experiment, recorded.receipt) == "train.py"


def test_a_config_whose_name_differs_by_case(experiment: Sandbox) -> None:
    """git keeps the name that it has, and the disk says another. The config left the tree."""
    experiment.write("exp/Config.yaml", "lr: 0.1\n")
    experiment.commit("config")
    (experiment.path / "exp" / "Config.yaml").rename(experiment.path / "exp" / "config.yaml")
    if not (experiment.path / "exp" / "CONFIG.YAML").exists():
        pytest.skip("to this disk these are two files")
    receipt = experiment.run(*WRITES_EXP).receipt
    assert receipt["git"]["kept"] == ["exp/Config.yaml", "exp/data.csv", "exp/train.py"]
    traced(experiment, receipt)
    edit(experiment, "exp/config.yaml")
    assert stale(experiment, receipt) == "exp/Config.yaml"


# Git LFS does this. A clean filter gets the content of a file and prints a pointer to it.
KEEPS_A_COPY = """\
import hashlib, pathlib, subprocess, sys
data = sys.stdin.buffer.read()
asked = subprocess.run(["git", "config", "lfs.storage"], capture_output=True, text=True)
folder = pathlib.Path(asked.stdout.strip() or ".git/lfs")
folder.mkdir(parents=True, exist_ok=True)
name = hashlib.sha256(data).hexdigest()
(folder / name).write_bytes(data)
print("pointer to", name)
"""


def test_large_files_that_git_lfs_manages(sandbox: Sandbox, tmp_path: Path) -> None:
    """check, verify and run --no-snapshot each added a copy of a changed one to .git/lfs."""
    script = tmp_path / "filter.py"
    script.write_text(KEEPS_A_COPY)
    sandbox.git("config", "filter.large.clean", f"'{PY}' '{script}'")
    sandbox.write(".gitattributes", "*.bin filter=large\n")
    sandbox.write("model.bin", "first weights\n")
    sandbox.commit("a model")
    copies = sandbox.path / ".git" / "lfs"
    assert len(list(copies.iterdir())) == 1

    sandbox.write("model.bin", "other weights\n")
    sandbox.write("new.bin", "more weights\n")
    receipt = sandbox.run("--no-snapshot", *TRAIN_COMMAND).receipt
    assert sandbox.cli("verify")[0] == 0
    assert sandbox.check(f"Accuracy 0.8125 {sandbox.tag(receipt)}.\n")[0] == 0
    assert len(list(copies.iterdir())) == 1
    # A snapshot has the pointers, so git needs the content that they point to.
    (sandbox.path / "report.md").unlink()
    stored = sandbox.run(*TRAIN_COMMAND).receipt
    assert len(list(copies.iterdir())) == 3
    assert stored["git"]["tree"] == receipt["git"]["tree"]
    pointer = sandbox.git("show", f"{stored['git']['tree']}:model.bin")
    assert (copies / pointer.split()[-1]).read_text() == "other weights\n"


@pytest.mark.parametrize("kind", ["clone", "submodule"])
def test_a_repository_in_a_declared_directory(experiment: Sandbox, kind: str) -> None:
    """A clone was not in the tree. A submodule had the commit from after the run."""
    path = str(library(experiment))
    if kind == "clone":
        experiment.git("clone", "-q", path, str(experiment.path / "exp" / "lib"))
    else:
        allow = ("-c", "protocol.file.allow=always")
        experiment.git(*allow, "submodule", "--quiet", "add", path, "exp/lib")
        experiment.commit("add submodule")
    first = experiment.run(*WRITES_EXP)
    assert "exp/lib" in first.receipt["git"]["kept"]
    assert "exp/lib" in names(experiment, first.receipt["git"]["tree"])
    assert ("none of its files: exp/lib" in first.err) is (kind == "clone")
    assert "note:" not in traced(experiment, first.receipt)

    # Edits that are not committed there. What the run writes into it is output.
    experiment.write("exp/lib/lib.py", "FACTOR = 3\n")
    edited = experiment.run(*WRITES_EXP, "exp/lib/out.bin=1")
    assert edited.receipt["git"]["nested_edits"] == ["exp/lib/lib.py"]
    assert "does not show these uncommitted changes in one: exp/lib/lib.py\n" in edited.err
    assert "used: exp/lib/lib.py\n" in traced(experiment, first.receipt)

    # A commit there while the run is in progress.
    commit = "import subprocess; subprocess.run(['git', 'commit', '-qam', 'x'], cwd='exp/lib')"
    during = run_script(experiment, commit).receipt
    assert during["git"]["changed_during_run"] == ["exp/lib"]
    code, out = experiment.check(f"0.5 {experiment.tag(during)}")
    assert code == 1 and "CHANGED DURING RUN" in out and "(exp/lib)" in out, out
    assert stale(experiment, first.receipt) == "exp/lib"


def test_a_clone_that_runs_make(experiment: Sandbox) -> None:
    """Such a clone is an output, until somebody commits in it."""
    source = library(experiment)
    make = (
        "import shutil, subprocess; shutil.rmtree('exp/lib', ignore_errors=True); "
        f"subprocess.run(['git', 'clone', '-q', {str(source)!r}, 'exp/lib'], check=True)"
    )

    def commit_in(folder: Path, text: str) -> str:
        (folder / "lib.py").write_text(text)
        experiment.git("commit", "-q", "-a", "-m", text, cwd=folder)
        return experiment.git("rev-parse", "HEAD", cwd=folder)

    first = run_script(experiment, make).receipt
    old = experiment.git("rev-parse", "HEAD", cwd=source)
    assert first["git"]["generated"] == [{"path": "exp/lib", "was": None, "blob": old}]
    assert "exp/lib" not in first["git"]["kept"]
    beside = experiment.run(*WRITES_MODEL).receipt
    new = commit_in(source, "FACTOR = 5\n")
    second = run_script(experiment, make).receipt
    assert second["git"]["generated"] == [{"path": "exp/lib", "was": old, "blob": new}]
    assert second["git"]["changed_during_run"] == []
    for receipt in (first, beside, second):
        traced(experiment, receipt)
    commit_in(experiment.path / "exp" / "lib", "FACTOR = 6\n")
    assert stale(experiment, beside) == "exp/lib"


def test_a_declared_script_that_git_ignores(experiment: Sandbox) -> None:
    """A snapshot never has what .gitignore covers, also if it is declared by its own name."""
    experiment.write(".gitignore", "private.py\n")
    experiment.commit("ignore")
    experiment.write("private.py", "password = 1")
    receipt = experiment.run("--output", "private.py", *WRITES_MODEL, "private.py=2").receipt
    assert receipt["git"]["kept"] == [] and receipt["git"]["generated"] == []
    for tree in ("tree", "tree_after"):
        assert "private.py" not in names(experiment, receipt["git"][tree])
    traced(experiment, receipt)


def test_a_script_in_a_submodule_that_is_declared_by_its_name(experiment: Sandbox) -> None:
    """git adds no file in there, so it cannot be in the tree."""
    allow = ("-c", "protocol.file.allow=always")
    experiment.git(*allow, "submodule", "--quiet", "add", str(library(experiment)), "lib")
    experiment.commit("add submodule")
    receipt = experiment.run("--output", "lib/lib.py", *WRITES_MODEL, "lib/lib.py=1").receipt
    assert receipt["git"]["kept"] == [] and receipt["git"]["generated"] == []
    traced(experiment, receipt)


@pytest.mark.parametrize("flag", ["--assume-unchanged", "--skip-worktree"])
def test_an_edit_that_git_is_told_to_skip_and_that_looks_like_none(
    experiment: Sandbox, flag: str
) -> None:
    """The size and the time stamps were those of the commit, as they are if both were made in
    one second, and the tree had the file as it was before the edit."""
    script = experiment.path / "exp" / "train.py"
    earlier = (os.stat(script).st_mtime_ns - 10**10,) * 2
    os.utime(script, ns=earlier)
    experiment.git("config", "core.trustctime", "false")
    experiment.git("update-index", "--refresh")
    experiment.git("update-index", flag, "exp/train.py")
    script.write_text("lr = 0.2\n")
    os.utime(script, ns=earlier)
    receipt = experiment.run(*WRITES_MODEL).receipt
    assert experiment.git("show", f"{receipt['git']['tree']}:exp/train.py") == "lr = 0.2"
    assert receipt["git"]["dirty"] is True
    assert receipt["git"]["changes"] == [{"path": "exp/train.py", "status": "M"}]
    traced(experiment, receipt)


@pytest.mark.parametrize("flag", ["--assume-unchanged", "--skip-worktree"])
def test_a_deleted_file_that_git_is_told_to_take_as_unchanged(
    experiment: Sandbox, flag: str
) -> None:
    """The tree was without the file, or still with it, and the receipt called it clean."""
    experiment.git("update-index", flag, "exp/train.py")
    (experiment.path / "exp" / "train.py").unlink()
    recorded = experiment.run(*WRITES_MODEL)
    assert recorded.receipt["git"]["dirty"] is True
    assert recorded.receipt["git"]["changes"] == [{"path": "exp/train.py", "status": "D"}]
    assert "differ from HEAD. The tree hash has them as they are on disk: exp/train.py" in (
        recorded.err
    )
    traced(experiment, recorded.receipt)


def test_hooks_that_are_about_the_index_of_the_user(experiment: Sandbox) -> None:
    """They ran for the private index of proofofrun, up to five times in one command."""
    seen = experiment.path.parent / "hooks.txt"
    for name in ("post-index-change", "reference-transaction"):
        hook = experiment.write(f".git/hooks/{name}", f'#!/bin/sh\necho {name} >> "{seen}"\n')
        hook.chmod(0o755)
    experiment.write("exp/train.py", "lr = 0.3\n")
    receipt = experiment.run(*WRITES_MODEL).receipt
    # The ref of the snapshot is really made in this repository.
    assert set(seen.read_text().split()) == {"reference-transaction"}
    seen.unlink()
    traced(experiment, receipt)
    assert experiment.cli("verify")[0] == 0 and not seen.exists()


@pytest.mark.parametrize(
    ("place", "setting"),
    [
        (("-f", ".gitmodules"), "submodule.lib/v1.0.ignore"),
        ((), "submodule.lib/v1.0.ignore"),
        ((), "diff.ignoreSubmodules"),
    ],
    ids=["project", "user", "diff"],
)
@pytest.mark.parametrize("ignore", ["dirty", "all"])
def test_a_submodule_that_git_is_told_to_ignore(
    experiment: Sandbox, place: tuple[str, ...], setting: str, ignore: str
) -> None:
    """The receipt said that nothing had changed, and check named no change either."""
    allow = ("-c", "protocol.file.allow=always")
    experiment.git(*allow, "submodule", "--quiet", "add", str(library(experiment)), "lib/v1.0")
    experiment.git("config", *place, setting, ignore)
    commit = experiment.commit("add submodule")[:12]
    inside = experiment.path / "lib" / "v1.0"
    first = experiment.run(*WRITES_MODEL).receipt
    assert first["git"]["dirty"] is False and first["warnings"] == []

    experiment.write("lib/v1.0/lib.py", "FACTOR = 3\n")
    edited = experiment.run(*WRITES_MODEL).receipt
    assert edited["git"]["dirty"] is True
    assert edited["git"]["nested_edits"] == ["lib/v1.0/lib.py"]

    experiment.git("commit", "-q", "-a", "-m", "three", cwd=inside)
    assert stale(experiment, first) == "lib/v1.0"
    moved = experiment.run(*WRITES_MODEL).receipt
    assert {"path": "lib/v1.0", "status": "M"} in moved["git"]["changes"]
    head = experiment.git("rev-parse", "HEAD", cwd=inside)
    assert experiment.git("rev-parse", f"{moved['git']['tree']}:lib/v1.0") == head
    traced(experiment, moved)
    assert stale(experiment, moved, f"@{commit}") == "lib/v1.0"


def test_a_submodule_to_ignore_that_is_not_checked_out(experiment: Sandbox) -> None:
    """Its folder is empty, and git run there would answer for the project around it."""
    allow = ("-c", "protocol.file.allow=always")
    experiment.git(*allow, "submodule", "--quiet", "add", str(library(experiment)), "lib")
    experiment.git("config", "-f", ".gitmodules", "submodule.lib.ignore", "all")
    experiment.commit("add submodule")
    first = experiment.run(*WRITES_MODEL).receipt
    experiment.git("submodule", "--quiet", "deinit", "-f", "lib")
    assert list((experiment.path / "lib").iterdir()) == []
    second = experiment.run(*WRITES_MODEL).receipt
    assert second["git"]["tree"] == first["git"]["tree"] and second["git"]["dirty"] is False
    traced(experiment, first)


CANNOT_WRITE = (
    "git add failed while hashing the working tree: insufficient permission for adding an "
    "object to repository database .git/objects. So the tree hash is recorded, but the content "
    "of that tree is not stored"
)


def set_mode(folder: Path, mode: int) -> None:
    """Set the mode of a folder and of every folder in it. With 0o555, only root can add files."""
    for path, _, _ in os.walk(folder):
        os.chmod(path, mode)


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write to any folder")
def test_a_repository_that_git_cannot_write_to(experiment: Sandbox) -> None:
    """That is so after sudo git pull. The tree had each edited file as the commit has it."""
    commit = experiment.git("rev-parse", "HEAD")[:12]
    edit(experiment, "exp/train.py")
    experiment.write("new.py", "x = 1\n")
    experiment.git("init", "-q", str(experiment.path / "empty"))
    objects = experiment.path / ".git" / "objects"
    set_mode(objects, 0o555)
    try:
        receipt = experiment.run(*WRITES_MODEL).receipt
        assert experiment.check(f"0.5 {experiment.tag(receipt)}")[0] == 0
        code, out = experiment.check(f"0.5 {experiment.tag(receipt, f'@{commit}')}")
    finally:
        set_mode(objects, 0o755)
    assert code == 1 and "  WRONG CODE  " in out and f"which is not {commit}; " in out, out
    assert receipt["warnings"][0] == CANNOT_WRITE, receipt["warnings"]
    assert receipt["git"]["tree_stored"] is False
    (experiment.path / "report.md").unlink()
    assert receipt["git"]["tree"] == experiment.run(*WRITES_MODEL).receipt["git"]["tree"]
    experiment.git("checkout", "-q", "--", "exp/train.py")
    code, out = experiment.check(f"0.5 {experiment.tag(receipt)}")
    assert code == 1 and "  STALE  " in out, out


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write to any folder")
def test_a_repository_that_git_cannot_write_to_after_the_run(experiment: Sandbox) -> None:
    lock = "import os; [os.chmod(path, 0o555) for path, _, _ in os.walk('.git/objects')]"
    write = "open('new.py', 'w').write('x = 1')"
    try:
        receipt = run_script(experiment, f"{lock}; {write}").receipt
    finally:
        set_mode(experiment.path / ".git" / "objects", 0o755)
    assert receipt["warnings"][0] == CANNOT_WRITE, receipt["warnings"]
    assert receipt["git"]["changed_during_run"] == ["new.py"]
    assert receipt["git"]["tree_after"] != receipt["git"]["tree"]


def test_temporary_files_in_the_working_tree(
    experiment: Sandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Our own index was in the tree then, so the code of every run changed during it."""
    experiment.write("tmp/notes.txt", "x\n")
    experiment.commit("a folder for temporary files")
    monkeypatch.setattr(tempfile, "tempdir", str(experiment.path / "tmp"))
    receipt = experiment.run(*WRITES_EXP).receipt
    assert receipt["warnings"] == [] and receipt["git"]["dirty"] is False
    assert names(experiment, receipt["git"]["tree"]).count("tmp/notes.txt") == 1
    traced(experiment, receipt)
    assert os.listdir(experiment.path / "tmp") == ["notes.txt"]
    assert not list((experiment.path / ".git").glob("proofofrun-*"))


def test_temporary_files_in_the_working_tree_by_another_name(
    experiment: Sandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Mac takes the name in other letters too, and then the index was in the tree again."""
    (experiment.path / "tmp").mkdir()
    other = experiment.path.parent / "PROJECT" / "tmp"
    if not other.exists():
        pytest.skip("this disk tells the two apart")
    monkeypatch.setattr(tempfile, "tempdir", str(other))
    receipt = experiment.run(*WRITES_MODEL).receipt
    assert receipt["warnings"] == [] and receipt["git"]["dirty"] is False
    assert receipt["git"]["changed_during_run"] == []
    traced(experiment, receipt)


def test_a_tracked_file_that_gitignore_covers_and_the_run_restores(experiment: Sandbox) -> None:
    """The index of the first snapshot had lost it. So check called the receipt stale, although
    the receipt said that nothing had changed during the run."""
    experiment.write("made.txt", "1\n")
    experiment.commit("a file that is made")
    experiment.write(".gitignore", "made.txt\n")
    experiment.commit("ignore it")
    (experiment.path / "made.txt").unlink()
    receipt = run_script(experiment, "open('made.txt', 'w').write('2')").receipt
    assert receipt["git"]["changes"] == [{"path": "made.txt", "status": "D"}]
    assert receipt["git"]["changed_during_run"] == ["made.txt"]
    assert "made.txt" in names(experiment, receipt["git"]["tree_after"])
    (experiment.path / "made.txt").unlink()
    # With the file declared, the code is what it was.
    receipt = experiment.run("--output", "made.txt", *WRITES_MODEL, "made.txt=2").receipt
    assert receipt["git"]["changed_during_run"] == []
    traced(experiment, receipt)


def test_a_sparse_checkout_with_new_files_outside_of_it(experiment: Sandbox) -> None:
    """git add and git rm want to be told that such a file is meant, so nothing was compared."""
    experiment.write("src/model.py", "acc = 0.5\n")
    experiment.write("data/large.csv", "1\n")
    experiment.commit("more")
    experiment.git("sparse-checkout", "set", "src")
    assert not (experiment.path / "data").exists()
    experiment.write("exp/notes.txt", "x\n")
    recorded = experiment.run(*WRITES_EXP, "exp/plot.py=1")
    git = recorded.receipt["git"]
    assert git is not None, recorded.err
    listed = names(experiment, git["tree"])
    assert {"src/model.py", "data/large.csv"} <= set(listed)
    assert not {"exp/w.bin", "exp/notes.txt", "exp/plot.py"} & set(listed)
    assert "note:" not in traced(experiment, recorded.receipt)
    edit(experiment, "src/model.py")
    assert stale(experiment, recorded.receipt) == "src/model.py"


@pytest.mark.parametrize("old", [False, True], ids=["this git", "git before 2.34"])
def test_an_edit_outside_of_a_sparse_checkout(
    experiment: Sandbox, monkeypatch: pytest.MonkeyPatch, old: bool
) -> None:
    """git add passes over it without a word. The tree had the file as it is in the commit."""
    whole = Repo.git
    refused: list[str] = []

    def git(self: Repo, *args: str, **options: Any) -> subprocess.CompletedProcess[bytes]:
        if old and args[0] == "add" and "--sparse" in args:
            refused.append(args[0])
            error = b"error: unknown option `sparse'\nusage: git add [<options>]\n"
            return subprocess.CompletedProcess(args, 129, b"", error)
        if old and args[0] == "add":  # an old version updates such a file without the option
            args = ("add", "--sparse", *args[1:])
        return whole(self, *args, **options)

    experiment.write("src/model.py", "acc = 0.5\n")
    experiment.write("data/large.csv", "1\n")
    experiment.commit("more")
    experiment.git("sparse-checkout", "set", "src")
    without = experiment.run(*WRITES_MODEL).receipt
    monkeypatch.setattr(Repo, "git", git)
    experiment.write("exp/train.py", "lr = 0.5\n")
    receipt = experiment.run(*WRITES_MODEL).receipt
    assert experiment.git("show", f"{receipt['git']['tree']}:exp/train.py") == "lr = 0.5"
    assert "data/large.csv" in names(experiment, receipt["git"]["tree"])
    assert not (experiment.path / "data").exists()
    traced(experiment, receipt)
    assert stale(experiment, without) == "exp/train.py"
    experiment.write("exp/train.py", "lr = 0.9\n")
    assert stale(experiment, receipt) == "exp/train.py"
    assert bool(refused) is old


def test_a_command_that_makes_it_a_sparse_checkout(experiment: Sandbox) -> None:
    experiment.write("src/model.py", "acc = 0.5\n")
    experiment.write("data/large.csv", "1\n")
    experiment.commit("more")
    makes_it = "subprocess.run(['git', 'sparse-checkout', 'set', 'src'], check=True)"
    code = f"import os, subprocess; {makes_it}; os.mkdir('data'); open('data/new.py', 'w')"
    recorded = experiment.run("--", PY, "-c", code)
    assert recorded.code == 0 and "could not be hashed after the run" not in recorded.err
    assert "data/new.py" in recorded.receipt["git"]["changed_during_run"]


def test_the_project_itself_as_an_input(experiment: Sandbox) -> None:
    """Its hash covers the new receipt as well, so it could never be verified."""
    recorded = experiment.run("--input", ".", "--input", "exp/data.csv", *WRITES_MODEL)
    assert (
        "warning: the project root was declared as an input, and it is left out of the inputs. "
        "The code tree has the project already. Declare the files that another run wrote\n"
    ) in recorded.err
    assert [entry["path"] for entry in recorded.receipt["inputs"]] == ["exp/data.csv"]
    assert experiment.cli("verify")[0] == 0


def test_an_input_that_the_code_tree_does_not_have(experiment: Sandbox, plain: Sandbox) -> None:
    """run said that the code tree has the project, although there was no code tree."""
    said = "is left out of the inputs. Declare the files that another run wrote\n"
    assert said in plain.run("--input", ".", *TRAIN_COMMAND).err
    assert said in experiment.run("--input", ".proofofrun", *WRITES_MODEL).err


@pytest.mark.parametrize(
    ("folder", "named"), [(".", "the project root"), (".proofofrun", "the folder .proofofrun")]
)
def test_the_project_itself_as_an_output(experiment: Sandbox, folder: str, named: str) -> None:
    """verify failed right after the run, because the receipt itself changed the folder."""
    options = ("--input", folder, "--output", folder, "--metrics", folder)
    recorded = experiment.run(*options, *WRITES_MODEL)
    for kind in ("an input", "an output", "a results file"):
        kinds = kind.partition(" ")[2] + "s"
        text = f"warning: {named} was declared as {kind}, and it is left out of the {kinds}. "
        assert text in recorded.err
    receipt = recorded.receipt
    assert receipt["inputs"] == receipt["outputs"] == []
    assert [entry["path"] for entry in receipt["metrics"]] == ["r.json"]
    code, out, _ = experiment.cli("verify")
    assert code == 0, out


def test_a_declared_folder_that_the_project_is_in(experiment: Sandbox) -> None:
    """The hash of a folder has no receipts in it, and neither has the list of what was written."""
    receipt = experiment.run("--output", "..", *WRITES_MODEL, "exp/model.bin=w").receipt
    (output,) = receipt["outputs"]
    assert output["path"] == experiment.path.parent.as_posix() and output["written_by_run"]
    assert sorted(files_written(output) or ()) == ["project/exp/model.bin", "project/r.json"]
    experiment.run("--", PY, "-c", "pass")
    code, out, _ = experiment.cli("verify", receipt["id"])
    assert code == 0, out


def test_check_in_a_commit_hook(experiment: Sandbox) -> None:
    """git tells a hook which index to use, and the clone was compared with that one."""
    library = experiment.path / "lib"
    library.mkdir()
    experiment.git("init", "-q", "-b", "main", cwd=library)
    (library / "lib.py").write_text("FACTOR = 2\n")
    experiment.git("add", "-A", cwd=library)
    experiment.git("commit", "-q", "-m", "library", cwd=library)
    receipt = experiment.run(*WRITES_MODEL).receipt
    experiment.write("report.md", "Accuracy\n")
    experiment.git("add", "report.md")
    experiment.write("report.md", f"Accuracy 0.5 {experiment.tag(receipt)}\n")
    hook = experiment.write(
        ".git/hooks/pre-commit", f'#!/bin/sh\nexec "{PY}" -m proofofrun check --strict report.md\n'
    )
    hook.chmod(0o755)
    done = subprocess.run(
        ["git", "commit", "-a", "-m", "report"],
        cwd=experiment.path,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=True,
    )
    assert "1 number checked against 1 receipt: 1 traced, 0 with a problem." in done.stdout
    assert "uncommitted changes" not in done.stdout


def test_line_endings_that_git_add_would_refuse(experiment: Sandbox) -> None:
    """With these two settings a file with mixed line endings left the run without a tree."""
    experiment.git("config", "core.autocrlf", "true")
    experiment.git("config", "core.safecrlf", "true")
    (experiment.path / "mixed.txt").write_bytes(b"a\r\nb\n")
    recorded = experiment.run(*WRITES_MODEL)
    assert "warning" not in recorded.err
    assert "mixed.txt" in names(experiment, recorded.receipt["git"]["tree"])
    assert "note:" not in traced(experiment, recorded.receipt)
    (experiment.path / "mixed.txt").write_bytes(b"a\r\nc\n")
    assert stale(experiment, recorded.receipt) == "mixed.txt"


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read every file")
def test_a_file_that_cannot_be_read_later(experiment: Sandbox) -> None:
    """git then keeps the version it knows, and the edit passed without a word."""
    receipt = experiment.run(*WRITES_MODEL).receipt
    edit(experiment, "train.py")
    (experiment.path / "train.py").chmod(0)
    report = f"Accuracy 0.5 {experiment.tag(receipt)}.\n"
    try:
        checked = [experiment.check(report, *options) for options in ((), ("--strict",))]
        verified = experiment.cli("verify")[1]
    finally:
        (experiment.path / "train.py").chmod(0o644)
    said = "git could not hash some files, so check does not see an edit to one: train.py. git says"
    for (code, out), expected in zip(checked, ("note: ", "NOT CHECKED  "), strict=True):
        assert code == (expected != "note: ") and expected + said in out, out
    assert "git could not hash some files, so an edit to one does not show: train.py." in verified


def test_a_repository_with_sha256_object_names(plain: Sandbox) -> None:
    """git can name its objects with SHA-256 as well, which are 64 characters long."""
    plain.git("init", "-q", "-b", "main", "--object-format=sha256")
    commit = plain.commit("initial")
    edit(plain, "emit.py")
    receipt = plain.train()
    git = receipt["git"]
    assert git["commit"] == commit and len(commit) == len(git["tree"]) == 64
    code, out = plain.check(f"Accuracy 0.81 {plain.tag(receipt)}.\n", "--strict")
    assert code == 0, out
    assert plain.cli("verify")[0] == 0
    edit(plain, "emit.py")
    code, out = plain.check(f"Accuracy 0.81 {plain.tag(receipt)}.\n")
    assert code == 1 and f"the code changed after run {receipt['id'][:12]}: emit.py" in out, out
