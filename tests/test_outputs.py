"""Which files are code, and which are outputs, when runs write into the project."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import unicodedata
from pathlib import Path

import pytest

from conftest import (
    PY,
    TRAIN,
    TRAIN_COMMAND,
    WRITE,
    WRITES_MODEL,
    Sandbox,
    generated,
    library,
    names,
)
from proofofrun import codestate
from proofofrun.gitstate import Excludes, GitError, Repo, Scratch, is_ignored
from proofofrun.outputs import files_written


def stored_contents(sandbox: Sandbox) -> bytes:
    """Everything that git has in its object store."""
    command = ["git", "cat-file", "--batch-all-objects", "--batch"]
    return subprocess.run(command, cwd=sandbox.path, capture_output=True, check=True).stdout


def test_code_in_a_directory_that_a_run_wrote_to_is_still_code(experiment: Sandbox) -> None:
    """--output exp took exp/train.py out of the tree, so edits to it passed every check."""
    experiment.write("exp/new.py", "x = 1\n")  # neither of these two is committed
    experiment.write("exp/notes.txt", "draft\n")
    written = ("exp/model.bin=weights", "exp/plot.py=print(1)")
    recorded = experiment.run("--output", "exp", *WRITES_MODEL, *written)
    git = recorded.receipt["git"]
    assert git["kept"] == ["exp/data.csv", "exp/new.py", "exp/train.py"]
    assert git["generated"] == [generated(experiment, "exp/plot.py")]
    assert names(experiment, git["tree"]) == [
        "emit.py",
        "exp/data.csv",
        "exp/new.py",
        "exp/train.py",
        "train.py",
        "write.py",
    ]
    assert git["changes"] == [{"path": "exp/new.py", "status": "??"}]
    assert git["changed_during_run"] == []
    assert (
        "note: output exp has files that this run did not change, and they stay part of the "
        "code: exp/data.csv, exp/new.py, exp/train.py"
    ) in recorded.err
    report = f"Accuracy 0.5 {experiment.tag(recorded.receipt)}.\n"
    code, out = experiment.check(report, "--strict")
    assert code == 0 and "note:" not in out, out
    assert experiment.cli("verify")[0] == 0

    for name in git["kept"]:
        text = (experiment.path / name).read_text()
        experiment.write(name, text + "# edited\n")
        code, out = experiment.check(report)
        assert code == 1 and "STALE" in out and f": {name}\n" in out, out
        experiment.write(name, text)
    # What the run wrote is its output. An untracked file there counts only if its name
    # says that it is code.
    for name in ("exp/model.bin", "exp/plot.py", "exp/notes.txt"):
        experiment.write(name, "other")
    code, out = experiment.check(report, "--strict")
    assert code == 0, out
    # One that is added later was not there for this run. It is code for the next one.
    experiment.write("exp/added.py", "y = 2\n")
    code, out = experiment.check(report, "--strict")
    assert code == 0, out
    later = experiment.run("--output", "exp", *WRITES_MODEL, "exp/model.bin=more").receipt
    assert "exp/added.py" in later["git"]["kept"]
    report = f"Accuracy 0.5 {experiment.tag(later)}.\n"
    assert experiment.check(report, "--strict")[0] == 0
    experiment.write("exp/added.py", "y = 3\n")
    code, out = experiment.check(report)
    assert code == 1 and f"changed after run {later['id'][:12]}: exp/added.py" in out, out


def test_a_directory_in_which_a_run_wrote_only_bytecode(experiment: Sandbox) -> None:
    """The cache that an import writes was taken for an output, and the code beside it went."""
    load = "import sys; sys.path.insert(0, 'exp'); import train"
    recorded = experiment.run("--output", "exp", "--", PY, "-c", load)
    assert list((experiment.path / "exp" / "__pycache__").iterdir())
    assert recorded.receipt["outputs"][0]["written_by_run"] is False
    assert "warning: output exp was not written by this run, so it counts as code" in recorded.err
    assert "exp/train.py" in names(experiment, recorded.receipt["git"]["tree"])
    assert recorded.receipt["git"]["excluded"] == [".proofofrun"]


def test_the_current_directory_as_the_output(experiment: Sandbox) -> None:
    """`cd exp; proofofrun run --output . -- python train.py`"""
    write = "open('model.bin', 'w').write('weights'); open('r.json', 'w').write('{\"acc\": 0.5}')"
    command = ("--output", ".", "--metrics", "r.json", "--", PY, "-c", write)
    receipt = experiment.run(*command, cwd=experiment.path / "exp").receipt
    assert receipt["outputs"][0]["path"] == "exp"
    assert receipt["git"]["kept"] == ["exp/data.csv", "exp/train.py"]
    report = f"Accuracy 0.5 {experiment.tag(receipt)}.\n"
    assert experiment.check(report, "--strict")[0] == 0
    experiment.write("exp/train.py", "lr = 0.5\n")
    code, out = experiment.check(report)
    assert code == 1 and "STALE" in out and ": exp/train.py\n" in out, out


def test_files_deleted_from_a_declared_directory(experiment: Sandbox) -> None:
    """Code that was gone before the run is a change. A data file that the run deletes is not."""
    experiment.write("exp/old.py", "a = 1\n")
    experiment.write("exp/cache.bin", "c\n")
    experiment.commit("more")
    (experiment.path / "exp" / "old.py").unlink()
    write = "import os; os.unlink('exp/cache.bin'); open('r.json', 'w').write('{\"acc\": 0.5}')"
    command = ("--output", "exp", "--metrics", "r.json", "--", PY, "-c", write)
    git = (recorded := experiment.run(*command)).receipt["git"]
    assert git["changes"] == [{"path": "exp/old.py", "status": "D"}]
    assert git["generated"] == [] and git["changed_during_run"] == []
    assert git["kept"] == ["exp/data.csv", "exp/old.py", "exp/train.py"]
    assert "exp/old.py" not in names(experiment, git["tree"])
    report = f"Accuracy 0.5 {experiment.tag(recorded.receipt)}.\n"
    code, out = experiment.check(report, "--strict")
    assert code == 0, out
    experiment.git("checkout", "--", "exp/old.py")
    code, out = experiment.check(report)
    assert code == 1 and "STALE" in out and ": exp/old.py\n" in out, out


DURING = "the working tree changed while the command ran"
BY_NAME = "Code that was in a declared directory before the run has to be declared by its own name"


@pytest.mark.parametrize("change", ["edit", "delete"])
@pytest.mark.parametrize("name", ["exp/train.py", "exp/new.py", "exp/config.yaml"])
def test_code_in_a_declared_directory_that_changes_during_the_run(
    experiment: Sandbox, name: str, change: str
) -> None:
    """Somebody edits exp/train.py while a long job writes to exp. It was taken for output."""
    experiment.write("exp/new.py", "x = 1\n")  # not committed
    experiment.write("exp/config.yaml", "lr: 0.1\n")  # code for this run, because of --input
    text = (experiment.path / name).read_text()
    act = {
        "edit": f"open('{name}', 'a').write('# edited\\n')",
        "delete": f"import os; os.unlink('{name}')",
    }[change]
    write = (
        f"{act}; open('exp/w.bin', 'w').write('w'); open('r.json', 'w').write('{{\"acc\": 0.5}}')"
    )
    options = ("--input", "exp/config.yaml", "--output", "exp", "--metrics", "r.json")
    recorded = experiment.run(*options, "--", PY, "-c", write)
    git = recorded.receipt["git"]
    assert f"warning: {DURING} ({name})" in recorded.err and BY_NAME in recorded.err
    assert git["changed_during_run"] == [name] and git["generated"] == []
    assert git["kept"] == ["exp/config.yaml", "exp/data.csv", "exp/new.py", "exp/train.py"]
    # The tree has the file as it was when the run started, and the one after it as it is.
    assert experiment.git("show", f"{git['tree']}:{name}") + "\n" == text
    assert (name in names(experiment, git["tree_after"])) is (change == "edit")
    code, out = experiment.check(f"Accuracy 0.5 {experiment.tag(recorded.receipt)}.\n")
    assert code == 1 and "CHANGED DURING RUN" in out and f"({name})" in out and BY_NAME in out, out


def test_code_that_a_run_only_touched_is_the_same_code(experiment: Sandbox) -> None:
    touch = "import os; os.utime('exp/train.py'); open('exp/w.bin', 'w').write('w'); "
    touch += "open('r.json', 'w').write('{\"acc\": 0.5}')"
    options = ("--output", "exp", "--metrics", "r.json", "--", PY, "-c", touch)
    receipt = experiment.run(*options).receipt
    assert receipt["git"]["changed_during_run"] == [] and receipt["git"]["generated"] == []
    assert "exp/train.py" in receipt["git"]["kept"]
    report = f"Accuracy 0.5 {experiment.tag(receipt)}.\n"
    assert experiment.check(report, "--strict")[0] == 0
    experiment.write("exp/train.py", "lr = 0.5\n")
    code, out = experiment.check(report)
    assert code == 1 and "STALE" in out and ": exp/train.py\n" in out, out


def test_code_that_a_run_rewrites_can_be_declared_by_its_own_name(experiment: Sandbox) -> None:
    options = ("--output", "exp", "--output", "exp/train.py")
    recorded = experiment.run(*options, *WRITES_MODEL, "exp/train.py=lr = 0.2", "exp/w.bin=w")
    git = recorded.receipt["git"]
    # The tree has the file that the run started from, and the one after it what it left.
    assert git["generated"] == [generated(experiment, "exp/train.py", "lr = 0.1\n")]
    assert git["kept"] == ["exp/data.csv", "exp/train.py"] and git["changed_during_run"] == []
    assert experiment.git("show", f"{git['tree']}:exp/train.py") == "lr = 0.1"
    assert experiment.git("show", f"{git['tree_after']}:exp/train.py") == "lr = 0.2"
    assert "warning" not in recorded.err
    report = f"Accuracy 0.5 {experiment.tag(recorded.receipt)}.\n"
    assert experiment.check(report, "--strict")[0] == 0
    # Somebody wrote it, so it stays code, for this run as well.
    experiment.write("exp/train.py", "lr = 0.5\n")
    code, out = experiment.check(report)
    assert code == 1 and "STALE" in out and ": exp/train.py\n" in out, out


def test_a_copy_of_the_code_that_each_run_writes_to_its_output(experiment: Sandbox) -> None:
    """Training scripts often save a copy of the code beside the model. Runs may replace it."""
    (experiment.path / "out").mkdir()
    first = experiment.run("--output", "out", *WRITES_MODEL, "out/copy.py=v1")
    assert first.receipt["git"]["generated"] == [generated(experiment, "out/copy.py")]
    beside = experiment.run(*WRITES_MODEL).receipt  # a run with another output, after the first
    second = experiment.run("--output", "out", *WRITES_MODEL, "out/copy.py=v2")
    git = second.receipt["git"]
    assert git["generated"] == [generated(experiment, "out/copy.py", "v1")]
    assert git["changed_during_run"] == [] and git["kept"] == []
    assert "out/copy.py" not in names(experiment, git["tree"])
    assert "out/copy.py" not in [change["path"] for change in git["changes"]]
    assert (
        "note: an earlier run wrote these files, so they count as output of this one too, "
        "although they look like code: out/copy.py"
    ) in second.err
    for receipt in (first.receipt, beside, second.receipt):
        code, out = experiment.check(f"Accuracy 0.5 {experiment.tag(receipt)}.\n", "--strict")
        assert code == 0, out

    # Once somebody edits the copy it is code, for the receipt that has it and for later runs.
    experiment.write("out/copy.py", "by hand")
    code, out = experiment.check(f"Accuracy 0.5 {experiment.tag(beside)}.\n")
    assert code == 1 and "STALE" in out and ": out/copy.py; run" in out, out
    third = experiment.run("--output", "out", *WRITES_MODEL, "out/copy.py=v3")
    assert third.receipt["git"]["changed_during_run"] == ["out/copy.py"] and BY_NAME in third.err
    # Deleting what a run wrote is fine.
    shutil.rmtree(experiment.path / "out")
    code, out = experiment.check(f"Accuracy 0.5 {experiment.tag(beside)}.\n", "--strict")
    assert code == 0, out


def test_a_script_that_one_run_declared_as_its_output(sandbox: Sandbox) -> None:
    """It was an output from then on, so no later edit to it made any number stale."""
    edit = "open('train.py', 'a').write('# edited\\n')"
    sandbox.run("--output", "train.py", "--", PY, "-c", edit)
    sandbox.commit("edited")
    receipt = sandbox.train()
    report = f"Accuracy 0.8125 {sandbox.tag(receipt)}.\n"
    assert sandbox.check(report, "--strict")[0] == 0
    sandbox.write("train.py", TRAIN + "# edited again\n")
    code, out = sandbox.check(report)
    assert code == 1 and "STALE" in out and ": train.py\n" in out, out


@pytest.mark.parametrize(
    "rewrite",
    [
        "import os; os.utime('train.py')",
        "t = open('train.py').read(); open('train.py', 'w').write(t.rstrip() + '\\n')",
    ],
    ids=["touch", "formatter"],
)
def test_an_edit_between_two_runs_that_rewrite_a_script(sandbox: Sandbox, rewrite: str) -> None:
    """Both versions were as a run had left them, so the edit between them did not count."""
    again = ("--output", "train.py", "--", PY, "-c", rewrite)
    sandbox.write("train.py", TRAIN + "\n\n")
    made = sandbox.run(*again).receipt["git"]["generated"]
    assert made == ([generated(sandbox, "train.py", TRAIN + "\n\n")] if "open" in rewrite else [])
    sandbox.commit("rewritten")
    receipt = sandbox.train()
    report = f"Accuracy 0.8125 {sandbox.tag(receipt)}.\n"
    assert sandbox.check(report, "--strict")[0] == 0
    sandbox.write("train.py", TRAIN + "# edited\n\n")
    sandbox.run(*again)
    sandbox.commit("edited and rewritten")
    code, out = sandbox.check(report)
    assert code == 1 and "STALE" in out and ": train.py\n" in out, out


def test_a_script_that_runs_generate_by_its_own_name(experiment: Sandbox) -> None:
    generate = ("--output", "gen.py", "--", PY, "write.py")
    assert experiment.run(*generate, "gen.py=v1").receipt["git"]["generated"] == [
        generated(experiment, "gen.py")
    ]
    receipt = experiment.run(*WRITES_MODEL).receipt
    report = f"Accuracy 0.5 {experiment.tag(receipt)}.\n"
    second = experiment.run(*generate, "gen.py=v2").receipt
    assert second["git"]["generated"] == [generated(experiment, "gen.py", "v1")]
    assert second["git"]["kept"] == []
    assert experiment.check(report, "--strict")[0] == 0
    # A run does not know what a person did to the file, so what it makes of that is code.
    experiment.write("gen.py", "by hand")
    third = experiment.run(*generate, "gen.py=v3").receipt
    assert third["git"]["generated"] == [generated(experiment, "gen.py", "by hand")]
    assert third["git"]["kept"] == ["gen.py"]
    code, out = experiment.check(report)
    assert code == 1 and "STALE" in out and ": gen.py\n" in out, out
    # Once the file is gone, a run can make it from nothing.
    (experiment.path / "gen.py").unlink()
    assert experiment.run(*generate, "gen.py=v4").receipt["git"]["generated"] == [
        generated(experiment, "gen.py")
    ]
    assert experiment.check(report, "--strict")[0] == 0


@pytest.mark.parametrize("back", ["by hand", "by a run"])
def test_a_patch_that_a_recorded_run_applies(sandbox: Sandbox, back: str) -> None:
    """The numbers passed for the code without the patch, because it was the work of a run."""
    before = sandbox.git("rev-parse", "HEAD")
    patched = TRAIN.replace("< 13", "< 14")
    writes = f"open('train.py', 'w').write({patched!r})"
    first = sandbox.train()
    sandbox.run("--output", "train.py", "--", PY, "-c", writes)
    receipt = sandbox.train()
    report = f"Accuracy 0.875 {sandbox.tag(receipt)}.\n"
    assert sandbox.check(report, "--strict")[0] == 0
    baseline = f"The baseline has 0.875 {sandbox.tag(receipt, '@' + before)}.\n"
    code, out = sandbox.check(baseline)
    assert code == 1 and "WRONG CODE" in out and " in train.py\n" in out, out
    code, out = sandbox.check(f"Accuracy 0.8125 {sandbox.tag(first)}.\n")
    assert code == 1 and "STALE" in out and ": train.py\n" in out, out
    if back == "by hand":
        sandbox.git("checkout", "--", "train.py")
    else:
        sandbox.run("--output", "train.py", "--", "git", "checkout", "--", "train.py")
    code, out = sandbox.check(report)
    assert code == 1 and "STALE" in out and ": train.py\n" in out, out
    code, out = sandbox.check(baseline)
    assert code == 1 and "WRONG CODE" in out, out


def test_an_edit_to_a_generated_script_that_comes_back(experiment: Sandbox) -> None:
    """A run that had made the script again meanwhile made the edit look like the work of runs."""
    generate = ("--output", "exp/gen.py", "--", PY, "write.py", "exp/gen.py=v1")
    experiment.run(*generate)
    receipt = experiment.run(*WRITES_MODEL).receipt
    report = f"Accuracy 0.5 {experiment.tag(receipt)}.\n"
    experiment.write("exp/gen.py", "by hand")
    made_again = experiment.run(*generate).receipt["git"]["generated"]
    assert made_again == [generated(experiment, "exp/gen.py", "by hand")]
    assert experiment.check(report, "--strict")[0] == 0  # it is what the run had
    experiment.write("exp/gen.py", "by hand")
    code, out = experiment.check(report)
    assert code == 1 and "STALE" in out and ": exp/gen.py\n" in out, out
    # The same holds for a run that writes to the folder: the edited script is code.
    later = experiment.run("--output", "exp", *WRITES_MODEL, "exp/gen.py=v2")
    git = later.receipt["git"]
    assert git["changed_during_run"] == ["exp/gen.py"] and "exp/gen.py" in git["kept"]
    assert "exp/gen.py" in names(experiment, git["tree"]) and BY_NAME in later.err


def test_an_edit_during_a_run_that_a_later_run_replaces(experiment: Sandbox) -> None:
    generate = ("--output", "gen.py", "--", PY, "write.py", "gen.py=v1")
    experiment.run(*generate)
    receipt = experiment.run(*WRITES_MODEL, "gen.py=by hand").receipt
    report = f"Accuracy 0.5 {experiment.tag(receipt)}.\n"
    for _ in range(2):
        code, out = experiment.check(report)
        assert code == 1 and "CHANGED DURING RUN" in out and "(gen.py)" in out, out
        experiment.run(*generate)


def test_an_edit_that_a_run_overwrote_and_another_one_rewrites(experiment: Sandbox) -> None:
    """The version that a run makes of an edit has the edit in it, so it is not generated code."""
    generate = ("--output", "exp/gen.py", "--", PY, "write.py", "exp/gen.py=v1")
    experiment.run(*generate)
    receipt = experiment.run(*WRITES_MODEL).receipt
    report = f"Accuracy 0.5 {experiment.tag(receipt)}.\n"
    experiment.write("exp/gen.py", "by hand")
    experiment.run(*generate)
    assert experiment.check(report, "--strict")[0] == 0
    experiment.write("exp/gen.py", "by hand")
    experiment.run("--output", "exp/gen.py", "--", PY, "write.py", "exp/gen.py=by hand, tidied")
    code, out = experiment.check(report)
    assert code == 1 and "STALE" in out and ": exp/gen.py\n" in out, out
    # So it is code for a run that writes to the folder, too.
    git = experiment.run("--output", "exp", *WRITES_MODEL, "exp/gen.py=v2").receipt["git"]
    assert git["changed_during_run"] == ["exp/gen.py"]
    assert experiment.git("show", f"{git['tree']}:exp/gen.py") == "by hand, tidied"


def test_an_edit_between_two_runs_that_apply_the_same_patch(sandbox: Sandbox) -> None:
    before = sandbox.git("rev-parse", "HEAD")
    add = "t = open('train.py').read(); open('train.py', 'w').write(t + '# patched\\n')"
    patch = ("--output", "train.py", "--", PY, "-c", add)
    sandbox.run(*patch)
    receipt = sandbox.train()
    report = f"Accuracy 0.8125 {sandbox.tag(receipt)}.\n"
    assert sandbox.check(report, "--strict")[0] == 0
    edited = TRAIN.replace("< 13", "< 14")
    sandbox.write("train.py", edited)
    sandbox.run(*patch)
    sandbox.run("--output", "train.py", "--", "git", "checkout", before, "--", "train.py")
    # Runs made both of these from the first version, or put it back. The edit is in between.
    sandbox.write("train.py", edited + "# patched\n")
    code, out = sandbox.check(report)
    assert code == 1 and "STALE" in out and ": train.py\n" in out, out


def test_a_patch_on_a_script_that_a_run_had_tidied(sandbox: Sandbox) -> None:
    """Runs had made both versions then, so the number passed for the code without the patch."""

    def rewrite(old: str, new: str) -> None:
        change = f"open('train.py').read().replace({old!r}, {new!r})"
        code = f"new = {change}; open('train.py', 'w').write(new)"
        sandbox.run("--output", "train.py", "--", PY, "-c", code)

    rewrite("\n\n", "\n")
    before = sandbox.commit("tidied by a run")
    rewrite("< 13", "< 14")
    receipt = sandbox.train()
    report = f"Accuracy 0.875 {sandbox.tag(receipt)}.\n"
    assert sandbox.check(report, "--strict")[0] == 0
    code, out = sandbox.check(f"The baseline has 0.875 {sandbox.tag(receipt, '@' + before)}.\n")
    assert code == 1 and "WRONG CODE" in out and " in train.py\n" in out, out
    patched = sandbox.commit("patched by a run")
    sandbox.git("checkout", before, "--", "train.py")
    code, out = sandbox.check(report)
    assert code == 1 and "STALE" in out and ": train.py\n" in out, out
    # The same goes for a second patch on top of the first.
    sandbox.git("checkout", patched, "--", "train.py")
    assert sandbox.check(report, "--strict")[0] == 0
    rewrite("< 14", "< 15")
    code, out = sandbox.check(report)
    assert code == 1 and "STALE" in out and ": train.py\n" in out, out


@pytest.mark.parametrize("change", ["with a checkout in between", "one on top of the other"])
def test_a_run_that_changes_the_code_itself(sandbox: Sandbox, change: str) -> None:
    """Its number passed for the code that another such run had made and measured."""

    def variant(old: str, new: str) -> dict[str, object]:
        rewrite = f"open('train.py').read().replace({old!r}, {new!r})"
        code = f"new = {rewrite}; open('train.py', 'w').write(new); exec(new)"
        options = ("--output", "train.py", "--metrics", "results.json")
        return sandbox.run(*options, "--", PY, "-c", code).receipt

    before = sandbox.git("rev-parse", "HEAD")
    first = variant("< 13", "< 14")
    assert sandbox.check(f"Accuracy 0.875 {sandbox.tag(first)}.\n", "--strict")[0] == 0
    if change == "one on top of the other":
        second = variant("< 14", "< 12")
    else:
        sandbox.git("checkout", "--", "train.py")
        second = variant("< 13", "< 12")
    final = sandbox.commit("the second one")
    for at in ("", f"@{final}"):
        assert sandbox.check(f"Accuracy 0.75 {sandbox.tag(second, at)}.\n", "--strict")[0] == 0
    code, out = sandbox.check(f"Accuracy 0.875 {sandbox.tag(first)}.\n")
    assert code == 1 and "STALE" in out and ": train.py\n" in out, out
    code, out = sandbox.check(f"Accuracy 0.875 {sandbox.tag(first, '@' + final)}.\n")
    assert code == 1 and "WRONG CODE" in out and " in train.py\n" in out, out
    # The tree of the first run has the file as it was before that.
    assert sandbox.check(f"Accuracy 0.875 {sandbox.tag(first, '@' + before)}.\n")[0] == 0


@pytest.mark.parametrize("there", [True, False])
def test_a_script_that_each_run_of_a_sweep_writes(experiment: Sandbox, there: bool) -> None:
    """If somebody wrote the first version, each new one is a change to the code."""
    if there:
        experiment.write("job.sh", "rate 0\n")
        experiment.commit("a sweep")

    def report(rate: int) -> str:
        done = experiment.run("--output", "job.sh", *WRITES_MODEL, f"job.sh=rate {rate}\n")
        return f"Accuracy 0.5 {experiment.tag(done.receipt)}.\n"

    first, second, last = report(1), report(2), report(3)
    assert experiment.check(last, "--strict")[0] == 0
    for each in (first, second):
        code, out = experiment.check(each, "--strict")
        assert code == there and ("STALE" in out and ": job.sh; run" in out) == there, out
    # If it was not there, each run makes the whole script, so an edit does not matter to them.
    experiment.write("job.sh", "rate 4\n")
    for each in (first, second, last):
        code, out = experiment.check(each)
        assert code == there and ("STALE" in out and ": job.sh" in out) == there, out


def test_two_notebooks_that_runs_execute_in_place(experiment: Sandbox) -> None:
    for name in ("one.ipynb", "two.ipynb"):
        experiment.write(name, f"{name} as somebody wrote it")
    before = experiment.commit("notebooks")

    def execute(name: str, result: str) -> str:
        """A report with the result of a run that also rewrites the notebook."""
        receipt = experiment.run("--output", name, *WRITES_MODEL, f"{name}={result}").receipt
        return f"Accuracy 0.5 {experiment.tag(receipt)}.\n"

    first, second = execute("one.ipynb", "one, run"), execute("two.ipynb", "two, run")
    assert experiment.check(second, "--strict")[0] == 0
    code, out = experiment.check(first)
    assert code == 1 and "STALE" in out and ": two.ipynb;" in out, out
    # Once the first has been executed again, both are good.
    again = execute("one.ipynb", "one, run again")
    for report in (second, again):
        code, out = experiment.check(report, "--strict")
        assert code == 0, out
    # But a notebook that somebody takes back is not as a run left it.
    experiment.git("checkout", before, "--", "one.ipynb")
    for report in (second, again):
        code, out = experiment.check(report)
        assert code == 1 and "STALE" in out and ": one.ipynb\n" in out, out


def test_a_file_that_is_made_executable(experiment: Sandbox) -> None:
    """The content is the same, but it can be another program that runs then."""
    receipt = experiment.run(*WRITES_MODEL).receipt
    report = f"Accuracy 0.5 {experiment.tag(receipt)}.\n"
    assert experiment.check(report, "--strict")[0] == 0
    (experiment.path / "write.py").chmod(0o755)
    code, out = experiment.check(report)
    assert code == 1 and "STALE" in out and ": write.py\n" in out, out
    experiment.commit("executable")
    script = "import os; open('r.json', 'w').write('{\"acc\": 0.5}'); os.chmod('write.py', 0o644)"
    receipt = experiment.run("--metrics", "r.json", "--", PY, "-c", script).receipt
    assert receipt["git"]["changed_during_run"] == ["write.py"]
    code, out = experiment.check(f"Accuracy 0.5 {experiment.tag(receipt)}.\n")
    assert code == 1 and "CHANGED DURING RUN" in out and "(write.py)" in out, out


@pytest.mark.parametrize("there", [True, False])
def test_a_change_during_a_run_and_a_later_run_that_writes_the_file(
    experiment: Sandbox, there: bool
) -> None:
    """The change passed for the work of the later run, which had not begun."""
    if there:
        experiment.write("params.json", '{"acc": 0.1}')
        experiment.commit("params")
    receipt = experiment.run(*WRITES_MODEL, 'params.json={"acc": 0.2}').receipt
    report = f"Accuracy 0.5 {experiment.tag(receipt)}.\n"
    for _ in range(2):
        code, out = experiment.check(report)
        assert code == 1 and "CHANGED DURING RUN" in out and "(params.json)" in out, out
        experiment.run("--metrics", "params.json", "--", PY, "write.py", 'params.json={"acc": 0.3}')


def test_a_script_written_while_a_run_wrote_to_the_same_directory(experiment: Sandbox) -> None:
    """The run in progress had declared the directory, so the new script passed for its output."""
    script = "import json; json.dump({'acc': 0.66}, open('a.json', 'w'))"
    long = experiment.run("--output", "exp", *WRITES_MODEL, "exp/w.bin=w", f"exp/new.py={script}")
    assert long.receipt["git"]["generated"] == [generated(experiment, "exp/new.py")]
    receipt = experiment.run("--metrics", "a.json", "--", PY, "exp/new.py").receipt
    report = f"Accuracy 0.66 {experiment.tag(receipt)}.\n"
    assert experiment.check(report, "--strict")[0] == 0
    experiment.write("exp/new.py", script + "  # edited")
    code, out = experiment.check(report)
    assert code == 1 and "STALE" in out and ": exp/new.py\n" in out, out


def test_the_nearest_declaration_of_a_file_decides(experiment: Sandbox) -> None:
    """--input data --output data/processed: what an earlier run left there is not an input."""
    experiment.write("data/raw.csv", "1\n")
    experiment.write("data/processed/old.csv", "1\n")
    options = ("--input", "data", "--output", "data/processed")
    recorded = experiment.run(*options, *WRITES_MODEL, "data/processed/old.csv=2")
    assert recorded.receipt["git"]["changed_during_run"] == []
    assert "data/raw.csv" in names(experiment, recorded.receipt["git"]["tree"])
    report = f"Accuracy 0.5 {experiment.tag(recorded.receipt)}.\n"
    experiment.write("data/processed/old.csv", "3\n")
    assert experiment.check(report, "--strict")[0] == 0
    experiment.write("data/raw.csv", "2\n")
    code, out = experiment.check(report)
    assert code == 1 and "STALE" in out and ": data/raw.csv\n" in out, out


def test_a_tracked_secret_in_a_declared_directory_is_hashed_only(experiment: Sandbox) -> None:
    experiment.write("exp/.env.example", "LR=0.1\n")
    experiment.commit("config")
    experiment.write("exp/.env.example", "LR=not-committed-5678\n")
    receipt = experiment.run("--output", "exp", *WRITES_MODEL, "exp/model.bin=x").receipt
    assert receipt["git"]["kept"] == ["exp/.env.example", "exp/data.csv", "exp/train.py"]
    assert names(experiment, receipt["git"]["tree"])[0] == ".proofofrun/hashed/exp/.env.example"
    assert b"not-committed-5678" not in stored_contents(experiment)
    report = f"Accuracy 0.5 {experiment.tag(receipt)}.\n"
    assert experiment.check(report, "--strict")[0] == 0
    experiment.write("exp/.env.example", "LR=0.9\n")
    code, out = experiment.check(report)
    assert code == 1 and "STALE" in out and ": exp/.env.example\n" in out, out


def test_a_declared_file_that_was_not_written_in_a_directory_that_was(
    experiment: Sandbox,
) -> None:
    """Declared by its own name, it counts as code, as run says, whatever it is called."""
    experiment.write("exp/vocab.txt", "a b c\n")
    options = ("--output", "exp", "--output", "exp/vocab.txt")
    recorded = experiment.run(*options, *WRITES_MODEL, "exp/model.bin=x")
    assert "output exp/vocab.txt was not written by this run, so it counts" in recorded.err
    assert "exp/vocab.txt" in recorded.receipt["git"]["kept"]
    report = f"Accuracy 0.5 {experiment.tag(recorded.receipt)}.\n"
    assert experiment.check(report, "--strict")[0] == 0
    experiment.write("exp/vocab.txt", "a b c d\n")
    code, out = experiment.check(report)
    assert code == 1 and "STALE" in out and ": exp/vocab.txt\n" in out, out


def test_a_run_that_wrote_among_its_code_can_be_checked_in_a_clone(
    experiment: Sandbox, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A plain clone does not have the tree. It is rebuilt from the commit."""
    # Both in one commit, so that no commit has the tree of the run as it is.
    experiment.write("exp/model.bin", "an older model")
    experiment.write("exp/eval.py", "print(1)\n")
    experiment.commit("model")
    receipt = experiment.run("--output", "exp", *WRITES_MODEL, "exp/model.bin=x").receipt
    assert receipt["git"]["dirty"] is False
    experiment.write("report.md", f"Accuracy 0.5 {experiment.tag(receipt)}.\n")
    experiment.commit("results, report and receipts")
    target = tmp_path / "clone"
    experiment.git("clone", "-q", "--no-local", str(experiment.path), str(target))
    other = Sandbox(target, capsys)
    code, out, _ = other.cli("check", "--strict", "report.md")
    # It can compare the code. Its one note is that git tracks a file that the run wrote.
    assert code == 0 and out.count("note:") == 1, out
    assert ": changes to exp/model.bin are not counted, because each counts as output" in out
    code, out, _ = other.cli("verify")
    assert code == 0 and "is the tree of commit" in out, out
    other.write("exp/train.py", "lr = 0.5\n")
    code, out, _ = other.cli("check", "report.md")
    assert code == 1 and "STALE" in out and ": exp/train.py\n" in out, out


def test_two_runs_at_a_time_can_be_checked_in_a_clone(
    experiment: Sandbox,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The results of the other run counted as a change of the code there, but not here."""
    experiment.run(*WRITES_MODEL)
    experiment.commit("a receipt, so that no commit has the tree of a run as it is")
    inner = [PY, "-m", "proofofrun", "run", "-m", "b.json", "--", PY, "write.py", 'b.json={"b": 7}']
    code = f"import subprocess; subprocess.run({inner}, check=True); open('a.json', 'w').write('5')"
    outer = experiment.cli("run", "--metrics", "a.json", "--", PY, "-c", code)
    assert outer[0] == 0
    (receipt,) = (r for r in experiment.store.load_all()[0] if r["metrics"][0]["path"] == "a.json")
    assert receipt["git"]["changed_during_run"] == ["b.json"] and not receipt["git"]["dirty"]
    experiment.write("report.md", f"It took 5 {experiment.tag(receipt)} hours.\n")
    experiment.commit("results, report and receipts")
    experiment.git("clone", "-q", "--no-local", str(experiment.path), str(tmp_path / "clone"))
    for box in (experiment, Sandbox(tmp_path / "clone", capsys)):
        code, out, _ = box.cli("check", "--strict", "report.md")
        assert code == 0, out

    def fails(*args: object, **options: object) -> None:
        raise GitError("No space left on device")

    with monkeypatch.context() as patched:
        patched.setattr(Scratch, "tree_without", fails)
        code, out, _ = box.cli("check", "report.md")
        assert code == 0 and "could not be compared (No space left on device)" in out, out
    box.write("exp/train.py", "lr = 0.5\n")
    assert "STALE  5  the code changed" in box.cli("check", "report.md")[1]


@pytest.mark.parametrize("stored", [True, False], ids=["tree", "versions"])
@pytest.mark.parametrize("reads", [(), ("--input", "data")])
def test_two_runs_at_a_time_whose_trees_are_not_there(
    experiment: Sandbox, reads: tuple[str, ...], stored: bool
) -> None:
    """check said something else in a clone, or after --no-snapshot, than with the tree.

    First the results of the other run counted as changed code there, and later still a copy
    of its script. Then a file that the run had read did not count, if somebody deleted it and
    the other run made it again.
    """
    options = () if stored else ("--no-snapshot",)
    for name in ("raw", "gone", "old"):
        experiment.write(f"data/{name}.csv", "1\n")
    experiment.commit("data")
    experiment.write("exp/train.py", "lr = 0.2\n")  # which is in no commit before the runs
    experiment.write("data/new.csv", "1\n")
    (experiment.path / "data" / "gone.csv").unlink()
    experiment.git("mv", "data/old.csv", "data/moved.csv")
    for name, before, counts in (
        ("data/b", "", False),  # the other run made it
        ("data/train.py", "", False),
        ("data/gone.csv", "", False),
        ("data/old.csv", "", False),
        ("data/c", "open('data/c', 'w').write('x')", bool(reads)),  # it found it
        ("data/raw.csv", "os.unlink('data/raw.csv')", True),
        ("data/new.csv", "os.unlink('data/new.csv')", True),
    ):
        inner = [PY, "-m", "proofofrun", "run", *options, "-o", "data"]
        inner += ["--", PY, "write.py", f"{name}=7"]
        code = f"import os, subprocess; {before or 'pass'}; subprocess.run({inner}, check=True)"
        code += "; open('a.json', 'w').write('5')"
        ran = experiment.cli("run", *options, *reads, "-m", "a.json", "--", PY, "-c", code)
        assert ran[0] == 0
        receipts = experiment.store.load_all()[0]
        receipt = max((r for r in receipts if r["metrics"]), key=lambda r: r["started_at"])
        assert receipt["git"]["changed_during_run"] == [name]
        assert receipt["git"]["tree_stored"] is stored
        code, out = experiment.check(f"It took 5 {experiment.tag(receipt)} hours.\n")
        assert ("CHANGED DURING RUN" in out and f"({name})" in out) is counts, (name, out)
        assert code == counts, (name, out)


def test_a_table_that_somebody_edited_while_a_run_whose_tree_is_not_there(
    experiment: Sandbox,
) -> None:
    """An earlier run had left the table. In a clone, check said OK and only named the file."""
    experiment.write("exp/table.csv", "1\n")
    experiment.commit("table")
    writes = ("--", PY, "write.py")
    experiment.run("-o", "exp", *writes, "exp/table.csv=2")
    for text, counts in (("2", False), ("by hand", True)):
        edits = (*writes, f"exp/table.csv={text}", "a.json=5")
        receipt = experiment.run("--no-snapshot", "-m", "a.json", *edits).receipt
        changed = receipt["git"]["changed_during_run_versions"]
        assert [entry["path"] for entry in changed] == ["exp/table.csv"] * counts
        code, out = experiment.check(f"It took 5 {experiment.tag(receipt)} hours.\n")
        assert (code, "CHANGED DURING RUN" in out) == (counts, counts), out


def test_a_receipt_without_the_versions_of_the_files_that_changed(experiment: Sandbox) -> None:
    """It names a file. Who made it is not known then, so the file counts."""
    experiment.write("data/raw.csv", "1\n")
    inner = [PY, "-m", "proofofrun", "run", "-o", "data", "--", PY, "write.py", "data/b=7"]
    code = f"import subprocess; subprocess.run({inner}); open('a.json', 'w').write('5')"
    options = ("--no-snapshot", "-m", "a.json")
    assert experiment.cli("run", *options, "--", PY, "-c", code)[0] == 0
    receipt = next(r for r in experiment.store.load_all()[0] if r["metrics"])
    report = f"It took 5 {experiment.tag(receipt)} hours.\n"
    assert experiment.check(report)[0] == 0
    experiment.store.receipt_path(receipt["id"]).unlink()
    del receipt["git"]["changed_during_run_versions"], receipt["id"]
    receipt = experiment.store.write_receipt(receipt)
    code, out = experiment.check(f"It took 5 {experiment.tag(receipt)} hours.\n")
    assert code == 1 and "CHANGED DURING RUN" in out and "(data/b)" in out, out


def test_a_receipt_has_the_versions_of_more_files_than_it_names(
    experiment: Sandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In a clone, a run failed if another one had made more than fifty files meanwhile."""
    monkeypatch.setattr(codestate, "MAX_LISTED", 1)
    experiment.write("data/raw.csv", "1\n")
    inner = [PY, "-m", "proofofrun", "run", "-o", "data", "--", PY, "write.py"]
    for limit, first in ((3, "data/1"), (2, "data/2")):
        monkeypatch.setattr(codestate, "MAX_VERSIONS", limit)
        made = [f"{first}{name}={name}" for name in ("a", "b", "c")]
        code = f"import subprocess; subprocess.run({[*inner, *made]}, check=True)"
        code += "; open('a.json', 'w').write('5')"
        ran = experiment.cli("run", "--no-snapshot", "-m", "a.json", "--", PY, "-c", code)
        assert ran[0] == 0
        receipts = [r for r in experiment.store.load_all()[0] if r["metrics"]]
        receipt = max(receipts, key=lambda r: r["started_at"])
        git = receipt["git"]
        assert (len(git["changed_during_run"]), git["changed_during_run_omitted"]) == (1, 2)
        versions = git["changed_during_run_versions"]
        assert versions[0] == {
            **{"path": f"{first}a", "was": None},
            "blob": experiment.git("hash-object", f"{first}a"),
        }
        assert len(versions) == limit
        code, out = experiment.check(f"It took 5 {experiment.tag(receipt)} hours.\n")
        assert code == (limit == 2), out
        assert ("(1 more paths the receipt does not list)" in out) is (limit == 2), out


@pytest.mark.parametrize("option", ["--private", "--no-snapshot"])
def test_a_file_that_a_run_still_going_on_writes_again(experiment: Sandbox, option: str) -> None:
    """The second run had read the first version. check said OK if git does not have its tree."""
    experiment.write(".gitignore", "started\n")
    reads = """
import pathlib, time
log = pathlib.Path("data/log")
was = log.read_text()
pathlib.Path("started").touch()
while log.read_text() in ("", was):
    time.sleep(0.02)
pathlib.Path("a.json").write_text("5")
"""
    writes = """
import pathlib, subprocess, sys, time
pathlib.Path("data").mkdir()
log = pathlib.Path("data/log")
log.write_text("1")
other = subprocess.Popen(sys.argv[1:])
while not pathlib.Path("started").exists():
    time.sleep(0.02)
log.write_text("1, 2")
assert other.wait() == 0
"""
    inner = (PY, "-m", "proofofrun", "run", option, "-i", "data", "-m", "a.json")
    inner += ("--", PY, "-c", reads)
    ran = experiment.cli("run", option, "-o", "data/log", "--", PY, "-c", writes, *inner)
    assert ran[0] == 0
    (receipt,) = (r for r in experiment.store.load_all()[0] if r["metrics"])
    assert receipt["inputs"][0]["changed_during_run"] == ["data/log"]
    code, out = experiment.check(f"It took 5 {experiment.tag(receipt)} hours.\n")
    assert code == 1 and "CHANGED DURING RUN" in out and "(data/log)" in out, out


def test_a_later_run_into_the_same_directory(experiment: Sandbox) -> None:
    """Two runs that write different files to one directory leave each other's receipts alone."""
    first = experiment.run("--output", "exp", *WRITES_MODEL, "exp/1.bin=x", "exp/log.txt=1")
    second = experiment.run("--output", "exp", *WRITES_MODEL, "exp/2.bin=y", "exp/log.txt=2")
    assert second.receipt["git"]["tree"] == first.receipt["git"]["tree"]
    for recorded in (first, second):
        code, out = experiment.check(f"Accuracy 0.5 {experiment.tag(recorded.receipt)}.\n")
        assert code == 0 and "note:" not in out, out


def test_the_receipt_names_what_a_run_wrote_in_a_directory(experiment: Sandbox) -> None:
    for name in ("same.txt", "rewritten.txt", "deleted.txt"):
        experiment.write(f"out/{name}", "1\n")
    script = (
        "import os; os.remove('out/deleted.txt'); os.mkdir('out/new'); "
        "open('out/new/a.bin', 'w').write('a'); open('out/rewritten.txt', 'w').write('2')"
    )
    receipt = experiment.run("--output", "out", "--output", "one.bin", "--", PY, "-c", script)
    directory, file = receipt.receipt["outputs"]
    now = {
        name: hashlib.sha256((experiment.path / "out" / name).read_bytes()).hexdigest()[:16]
        for name in ("new/a.bin", "rewritten.txt", "same.txt")
    }
    assert directory["wrote"] == {
        "created": {"new/a.bin": now["new/a.bin"]},
        "changed": {"rewritten.txt": now["rewritten.txt"]},
        "deleted": ["deleted.txt"],
    }
    assert directory["others"] == {"same.txt": now["same.txt"]}
    assert "created_by_run" not in directory and "deleted_by_run" not in directory
    assert file == {"path": "one.bin", "kind": "missing", "written_by_run": False}
    # A directory named as a results file by mistake says the same.
    mistaken = experiment.run("--metrics", "out", *WRITES_MODEL[2:], "out/b.bin=b").receipt
    assert list(files_written(mistaken["metrics"][0]) or ()) == ["b.bin"]


def test_the_receipt_says_what_a_run_made_and_deleted(experiment: Sandbox) -> None:
    experiment.write("old.bin", "1")
    experiment.write("old/a.bin", "1")
    script = (
        "import os, shutil; os.remove('old.bin'); shutil.rmtree('old'); os.mkdir('new'); "
        "open('new/a.bin', 'w'); open('new.json', 'w').write('{}')"
    )
    options = ("-o", "old.bin", "-o", "old", "-o", "new", "-m", "new.json", "-m", "none.json")
    receipt = experiment.run(*options, "--", PY, "-c", script).receipt
    entries = [*receipt["outputs"], *receipt["metrics"]]
    fields = ("kind", "written_by_run", "created_by_run", "deleted_by_run")
    assert [tuple(entry.get(field) for field in fields) for entry in entries] == [
        ("missing", False, None, True),
        ("missing", False, None, True),
        ("dir", True, True, None),
        ("file", True, True, None),
        ("missing", False, None, None),
    ]
    again = experiment.run("-o", "new", *WRITES_MODEL[2:], "new/a.bin=2").receipt["outputs"][0]
    assert again["written_by_run"] and "created_by_run" not in again


LATEST = """\
import json, os, pathlib, sys
folder = pathlib.Path("runs", sys.argv[1])
folder.mkdir(parents=True)
(folder / "r.json").write_text(json.dumps({"accuracy": float(sys.argv[2])}))
link = pathlib.Path("runs", "latest")
link.unlink(missing_ok=True)
link.symlink_to(sys.argv[1])
"""


@pytest.mark.parametrize("private", [False, True])
def test_a_link_on_the_way_that_the_run_points_elsewhere(
    experiment: Sandbox, private: bool
) -> None:
    """The results were those of the run before, and run did not say how that could be."""
    experiment.write(".gitignore", "runs/\n")
    experiment.write("latest.py", LATEST)
    experiment.commit()
    where = experiment.path.as_posix() if private else "."
    options = ("-o", f"{where}/runs/latest", "-m", f"{where}/runs/latest/r.json")
    options = (*(["--private"] if private else []), *options, "--", PY, "latest.py")
    first = experiment.run(*options, "one", "0.5").receipt
    assert first["warnings"] == [] and first["metrics"][0]["values"] == {"accuracy": "0.5"}
    second = experiment.run(*options, "two", "0.6").receipt
    assert second["outputs"][0]["written_by_run"] and not second["metrics"][0]["written_by_run"]
    given = "r.json" if private else "./runs/latest/r.json"
    assert second["warnings"][-1] == (
        f"'{given}' was runs/one/r.json when the run started, and the receipt is about that file. "
        "A link on the way leads to runs/two/r.json now. Let the command copy what it wrote to a "
        "path that stays the same, and declare that one"
    )
    assert experiment.cli("verify")[0] == 0


@pytest.mark.parametrize("kind", ["committed", "untracked", "there before the run"])
def test_a_config_written_by_hand_into_an_output_directory(experiment: Sandbox, kind: str) -> None:
    """Every file in a directory that any earlier run had declared passed for its output."""
    if kind == "there before the run":
        experiment.write("out/conf.yaml", "lr: 0.1\n")
    (experiment.path / "out").mkdir(exist_ok=True)
    experiment.run("--output", "out", *WRITES_MODEL[2:], "out/model.bin=x")
    if kind != "there before the run":
        experiment.write("out/conf.yaml", "lr: 0.1\n")
    if kind == "committed":
        experiment.commit("config")
    receipt = experiment.run(*WRITES_MODEL).receipt
    report = f"Accuracy 0.5 {experiment.tag(receipt)}.\n"
    # What the earlier run did write is an output, and may change.
    experiment.run("--output", "out", *WRITES_MODEL[2:], "out/model.bin=y")
    assert experiment.check(report, "--strict")[0] == 0
    experiment.write("out/conf.yaml", "lr: 0.5\n")
    code, out = experiment.check(report)
    assert code == 1 and "STALE" in out and ": out/conf.yaml\n" in out, out


def test_files_in_an_output_directory_that_no_run_wrote_are_named(experiment: Sandbox) -> None:
    """A config beside the outputs was left out of the code without a word."""
    experiment.write("exp/conf.yaml", "lr: 0.1\n")
    experiment.write("exp/old.ckpt", "x")
    experiment.write("exp/notes.md", "x\n")
    experiment.write(".gitignore", "*.ckpt\n.proofofrun/\n")
    experiment.write(".proofofrun/ignore", "*.md\n")
    options = ("--output", "exp", "--metrics", "exp/r.json", "--", PY, "write.py", "exp/r.json={}")

    def note(*more: str) -> str:
        """What run says about them. The files that git or a pattern ignores are never in it."""
        err = experiment.run(*more, *options, f"exp/{len(more)}.bin=w").err
        assert "old.ckpt" not in err and "notes.md" not in err, err
        return "".join(line for line in err.splitlines(True) if "no recorded run wrote" in line)

    assert note() == (
        "proofofrun: note: output exp has files that no recorded run wrote and git does not "
        "track: exp/conf.yaml. They are left out of the code. Declare with --input those that "
        "the command reads\n"
    )
    # 0.bin and r.json are from a recorded run now. The config is code once it is declared.
    assert note("--input", "exp/conf.yaml") == ""


@pytest.mark.parametrize("joins", ["true", "false"])
def test_names_in_which_a_letter_and_its_accent_are_apart(experiment: Sandbox, joins: str) -> None:
    """macOS keeps such a name. git there lists it with the two joined, unless it is told not to.

    The two spellings were taken for two files: data in an output directory was lost from the
    tree, outputs and the report itself counted as code, and patterns did not match.
    """
    experiment.git("config", "core.precomposeunicode", joins)
    data, made, report, notes, kept = (
        unicodedata.normalize("NFD", name)
        for name in ("exp/donnée.csv", "exp/modèle.bin", "résumé.md", "été.txt", "exp/설정.yaml")
    )
    experiment.write(data, "1,2\n")
    experiment.commit("data")
    experiment.write(kept, "lr: 0.1\n")
    writes = ("--output", "exp", "--input", kept, *WRITES_MODEL)
    recorded = experiment.run(*writes, f"{made}=1")
    listed = experiment.git("ls-files", "-z", "--others", "--cached", "exp").split("\0")
    there = {unicodedata.normalize("NFD", name): name for name in listed}
    git = recorded.receipt["git"]
    assert git["kept"] == sorted(["exp/data.csv", there[data], "exp/train.py", there[kept]])
    wrote = files_written(recorded.receipt["outputs"][0]) or ()
    assert list(wrote) == [there[made].removeprefix("exp/")]
    tree = experiment.git("ls-tree", "-r", "-z", "--name-only", git["tree"]).split("\0")
    assert there[data] in tree and there[kept] in tree and there[made] not in tree
    # A run that does not write there, and then the first one again.
    reads = experiment.run(*WRITES_MODEL).receipt
    experiment.run(*writes, f"{made}=2")
    for run in (recorded.receipt, reads):
        text = f"Accuracy 0.5 {experiment.tag(run)}.\n"
        code, out = experiment.check(text, "--strict", name=report)
        assert code == 0, out
    experiment.write(notes, "x\n")
    assert "STALE" in experiment.check(text, name=report)[1]
    assert experiment.check(text, "--ignore", notes, name=report)[0] == 0
    experiment.write(".proofofrun/ignore", f"{notes}\n")
    assert experiment.check(text, name=report)[0] == 0
    experiment.write(data, "1,3\n")
    code, out = experiment.check(text, name=report)
    assert code == 1 and f": {there[data]}\n" in out, out


def test_how_git_writes_a_list_of_names(sandbox: Sandbox) -> None:
    repo = Repo(sandbox.path)
    apart = "e\u0301"
    together = "\u00e9" if sys.platform == "darwin" else apart
    # U+09DC has two forms as well. Python's normal form takes it apart, and git does not.
    names = ["a b", "\u09dc", apart * 600]
    assert repo.spelled([*names[:2], *(f"{i}\n/{apart}.csv" for i in range(450)), names[2]]) == [
        *names[:2],
        *(f"{i}\n/{together}.csv" for i in range(450)),
        names[2],  # longer than any path on macOS
    ]
    # No path has this in it, and it makes the answer unreadable. Then Python joins the two.
    assert repo.spelled([f"a\n//\n{apart}", apart]) == [f"a\n//\n{together}", together]
    assert repo.spelled([]) == []
    sandbox.git("config", "core.precomposeunicode", "false")
    assert Repo(sandbox.path).spelled([apart]) == [apart]


@pytest.fixture
def two_results(sandbox: Sandbox) -> Sandbox:
    """A project whose results files are committed, as many are."""
    sandbox.write("a.json", '{"accuracy": 0.1}')
    sandbox.write("b.json", '{"accuracy": 0.1}')
    sandbox.commit("results of an earlier day")
    return sandbox


def test_a_results_file_that_a_later_run_rewrote(two_results: Sandbox) -> None:
    """With results files in git, each run made the receipts before it stale."""
    first = two_results.emit('{"accuracy": 0.81}', file="a.json").receipt
    reader = two_results.emit(
        '{"accuracy": 0.82}', "--input", "b.json", file="results.json"
    ).receipt
    two_results.emit('{"accuracy": 0.91}', file="b.json")
    two_results.commit("new results")

    name = first["id"][:12]
    code, out = two_results.check(f"Accuracy 0.81 {two_results.tag(first)}.\n", "--strict")
    assert code == 0, out
    assert (
        f"note: run {name}: changes to b.json are not counted, because each counts as output of "
        "a recorded run. If one of these runs read such a file, declare it with --input and run "
        "it again"
    ) in out
    # A run that read the file says so, and for that one it does count.
    code, out = two_results.check(f"Accuracy 0.82 {two_results.tag(reader)}.\n")
    assert code == 1 and "STALE" in out and ": b.json\n" in out, out


def test_naming_a_script_as_a_results_file_hides_no_edit(sandbox: Sandbox) -> None:
    """Only a file that numbers were read from is somebody's results."""
    receipt = sandbox.train()
    sandbox.write("train.py", TRAIN + "# edited\n")
    sandbox.commit("edit")
    touch = "import os; os.utime('train.py')"
    later = sandbox.run("--metrics", "train.py", "--", PY, "-c", touch).receipt
    assert later["metrics"][0]["written_by_run"] is True and later["metrics"][0]["values"] == {}
    code, out = sandbox.check(f"Accuracy 0.8125 {sandbox.tag(receipt)}.\n")
    assert code == 1 and "STALE  0.8125  the code changed after run" in out, out


def test_a_declared_input_counts_although_an_earlier_run_wrote_it(sandbox: Sandbox) -> None:
    """Without --input, an earlier run's output is not part of the code, so a change is missed."""
    sandbox.emit('{"accuracy": 0.6}', file="before.json")
    declared = sandbox.emit('{"gain": 0.2}', "--input", "before.json", file="gain.json").receipt
    silent = sandbox.emit('{"gain": 0.3}', file="other.json").receipt
    sandbox.write("before.json", '{"accuracy": 0.7}')
    code, out = sandbox.check(f"A gain of 0.3 {sandbox.tag(silent)}.\n")
    assert code == 0, out
    code, out = sandbox.check(f"A gain of 0.2 {sandbox.tag(declared)}.\n")
    assert code == 1 and "STALE" in out and ": before.json\n" in out, out


def test_a_generated_script_counts_for_the_run_that_declared_it_as_input(sandbox: Sandbox) -> None:
    """For the others it is no change of the code if another run writes it again."""
    (sandbox.path / "gen").mkdir()
    writes = ("--output", "gen", "--", PY, "emit.py")
    assert sandbox.run(*writes, "x = 1", "gen/conf.py").code == 0
    declared = sandbox.emit('{"gain": 0.2}', "--input", "gen", file="gain.json").receipt
    silent = sandbox.emit('{"gain": 0.3}', file="other.json").receipt
    sandbox.run(*writes, "x = 2", "gen/conf.py")
    code, out = sandbox.check(f"A gain of 0.3 {sandbox.tag(silent)}.\n")
    assert code == 0, out
    code, out = sandbox.check(f"A gain of 0.2 {sandbox.tag(declared)}.\n")
    assert code == 1 and "STALE" in out and ": gen/conf.py\n" in out, out


def test_files_that_later_runs_add_to_a_folder_that_a_run_read(sandbox: Sandbox) -> None:
    """Of two evaluations with their results beside those they read, the first was stale."""
    sandbox.write("results/model.json", "{}")
    sandbox.commit()
    reads = ("--input", "results")
    first = sandbox.emit('{"accuracy": 0.81}', *reads, file="results/a.json").receipt
    second = sandbox.emit('{"accuracy": 0.82}', *reads, file="results/b.json").receipt
    report = "".join(
        f"Accuracy {number} {sandbox.tag(receipt, '#accuracy')}.\n"
        for number, receipt in (("0.81", first), ("0.82", second))
    )
    # The name of the file can be that of code as well.
    plots = ("--output", "results", "--", PY, "emit.py", "x = 1", "results/plot.py")
    assert sandbox.run(*plots).receipt["git"]["generated"][0]["path"] == "results/plot.py"
    code, out = sandbox.check(report, "--strict")
    assert code == 0, out
    code, out, _ = sandbox.cli("verify")
    assert code == 0, out

    # Only a run has this excuse, and only for a file that was not there.
    for name in ("results/c.json", "results/more.py", "results/plot.py"):
        sandbox.write(name, "{}")
        code, out = sandbox.check(report)
        assert code == 1 and out.count(f": {name}\n") == 2, out
        (sandbox.path / name).unlink()
    sandbox.write("results/plot.py", "x = 1")
    sandbox.emit('{"accuracy": 0.83}', file="results/a.json")
    code, out = sandbox.check(report)
    assert code == 1 and out.count("STALE") == 2 and "report.md:2:10  STALE  0.82" in out, out


def test_runs_with_the_same_note_share_it(two_results: Sandbox) -> None:
    """A report about twenty seeds would have ended in twenty lines that say the same."""
    runs = [two_results.emit(f'{{"accuracy": 0.8{n}}}', file="a.json").receipt for n in range(6)]
    two_results.emit('{"accuracy": 0.91}', file="b.json")
    lines = [f"Accuracy 0.8{n} {two_results.tag(run)}.\n\n" for n, run in enumerate(runs)]
    code, out = two_results.check("".join(lines))
    assert code == 0, out
    (note,) = (line for line in out.splitlines() if line.startswith("note:"))
    shown = ", ".join(run["id"][:12] for run in runs[:4])
    assert note.startswith(f"note: run {shown} and 2 more: changes to b.json are not counted")


# What a pattern in .proofofrun/ignore covers, and a file beside it that it does not.
PATTERNS = {
    "data/": ("data/big.bin", "data.txt"),
    "*.ckpt": ("deep/er/model.ckpt", "model.ckpt.py"),
    "runs/*": ("runs/1/log.bin", "run.bin"),
    "notes": ("notes/a.bin", "notes.md"),
    "out/*.bin": ("out/sub/x.bin", "out/x.bin.py"),
}


def test_ignored_files_are_not_stored(sandbox: Sandbox) -> None:
    """A checkpoint folder in .proofofrun/ignore went into .git with every run all the same."""
    sandbox.write(".proofofrun/ignore", "\n".join(PATTERNS))
    for covered, beside in PATTERNS.values():
        sandbox.write(covered, f"not stored {covered}\n")
        sandbox.write(beside, f"stored {beside}\n")
    receipt = sandbox.train()
    contents = stored_contents(sandbox)
    listed = names(sandbox, receipt["git"]["tree"])
    for covered, beside in PATTERNS.values():
        assert f"not stored {covered}".encode() not in contents
        assert f"stored {beside}".encode() in contents
        assert covered not in listed and beside in listed
    assert sandbox.check(f"Accuracy 0.8125 {sandbox.tag(receipt)}.\n", "--strict")[0] == 0


ODD_NAMES = """\
a a.b a/b a/b/c a.bin A.bin ab b a/a.bin a/A ab/a ab/a.bin -a :a (a) !a a* a[b] a?b a\\b *
[a] é a/é x/a x/a/b a~ a#b {a,b} a$b
"""


def test_git_leaves_out_no_file_that_a_pattern_does_not_cover(sandbox: Sandbox) -> None:
    """git add then passes over an edited file, and the tree would have the old one."""
    paths = ODD_NAMES.split()
    made = []
    for path in paths:
        target = sandbox.path / "t" / path
        if any(parent.is_file() for parent in target.parents) or target.exists():
            continue  # also where A.bin and a.bin are the same file
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(path)
        made.append(path)
    assert len(made) > 20
    sandbox.git("config", "core.quotepath", "false")
    top = Repo(sandbox.path / "t")
    patterns = [*paths, "a*", "*a", "*", "*/a", "a/", "a/*", "*/*", "**/a", "a/**", "*.bin", "./a"]
    skipped_by_git = 0
    for pattern in patterns:
        specs = Excludes(paths=(), patterns=(), ignore=(pattern,)).ignore_specs()
        listed = top.git("ls-files", "-z", "--others", "--", ".", *specs).stdout
        seen = {os.fsdecode(raw) for raw in listed.split(b"\0") if raw}
        hidden = {path for path in made if path not in seen}
        expected = {path for path in made if is_ignored(path, [pattern])}
        assert hidden <= expected, pattern
        if specs:  # a pattern that git reads the same way leaves out all of them
            assert hidden == expected, pattern
            skipped_by_git += 1
    assert skipped_by_git > 20


@pytest.mark.parametrize("pattern", ["data/", "data", "data/*", "data/big.bin", "*.bin", "da?a"])
def test_an_ignore_pattern_for_what_git_ignores_already(sandbox: Sandbox, pattern: str) -> None:
    """git add fails when it is told to leave out a path by a name that .gitignore covers."""
    sandbox.write(".gitignore", "data/\n")
    sandbox.commit("ignore data")
    sandbox.write("data/big.bin", "x\n")
    sandbox.write(".proofofrun/ignore", f"{pattern}\n")
    receipt = sandbox.train()
    assert receipt["warnings"] == [] and receipt["git"]["dirty"] is False


def test_an_ignore_file_that_is_not_utf8(sandbox: Sandbox) -> None:
    """Every command ended with a traceback. The name of a file can have any bytes as well."""
    sandbox.write("notes.txt", "draft\n")
    (sandbox.store.root).mkdir()
    (sandbox.store.root / "ignore").write_bytes(b"caf\xe9/\nnotes.txt\n")
    receipt = sandbox.train()
    assert receipt["git"]["ignored"] == ["caf\udce9/", "notes.txt"]
    assert receipt["git"]["dirty"] is False
    assert sandbox.check(f"Accuracy 0.8125 {sandbox.tag(receipt)}.\n", "--strict")[0] == 0
    assert sandbox.cli("verify")[0] == 0


def test_an_edit_to_a_tracked_file_beside_an_ignored_one(sandbox: Sandbox) -> None:
    for name in ("run[1].cfg", "run1.cfg", "run2.cfg"):
        sandbox.write(name, "steps = 1\n")
    sandbox.commit("config")
    sandbox.write(".proofofrun/ignore", "run[1].cfg\n")  # a pattern: it covers run1.cfg
    sandbox.write("run[1].cfg", "steps = 2\n")
    sandbox.write("run1.cfg", "steps = 2\n")
    recorded = sandbox.run(*TRAIN_COMMAND)
    git = recorded.receipt["git"]
    assert git["changes"] == [{"path": "run[1].cfg", "status": "M"}]
    assert git["ignored_edits"] == ["run1.cfg"]
    assert "run1.cfg" not in names(sandbox, git["tree"])
    assert sandbox.git("show", f"{git['tree']}:run[1].cfg") == "steps = 2"


def untracked_note(err: str) -> str:
    (line,) = (line for line in err.splitlines() if "untracked file" in line)
    return line.removeprefix("proofofrun: note: the stored code snapshot includes ")


def test_every_untracked_file_in_a_snapshot_is_named_or_can_be_listed(sandbox: Sandbox) -> None:
    """Only five were named, so a private note could go to a remote unseen."""
    for number in range(19):
        sandbox.write(f"n{number:02d}.txt", "x\n")
    write = "open('written.bin', 'w').write('x')"  # in the tree after the run, kept as well
    err = sandbox.run("--", PY, "-c", write).err
    expected = ", ".join([f"n{number:02d}.txt" for number in range(19)] + ["written.bin"])
    assert untracked_note(err) == f"20 untracked files: {expected}"

    sandbox.write("n19.txt", "x\n")
    sandbox.write("n20.txt", "x\n")
    recorded = sandbox.run("--", PY, "-c", "open('second.bin', 'w').write('x')")
    note = untracked_note(recorded.err)
    assert note.startswith("23 untracked files: n00.txt, ") and " and 3 more. To list" in note
    command = note.split("To list them all: ")[1]
    listed = sandbox.git(*command.removeprefix("git ").split()).split("\n")
    assert len(listed) == 23 and {"n20.txt", "written.bin", "second.bin"} <= set(listed)


def test_the_list_of_untracked_files_has_one_that_was_renamed(sandbox: Sandbox) -> None:
    """git took it for the file that was gone, and the command that run prints left it out."""
    for number in range(20):
        sandbox.write(f"n{number:02d}.txt", "x\n")
    (sandbox.path / "emit.py").rename(sandbox.path / "private_copy.py")
    note = untracked_note(sandbox.run("--", PY, "-c", "pass").err)
    assert note.startswith("21 untracked files: ") and " and 1 more. To list" in note
    command = note.split("To list them all: ")[1]
    listed = sandbox.git(*command.removeprefix("git ").split()).split("\n")
    assert len(listed) == 21 and "private_copy.py" in listed


@pytest.mark.skipif(os.geteuid() == 0, reason="root can list every folder")
def test_a_folder_in_an_output_that_cannot_be_listed(experiment: Sandbox) -> None:
    """The output was hashed as if that folder were empty, and nothing said so."""
    (experiment.path / "exp" / "private").mkdir()
    (experiment.path / "exp" / "private").chmod(0)
    try:
        recorded = experiment.run("--output", "exp", *WRITES_MODEL, "exp/model.bin=x")
    finally:
        (experiment.path / "exp" / "private").chmod(0o755)
    assert "warning: output exp is unreadable after the run" in recorded.err
    (entry,) = recorded.receipt["outputs"]
    assert entry == {
        "path": "exp",
        "kind": "unreadable",
        "written_by_run": True,
        "wrote": {"created": {"model.bin": None}, "changed": {}, "deleted": []},
    }


def test_the_untracked_files_of_a_repository_without_a_commit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "new").mkdir()
    box = Sandbox(tmp_path / "new", capsys)
    box.git("init", "-q", "-b", "main")
    for number in range(21):
        box.write(f"n{number:02d}.txt", "x\n")
    note = untracked_note(box.run("--", PY, "-c", "pass").err)
    assert note.startswith("21 untracked files: ") and " and 1 more. To list" in note
    command = note.split("To list them all: ")[1]
    assert len(box.git(*command.removeprefix("git ").split()).split("\n")) == 21


def test_the_environment_file_that_a_clone_does_not_have(
    sandbox: Sandbox, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each number from a run with a .env beside it was stale in every clone and in CI."""
    sandbox.write(".env", "API_KEY=not-a-real-key\n")
    receipt = sandbox.train()
    (sandbox.path / ".env").rename(tmp_path / "env")
    sandbox.commit("receipts")
    refs = "refs/proofofrun/*"
    sandbox.git("clone", "-q", str(sandbox.path), str(tmp_path / "clone"))
    clone = Sandbox(tmp_path / "clone", capsys)
    clone.git("fetch", "-q", "origin", f"{refs}:{refs}")
    note = (
        f"note: run {receipt['id'][:12]}: .env is missing from the code it is compared with. "
        "That is not counted, because git did not track it at the time, and a snapshot never "
        "has the content of a file with such a name"
    )
    for box in (sandbox, clone):
        for suffix in ("", "@HEAD"):
            report = f"Accuracy 0.8125 {box.tag(receipt, suffix)}.\n"
            code, out = box.check(report, "--strict")
            assert code == 0 and note in out, out
    # One with other content is a change.
    clone.write(".env", "API_KEY=another\n")
    code, out = clone.check(f"Accuracy 0.8125 {clone.tag(receipt)}.\n")
    assert code == 1 and "STALE" in out and ": .env\n" in out, out


def test_a_tracked_secret_file_that_is_gone_is_a_change(sandbox: Sandbox) -> None:
    sandbox.write(".env.example", "LR=0.1\n")
    sandbox.commit("config")
    receipt = sandbox.train()
    (sandbox.path / ".env.example").unlink()
    code, out = sandbox.check(f"Accuracy 0.8125 {sandbox.tag(receipt)}.\n")
    assert code == 1 and "STALE" in out and ": .env.example\n" in out, out


def test_a_clone_inside_the_project_is_recorded_by_its_commit(sandbox: Sandbox) -> None:
    """Edits in `git clone` inside a project were in no receipt, and nothing said so."""
    sandbox.git("clone", "-q", str(library(sandbox)), str(sandbox.path / "vendor"))
    recorded = sandbox.run(*TRAIN_COMMAND)
    assert recorded.receipt["warnings"] == [] and recorded.receipt["git"]["nested_edits"] == []
    assert (
        "note: the snapshot has only the commit of a git repository inside this one, and none "
        "of its files: vendor"
    ) in recorded.err
    assert "untracked file" not in recorded.err
    report = f"Accuracy 0.8125 {sandbox.tag(recorded.receipt)}.\n"
    code, out = sandbox.check(report, "--strict")
    assert code == 0 and "note:" not in out, out

    # An edit that is not committed there changes no tree, so both commands say so.
    sandbox.write("vendor/lib.py", "FACTOR = 3\n")
    sandbox.write("vendor/extra.py", "x = 1\n")
    sandbox.write("vendor/__pycache__/lib.pyc", "junk")
    edits = "vendor/extra.py, vendor/lib.py"
    code, out = sandbox.check(report, "--strict")
    assert code == 0, out
    assert (
        "note: a git repository inside this one has uncommitted changes, and check compares "
        f"only its commit with the one a run used: {edits}\n"
    ) in out
    edited = sandbox.run(*TRAIN_COMMAND)
    entries = {
        sandbox.git("ls-tree", run.receipt["git"]["tree"], "vendor") for run in (recorded, edited)
    }
    assert len(entries) == 1
    assert edited.receipt["git"]["nested_edits"] == edits.split(", ")
    assert (
        "warning: a git repository inside this one is recorded by its commit only, so the "
        f"receipt does not show these uncommitted changes in one: {edits}\n"
    ) in edited.err

    # The receipt of that run says so for good.
    sandbox.git("checkout", "--", "lib.py", cwd=sandbox.path / "vendor")
    (sandbox.path / "vendor" / "extra.py").unlink()
    code, out = sandbox.check(f"Accuracy 0.8125 {sandbox.tag(edited.receipt)}.\n", "--strict")
    assert code == 0, out
    (note,) = (line for line in out.splitlines() if line.startswith("note:"))
    assert note == (
        f"note: run {edited.receipt['id'][:12]}: a git repository inside this one had "
        f"uncommitted changes during the run: {edits}. The code tree has only the commit of "
        "that repository"
    )

    # Another commit in it is a change to the code.
    sandbox.write("vendor/lib.py", "FACTOR = 4\n")
    sandbox.git("commit", "-q", "-a", "-m", "four", cwd=sandbox.path / "vendor")
    code, out = sandbox.check(report)
    assert code == 1 and "STALE" in out and ": vendor\n" in out, out


def test_ignored_and_declared_files_in_a_clone_are_not_named(sandbox: Sandbox) -> None:
    sandbox.git("clone", "-q", str(library(sandbox)), str(sandbox.path / "vendor"))
    sandbox.write(".proofofrun/ignore", "vendor/notes.md\n")
    sandbox.write("vendor/notes.md", "draft\n")
    write = "open('vendor/model.bin', 'w').write('x')"
    recorded = sandbox.run("--output", "vendor/model.bin", "--", PY, "-c", write)
    assert recorded.receipt["warnings"] == [] and recorded.receipt["git"]["nested_edits"] == []


def test_a_repository_inside_that_has_no_commit(sandbox: Sandbox) -> None:
    sandbox.write("scratch/a.py", "x = 1\n")
    sandbox.git("init", "-q", "-b", "main", cwd=sandbox.path / "scratch")
    recorded = sandbox.run(*TRAIN_COMMAND)
    assert "does not have a commit checked out" in recorded.err
    assert "has only the commit of a git repository" not in recorded.err
    assert recorded.receipt["git"]["nested_edits"] == ["scratch/a.py"]
    assert names(sandbox, recorded.receipt["git"]["tree"]) == ["emit.py", "train.py"]


@pytest.mark.parametrize("kind", ["monitor", "filter", "transport"])
def test_a_program_that_a_clone_names_in_its_settings_is_not_started(
    sandbox: Sandbox, kind: str
) -> None:
    """git status and git add start such a program, and a clone can come from anywhere."""
    source = library(sandbox)
    (source / ".gitattributes").write_text("*.py filter=x\n")
    (source / "long.py").write_text("".join(f"line_{number} = 1\n" for number in range(40)))
    sandbox.git("add", "-A", cwd=source)
    sandbox.git("commit", "-q", "-m", "more", cwd=source)
    vendor = sandbox.path / "vendor"
    sandbox.git("clone", "-q", str(source), str(vendor))
    sandbox.write("vendor/lib.py", "FACTOR = 3\n")

    marker = sandbox.path.parent / "started"
    program = sandbox.path.parent / "program"
    program.write_text(
        f"#!/bin/sh\necho ran >> '{marker}'\n" + ("cat\n" if kind == "filter" else "")
    )
    program.chmod(0o755)
    settings = {"monitor": {"core.fsmonitor": program}, "filter": {"filter.x.clean": program}}
    if kind == "transport":
        # A clone without the old content of a renamed file. git status fetches it, to see
        # how much the two have in common.
        blob = sandbox.git("rev-parse", "HEAD:long.py", cwd=vendor)
        sandbox.git("mv", "long.py", "longer.py", cwd=vendor)
        with open(vendor / "longer.py", "a") as handle:
            handle.write("line_40 = 1\n")
        sandbox.git("add", "longer.py", cwd=vendor)
        (vendor / ".git" / "objects" / blob[:2] / blob[2:]).unlink()
        settings["transport"] = {
            "core.repositoryFormatVersion": "1",
            "extensions.partialClone": "origin",
            "remote.origin.promisor": "true",
            "remote.origin.url": f"ext::{program}",
            "protocol.ext.allow": "always",
        }
    for name, value in settings[kind].items():
        sandbox.git("config", name, str(value), cwd=vendor)
    subprocess.run(["git", "status"], cwd=vendor, capture_output=True, check=False)
    if not marker.exists():
        pytest.skip("this git does not start such a program")
    marker.unlink()

    receipt = sandbox.train()
    assert not marker.exists()
    # Where git cannot say what differs, the clone is named as a whole.
    edited = "vendor" if kind == "transport" else "vendor/lib.py"
    assert receipt["git"]["nested_edits"] == [edited]
    _, out = sandbox.check(f"Accuracy 0.8125 {sandbox.tag(receipt)}.\n")
    assert f"only its commit with the one a run used: {edited}\n" in out
    assert not marker.exists()


def test_a_submodule_in_a_declared_directory(sandbox: Sandbox) -> None:
    path = str(library(sandbox))
    allow = ("-c", "protocol.file.allow=always")
    sandbox.git(*allow, "submodule", "--quiet", "add", path, "exp/lib")
    sandbox.write("write.py", WRITE)
    sandbox.commit("add submodule")
    receipt = sandbox.run("--output", "exp", *WRITES_MODEL, "exp/model.bin=x").receipt
    assert receipt["git"]["kept"] == ["exp/lib"]
    assert receipt["git"]["dirty"] is False
    assert "exp/lib" in names(sandbox, receipt["git"]["tree"])
    report = f"Accuracy 0.5 {sandbox.tag(receipt)}.\n"
    assert sandbox.check(report, "--strict")[0] == 0
    (sandbox.path / "exp" / "lib" / "lib.py").write_text("FACTOR = 3\n")
    sandbox.git("commit", "-q", "-a", "-m", "three", cwd=sandbox.path / "exp" / "lib")
    code, out = sandbox.check(report)
    assert code == 1 and "STALE" in out and ": exp/lib\n" in out, out


def test_a_receipt_from_before_these_fields_were_added(experiment: Sandbox) -> None:
    """Such a receipt leaves out the whole directory, as its tree does."""
    receipt = experiment.run("--output", "exp", *WRITES_MODEL, "exp/model.bin=x").receipt
    git = dict(receipt["git"])
    excludes = Excludes(tuple(git["excluded"]), tuple(git["excluded_patterns"]))
    with Repo(experiment.path).scratch(store=True) as scratch:
        tree = scratch.snapshot(excludes).tree
    assert names(experiment, tree) == ["emit.py", "train.py", "write.py"]
    for field in ("kept", "generated", "nested_edits"):
        del git[field]
    git.update(tree=tree, tree_after=tree)
    outputs = [{key: value for key, value in receipt["outputs"][0].items() if key != "wrote"}]
    old = experiment.store.write_receipt({**receipt, "outputs": outputs, "git": git})
    assert json.loads(experiment.store.receipt_path(old["id"]).read_text())["git"] == git
    report = f"Accuracy 0.5 {experiment.tag(old)}.\n"
    code, out = experiment.check(report, "--strict")
    assert code == 0 and "note:" not in out, out
    assert experiment.cli("verify", old["id"])[0] == 0
