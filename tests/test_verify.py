"""`proofofrun verify`: does what a receipt recorded still hold on disk?"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import unicodedata
from pathlib import Path
from typing import Any

import pytest

from conftest import PY, TRAIN, WRITE, Sandbox, library
from proofofrun import record, verify
from proofofrun.outputs import files_written

REFSPEC = "refs/proofofrun/*:refs/proofofrun/*"


def test_a_fresh_receipt_verifies(sandbox: Sandbox) -> None:
    sandbox.write("data.csv", "a\n1\n")
    sandbox.commit()
    receipt = sandbox.train("--input", "data.csv")
    code, out, _ = sandbox.cli("verify", receipt["id"])
    assert code == 0
    assert out.splitlines() == [
        f"receipt {receipt['id'][:12]}  {PY} train.py",
        "  ok    the receipt matches its id",
        "  ok    log (16 bytes)",
        "  ok    input data.csv",
        "  ok    results file results.json",
        f"  ok    code tree {receipt['git']['tree'][:10]} is stored in this repository",
        "  note  the working tree still matches that code tree",
        "  note  the Python environment still matches the one recorded",
        "OK  1 receipt verified",
    ]


def test_verify_reads_the_results_file_again(sandbox: Sandbox) -> None:
    """A receipt whose numbers were edited, and its id computed again."""
    receipt = dict(sandbox.train())
    path = sandbox.store.receipt_path(receipt["id"])
    del receipt["id"]
    receipt["metrics"] = [dict(receipt["metrics"][0])]
    receipt["metrics"][0]["values"] = {**receipt["metrics"][0]["values"], "accuracy": "0.9125"}
    path.unlink()
    forged = sandbox.store.write_receipt(receipt)
    code, out, _ = sandbox.cli("verify", forged["id"])
    assert code == 1
    assert (
        "  FAIL  results file results.json has the recorded hash, but the receipt lists other "
        "numbers: accuracy is 0.9125 in the receipt, 0.8125 in the file"
    ) in out.splitlines()


def test_a_results_file_that_the_run_could_not_read(
    sandbox: Sandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another Python version says what is wrong in other words, and verify failed for that."""

    def verified(*loaded: Any) -> tuple[int, str]:
        monkeypatch.setattr("proofofrun.verify.load_metrics", lambda path: loaded)
        return sandbox.cli("verify")[:2]

    (results,) = sandbox.emit('{"accuracy": 0.9,}').receipt["metrics"]
    assert results["values"] == {} and results["error"].startswith("not valid JSON (")
    for error in (results["error"], "not valid JSON (in other words)"):
        code, out = verified(None, [error])
        assert code == 0 and "  ok    results file results.json\n" in out, out
    code, out = verified({"accuracy": "0.9"}, [])
    assert code == 0
    assert (
        "  note  results file results.json is as the run left it, but the receipt has none of its "
        f"numbers: {results['error']}\n"
    ) in out
    # If the receipt has numbers, the file has to have them.
    sandbox.emit('{"accuracy": 0.9}')
    code, out = verified(None, ["not valid JSON"])
    assert code == 1
    assert "  FAIL  results file results.json cannot be read now: not valid JSON\n" in out


def test_every_receipt_is_verified_by_default(sandbox: Sandbox) -> None:
    code, _, err = sandbox.cli("verify")
    assert code == 2 and "no receipts in" in err
    sandbox.train()
    sandbox.train()
    code, out, _ = sandbox.cli("verify")
    assert code == 0 and out.rstrip().endswith("OK  2 receipts verified")


def test_receipts_are_verified_oldest_first(sandbox: Sandbox) -> None:
    ids = [sandbox.train()["id"]]
    while ids == sorted(ids):  # until the order of the file names is not the order in time
        ids.append(sandbox.train()["id"])
        assert len(ids) < 12
    code, out, _ = sandbox.cli("verify")
    assert code == 0
    shown = [line.split()[1] for line in out.splitlines() if line.startswith("receipt ")]
    assert shown == [identifier[:12] for identifier in ids]
    code, listing, _ = sandbox.cli("list")
    assert [line.split()[0] for line in listing.splitlines()] == shown

    # A file that is no longer a valid receipt is reported after the others.
    broken = sandbox.store.receipt_path(ids[0])
    broken.write_text("{}")
    code, out, _ = sandbox.cli("verify")
    assert code == 1
    headers = [line for line in out.splitlines() if line.startswith("receipt ")]
    assert [line.split()[1] for line in headers[:-1]] == [identifier[:12] for identifier in ids[1:]]
    assert headers[-1].endswith(broken.name)
    assert f"FAILED  1 of {len(ids)} receipts did not verify" in out


def test_an_edited_receipt_fails(sandbox: Sandbox) -> None:
    receipt = sandbox.train()
    path = sandbox.store.receipt_path(receipt["id"])
    path.write_text(path.read_text().replace('"0.8125"', '"0.9125"'))
    code, out, _ = sandbox.cli("verify", receipt["id"][:12])
    assert code == 1
    assert "FAIL  " in out and "content does not match its id" in out
    assert "FAILED  1 of 1 receipt did not verify" in out
    code, out, _ = sandbox.cli("verify")
    assert code == 1


def test_an_edited_or_missing_log_fails(sandbox: Sandbox) -> None:
    receipt = sandbox.train()
    log = sandbox.store.log_path(receipt["log"]["sha256"])
    log.write_text("accuracy 0.9999\n")
    code, out, _ = sandbox.cli("verify")
    assert code == 1 and "FAIL  the log has changed since the run" in out
    log.unlink()
    code, out, _ = sandbox.cli("verify")
    assert code == 1 and "FAIL  the log is missing from the store" in out


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read any file")
def test_a_log_and_a_report_that_cannot_be_read(sandbox: Sandbox) -> None:
    """Both commands ended with a traceback."""
    log = sandbox.store.log_path(sandbox.train()["log"]["sha256"])
    report = sandbox.write("report.md", "Accuracy 0.8125.\n")
    for path in (log, report):
        path.chmod(0)
    try:
        verified, checked = sandbox.cli("verify"), sandbox.cli("check", "report.md")
    finally:
        for path in (log, report):
            path.chmod(0o644)
    assert verified[0] == 1 and "FAIL  the log cannot be read: Permission denied" in verified[1]
    assert checked == (2, "", f"proofofrun: {report}: Permission denied\n")


def test_git_status_in_a_declared_clone_does_not_change_it(sandbox: Sandbox) -> None:
    """git status writes the index of the clone, and verify said that the input had changed."""
    vendor = sandbox.path / "vendor"
    sandbox.git("clone", "-q", str(library(sandbox)), str(vendor))
    sandbox.run("--input", "vendor", "--", PY, "-c", "pass")
    index = (vendor / ".git" / "index").read_bytes()
    os.utime(vendor / "lib.py", (10**9, 10**9))
    sandbox.git("status", cwd=vendor)
    assert (vendor / ".git" / "index").read_bytes() != index
    code, out, _ = sandbox.cli("verify")
    assert code == 0 and "ok    input vendor" in out, out
    sandbox.write("vendor/lib.py", "FACTOR = 3\n")
    code, out, _ = sandbox.cli("verify")
    assert code == 1 and "FAIL  input vendor has changed since the run started" in out, out


def test_a_changed_input_fails(sandbox: Sandbox) -> None:
    sandbox.write("data/train.csv", "a,b\n1,2\n")
    sandbox.write("data/test.csv", "a,b\n3,4\n")
    sandbox.commit()
    sandbox.run("--input", "data", "--input", "later.txt", "--", PY, "-c", "pass")
    code, out, _ = sandbox.cli("verify")
    assert code == 0
    assert "ok    input data" in out
    assert "note  input later.txt was missing when the run started" in out

    sandbox.write("data/test.csv", "a,b\n3,5\n")
    code, out, _ = sandbox.cli("verify")
    since = "FAIL  input data has changed since the run started: "
    assert code == 1 and f"{since}data/test.csv\n" in out
    sandbox.write("data/test.csv", "a,b\n3,4\n")
    assert sandbox.cli("verify")[0] == 0
    (sandbox.path / "data" / "test.csv").rename(sandbox.path / "data" / "renamed.csv")
    code, out, _ = sandbox.cli("verify")
    assert code == 1 and f"{since}data/renamed.csv, data/test.csv\n" in out


WRITES = """\
import pathlib, sys
for name in sys.argv[1:]:
    path = pathlib.Path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("written\\n")
"""


@pytest.fixture
def cleaning(sandbox: Sandbox) -> Sandbox:
    """A project whose script writes into the folder that it reads."""
    sandbox.write("write.py", WRITES)
    sandbox.write("data/raw.csv", "a,b\n1,2\n")
    sandbox.commit("cleaning")
    return sandbox


@pytest.mark.parametrize("linked", [False, True])
def test_an_output_in_an_input_folder(cleaning: Sandbox, linked: bool) -> None:
    """verify failed right after the run, because the run had written its output there."""
    if linked:
        (cleaning.path / "data").rename(cleaning.path.parent / "elsewhere")
        (cleaning.path / "data").symlink_to(cleaning.path.parent / "elsewhere")
    options = ("-i", "data", "-i", "data/raw.csv", "-o", "data/clean.csv", "-o", "data/fig")
    command = ("--", PY, "write.py", "data/clean.csv", "data/fig/a.txt", "r.json")
    first = cleaning.run(*options, "-m", "r.json", *command)
    assert "changed while" not in first.err
    folder, _ = first.receipt["inputs"]
    assert folder["without"] == ["clean.csv", "fig"] and folder["files"] == 1
    code, out, _ = cleaning.cli("verify")
    assert code == 0 and "ok    input data\n" in out, out
    _, out, _ = cleaning.cli("show", first.receipt["id"])
    assert f"data  (dir, sha256 {folder['sha256'][:12]}, without clean.csv, fig)" in out
    # In the next run the output is there from the start. The input is the same.
    again = cleaning.run(*options, *command).receipt["inputs"]
    assert again[0]["listing"] == folder["listing"]
    assert [entry["sha256"] for entry in again] == [
        entry["sha256"] for entry in first.receipt["inputs"]
    ]
    # All else in the folder still counts, also what the hash of the first run did not have.
    cleaning.write("data/fig.txt", "x")
    code, out, _ = cleaning.cli("verify", first.receipt["id"])
    assert code == 1
    assert "FAIL  input data has changed since the run started: data/fig.txt\n" in out


@pytest.mark.skipif(sys.platform != "darwin", reason="elsewhere these are two names")
@pytest.mark.parametrize("forms", [("NFC", "NFD"), ("NFD", "NFC")])
def test_an_output_in_an_input_folder_with_an_accent(
    cleaning: Sandbox, forms: tuple[str, str]
) -> None:
    """With the accent in one form on the disk and in the other one in the option, the output
    belonged to the input, so verify failed right after the run."""
    typed, written = (unicodedata.normalize(form, "data/r\u00e9sum\u00e9.csv") for form in forms)
    recorded = cleaning.run("-i", "data", "-o", typed, "--", PY, "write.py", written).receipt
    assert recorded["warnings"] == [] and recorded["inputs"][0]["files"] == 1
    assert about(cleaning) == ["ok    input data", f"ok    output {recorded['outputs'][0]['path']}"]


def test_an_input_that_changes_while_the_command_runs(cleaning: Sandbox) -> None:
    """Only verify said so, with words that blamed something after the run."""

    def warned(declared: str, *names: str) -> list[str]:
        recorded = cleaning.run("-i", declared, "--", PY, "write.py", *names)
        found = [text for text in recorded.receipt["warnings"] if text.startswith("input ")]
        assert all(f"proofofrun: warning: {text}\n" in recorded.err for text in found)
        return found

    it = "and verify will report that. If the command writes it, declare it with --output as well"
    assert warned("data", "data/cache.bin") == [
        f"input data changed while the command ran (data/cache.bin), {it}"
    ]
    assert warned("data", "data/raw.csv", "data/b") == [
        "input data changed while the command ran (data/b, data/raw.csv), "
        + it.replace(" it,", " them,").replace(" it ", " them ")
    ]
    (many,) = warned("data", *(f"data/{number}" for number in range(9)))
    assert many.startswith("input data changed while the command ran (9 files in it), and ")
    cleaning.write("data/raw.csv", "a,b\n1,2\n")
    assert warned("data/raw.csv", "data/raw.csv") == [
        f"input data/raw.csv changed while the command ran, {it}"
    ]
    # The files are what they were, and only their times are new.
    assert warned("data/raw.csv", "data/raw.csv") == warned("data", "data/raw.csv") == []


def test_an_input_that_changes_and_is_put_back(cleaning: Sandbox) -> None:
    """The run can have read what was there meanwhile, but verify found nothing wrong."""
    raw = (cleaning.path / "data/raw.csv").read_text(encoding="utf-8")
    # The command stands for somebody who edits the file while another one runs.
    edit = ("--", PY, "write.py", "data/raw.csv")
    alone = cleaning.run("-i", "data/raw.csv", *edit).receipt
    cleaning.write("data/raw.csv", raw)
    folder = cleaning.run("-i", "data", *edit, "data/new").receipt
    cleaning.write("data/raw.csv", raw)
    (cleaning.path / "data/new").unlink()
    assert alone["inputs"][0]["changed_during_run"] == ["data/raw.csv"]
    assert folder["inputs"][0]["changed_during_run"] == ["data/raw.csv"]
    assert folder["inputs"][0]["added_during_run"] == ["data/new"]
    assert about(cleaning, alone["id"]) == [
        "FAIL  input data/raw.csv changed while the command ran"
    ]
    assert about(cleaning, folder["id"]) == [
        "FAIL  input data changed while the command ran: data/new, data/raw.csv"
    ]


STARTS_ANOTHER = """\
import subprocess, sys
from pathlib import Path

def other():
    subprocess.run(sys.argv[1:], check=True)

"""


def around(
    sandbox: Sandbox, options: tuple[str, ...], code: str, *inner: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Record a run with this ``code``, in which ``other()`` records another one.

    Returns the receipts of both.
    """
    before = {receipt["id"] for receipt in sandbox.store.load_all()[0]}
    command = (PY, "-c", STARTS_ANOTHER + code, PY, "-m", "proofofrun", "run", *inner)
    assert sandbox.cli("run", *options, "--", *command)[0] == 0
    outer, other = (
        receipt for receipt in sandbox.store.load_all()[0] if receipt["id"] not in before
    )
    assert outer["started_at"] < other["started_at"] < other["ended_at"] < outer["ended_at"]
    return outer, other


SAME = "note  input data is what it was when the run started"


def test_an_input_that_is_written_again_while_another_run_adds_a_file(cleaning: Sandbox) -> None:
    """verify said that the first had changed, and that the other run had rewritten it."""
    adds = ("-o", "data", "--", PY, "write.py")
    code = "raw = Path('data/raw.csv'); raw.write_bytes(raw.read_bytes()); other()"
    outer, other = around(cleaning, ("-i", "data"), code, *adds, "data/a")
    assert outer["inputs"][0]["added_during_run"] == ["data/a"]
    assert "changed_during_run" not in outer["inputs"][0]
    assert about(cleaning, outer["id"]) == [
        f"{SAME}, except for files that other runs added: data/a (run {other['id'][:12]})"
    ]
    code = "Path('data/raw.csv').write_bytes(b'x'); other()"
    outer, _ = around(cleaning, ("-i", "data"), code, *adds, "data/b")
    assert outer["inputs"][0]["changed_during_run"] == ["data/raw.csv"]
    assert outer["inputs"][0]["added_during_run"] == ["data/b"]
    assert about(cleaning, outer["id"]) == [
        "FAIL  input data changed while the command ran: data/raw.csv"
    ]


def test_an_input_that_one_run_changes_and_another_puts_back(cleaning: Sandbox) -> None:
    """verify passed the run that had read it in between."""

    def writing(name: str, text: str) -> tuple[str, ...]:
        code = "import pathlib, sys; pathlib.Path(sys.argv[1]).write_text(sys.argv[2])"
        return ("-o", "data", "--", PY, "-c", code, name, text)

    raw = (cleaning.path / "data" / "raw.csv").read_text()
    read = around(cleaning, ("-i", "data"), "other()", *writing("data/raw.csv", "x"))[0]["id"]
    fails = ["FAIL  input data changed while the command ran: data/raw.csv"]
    assert about(cleaning, read) == fails
    cleaning.run(*writing("data/raw.csv", raw))
    assert about(cleaning, read) == fails

    # It cannot have missed a file that was not there when it started.
    outer, other = around(cleaning, ("-i", "data"), "other()", *writing("data/new", "x"))
    read, by = outer["id"], f"data/new (run {other['id'][:12]})"
    assert about(cleaning, read) == [f"{SAME}, except for files that other runs added: {by}"]
    cleaning.run("-o", "data", "--", "rm", "data/new")
    assert about(cleaning, read) == [
        f"{SAME}. Other runs added files meanwhile, and these are gone again"
    ]
    # Only a recorded run has this excuse, and only for a file that it made.
    read = around(
        cleaning,
        ("-i", "data"),
        "Path('data/late').write_text('x'); other()",
        *writing("data/late", "y"),
    )[0]["id"]
    assert about(cleaning, read) == ["FAIL  input data changed while the command ran: data/late"]


def test_another_run_that_writes_to_an_input_meanwhile(
    cleaning: Sandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In a sweep each run may add files to the folder that all of them read."""

    def meanwhile(read: str, written: str, *names: str) -> tuple[str, str]:
        """A run that goes on for longer than another one, which writes ``names``."""
        inner = ("-o", written, "--", PY, "write.py", *names)
        outer, other = around(cleaning, ("-i", read), "other()", *inner)
        assert outer["warnings"][0].startswith(f"input {read} changed while the command ran")
        return outer["id"], other["id"][:12]

    outer, other = meanwhile("data", "data/b", "data/b/x", "data/b/y")
    by = f"data/b/x (run {other}), data/b/y (run {other})"
    assert about(cleaning, outer) == [f"{SAME}, except for files that other runs added: {by}"]
    cleaning.write("data/b/y", "by hand")
    assert about(cleaning, outer) == [
        "FAIL  input data has changed since the run started: data/b/y"
    ]

    monkeypatch.setattr(record, "MAX_WROTE", 1)  # it names no files if there are more
    outer, _ = meanwhile("data", "data/c", "data/c/x", "data/c/y")
    assert about(cleaning, outer) == ["FAIL  input data changed while the command ran"]

    outer, other = meanwhile("data/raw.csv", "data/raw.csv", "data/raw.csv")
    assert about(cleaning, outer) == [
        f"FAIL  input data/raw.csv changed while the command ran; run {other} rewrote it"
    ]


def test_reading_a_folder_that_another_run_is_still_writing_to(cleaning: Sandbox) -> None:
    """An evaluation of the checkpoints so far. verify said that something had changed there."""
    code = "Path('data/1').touch(); other(); Path('data/2').touch()"
    outer, read = around(cleaning, ("-o", "data"), code, "-i", "data", "--", PY, "-c", "pass")
    assert list(read["inputs"][0]["listing"]) == ["1", "raw.csv"]
    added = f"data/2 (run {outer['id'][:12]})"
    assert about(cleaning, read["id"]) == [
        f"{SAME}, except for files that other runs added: {added}"
    ]
    cleaning.write("data/1", "by hand")
    since = "FAIL  input data has changed since the run started"
    assert about(cleaning, read["id"]) == [f"{since}: data/1"]

    # The other run adds a file while this one goes on.
    cleaning.write(".gitignore", "started\n")
    code = """
import time
inner = subprocess.Popen(sys.argv[1:])
while not Path("started").exists():
    time.sleep(0.02)
Path("data/late").touch()
assert inner.wait() == 0
"""
    waits = "from pathlib import Path; import time; Path('started').touch()\n"
    waits += "while not Path('data/late').exists(): time.sleep(0.02)"
    outer, read = around(cleaning, ("-o", "data"), code, "-i", "data", "--", PY, "-c", waits)
    assert read["inputs"][0]["added_during_run"] == ["data/late"]
    late = f"data/late (run {outer['id'][:12]})"
    assert about(cleaning, read["id"]) == [
        f"{SAME}, except for files that other runs added: {late}"
    ]

    # A private receipt has no list, so there is nothing that shows what was there before.
    code = "Path('data/3').touch(); other(); Path('data/4').touch()"
    private = ("--private", "-i", "data", "--", PY, "-c", "pass")
    outer, read = around(cleaning, ("-o", "data"), code, *private)
    by = ", ".join(f"data/{name} (run {outer['id'][:12]})" for name in "34")
    (line,) = about(cleaning, read["id"])
    assert line.startswith(f"{since} (sha256 was ")
    assert line.endswith(f"). Later runs wrote to it: {by}")


@pytest.mark.parametrize("step", ["look", "host_facts", "_wrote"])
def test_a_run_while_another_one_gets_ready_or_looks_at_its_files(
    cleaning: Sandbox, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    """Most short jobs that wrote to the folder that all of them read failed.

    Some ended before the command of another one started, and some started after it had ended.
    """
    real, others = getattr(record, step), []

    def slowly(*args: Any) -> Any:
        monkeypatch.setattr(record, step, real)
        others.append(cleaning.run("-o", "data/b", "--", PY, "write.py", "data/b").receipt["id"])
        return real(*args)

    monkeypatch.setattr(record, step, slowly)
    code = "import pathlib; pathlib.Path('data/a').touch(); pathlib.Path('r.json').write_text('12')"
    options = ("-i", "data", "-o", "data/a", "-m", "r.json")
    assert cleaning.cli("run", *options, "--", PY, "-c", code)[0] == 0
    first, other = cleaning.store.load_all()[0]
    if [other["id"]] != others:
        first, other = other, first
    note = f"{SAME}, except for files that other runs added: data/b (run {others[0][:12]})"
    # It can come before the files are hashed, before the command starts, or after its end.
    assert about(cleaning, first["id"])[0] == ("ok    input data" if step == "look" else note)
    assert first["ended_at"] < first["recorded_at"]
    if step == "_wrote":
        assert first["ended_at"] < other["started_at"] < other["ended_at"] < first["recorded_at"]
    code, out = cleaning.check(f"It has 12 rows {cleaning.tag(first)}.\n")
    assert code == 0, out


@pytest.mark.parametrize("declared", ["data", "data/late"])
def test_an_input_that_is_written_between_the_first_look_and_its_hash(
    cleaning: Sandbox, monkeypatch: pytest.MonkeyPatch, declared: str
) -> None:
    """verify said that it had changed, although the command found what the receipt says."""
    real, late = record.look, cleaning.path / "data" / "late"

    def put(text: str | None) -> None:
        late.unlink(missing_ok=True) if text is None else late.write_text(text)

    def slowly(*args: Any) -> Any:
        monkeypatch.setattr(record, "look", real)
        put(hashed)
        return real(*args)

    nothing, deletes = ((PY, "-c", code) for code in ("pass", "import os; os.unlink('data/late')"))
    writes = (PY, "write.py", "data/late")
    by_run = (PY, "-m", "proofofrun", "run", "-o", "data/late", "--", *writes)
    hashed: str | None
    for first, hashed, command, passes in (
        ("a part", "all of it", nothing, True),
        ("a part", "all of it", writes, False),
        ("a part", "all of it", by_run, False),
        ("a part", None, nothing, True),
        ("a part", None, writes, False),
        ("a part", None, by_run, True),
        (None, "all of it", nothing, True),
        (None, "all of it", deletes, False),
    ):
        if hashed is None and declared != "data":
            continue  # no file, no hash
        put(first)
        monkeypatch.setattr(record, "look", slowly)
        assert cleaning.cli("run", "-i", declared, "--", *command)[0] == 0
        receipts = [receipt for receipt in cleaning.store.load_all()[0] if receipt["inputs"]]
        receipt = max(receipts, key=lambda receipt: receipt["started_at"])
        if hashed is not None:
            put(hashed)  # verify also says so if it is as it was
        code = cleaning.cli("verify", receipt["id"])[0]
        assert (code == 0) is passes, (first, hashed, command, about(cleaning, receipt["id"]))


def test_a_run_that_starts_while_another_one_hashes_its_outputs(
    cleaning: Sandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first had seen everything else by then, but the second counted as going on with it.

    So a file that somebody had put into the input passed, and numbers that both runs came to
    did not.
    """
    real, late = record._left_by_run, cleaning.path / "data" / "late"
    writes = "from pathlib import Path; Path('out').touch(); Path('r.json').write_text('12')"

    def slowly(stored: str, *args: Any) -> Any:
        if stored == "out":
            monkeypatch.setattr(record, "_left_by_run", real)
            late.unlink(missing_ok=True)
            cleaning.run("-o", "data/late", "-m", "r.json", "--", PY, "-c", f"{writes}; {adds}")
        return real(stored, *args)

    for adds, passes in (("Path('data/raw.csv')", True), ("Path('data/late').touch()", False)):
        monkeypatch.setattr(record, "_left_by_run", slowly)
        options = ("-i", "data", "-o", "out", "-m", "r.json", "--", PY, "-c", f"{writes}; {adds}")
        assert cleaning.cli("run", *options)[0] == 0
        receipts = [receipt for receipt in cleaning.store.load_all()[0] if receipt["inputs"]]
        first = max(receipts, key=lambda receipt: receipt["started_at"])
        fails = "FAIL  input data changed while the command ran: data/late"
        assert (about(cleaning, first["id"])[0] == fails) is not passes
        code, out = cleaning.check(f"It has 12 rows {cleaning.tag(first)}.\n")
        assert code == (not passes) and ("CHANGED DURING RUN" in out) is not passes, out


def test_an_input_that_came_just_before_and_changed_during_the_run(
    cleaning: Sandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    """verify passed if the file was put back. Another run had added it before it was hashed."""
    real = record.look

    def slowly(*args: Any) -> Any:
        monkeypatch.setattr(record, "look", real)
        cleaning.run("-o", "data/b", "--", PY, "write.py", "data/b")
        return real(*args)

    monkeypatch.setattr(record, "look", slowly)
    code = "from pathlib import Path; Path('data/b').write_text('other')"
    assert cleaning.cli("run", "-i", "data", "--", PY, "-c", code)[0] == 0
    (read,) = (receipt for receipt in cleaning.store.load_all()[0] if receipt["inputs"])
    fails = "FAIL  input data changed while the command ran: data/b"
    cleaning.run("-o", "data/b", "--", PY, "write.py", "data/b")
    assert about(cleaning, read["id"])[0].startswith(fails)


def test_a_file_that_somebody_and_later_a_run_adds_to_an_input(cleaning: Sandbox) -> None:
    """verify and check took it for the work of the run, which had not started by then."""
    adds = "from pathlib import Path; Path('data/late').touch(); Path('r.json').write_text('12')"
    read = cleaning.run("-i", "data", "-m", "r.json", "--", PY, "-c", adds).receipt
    fails = "FAIL  input data changed while the command ran: data/late"
    report = f"It has 12 rows {cleaning.tag(read)}.\n"
    for again in (False, True):
        assert about(cleaning, read["id"])[0] == fails
        code, out = cleaning.check(report)
        assert code == 1 and "CHANGED DURING RUN  12" in out and "(data/late)" in out, out
        if not again:
            (cleaning.path / "data" / "late").unlink()
            cleaning.run("-o", "data/late", "--", PY, "write.py", "data/late")

    # If the run was going on by then, it can have made the file, unless it found it there.
    code = "other(); Path('r.json').write_text('13')"
    options = ("-i", "data", "-m", "r.json")
    for name, by_hand, declared in (
        *(("data/more", False, "data"), ("data/both", True, "data")),
        ("data/also", True, "data/also"),
    ):
        made = f"Path({name!r}).write_text('x'); " if by_hand else ""
        inner = ("-o", declared, "--", PY, "write.py", name)
        read = around(cleaning, options, made + code, *inner)[0]
        note = f"{SAME}, except for files that other runs added: {name}"
        shown = f"FAIL  input data changed while the command ran: {name}" if by_hand else note
        assert about(cleaning, read["id"])[0].startswith(shown)
        code_of_check, out = cleaning.check(f"It has 13 rows {cleaning.tag(read)}.\n")
        assert code_of_check == (1 if by_hand else 0), out
        assert (f"({name})" in out) is by_hand, out


def test_a_file_that_one_run_adds_and_another_one_rewrites_meanwhile(cleaning: Sandbox) -> None:
    """The second of them found it there, but it is the work of the first."""
    code = "other(); other(); Path('r.json').write_text('13')"
    inner = (PY, "-m", "proofofrun", "run", "-o", "data", "--", PY, "write.py", "data/more")
    command = (PY, "-c", STARTS_ANOTHER + code, *inner)
    assert cleaning.cli("run", "-i", "data", "-m", "r.json", "--", *command)[0] == 0
    (read,) = (receipt for receipt in cleaning.store.load_all()[0] if receipt["metrics"])
    added = f"{SAME}, except for files that other runs added: data/more"
    assert about(cleaning, read["id"])[0].startswith(added)
    status, out = cleaning.check(f"It has 13 rows {cleaning.tag(read)}.\n")
    assert status == 0, out


def test_an_input_that_later_runs_delete_and_make_anew(
    cleaning: Sandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    """verify named the same hash twice, and said that something else had changed as well."""
    makes = ("-o", "data", "--", PY, "write.py", "data/raw.csv")
    deletes = ("-o", "data", "--", "rm", "-r", "data")
    cleaning.run(*makes)
    adds = ("-o", "data/late", "--", PY, "write.py", "data/late")
    with monkeypatch.context() as patched:
        patched.setattr("proofofrun.outputs.MAX_OTHERS", 0)
        read = around(cleaning, ("-i", "data"), "other()", *adds)[0]
    (entry,) = read["inputs"]
    assert entry["listing"] is None and entry["added_during_run"] == ["data/late"]
    cleaning.run(*deletes)
    cleaning.run(*makes)
    assert about(cleaning, read["id"]) == [
        f"{SAME}. Other runs added files meanwhile, and these are gone again"
    ]
    # Which of the files were there before the folder was deleted? The receipts do not say.
    cleaning.run(*deletes)
    last = cleaning.run(*makes, "data/new").receipt["id"][:12]
    by = f"data/new (run {last}), data/raw.csv (run {last})"
    (line,) = about(cleaning, read["id"])
    assert line.startswith("FAIL  input data has changed since the run started (sha256 was ")
    assert line.endswith(f"). Later runs wrote to it: {by}")


@pytest.mark.parametrize("why", ["private", "too many files"])
def test_an_input_whose_files_the_receipt_does_not_list(
    cleaning: Sandbox, monkeypatch: pytest.MonkeyPatch, why: str
) -> None:
    """The receipts of later runs say which files they made, and there is a hash of the rest."""
    cleaning.write(".gitignore", "data/notes*\n")
    cleaning.write("data/notes-on-a-person.txt", "x")
    options = ("-i", "data", "--", PY, "-c", "pass")
    with monkeypatch.context() as patched:
        if why == "private":
            first = cleaning.run("--private", *options).receipt
        else:
            patched.setattr("proofofrun.outputs.MAX_OTHERS", 1)
            first = cleaning.run(*options).receipt
    assert first["inputs"][0]["listing"] is None and "notes" not in json.dumps(first)
    writes = ("-o", "data", "--", PY, "write.py")
    by = f"data/more (run {cleaning.run(*writes, 'data/more').receipt['id'][:12]})"
    same = [f"{SAME}, except for files that other runs added: {by}"]
    assert about(cleaning, first["id"]) == same

    def changed() -> str:
        (line,) = about(cleaning, first["id"])
        since, _, what = line.partition(" (sha256 was ")
        assert since == "FAIL  input data has changed since the run started"
        return what.partition(")")[2]

    cleaning.write("data/notes-on-a-person.txt", "by hand")
    assert changed() == (
        f". Later runs added files ({by}), and without them the hash differs as well"
    )
    cleaning.write("data/notes-on-a-person.txt", "x")
    assert about(cleaning, first["id"]) == same
    last = cleaning.run(*writes, "data/raw.csv").receipt["id"][:12]
    assert changed() == f". Later runs wrote to it: data/raw.csv (run {last})"


@pytest.mark.parametrize(
    ("read", "written"),
    [("data/raw.csv", "data/raw.csv"), ("data", "data"), ("data/raw.csv", "data")],
)
def test_an_input_that_the_run_updates(cleaning: Sandbox, read: str, written: str) -> None:
    """The receipt says itself that the run wrote there, so it is no failure of verify."""
    recorded = cleaning.run("-i", read, "-o", written, "--", PY, "write.py", "data/raw.csv")
    assert "warning: input" not in recorded.err and "without" not in recorded.receipt["inputs"][0]
    code, out, _ = cleaning.cli("verify")
    text = (
        f"note  input {read} is not what it was when the run started, because the run wrote to it"
    )
    assert code == 0 and f"{text} (output {written})\n" in out, out
    cleaning.write("data/raw.csv", "a,b\n3,4\n")
    code, out, _ = cleaning.cli("verify")
    what = ": data/raw.csv\n" if written == "data" else " (sha256 was "
    assert code == 1 and f"FAIL  output {written} has changed since the run{what}" in out, out


def test_an_input_that_the_run_only_says_it_updates(cleaning: Sandbox) -> None:
    """It declared the file as an output and did not write it. A later run did."""
    cleaning.run("-i", "data/raw.csv", "-o", "data/raw.csv", "--", PY, "-c", "pass")
    writes = ("-o", "data/raw.csv", "--", PY, "write.py", "data/raw.csv")
    later = cleaning.run(*writes).receipt["id"][:12]
    code, out, _ = cleaning.cli("verify")
    text = f"FAIL  input data/raw.csv has changed since the run started; run {later} rewrote it ("
    assert code == 1 and text in out, out


def about(sandbox: Sandbox, *receipts: str) -> list[str]:
    """What verify says about the declared files of these receipts, or of all."""
    out = sandbox.cli("verify", *receipts)[1]
    kinds = ("input", "output", "results file")
    return [line.strip() for line in out.splitlines() if line[8:].startswith(kinds)]


def test_an_input_beside_the_outputs_that_somebody_edits(cleaning: Sandbox) -> None:
    """verify said that the run had written it, although the receipt lists what the run wrote."""
    options = ("-i", "data/raw.csv", "-o", "data", "-m", "data/r.json", "--")
    first = cleaning.run(*options, PY, "write.py", "data/r.json").receipt
    assert first["inputs"][0]["written_by_run"] is False
    assert list(files_written(first["outputs"][0]) or ()) == ["r.json"]
    assert list(first["outputs"][0]["others"]) == ["raw.csv"]
    assert cleaning.cli("verify")[0] == 0
    cleaning.write("data/raw.csv", "a,b\n3,4\n")

    def judged() -> list[str]:
        assert cleaning.cli("verify", first["id"])[0] == 1
        return [line.partition(" (")[0] for line in about(cleaning, first["id"])]

    lost = [
        "FAIL  input data/raw.csv has changed since the run started",
        "FAIL  output data has changed since the run: data/raw.csv",
    ]
    assert judged() == [*lost, "ok    results file data/r.json"]
    # A later run does not account for the edit. It says itself that it did not write the file.
    cleaning.run(*options, PY, "-c", "open('data/r.json', 'w').write('{}')")
    assert judged()[:2] == lost


@pytest.mark.parametrize("read", ["data", "data/sub"])
def test_an_input_folder_that_the_run_writes_to(cleaning: Sandbox, read: str) -> None:
    """Whatever became of its files, verify said that the run had written there."""
    cleaning.write("data/sub/a.txt", "a")
    cleaning.write("data/sub/b.txt", "b")
    options = ("-i", read, "-o", "data", "--", PY, "write.py")
    recorded = cleaning.run(*options, "data/sub/b.txt")
    first = recorded.receipt["id"]
    assert ("note: input data/sub changed" in recorded.err) == (read == "data/sub")
    own = f"input {read} is not what it was when the run started, because the run wrote to it"
    assert about(cleaning, first) == [f"note  {own} (output data)", "ok    output data"]
    # A later run adds a file, and that is no change to what this one read.
    later = cleaning.run("-o", "data/sub/c.txt", "--", PY, "write.py", "data/sub/c.txt").receipt
    by = f"data/sub/c.txt (run {later['id'][:12]})"
    assert about(cleaning, first) == [
        f"note  {own} (output data). Later runs added files: {by}",
        f"note  output data is not as the run left it, because later runs wrote to it: {by}",
    ]
    # It rewrites one, and what this run read is gone.
    later = cleaning.run("-o", "data/sub/a.txt", "--", PY, "write.py", "data/sub/a.txt").receipt
    gone = f"data/sub/a.txt (run {later['id'][:12]})"
    text = f"FAIL  input {read} has changed since the run started: {gone}"
    assert about(cleaning, first)[0] == text
    # And one is edited by hand.
    cleaning.write("data/sub/a.txt", "by hand")
    assert about(cleaning, first) == [
        f"FAIL  input {read} has changed since the run started: data/sub/a.txt",
        "FAIL  output data has changed since the run: data/sub/a.txt",
    ]


def test_an_input_folder_with_an_output_that_the_run_did_not_write(cleaning: Sandbox) -> None:
    """The input does not cover it, so it is no file of the input that is gone."""
    cleaning.run("-o", "data/fig", "--", PY, "write.py", "data/fig/a.txt")
    options = ("-i", "data", "-o", "data", "-o", "data/fig", "--", PY, "write.py", "data/x")
    assert about(cleaning, cleaning.run(*options).receipt["id"]) == [
        "note  input data is not what it was when the run started, because the run wrote to it "
        "(output data)",
        "ok    output data",
        "ok    output data/fig",
    ]


def test_an_input_that_two_output_folders_cover(
    cleaning: Sandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The inner one tells more about it if the outer one has too many files to list."""
    monkeypatch.setattr("proofofrun.outputs.MAX_OTHERS", 1)
    cleaning.write("data/sub/a.txt", "a")
    options = ("-i", "data/sub", "-o", "data", "-o", "data/sub", "--", PY, "write.py")
    first = cleaning.run(*options, "data/sub/b.txt", "data/c.txt").receipt
    assert [entry["others"] is None for entry in first["outputs"]] == [True, False]
    lost = "FAIL  input data/sub has changed since the run started: data/sub/a.txt"
    cleaning.write("data/sub/a.txt", "by hand")
    assert about(cleaning, first["id"])[0] == lost
    # The list of the input is enough, if the one of the output is too long.
    options = ("-i", "data/sub", "-o", "data", "--", PY, "write.py")
    (cleaning.path / "data/sub/b.txt").unlink()
    first = cleaning.run(*options, "data/sub/b.txt").receipt
    assert list(first["inputs"][0]["listing"]) == ["a.txt"]
    assert first["outputs"][0]["others"] is None
    assert about(cleaning, first["id"])[0].startswith("note  input data/sub is not what it was ")
    cleaning.write("data/sub/a.txt", "by hand again")
    assert about(cleaning, first["id"])[0] == lost


def test_an_input_in_an_output_folder_that_changes_meanwhile(cleaning: Sandbox) -> None:
    """Nobody can tell whether the command wrote it, and run said nothing."""
    options = ("-i", "data/raw.csv", "-o", "data", "--", PY, "write.py")
    recorded = cleaning.run(*options, "data/raw.csv")
    assert recorded.receipt["inputs"][0]["written_by_run"] is True
    assert (
        "proofofrun: note: input data/raw.csv changed while the command ran. It is in a "
        "directory that was declared as output, so verify takes that for the work of the "
        "command, although somebody can have edited it meanwhile. If the command writes it, "
        "declare it with --output as well\n"
    ) in recorded.err
    assert not [text for text in recorded.receipt["warnings"] if "input" in text]
    _, out, _ = cleaning.cli("show", recorded.receipt["id"])
    assert ", written by this run as well)" in out
    cleaning.write("data/raw.csv", "a,b\n1,2\n")
    recorded = cleaning.run("-o", "data/raw.csv", *options, "data/raw.csv", "data/other")
    assert recorded.receipt["inputs"][0]["written_by_run"] is True
    assert "input" not in recorded.err


def test_an_input_that_is_edited_before_the_command_starts(
    cleaning: Sandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It is hashed first. The edit counted as the work of the command, which came later."""
    probe = record.probe_python

    def edit_meanwhile(*args: str) -> Any:
        cleaning.write("data/raw.csv", "a,b\n3,4\n")
        return probe(*args)

    monkeypatch.setattr(record, "probe_python", edit_meanwhile)
    options = ("-i", "data/raw.csv", "-i", "data", "-o", "data", "--", PY, "write.py")
    recorded = cleaning.run(*options, "data/r.json")
    assert [entry["written_by_run"] for entry in recorded.receipt["inputs"]] == [False, False]
    advice = "If the command writes it, declare it with --output as well"
    assert recorded.receipt["warnings"][:2] == [
        f"input data/raw.csv changed while the command ran, and verify will report that. {advice}",
        "input data changed while the command ran (data/raw.csv), and verify will report that. "
        f"{advice}",
    ]
    assert about(cleaning, recorded.receipt["id"]) == [
        "FAIL  input data/raw.csv changed while the command ran",
        "FAIL  input data changed while the command ran: data/raw.csv",
        "ok    output data",
    ]


AFTER = "note  output out is not as the run left it, because later runs wrote to it: "
CANNOT_TELL = (
    ". The receipt does not list every file there, so a change to another one would not show"
)


@pytest.mark.parametrize("why", ["private", "too many files"])
def test_files_that_the_run_left_alone_and_the_receipt_does_not_list(
    cleaning: Sandbox, monkeypatch: pytest.MonkeyPatch, why: str
) -> None:
    """Somebody edited one, and it passed as soon as a later run had put a file beside it."""
    cleaning.write(".gitignore", "out/\n")
    cleaning.write("out/notes-on-a-person.txt", "x")
    cleaning.write("out/b.txt", "x")
    options = ("-o", "out", "--", PY, "write.py")
    with monkeypatch.context() as patched:
        if why == "private":
            first = cleaning.run("--private", *options, "out/r.json").receipt
        else:
            patched.setattr("proofofrun.outputs.MAX_OTHERS", 1)
            first = cleaning.run(*options, "out/r.json").receipt
    (output,) = first["outputs"]
    assert list(output["wrote"]["created"]) == ["r.json"] and output["others"] is None
    assert "notes" not in json.dumps(first)
    later = cleaning.run(*options, "out/s.json").receipt
    assert "notes-on-a-person.txt" in later["outputs"][0]["others"]
    added = f"{AFTER}out/s.json (run {later['id'][:12]})"
    assert about(cleaning, first["id"]) == [added]
    # What the receipt does not list has to be as it was.
    cleaning.write("out/notes-on-a-person.txt", "by hand")
    changed = "FAIL  output out has changed since the run (sha256 was "
    assert about(cleaning, first["id"])[0].startswith(changed)
    cleaning.write("out/notes-on-a-person.txt", "x")
    assert about(cleaning, first["id"]) == [added]
    # Once a later run has replaced a file, the hash of the folder says nothing any more.
    cleaning.write("out/notes-on-a-person.txt", "by hand")
    last = cleaning.run(*options, "out/b.txt").receipt["id"][:12]
    by = f"out/b.txt (run {last}), out/s.json (run {later['id'][:12]})"
    assert about(cleaning, first["id"]) == [f"{AFTER}{by}{CANNOT_TELL}"]
    # What the run wrote itself is listed.
    cleaning.write("out/r.json", "by hand")
    lost = "FAIL  output out has changed since the run: out/r.json"
    assert about(cleaning, first["id"]) == [lost]


def test_two_private_runs_at_a_time_in_one_folder(cleaning: Sandbox) -> None:
    """verify failed for the first one to end, if the other one had put a file there before."""
    cleaning.write(".gitignore", "out/\n")
    code = "Path('out').mkdir(); Path('out/a').touch(); other(); Path('out/c').touch()"
    private = ("--private", "-o", "out", "--", PY, "write.py", "out/b")
    outer, first = around(cleaning, ("--private", "-o", "out"), code, *private)
    by = ", ".join(f"out/{name} (run {outer['id'][:12]})" for name in "ac")
    assert about(cleaning, first["id"]) == [f"{AFTER}{by}{CANNOT_TELL}"]


def test_a_private_run_and_later_a_new_file_and_an_old_one_as_it_was(cleaning: Sandbox) -> None:
    """The hash of the folder is the one from then without the first file and with the second."""
    cleaning.write(".gitignore", "out/\n")
    cleaning.write("out/old", "written\n")
    private = ("--private", "-o", "out", "--", PY, "write.py")
    code = "other(); Path('out/new').touch()"
    outer, first = around(cleaning, ("--private", "-o", "out"), code, *private, "out/b")
    cleaning.run(*private, "out/old")
    assert about(cleaning, first["id"]) == [f"{AFTER}out/new (run {outer['id'][:12]})"]


def test_a_private_run_and_a_new_file_that_a_later_run_only_rewrites(cleaning: Sandbox) -> None:
    """Somebody had put it there in between. The other files have the hash from then."""
    first = cleaning.run("--private", "-i", "data", "--", PY, "-c", "pass").receipt["id"]
    cleaning.write("data/new", "by hand")
    later = cleaning.run("-o", "data/new", "--", PY, "write.py", "data/new").receipt["id"]
    text = f"{SAME}, except for files that other runs added: data/new (run {later[:12]})"
    assert about(cleaning, first) == [text]


def test_an_edit_beside_a_folder_in_which_a_later_run_makes_a_file(cleaning: Sandbox) -> None:
    """The receipt does not list the file that was edited, and the later run did not write it."""
    cleaning.write(".gitignore", "out/\n")
    cleaning.write("out/old", "x")
    cleaning.write("out/sub/old", "x")
    private = ("--private", "-o", "out", "--", PY, "write.py", "out/a")
    first = cleaning.run(*private).receipt["id"]
    later = cleaning.run("-o", "out/sub", "--", PY, "write.py", "out/sub/new").receipt["id"]
    assert about(cleaning, first) == [f"{AFTER}out/sub/new (run {later[:12]})"]
    cleaning.write("out/old", "edited")
    assert about(cleaning, first)[0].startswith("FAIL  output out has changed since the run (")


def test_a_later_run_that_deletes_a_file_the_receipt_does_not_list(cleaning: Sandbox) -> None:
    cleaning.write(".gitignore", "out/\n")
    cleaning.write("out/old.txt", "x")
    private = ("--private", "-o", "out", "--", PY, "write.py", "out/r.json")
    first = cleaning.run(*private).receipt["id"]
    cleaning.run("-o", "out", "--", PY, "-c", "import os; os.unlink('out/old.txt')")
    text = AFTER.removesuffix(": ") + CANNOT_TELL
    assert about(cleaning, first) == [text]


def test_verify_reads_each_file_once(cleaning: Sandbox, monkeypatch: pytest.MonkeyPatch) -> None:
    """With one receipt per run of a sweep, it read the same data for each of them."""
    for number in range(3):
        cleaning.run("-i", "data", "--", PY, "-c", f"print({number})")
    seen: list[Path] = []
    look = verify.look

    def count(path: Path, without: tuple[str, ...] = ()) -> Any:
        seen.append(path)
        return look(path, without)

    monkeypatch.setattr(verify, "look", count)
    assert cleaning.cli("verify")[0] == 0
    assert seen == [cleaning.path / "data"]


def test_training_and_evaluating_in_one_folder(sandbox: Sandbox) -> None:
    """The run that wrote the model failed as soon as another had put its results there."""
    sandbox.write(".gitignore", "out/\n")
    sandbox.write("write.py", WRITE)
    sandbox.commit()
    (sandbox.path / "out").mkdir()

    def train(text: str) -> str:
        return sandbox.run("-o", "out", "--", PY, "write.py", f"out/model={text}").receipt["id"]

    def evaluate(number: str) -> str:
        options = ("-i", "out", "-m", "out/eval.json", "--", PY, "write.py")
        return sandbox.run(*options, f'out/eval.json={{"acc": {number}}}').receipt["id"]

    def wrote(**runs: str) -> str:
        return ", ".join(f"out/{n.replace('_', '.')} (run {r[:12]})" for n, r in runs.items())

    rewritten = "note  results file out/eval.json was rewritten by later run "
    first, one = train("one"), evaluate("0.1")
    assert about(sandbox, first) == [AFTER + wrote(eval_json=one)]
    assert about(sandbox, one) == ["ok    input out", "ok    results file out/eval.json"]
    two = evaluate("0.2")
    assert about(sandbox, first) == [AFTER + wrote(eval_json=two)]
    assert about(sandbox, one) == ["ok    input out", rewritten + two[:12]]
    second, three = train("two"), evaluate("0.3")
    assert about(sandbox, first) == [AFTER + wrote(eval_json=three, model=second)]
    assert about(sandbox, second) == [AFTER + wrote(eval_json=three)]
    # The model that the first two evaluations read is gone.
    for early in (one, two):
        assert about(sandbox, early) == [
            f"FAIL  input out has changed since the run started: {wrote(model=second)}",
            rewritten + three[:12],
        ]
    assert sandbox.cli("verify", first, second, three)[0] == 0
    # What a run deletes counts as well, and only in the folders that it declared.
    delete = "import os; os.unlink('out/eval.json')"
    last = sandbox.run("-o", "out", "--", PY, "-c", delete).receipt["id"]
    assert about(sandbox, second) == [AFTER + wrote(eval_json=last)]
    # Nobody but a run has an excuse.
    sandbox.write("out/model", "by hand")
    sandbox.write("out/notes.txt", "by hand")
    names = "out/model, out/notes.txt"
    assert about(sandbox, second) == [f"FAIL  output out has changed since the run: {names}"]


def test_more_files_than_a_receipt_lists(sandbox: Sandbox, monkeypatch: pytest.MonkeyPatch) -> None:
    """The hash of the folder still shows whether later runs did more than add files."""
    monkeypatch.setattr("proofofrun.outputs.MAX_WROTE", 2)
    sandbox.write("write.py", WRITES)
    sandbox.commit()
    many = [f"out/{name}" for name in "abc"]
    first = sandbox.run("-o", "out", "--", PY, "write.py", *many).receipt
    assert first["outputs"][0]["wrote"] is None and first["outputs"][0]["others"] is None
    first = first["id"]
    read = sandbox.run("-i", "out", "-o", "out", "--", PY, "write.py", "out/r.json").receipt["id"]
    later = sandbox.run("-m", "out/s.json", "--", PY, "write.py", "out/s.json").receipt["id"]
    by = [f"out/r.json (run {read[:12]})", f"out/s.json (run {later[:12]})"]
    assert about(sandbox, first) == [AFTER + ", ".join(by)]
    assert about(sandbox, read) == [
        "note  input out is not what it was when the run started, because the run wrote to it "
        f"(output out). Later runs added files: {by[1]}",
        AFTER + by[1],
    ]
    sandbox.write("out/a", "by hand")
    (line,) = about(sandbox, first)
    assert line.startswith("FAIL  output out has changed since the run (sha256 was ")
    assert about(sandbox, read) == [
        "FAIL  input out has changed since the run started: out/a",
        "FAIL  output out has changed since the run: out/a",
    ]
    # Another run leaves all of it the same way.
    sandbox.run("-o", "out", "--", PY, "write.py", *many)
    assert about(sandbox, first) == [AFTER + ", ".join(by)]
    # And one writes other content. It counts for any file there, and verify said that somebody
    # had changed them.
    sandbox.write("other.py", WRITES.replace("written", "other"))
    whole = sandbox.run("-o", "out", "--", PY, "other.py", *many).receipt["id"][:12]
    names = [f"{name} (run {whole})" for name in many]
    assert about(sandbox, first) == [f"{AFTER}{', '.join([*names, by[0]])} and 1 more{CANNOT_TELL}"]
    assert about(sandbox, read) == [
        f"FAIL  input out has changed since the run started: {', '.join(names)}",
        f"{AFTER}{', '.join([*names, by[1]])}",
    ]
    sandbox.write("out/a", "by hand")
    (line,) = about(sandbox, whole)
    assert line.startswith("FAIL  output out has changed since the run (sha256 was ")


@pytest.mark.parametrize("recorded", [True, False])
def test_a_step_that_is_run_again_with_the_same_result(cleaning: Sandbox, recorded: bool) -> None:
    """verify failed for the run that had read it, if there was a new file as well."""
    prepare = ("-o", "data", "--", PY, "write.py", "data/raw.csv")
    first = cleaning.run(*prepare).receipt["id"] if recorded else None
    cleaning.write("data/raw.csv", "written\n")  # as that run left it, or by hand
    read = cleaning.run("-i", "data", "--", PY, "-c", "pass").receipt["id"]
    again = cleaning.run(*prepare, "data/more.csv").receipt["id"]
    by = f"data/more.csv (run {again[:12]})"
    assert about(cleaning, read) == [f"{SAME}, except for files that other runs added: {by}"]
    if first is not None:
        assert about(cleaning, first) == [
            f"note  output data is not as the run left it, because later runs wrote to it: {by}"
        ]
    # With another result, what the run read is gone.
    other = "open('data/raw.csv', 'w').write('other')"
    last = cleaning.run("-o", "data", "--", PY, "-c", other).receipt["id"]
    assert about(cleaning, read) == [
        f"FAIL  input data has changed since the run started: data/raw.csv (run {last[:12]})"
    ]


DELETES = """\
import os, shutil, sys
for path in sys.argv[1:]:
    shutil.rmtree(path) if os.path.isdir(path) else os.unlink(path)
"""


@pytest.mark.parametrize(
    ("read", "wrote"),
    [
        ("data/raw.csv", "data"),
        ("data/raw.csv", "data/raw.csv"),
        ("data/sub", "data"),
        ("data", "data"),
        ("empty", "empty"),
    ],
)
def test_an_input_that_the_run_deletes(cleaning: Sandbox, read: str, wrote: str) -> None:
    """An archive that is unpacked and then deleted. verify said that the input was missing."""
    cleaning.write("data/sub/a.csv", "1")
    (cleaning.path / "empty").mkdir()
    recorded = cleaning.run("-i", read, "-o", wrote, "--", PY, "-c", DELETES, read)
    assert "changed_during_run" not in recorded.receipt["inputs"][0]
    text = (
        f"note  input {read} is not what it was when the run started, because the run wrote to it "
        f"(output {wrote})"
    )
    gone = f"note  output {wrote} was missing when the run ended"
    lines = about(cleaning, recorded.receipt["id"])
    assert lines == [text, f"ok    output {wrote}" if wrote != read else gone]
    assert cleaning.cli("verify")[0] == 0


@pytest.mark.parametrize("declared", ["out", "out/ck"])
def test_an_output_that_a_later_run_deletes(sandbox: Sandbox, declared: str) -> None:
    """A step that removes old checkpoints. verify said that the output was missing."""
    sandbox.write("write.py", WRITES)
    sandbox.commit()
    writes = ("--", PY, "write.py", "out/ck/a", "out/ck/b", "out/one.bin")
    first = sandbox.run("-o", "out/ck", "-o", "out/one.bin", *writes).receipt["id"]
    options = ("-o", "out") if declared == "out" else ("-o", "out/ck", "-o", "out/one.bin")
    delete = ("--", PY, "-c", DELETES, "out/ck", "out/one.bin")
    later = sandbox.run(*options, *delete).receipt["id"][:12]
    text = {
        "out": "is not as the run left it, because later runs wrote to it: "
        f"out/ck/a (run {later}), out/ck/b (run {later})",
        "out/ck": f"was deleted by later run {later}",
    }
    assert about(sandbox, first) == [
        f"note  output out/ck {text[declared]}",
        f"note  output out/one.bin was deleted by later run {later}",
    ]
    assert sandbox.cli("verify")[0] == 0
    # Somebody puts other files there.
    sandbox.write("out/ck/a", "by hand")
    sandbox.write("out/one.bin", "by hand")
    folder, file = about(sandbox, first)
    assert folder == "FAIL  output out/ck has changed since the run: out/ck/a"
    assert file.startswith("FAIL  output out/one.bin has changed since the run (sha256 was ")


def test_an_output_that_somebody_deletes(sandbox: Sandbox) -> None:
    sandbox.write("write.py", WRITES)
    sandbox.commit()
    writes = ("--", PY, "write.py", "out/ck/a", "out/one.bin")
    sandbox.run("-o", "out/ck", "-o", "out/one.bin", *writes)
    sandbox.run("-o", "out/other", "--", PY, "write.py", "out/other/a")
    shutil.rmtree(sandbox.path / "out" / "ck")
    (sandbox.path / "out" / "one.bin").unlink()
    assert about(sandbox) == [
        "FAIL  output out/ck is missing",
        "FAIL  output out/one.bin is missing",
        "ok    output out/other",
    ]


def test_results_behind_a_link(cleaning: Sandbox) -> None:
    """A folder on another disk. One run declares the link, and the next one a file in it."""
    disk = cleaning.path.parent / "disk"
    disk.mkdir()
    (cleaning.path / "results").symlink_to(disk)
    train = ("-o", "results", "--", PY, "write.py", "results/model", "results/state")
    first = cleaning.run(*train).receipt["id"]
    options = ("-i", "results/model", "-m", "results/eval.json")
    second = cleaning.run(*options, "--", PY, "write.py", "results/eval.json").receipt
    file = f"{disk.as_posix()}/eval.json"
    assert [entry["path"] for entry in second["metrics"]] == [file]
    assert about(cleaning, first) == [
        "note  output results is not as the run left it, because later runs wrote to it: "
        f"results/eval.json (run {second['id'][:12]})"
    ]
    # The other way round, and the run itself.
    cleaning.write("append.py", "open('results/state', 'a').write('more')")
    cleaning.commit()
    resume = ("-i", "results/state", "-o", "results", "--", PY, "append.py")
    third = cleaning.run(*resume)
    assert "warning" not in third.err
    assert about(cleaning, third.receipt["id"]) == [
        f"note  input {disk.as_posix()}/state is not what it was when the run started, because "
        "the run wrote to it (output results)",
        "ok    output results",
    ]
    evaluate = ("-o", "results", "--", PY, "-c", "open('results/eval.json', 'w').write('{}')")
    last = cleaning.run(*evaluate).receipt["id"][:12]
    text = f"note  results file {file} was rewritten by later run {last}"
    assert text in about(cleaning, second["id"])
    assert cleaning.cli("verify")[0] == 0
    (disk / "model").write_text("by hand")
    assert about(cleaning, first) == [
        "FAIL  output results has changed since the run: results/model"
    ]


RESUMES = """\
import os, pathlib, sys

folder, name = pathlib.Path(sys.argv[1]), sys.argv[2]
latest = pathlib.Path("ckpt", "latest")
latest.parent.mkdir(exist_ok=True)
if latest.is_symlink():
    assert list(latest.iterdir())
    latest.unlink()
folder.mkdir(parents=True)
(folder / name).write_text(folder.name)
latest.symlink_to(os.path.relpath(folder, "ckpt"))
"""


@pytest.mark.parametrize("name", ["model", "model-{}"])
@pytest.mark.parametrize("folder", ["ckpt/{}", "../disk/{}"])
def test_resuming_from_a_link_to_the_last_checkpoint(
    cleaning: Sandbox, folder: str, name: str
) -> None:
    """Each run points it at its own checkpoint. verify failed for the first one that resumed."""
    cleaning.write("resume.py", RESUMES)
    cleaning.write(".gitignore", "ckpt/\n")
    cleaning.commit()

    def step(number: int, *options: str) -> dict[str, Any]:
        command = (PY, "resume.py", folder.format(number), name.format(number))
        recorded = cleaning.run(*options, "-o", "ckpt", "--", *command)
        assert "warning" not in recorded.err
        return recorded.receipt

    step(1)
    second = step(2, "-i", "ckpt/latest")
    assert second["inputs"][0]["written_by_run"] is True
    evaluation = cleaning.run("-i", "ckpt/latest", "--", PY, "-c", "pass").receipt["id"]
    assert cleaning.cli("verify")[0] == 0
    third = step(3, "-i", "ckpt/latest")
    moved = (
        "note  input ckpt/latest is not what it was when the run started, because the run wrote to "
        "it (output ckpt)"
    )
    for receipt in second, third:
        assert about(cleaning, receipt["id"])[0] == moved
        assert cleaning.cli("verify", receipt["id"])[0] == 0
    # The evaluation read what the link led to then. A later run has pointed it elsewhere.
    assert about(cleaning, evaluation)[0].startswith(
        f"FAIL  input ckpt/latest has changed since the run started: ckpt/latest/{name.format(2)}"
    )
    if name == "model":
        # A run that declares only the folder of its own checkpoint.
        command = (PY, "resume.py", folder.format(4), name)
        options = ("-i", "ckpt/latest", "-o", folder.format(4))
        fourth = cleaning.run(*options, "--", *command).receipt
        assert cleaning.cli("verify", fourth["id"])[0] == 0
        step(5)
        assert about(cleaning, fourth["id"]) == [
            moved.removesuffix(" (output ckpt)"),
            f"ok    output {fourth['outputs'][0]['path']}",
        ]
    if folder.startswith("ckpt"):
        cleaning.write(f"ckpt/1/{name.format(1)}", "by hand")
        lost = f"FAIL  output ckpt has changed since the run: ckpt/1/{name.format(1)}"
        assert about(cleaning, second["id"]) == [moved, lost]


def test_files_that_later_runs_add_to_an_input_folder(cleaning: Sandbox) -> None:
    """Every file that the run read is still there, and a receipt accounts for the others."""
    first = cleaning.run("-i", "data", "--", PY, "-c", "pass").receipt["id"]
    later = cleaning.run("-o", "data/new", "--", PY, "write.py", "data/new/x").receipt["id"][:12]
    by = f"data/new/x (run {later})"
    assert about(cleaning, first) == [f"{SAME}, except for files that other runs added: {by}"]
    cleaning.write("data/new/x", "by hand")
    assert about(cleaning, first) == [
        "FAIL  input data has changed since the run started: data/new/x"
    ]


def test_a_run_that_starts_first_and_ends_last(sandbox: Sandbox) -> None:
    """It wrote the results file later than the other one, and verify failed for that one."""
    sandbox.write("write.py", WRITE)
    sandbox.commit()

    def results(number: str) -> tuple[str, ...]:
        return ("-m", "r.json", "--", PY, "write.py", f'r.json={{"acc": {number}}}')

    short = sandbox.run(*results("0.5")).receipt
    of_short = (sandbox.path / "r.json").read_text(encoding="utf-8")
    long = dict(sandbox.run(*results("0.6")).receipt)
    sandbox.store.receipt_path(long.pop("id")).unlink()
    long["started_at"] = short["started_at"][:4].replace("2", "1", 1) + short["started_at"][4:]
    changed = sandbox.store.write_receipt(long)
    assert changed["started_at"] < short["started_at"] < short["ended_at"] < changed["ended_at"]
    by = "note  results file r.json was rewritten by later run"
    assert about(sandbox, short["id"]) == [f"{by} {changed['id'][:12]}"]
    last = sandbox.run(*results("0.6")).receipt  # with the same numbers
    assert about(sandbox, short["id"]) == [f"{by} {last['id'][:12]}"]
    # Somebody puts the version of the other run back. That one ended before this one.
    sandbox.write("r.json", of_short)
    assert about(sandbox, short["id"]) == ["ok    results file r.json"]
    (fails,) = about(sandbox, changed["id"])
    assert fails.startswith("FAIL  results file r.json has changed since the run (sha256 was ")


@pytest.mark.skipif(os.geteuid() == 0, reason="root can enter any folder")
def test_an_input_in_a_folder_that_may_not_be_entered(sandbox: Sandbox) -> None:
    """run did not start the command, or had no receipt if the command locked the folder."""
    path = sandbox.write("locked/in.txt", "x")
    folder = path.parent
    lock = f"import os; os.chmod('{folder.name}', 0)"
    try:
        locked = sandbox.run("-i", "locked/in.txt", "--", PY, "-c", lock)
        assert locked.code == 0 and locked.receipt["inputs"][0]["kind"] == "file"
        again = sandbox.run("-i", "locked/in.txt", "-o", "locked/out", "--", PY, "-c", "pass")
        assert again.code == 0
        assert [again.receipt[group][0]["kind"] for group in ("inputs", "outputs")] == [
            "unreadable",
            "unreadable",
        ]
        assert "warning: input locked/in.txt is unreadable\n" in again.err
        assert about(sandbox, locked.receipt["id"]) == ["FAIL  input locked/in.txt is unreadable"]
        code, _, err = sandbox.cli("list", cwd=folder / "deeper")
        assert code == 2 and f"{folder / 'deeper'}: not a directory" in err
    finally:
        folder.chmod(0o755)


def test_importing_from_a_declared_directory_does_not_change_it(sandbox: Sandbox) -> None:
    """The import writes a __pycache__ there, and verify said that the input had changed."""
    sandbox.write("src/helper.py", "VALUE = 3\n")
    sandbox.write("main.py", "import sys; sys.path.insert(0, 'src'); import helper\n")
    sandbox.commit()
    receipt = sandbox.run("--input", "src", "--", PY, "main.py").receipt
    assert list((sandbox.path / "src" / "__pycache__").iterdir())
    assert receipt["inputs"][0]["files"] == 1
    code, out, _ = sandbox.cli("verify")
    assert code == 0 and "ok    input src" in out, out
    sandbox.write("src/.DS_Store", "finder")
    assert sandbox.cli("verify")[0] == 0
    sandbox.write("src/helper.py", "VALUE = 4\n")
    assert sandbox.cli("verify")[0] == 1


def test_a_changed_or_deleted_output_fails(sandbox: Sandbox) -> None:
    job = (
        "import os\nos.makedirs('out/sub', exist_ok=True)\n"
        "open('out/a.txt', 'w').write('alpha')\nopen('out/sub/b.txt', 'w').write('beta')\n"
    )
    sandbox.write("job.py", job)
    sandbox.commit()
    sandbox.run("--output", "out", "--", PY, "job.py")
    assert sandbox.cli("verify")[0] == 0
    sandbox.write("out/sub/b.txt", "BETA")
    code, out, _ = sandbox.cli("verify")
    assert code == 1 and "FAIL  output out has changed since the run" in out
    sandbox.write("out/sub/b.txt", "beta")
    assert sandbox.cli("verify")[0] == 0
    (sandbox.path / "out" / "a.txt").unlink()
    (sandbox.path / "out" / "sub" / "b.txt").unlink()
    (sandbox.path / "out" / "sub").rmdir()
    (sandbox.path / "out").rmdir()
    code, out, _ = sandbox.cli("verify")
    assert code == 1 and "FAIL  output out is missing" in out


def test_a_results_file_rewritten_by_a_later_run_is_a_note(sandbox: Sandbox) -> None:
    first = sandbox.emit('{"accuracy": 0.71}').receipt
    second = sandbox.emit('{"accuracy": 0.84}').receipt

    code, out, _ = sandbox.cli("verify", first["id"])
    assert code == 0
    assert f"note  results file results.json was rewritten by later run {second['id'][:12]}" in out
    # The first receipt still backs its own number.
    assert (
        sandbox.check(f"First {0.71} {sandbox.tag(first)}, then 0.84 {sandbox.tag(second)}.\n")[0]
        == 0
    )

    # An edit that no run accounts for fails both.
    sandbox.write("results.json", '{"accuracy": 0.99}')
    code, out, _ = sandbox.cli("verify")
    assert code == 1
    assert out.count("FAIL  results file results.json has changed since the run") == 2
    assert "FAILED  2 of 2 receipts did not verify" in out


def test_the_results_of_an_earlier_run_put_back_by_hand(sandbox: Sandbox) -> None:
    """Only a later run can account for a file that is not as this one left it."""
    first, second = (
        sandbox.run("--metrics", "r.json", "--", PY, "emit.py", text, "r.json").receipt["id"][:12]
        for text in ('{"acc": 0.5}', '{"acc": 0.6}')
    )
    code, out, _ = sandbox.cli("verify", first)
    assert code == 0 and f"note  results file r.json was rewritten by later run {second}" in out
    sandbox.write("r.json", '{"acc": 0.5}')
    code, out, _ = sandbox.cli("verify", second)
    assert code == 1 and "FAIL  results file r.json has changed since the run" in out
    assert first not in out


def test_a_tree_that_was_hashed_but_not_stored(sandbox: Sandbox) -> None:
    sandbox.write("train.py", TRAIN + "# not committed\n")
    receipt = sandbox.train("--no-snapshot")
    name = receipt["git"]["tree"][:10]

    code, out, _ = sandbox.cli("verify")
    assert code == 0
    assert f"ok    code tree {name} is the working tree as it is now" in out

    sandbox.write("train.py", TRAIN + "# changed again\n")
    code, out, _ = sandbox.cli("verify")
    assert code == 1
    assert f"FAIL  code tree {name} is not in this repository (its content was never stored)" in out

    # Check cannot list what changed, and says so.
    code, out = sandbox.check(f"Accuracy 0.81 {sandbox.tag(receipt)}\n")
    assert code == 0
    assert f"note: run {receipt['id'][:12]} was made from tree {name}, which is not stored" in out
    assert "code changes since the run are unchecked" in out


def test_a_stored_tree_survives_garbage_collection(sandbox: Sandbox) -> None:
    sandbox.write("train.py", TRAIN + "# never committed\n")
    receipt = sandbox.train()
    sandbox.git("checkout", "--", "train.py")
    sandbox.git("gc", "--prune=now", "--quiet")
    code, out, _ = sandbox.cli("verify")
    assert code == 0
    assert f"ok    code tree {receipt['git']['tree'][:10]} is stored in this repository" in out
    assert "note  the working tree has changed since: train.py" in out
    # The exact code that ran can still be read back.
    assert sandbox.git("show", f"{receipt['git']['tree']}:train.py").endswith("# never committed")


def clone(
    sandbox: Sandbox, tmp_path: Path, capsys, *refspecs: str, options: tuple[str, ...] = ()
) -> Sandbox:
    """Push the project to a bare repository and clone that, as a colleague would."""
    remote = tmp_path / "remote.git"
    sandbox.git("init", "-q", "--bare", "-b", "main", str(remote))
    sandbox.git("push", "-q", str(remote), "main", *refspecs)
    target = tmp_path / "clone"
    # --no-local uses the same transport as a network clone, which copies only
    # what the fetched branches can reach.
    sandbox.git("clone", "-q", "--no-local", *options, str(remote), str(target))
    return Sandbox(target, capsys)


def test_a_clean_run_can_be_checked_in_a_clone(sandbox: Sandbox, tmp_path: Path, capsys) -> None:
    sandbox.write("results.json", "{}")  # the results file is tracked, as in many projects
    sandbox.write("config.yaml", "lr: 0.1\n")
    sandbox.commit("track results")
    receipt = sandbox.train()
    sandbox.write("report.md", f"Accuracy 0.81 {sandbox.tag(receipt)}\n")
    sandbox.commit("results, report and receipts")

    other = clone(sandbox, tmp_path, capsys)  # the branch only, no proofofrun refs

    code, out, _ = other.cli("check", "report.md")
    assert code == 0 and "note:" not in out, out
    code, out, _ = other.cli("verify")
    assert code == 0, out
    tree, commit = receipt["git"]["tree"][:10], receipt["git"]["commit"][:10]
    assert f"ok    code tree {tree} is the tree of commit {commit}" in out

    # A change in the clone is noticed there.
    other.write("train.py", TRAIN + "# edited in the clone\n")
    code, out, _ = other.cli("check", "report.md")
    assert code == 1 and "STALE" in out and "train.py" in out


def test_a_shallow_clone(sandbox: Sandbox, tmp_path: Path, capsys) -> None:
    """CI services make one. check --strict passed in it although it had not compared the code."""
    sandbox.write("results.json", "{}")
    sandbox.commit("track results")
    receipt = sandbox.train()
    sandbox.write("report.md", f"Accuracy 0.81 {sandbox.tag(receipt)}\n")
    sandbox.write("train.py", TRAIN + "# edited since\n")
    sandbox.commit("results, report, receipts and an edit")

    other = clone(sandbox, tmp_path, capsys, options=("--depth", "1"))
    tree, commit = receipt["git"]["tree"][:10], receipt["git"]["commit"][:10]
    unchecked = (
        f"run {receipt['id'][:12]} was made on commit {commit}, which this shallow clone does not "
        "have, so code changes since the run are unchecked; git fetch --unshallow gets it\n"
    )
    code, out, _ = other.cli("check", "report.md")
    assert code == 0 and f"note: {unchecked}" in out, out
    code, out, _ = other.cli("check", "report.md", "--strict")
    assert code == 1 and f"NOT CHECKED  {unchecked}" in out, out
    code, out, _ = other.cli("verify")
    assert code == 1
    assert (
        f"FAIL  code tree {tree} is not in this repository (nor is its commit {commit}, because "
        "this is a shallow clone; git fetch --unshallow gets both)\n"
    ) in out

    other.git("fetch", "-q", "--unshallow")
    code, out, _ = other.cli("check", "report.md")
    assert code == 1 and "STALE" in out and ": train.py\n" in out, out
    assert other.cli("verify")[0] == 0


def test_a_dirty_run_needs_its_snapshot_fetched(sandbox: Sandbox, tmp_path: Path, capsys) -> None:
    sandbox.write("train.py", TRAIN + "# not committed when the run happened\n")
    receipt = sandbox.train()
    name = receipt["git"]["tree"][:10]
    sandbox.write("report.md", f"Accuracy 0.81 {sandbox.tag(receipt)}\n")
    sandbox.commit("everything")

    other = clone(sandbox, tmp_path, capsys, REFSPEC)

    # A plain clone does not bring the snapshot along.
    code, out, _ = other.cli("verify")
    assert code == 1
    assert f"FAIL  code tree {name} is not in this repository" in out
    assert "fetch refs/proofofrun/*" in out
    code, out, _ = other.cli("check", "report.md")
    assert code == 0 and "is not stored in this repository" in out
    code, out, _ = other.cli("check", "--strict", "report.md")
    assert code == 1 and f"was made from tree {name}, which is not stored in this" in out

    # What check says to do.
    (fetch,) = re.findall(r"unchecked; git (fetch origin \S+) gets it if the snapshot was", out)
    other.git(*fetch.split())
    code, out, _ = other.cli("verify")
    assert code == 0, out
    assert f"ok    code tree {name} is stored in this repository" in out
    code, out, _ = other.cli("check", "report.md")
    assert code == 0 and "note:" not in out, out


def test_a_snapshot_that_has_lost_a_file(sandbox: Sandbox) -> None:
    sandbox.write("helper.py", "y = 2\n")
    receipt = sandbox.train()
    tree = receipt["git"]["tree"]
    blob = sandbox.git("rev-parse", f"{tree}:helper.py")
    assert sandbox.cli("verify")[0] == 0
    (sandbox.path / ".git" / "objects" / blob[:2] / blob[2:]).unlink()
    code, out, _ = sandbox.cli("verify")
    assert code == 1
    assert f"FAIL  code tree {tree[:10]} is incomplete: 1 file(s) are gone" in out


def test_a_receipt_file_is_looked_up_from_the_directory_given_with_c(
    sandbox: Sandbox, tmp_path: Path, monkeypatch
) -> None:
    receipt = sandbox.train()
    relative = f".proofofrun/receipts/{receipt['id']}.json"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    code, out, _ = sandbox.cli("verify", relative)
    assert code == 0, out
    code, out, _ = sandbox.cli("show", relative)
    assert code == 0 and out.startswith(f"receipt {receipt['id']}")
    code, out, _ = sandbox.cli("verify", str(sandbox.path / relative))
    assert code == 0, out
    code, out, _ = sandbox.cli("verify", "no/such/file.json")
    assert code == 1 and "no/such/file.json: no such receipt file" in out


REWRITES = """\
import sys

for name in sys.argv[1:]:
    with open(name, "a") as handle:
        handle.write("more\\n")
"""


def test_an_input_or_output_that_a_later_run_rewrote(sandbox: Sandbox) -> None:
    sandbox.write("rewrite.py", REWRITES)
    sandbox.write("data.csv", "a\n1\n")
    sandbox.commit()
    first = sandbox.run(
        "--input", "data.csv", "--output", "model.bin", "--", PY, "rewrite.py", "model.bin"
    ).receipt
    later = sandbox.run(
        "--output", "data.csv", "--output", "model.bin", "--", PY, "rewrite.py",
        "data.csv", "model.bin",
    ).receipt  # fmt: skip
    code, out, _ = sandbox.cli("verify", first["id"])
    name = later["id"][:12]
    assert code == 1
    # The input is not what the first run read, whoever changed it.
    assert f"FAIL  input data.csv has changed since the run started; run {name} rewrote it" in out
    assert f"note  output model.bin was rewritten by later run {name}" in out


FAKE_PYTHON = """\
#!/bin/sh
# Stands in for an interpreter: answers the package probe from a file.
cat "$(dirname "$0")/probe.json"
"""


def test_a_changed_python_environment_is_a_note(sandbox: Sandbox, tmp_path: Path) -> None:
    fake = tmp_path / "bin" / "python3"
    fake.parent.mkdir()
    fake.write_text(FAKE_PYTHON, encoding="utf-8")
    fake.chmod(0o755)
    probe = fake.parent / "probe.json"
    packages = '["numpy==2.0.0", "torch==2.5.1"]'
    probe.write_text(
        f'{{"version": "3.12.1", "implementation": "CPython", "packages": {packages}}}\n',
        encoding="utf-8",
    )
    receipt = sandbox.train("--python", str(fake))
    assert receipt["environment"]["found_by"] == "flag"
    assert receipt["environment"]["packages"] == 2
    code, out, _ = sandbox.cli("verify", receipt["id"])
    assert code == 0 and "note  the Python environment still matches the one recorded" in out

    probe.write_text(
        '{"version": "3.12.4", "implementation": "CPython", '
        '"packages": ["numpy==2.0.1", "torch==2.5.1"]}\n',
        encoding="utf-8",
    )
    code, out, _ = sandbox.cli("verify", receipt["id"])
    assert code == 0
    assert (
        "note  the Python environment has changed since the run: "
        "python 3.12.1 -> 3.12.4, numpy==2.0.0, numpy==2.0.1" in out
    )
    # With the interpreter gone there is nothing to compare, and verify says nothing.
    fake.unlink()
    code, out, _ = sandbox.cli("verify", receipt["id"])
    assert code == 0 and "Python environment" not in out


MARKS = """\
#!/bin/sh
# Leaves a file behind if anything starts it.
touch "$(dirname "$0")/started"
echo '{"version": "3.12.1", "implementation": "CPython", "packages": []}'
"""


def test_an_interpreter_named_by_a_receipt_is_started_only_for_a_run_made_here(
    sandbox: Sandbox, tmp_path: Path
) -> None:
    tools = tmp_path / "tools"
    tools.mkdir()
    for name in ("python3", "launcher"):
        script = tools / name
        script.write_text(MARKS, encoding="utf-8")
        script.chmod(0o755)
    started = tools / "started"
    receipt = sandbox.train()

    def forged(**changes: object) -> dict:
        body = {key: value for key, value in receipt.items() if key != "id"}
        body["environment"] = dict(receipt["environment"], executable=changes["executable"])
        body["host"] = dict(receipt["host"], hostname=changes.get("hostname", "elsewhere"))
        return sandbox.store.write_receipt(body)

    # From another machine: nothing is started, and verify says so.
    other = forged(executable=str(tools / "python3"))
    code, out, _ = sandbox.cli("verify", other["id"])
    assert code == 0, out
    assert "note  the run was recorded under another host name, so the Python environment" in out
    assert not started.exists()
    # From this machine, but not named like a Python interpreter: not started either.
    here = receipt["host"]["hostname"]
    odd = forged(executable=str(tools / "launcher"), hostname=here)
    code, out, _ = sandbox.cli("verify", odd["id"])
    assert code == 0 and "Python environment" not in out
    assert not started.exists()
    # From this machine and named like one: started, and its answer is compared.
    local = forged(executable=str(tools / "python3"), hostname=here)
    code, out, _ = sandbox.cli("verify", local["id"])
    assert code == 0 and "note  the Python environment has changed since the run" in out
    assert started.exists()


def test_verify_says_nothing_about_the_environment_of_a_private_receipt(sandbox: Sandbox) -> None:
    receipt = sandbox.train("--private")
    code, out, _ = sandbox.cli("verify", receipt["id"])
    assert code == 0, out
    assert "Python environment" not in out
