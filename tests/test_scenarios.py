"""The five situations proofofrun exists for, end to end in temporary git repositories."""

from __future__ import annotations

import hashlib
import os
import platform

from conftest import PY, TRAIN, TRAIN_COMMAND, Sandbox
from proofofrun.receipts import receipt_id


def test_clean_run_records_what_ran_and_verifies(sandbox: Sandbox) -> None:
    head = sandbox.git("rev-parse", "HEAD")

    recorded = sandbox.run("--metrics", "results.json", "--", PY, "train.py", "--lr", "0.05")
    receipt = recorded.receipt

    assert recorded.code == 0
    assert receipt["argv"] == [PY, "train.py", "--lr", "0.05"]
    assert receipt["cwd"] == str(sandbox.path)
    assert receipt["exit_code"] == 0 and receipt["signal"] is None
    assert receipt["started_at"] < receipt["ended_at"]

    git = receipt["git"]
    assert git["commit"] == head
    assert git["dirty"] is False and git["changes"] == []
    assert git["tree"] == sandbox.git("rev-parse", "HEAD^{tree}")
    assert git["tree_after"] == git["tree"] and git["changed_during_run"] == []

    (results,) = receipt["metrics"]
    assert results["path"] == "results.json" and results["written_by_run"] is True
    assert results["values"] == {"accuracy": "0.8125", "n_test": "160", "loss.final": "0.2314"}
    on_disk = (sandbox.path / "results.json").read_bytes()
    assert results["sha256"] == hashlib.sha256(on_disk).hexdigest()

    log = sandbox.store.log_path(receipt["log"]["sha256"])
    assert log.read_text() == "accuracy 0.8125\n"
    assert receipt["log"]["sha256"] == hashlib.sha256(log.read_bytes()).hexdigest()

    assert receipt["environment"]["python_version"] == platform.python_version()
    assert len(receipt["environment"]["hash"]) == 64
    assert receipt["host"]["cpu_count"] == os.cpu_count()
    assert receipt["host"]["system"] == platform.system()

    # The id is the hash of the receipt, and the file is named after it.
    assert receipt["id"] == receipt_id(receipt)
    assert sandbox.store.receipt_path(receipt["id"]).is_file()

    code, out, _ = sandbox.cli("verify", receipt["id"][:12])
    assert code == 0
    assert "ok    results file results.json" in out
    assert f"ok    code tree {git['tree'][:10]} is stored in this repository" in out


def test_dirty_tree_is_hashed_as_it_actually_was(sandbox: Sandbox) -> None:
    sandbox.write(".gitignore", "scratch/\n")
    head = sandbox.commit("ignore scratch")
    sandbox.write("train.py", TRAIN + "\n# local tweak\n")  # a tracked file, changed
    sandbox.write("helper.py", "VALUE = 1\n")  # a new file, never added
    sandbox.write("scratch/notes.txt", "ignored by git\n")

    receipt = sandbox.train()
    git = receipt["git"]

    assert git["dirty"] is True
    assert sorted((change["path"], change["status"]) for change in git["changes"]) == [
        ("helper.py", "??"),
        ("train.py", "M"),
    ]
    # The commit alone would hide both changes. The tree does not.
    assert git["commit"] == head
    assert git["tree"] != sandbox.git("rev-parse", "HEAD^{tree}")
    assert sandbox.git("ls-tree", "-r", "--name-only", git["tree"]).splitlines() == [
        ".gitignore",
        "emit.py",
        "helper.py",
        "train.py",
    ]
    assert sandbox.git("show", f"{git['tree']}:train.py").endswith("# local tweak")
    assert sandbox.git("show", f"{git['tree']}:helper.py") == "VALUE = 1"

    # The tree is kept alive by a ref, and the user's own index is left alone.
    assert git["tree_stored"] is True
    assert sandbox.git("rev-parse", f"refs/proofofrun/trees/{git['tree']}") == git["tree"]
    assert sandbox.git("status", "--porcelain").splitlines() == [
        " M train.py",
        "?? .proofofrun/",
        "?? helper.py",
        "?? results.json",
    ]
    code, _, _ = sandbox.cli("verify", receipt["id"])
    assert code == 0


def test_output_edited_after_the_run_fails_verify(sandbox: Sandbox) -> None:
    receipt = sandbox.train()
    assert sandbox.cli("verify", receipt["id"])[0] == 0

    results = sandbox.path / "results.json"
    results.write_text(results.read_text().replace("0.8125", "0.9125"))

    code, out, _ = sandbox.cli("verify", receipt["id"])
    assert code == 1
    assert "FAIL  results file results.json has changed since the run" in out
    assert "FAILED  1 of 1 receipt did not verify" in out


def test_number_that_no_run_produced_is_flagged(sandbox: Sandbox) -> None:
    receipt = sandbox.train()
    tag = sandbox.tag(receipt)
    sandbox.write(
        "report.md",
        f"Baseline accuracy is 0.81 {tag}.\nThe new method reaches 0.93, a +12% gain.\n",
    )

    code, out, _ = sandbox.cli("check", "report.md")

    assert code == 1
    assert "report.md:2:24  NO RECEIPT  0.93" in out
    assert "report.md:2:32  NO RECEIPT  +12%" in out
    assert "report.md:1" not in out  # the real number is not flagged
    assert out.rstrip().endswith("FAILED")

    # Without the invented numbers the same report passes.
    sandbox.write("report.md", f"Baseline accuracy is 0.81 {tag}.\n")
    code, out, _ = sandbox.cli("check", "report.md")
    assert code == 0
    assert out.rstrip().endswith("OK")


def test_leftover_patch_gives_a_different_receipt(sandbox: Sandbox) -> None:
    clean = sandbox.train()
    again = sandbox.train()

    # A patch from an earlier experiment is still applied to the working tree.
    sandbox.write("train.py", TRAIN.replace("% 16 < 13", "% 16 < 14"))
    patched = sandbox.train()

    # Same code gives the same tree, even though each run has its own receipt.
    assert again["git"]["tree"] == clean["git"]["tree"]
    assert again["id"] != clean["id"]

    # The commit and the command are identical. Only the tree tells the runs apart.
    assert patched["git"]["commit"] == clean["git"]["commit"]
    assert patched["argv"] == clean["argv"]
    assert patched["git"]["tree"] != clean["git"]["tree"]
    assert patched["git"]["dirty"] is True and clean["git"]["dirty"] is False
    assert patched["git"]["changes"] == [{"path": "train.py", "status": "M"}]
    assert patched["id"] != clean["id"]
    assert patched["metrics"][0]["values"]["accuracy"] == "0.875"

    # Take the patch out and the tree is the first one again.
    sandbox.git("checkout", "--", "train.py")
    restored = sandbox.train()
    assert restored["git"]["tree"] == clean["git"]["tree"]
    assert restored["git"]["dirty"] is False


def test_the_wrapper_is_transparent(sandbox: Sandbox) -> None:
    """The command's output and exit code pass through, and receipts go to stderr."""
    code, out, err = sandbox.cli("run", *TRAIN_COMMAND)
    assert code == 0
    assert out == "accuracy 0.8125\n"
    assert "proofofrun: receipt " in err and "cite it as [run:" in err
