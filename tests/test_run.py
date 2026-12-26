"""`proofofrun run`: what ends up in a receipt in less ordinary situations."""

from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from conftest import DEFAULT_SIGNALS, PY, TRAIN, TRAIN_COMMAND, Sandbox
from proofofrun import record
from proofofrun.cli import main
from proofofrun.gitstate import (
    JUNK_PATTERNS,
    SECRET_PATTERNS,
    Excludes,
    GitError,
    Repo,
    delete_temporary_folders,
)

REFS = "refs/proofofrun"


def test_exit_status_passes_through(sandbox: Sandbox) -> None:
    recorded = sandbox.run("--", PY, "-c", "raise SystemExit(3)")
    assert recorded.code == 3
    assert recorded.receipt["exit_code"] == 3
    assert "exit 3" in recorded.err


def test_a_command_killed_by_a_signal(sandbox: Sandbox) -> None:
    recorded = sandbox.run("--", "sh", "-c", "kill -TERM $$")
    assert recorded.code == 143
    assert (recorded.receipt["exit_code"], recorded.receipt["signal"]) == (143, "SIGTERM")


def test_a_command_that_cannot_start_leaves_no_receipt(sandbox: Sandbox) -> None:
    code, _, err = sandbox.cli("run", "--", "no-such-command-proofofrun", "--flag")
    assert code == 127
    assert "command not found: no-such-command-proofofrun" in err
    assert sandbox.store.paths() == []
    assert list(sandbox.store.logs_dir.iterdir()) == []


def test_no_command_is_an_error(sandbox: Sandbox) -> None:
    code, _, err = sandbox.cli("run", "--metrics", "results.json")
    assert code == 2 and "give the command to run after --" in err
    code, _, err = sandbox.cli("run", "--")
    assert code == 2


def test_the_separator_can_be_left_out(sandbox: Sandbox) -> None:
    recorded = sandbox.run("--metrics", "results.json", PY, "train.py", "--lr", "0.05")
    assert recorded.receipt["argv"] == [PY, "train.py", "--lr", "0.05"]
    assert recorded.receipt["metrics"][0]["values"]["accuracy"] == "0.8125"


def test_a_double_dash_inside_the_command_is_kept(sandbox: Sandbox) -> None:
    recorded = sandbox.run("--", "git", "log", "--oneline", "--", "train.py")
    assert recorded.receipt["argv"] == ["git", "log", "--oneline", "--", "train.py"]
    assert recorded.code == 0


def test_name_and_times(sandbox: Sandbox) -> None:
    receipt = sandbox.run("--name", "baseline, seed 0", "--", PY, "-c", "pass").receipt
    assert receipt["name"] == "baseline, seed 0"
    assert receipt["started_at"].endswith("Z") and len(receipt["started_at"]) == 27
    assert receipt["started_at"] < receipt["ended_at"]
    assert float(receipt["duration_seconds"]) >= 0
    assert receipt["tool"].startswith("proofofrun ")


def test_no_snapshot_writes_nothing_to_the_repository(sandbox: Sandbox) -> None:
    sandbox.write("train.py", TRAIN + "# tweak\n")
    sandbox.write("notes.txt", "untracked\n")
    objects = sandbox.git("count-objects", "-v")

    hashed = sandbox.train("--no-snapshot")
    assert hashed["git"]["tree_stored"] is False
    assert sandbox.git("count-objects", "-v") == objects
    assert sandbox.git("for-each-ref", REFS) == ""
    assert hashed["warnings"] == []

    # Storing the snapshot gives the same hash, and now git has the content.
    stored = sandbox.train()
    assert stored["git"]["tree"] == hashed["git"]["tree"]
    assert stored["git"]["tree_stored"] is True
    assert sandbox.git("for-each-ref", "--format=%(refname)", REFS) == (
        f"{REFS}/trees/{stored['git']['tree']}"
    )
    assert sandbox.git("show", f"{stored['git']['tree']}:notes.txt") == "untracked"


def test_large_uncommitted_files_are_hashed_but_not_stored(sandbox: Sandbox) -> None:
    sandbox.write("big.bin", "x" * 4096)
    recorded = sandbox.run("--snapshot-limit-mb", "0", "--", PY, "-c", "pass")
    assert recorded.receipt["git"]["tree_stored"] is False
    assert recorded.receipt["git"]["changes"] == [{"path": "big.bin", "status": "??"}]
    assert "over the snapshot limit" in recorded.err
    assert sandbox.git("for-each-ref", REFS) == ""
    # A clean tree has nothing new to store, so the limit does not apply.
    (sandbox.path / "big.bin").unlink()
    clean = sandbox.run("--snapshot-limit-mb", "0", "--", PY, "-c", "pass").receipt
    assert clean["git"]["tree_stored"] is True and clean["warnings"] == []


def test_bytecode_caches_are_not_code(sandbox: Sandbox) -> None:
    sandbox.write("helper.py", "VALUE = 3\n")
    sandbox.write("main.py", "import helper\nprint(helper.VALUE)\n")
    sandbox.write("pkg/__init__.py", "")
    sandbox.commit()

    first = sandbox.run("--", PY, "main.py")
    assert (sandbox.path / "__pycache__").is_dir()  # the import wrote a cache
    git = first.receipt["git"]
    assert git["dirty"] is False and git["changed_during_run"] == []
    assert git["tree"] == sandbox.git("rev-parse", "HEAD^{tree}")
    assert first.receipt["warnings"] == []

    sandbox.write("pkg/__pycache__/mod.cpython-312.pyc", "stale bytecode")
    sandbox.write("pkg/.DS_Store", "finder")
    second = sandbox.run("--", PY, "main.py").receipt
    assert second["git"]["dirty"] is False
    assert second["git"]["tree"] == git["tree"]


def test_the_users_index_is_left_alone(sandbox: Sandbox) -> None:
    sandbox.write("train.py", TRAIN + "# staged\n")
    sandbox.git("add", "train.py")
    sandbox.write("train.py", TRAIN + "# staged\n# and not staged\n")
    sandbox.write("new.py", "x = 1\n")
    sandbox.git("status")  # let git refresh its index before we look at it
    index = sandbox.path / ".git" / "index"
    before = index.read_bytes()

    receipt = sandbox.train()

    assert index.read_bytes() == before
    assert sandbox.git("diff", "--cached", "--name-only") == "train.py"
    assert sandbox.git("show", ":train.py") + "\n" == TRAIN + "# staged\n"
    # The receipt's tree is the working tree, not the index.
    tree = receipt["git"]["tree"]
    assert sandbox.git("show", f"{tree}:train.py").endswith("# and not staged")
    assert sandbox.git("show", f"{tree}:new.py") == "x = 1"
    assert sorted(change["path"] for change in receipt["git"]["changes"]) == ["new.py", "train.py"]


def test_a_run_from_a_subdirectory(sandbox: Sandbox) -> None:
    sub = sandbox.path / "exp"
    sub.mkdir()
    recorded = sandbox.run("--metrics", "results.json", "--", PY, "../train.py", cwd=sub)
    receipt = recorded.receipt

    assert receipt["cwd_in_project"] == "exp"
    assert receipt["metrics"][0]["path"] == "exp/results.json"
    assert receipt["git"]["excluded"] == [".proofofrun", "exp/results.json"]
    assert receipt["git"]["dirty"] is False
    # One store per project, at the top of the repository.
    assert not (sub / ".proofofrun").exists()

    (sub / "report.md").write_text(f"Accuracy 0.8125 {sandbox.tag(receipt)}\n")
    code, out, _ = sandbox.cli("check", "report.md", cwd=sub)
    assert code == 0, out
    code, out, _ = sandbox.cli("check", "exp/report.md")
    assert code == 0, out
    code, out, _ = sandbox.cli("verify", cwd=sub)
    assert code == 0 and "ok    results file exp/results.json" in out


def test_private_receipts_leave_out_the_host_name_and_local_paths(sandbox: Sandbox) -> None:
    receipt = sandbox.train("--private")
    assert receipt["cwd"] is None and receipt["cwd_in_project"] == "."
    hostname = socket.gethostname()
    expected = "sha256:" + hashlib.sha256(hostname.encode()).hexdigest()[:16]
    assert receipt["host"]["hostname"] == expected
    assert "/" not in receipt["environment"]["executable"]
    text = json.dumps({key: value for key, value in receipt.items() if key != "argv"})
    assert hostname not in text
    assert str(sandbox.path) not in text
    # The command line is stored as it was typed.
    assert receipt["argv"][0] == PY


def test_private_receipts_hash_the_container_id(
    sandbox: Sandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Docker names a container after the first twelve digits of its id, so the
    # id would give the hashed host name away.
    identifier = "0123456789ab" + "c" * 52
    facts = {"runtime": "docker", "image": None, "image_source": None, "container_id": identifier}
    monkeypatch.setattr("proofofrun.record.container_facts", lambda: dict(facts))
    plain = sandbox.train()
    assert plain["container"] == facts
    private = sandbox.train("--private")
    hashed = "sha256:" + hashlib.sha256(identifier.encode()).hexdigest()[:16]
    assert private["container"] == {**facts, "container_id": hashed}
    for receipt, shown in ((plain, "0123456789ab"), (private, hashed)):
        code, out, _ = sandbox.cli("show", receipt["id"])
        assert code == 0
        assert f"  container  docker, id {shown}, image not recorded" in out.splitlines()


def test_the_image_id_comes_from_a_flag_or_the_environment(
    sandbox: Sandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    flagged = sandbox.train("--image", "sha256:abc123")["container"]
    assert (flagged["image"], flagged["image_source"]) == ("sha256:abc123", "flag")
    monkeypatch.setenv("PROOFOFRUN_IMAGE", "registry.example/train@sha256:def456")
    from_env = sandbox.train()["container"]
    assert from_env["image"] == "registry.example/train@sha256:def456"
    assert from_env["image_source"] == "env:PROOFOFRUN_IMAGE"


def test_the_environment_is_the_commands_own_interpreter(sandbox: Sandbox) -> None:
    receipt = sandbox.train()
    environment = receipt["environment"]
    assert environment["found_by"] == "command"
    assert environment["executable"] == PY
    stored = sandbox.store.read_env(environment["hash"])
    assert stored is not None
    assert len(stored["packages"]) == environment["packages"]
    assert any(item.startswith("pytest==") for item in stored["packages"])
    # The same interpreter gives the same hash on the next run.
    assert sandbox.train()["environment"]["hash"] == environment["hash"]

    shell = sandbox.run("--python", PY, "--", "sh", "-c", "true").receipt
    assert shell["environment"]["found_by"] == "flag"
    assert shell["environment"]["hash"] == environment["hash"]


def test_outside_git_the_code_state_is_not_recorded(plain: Sandbox) -> None:
    recorded = plain.run("--metrics", "results.json", "--", PY, "train.py")
    assert recorded.receipt["git"] is None
    assert "warning: the code state is not recorded: not a git repository" in recorded.err
    assert "no code tree" in recorded.err
    assert (plain.path / ".proofofrun" / "receipts").is_dir()

    code, out = plain.check("Accuracy 0.81, later 0.93.\n")
    assert code == 1
    assert "NO RECEIPT  0.93" in out
    assert "note: this is not a git repository, so code changes since the run are unchecked" in out
    code, out, _ = plain.cli("verify")
    assert code == 0 and "note  the run recorded no code tree" in out


def owned_by_another_user(sandbox: Sandbox, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make git refuse to read the repository, or skip the test if this git reads any."""
    monkeypatch.setenv("GIT_TEST_ASSUME_DIFFERENT_OWNER", "1")
    probe = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"], cwd=sandbox.path, capture_output=True, check=False
    )
    if probe.returncode == 0:
        pytest.skip("this git has no ownership check")


def test_a_repository_git_refuses_to_read(
    sandbox: Sandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    """git refuses a repository owned by another user, as with a bind mount in a container."""
    receipt = sandbox.train()
    report = f"Accuracy 0.81 {sandbox.tag(receipt)}.\n"
    assert sandbox.check(report)[0] == 0

    owned_by_another_user(sandbox, monkeypatch)
    recorded = sandbox.run("--", PY, "-c", "print(1)")
    assert recorded.code == 0
    assert recorded.receipt["git"] is None
    assert (
        "the code state is not recorded: detected dubious ownership in repository" in recorded.err
    )
    # git's own remedy is passed along.
    assert "to allow it, run: git config --global --add safe.directory " in recorded.err

    # The receipts are still found, and nothing claims to have compared the code.
    code, out = sandbox.check(report)
    assert code == 0
    assert "note: git cannot read this repository (detected dubious ownership" in out
    assert "so code changes since the run are unchecked" in out
    code, out, _ = sandbox.cli("verify", receipt["id"])
    assert code == 1
    assert "cannot be looked up: git cannot read this repository (detected dubious" in out


def test_inputs_are_hashed(sandbox: Sandbox) -> None:
    sandbox.write("data/train.csv", "a,b\n1,2\n")
    sandbox.write("data/test.csv", "a,b\n3,4\n")
    sandbox.write("config.yaml", "lr: 0.1\n")
    sandbox.commit()
    recorded = sandbox.run(
        "--input", "data", "--input", "config.yaml", "--input", "absent.txt", "--", PY, "-c", "pass"
    )
    by_path = {entry["path"]: entry for entry in recorded.receipt["inputs"]}
    assert (by_path["data"]["kind"], by_path["data"]["files"], by_path["data"]["bytes"]) == (
        "dir",
        2,
        16,
    )
    assert by_path["config.yaml"]["sha256"] == hashlib.sha256(b"lr: 0.1\n").hexdigest()
    assert by_path["config.yaml"]["written_by_run"] is False
    absent = {"path": "absent.txt", "kind": "missing", "written_by_run": False}
    read_at = [by_path[name].pop("read_at") for name in ("data", "config.yaml", "absent.txt")]
    assert read_at == sorted(read_at) and read_at[-1] <= recorded.receipt["started_at"]
    assert by_path["absent.txt"] == absent
    assert "warning: input absent.txt is missing" in recorded.err


def test_an_input_outside_the_project_keeps_its_full_path(sandbox: Sandbox) -> None:
    outside = sandbox.path.parent / "shared-data.csv"
    outside.write_text("x\n1\n")
    receipt = sandbox.run("--input", str(outside), "--", PY, "-c", "pass").receipt
    assert receipt["inputs"][0]["path"] == outside.as_posix()
    code, out, _ = sandbox.cli("verify")
    assert code == 0
    outside.write_text("x\n2\n")
    code, out, _ = sandbox.cli("verify")
    assert code == 1 and "has changed since the run" in out


OUTPUTS = """\
import json
import os
import shutil

os.makedirs("out/sub", exist_ok=True)
with open("out/a.txt", "w") as handle:
    handle.write("alpha")
with open("out/sub/b.txt", "w") as handle:
    handle.write("beta")
with open("results.json", "w") as handle:
    json.dump({"accuracy": 0.75}, handle)
"""


def test_declared_outputs_are_hashed_and_kept_out_of_the_code_tree(sandbox: Sandbox) -> None:
    sandbox.write("job.py", OUTPUTS)
    sandbox.commit()
    recorded = sandbox.run("--metrics", "results.json", "--output", "out", "--", PY, "job.py")
    receipt = recorded.receipt
    (output,) = receipt["outputs"]
    assert (output["path"], output["kind"], output["files"], output["bytes"]) == (
        "out",
        "dir",
        2,
        9,
    )
    assert output["written_by_run"] is True
    assert receipt["git"]["excluded"] == [".proofofrun", "out", "results.json"]
    assert receipt["git"]["dirty"] is False and receipt["git"]["changed_during_run"] == []
    assert receipt["warnings"] == []

    # A second run that writes nothing is told so.
    idle = sandbox.run("--output", "out", "--output", "never.txt", "--", PY, "-c", "pass")
    states = {entry["path"]: entry["written_by_run"] for entry in idle.receipt["outputs"]}
    assert states == {"out": False, "never.txt": False}
    assert "warning: output out was not written by this run" in idle.err
    assert "warning: output never.txt is missing after the run" in idle.err


UNDECLARED = """\
import json

with open("model.bin", "w") as handle:
    handle.write("weights")
with open("results.json", "w") as handle:
    json.dump({"accuracy": 0.75}, handle)
"""


def test_an_undeclared_output_is_flagged_unless_it_is_ignored(sandbox: Sandbox) -> None:
    sandbox.write("job.py", UNDECLARED)
    sandbox.commit()
    recorded = sandbox.run("--metrics", "results.json", "--", PY, "job.py")
    assert recorded.receipt["git"]["changed_during_run"] == ["model.bin"]
    assert recorded.receipt["git"]["tree_after"] != recorded.receipt["git"]["tree"]
    assert "warning: the working tree changed while the command ran (model.bin)" in recorded.err

    report = f"Accuracy 0.75 {sandbox.tag(recorded.receipt)}\n"
    code, out = sandbox.check(report)
    assert code == 1
    assert "CHANGED DURING RUN  0.75" in out and "model.bin" in out

    code, out = sandbox.check(report, "--ignore", "model.bin")
    assert code == 0, out
    sandbox.write(".proofofrun/ignore", "# what the job writes\nmodel.bin\n")
    code, out = sandbox.check(report)
    assert code == 0, out
    (sandbox.path / ".proofofrun" / "ignore").unlink()

    # A later run that declares it is good, and settles nothing for the earlier one. Somebody
    # can have made the file while that was going on.
    declared = sandbox.run(
        "--metrics", "results.json", "--output", "model.bin", "--", PY, "job.py"
    ).receipt
    assert declared["git"]["changed_during_run"] == []
    assert sandbox.check(f"Accuracy 0.75 {sandbox.tag(declared)}\n", "--strict")[0] == 0
    code, out = sandbox.check(report)
    assert code == 1 and "CHANGED DURING RUN  0.75" in out, out


EDITS_CODE = """\
import json

with open("train.py", "a") as handle:
    handle.write("# edited while the job was running\\n")
with open("results.json", "w") as handle:
    json.dump({"accuracy": 0.5}, handle)
"""


def test_code_edited_while_the_command_ran(sandbox: Sandbox) -> None:
    sandbox.write("job.py", EDITS_CODE)
    sandbox.commit()
    recorded = sandbox.run("--metrics", "results.json", "--", PY, "job.py")
    git = recorded.receipt["git"]
    assert git["changed_during_run"] == ["train.py"]
    assert git["dirty"] is False  # it was clean when the command started
    # Both states are kept, so the edit can be inspected later.
    assert sandbox.git("diff", "--name-only", git["tree"], git["tree_after"]) == "train.py"

    code, out = sandbox.check(f"Accuracy 0.5 {sandbox.tag(recorded.receipt)}\n")
    assert code == 1
    assert "CHANGED DURING RUN  0.5" in out
    assert "cannot say which version produced the numbers" in out


def test_results_that_cannot_be_read(sandbox: Sandbox) -> None:
    broken = sandbox.emit("accuracy: 0.9")
    entry = broken.receipt["metrics"][0]
    assert entry["values"] == {} and entry["error"].startswith("not valid JSON")
    assert "warning: results file results.json: not valid JSON" in broken.err

    absent = sandbox.run("--metrics", "never.json", "--", PY, "-c", "pass")
    assert absent.receipt["metrics"][0] == {
        "path": "never.json",
        "kind": "missing",
        "written_by_run": False,
        "values": {},
    }
    assert "warning: results file never.json is missing after the run" in absent.err

    partial = sandbox.emit('{"loss": NaN, "accuracy": 0.5}')
    assert partial.receipt["metrics"][0]["values"] == {"accuracy": "0.5"}
    assert (
        "warning: results file results.json: 1 value(s) left out because they are NaN, "
        "infinite or out of range (loss)" in partial.err
    )


def test_several_results_files(sandbox: Sandbox) -> None:
    sandbox.write("eval.json", '{"f1": 0.66}')
    recorded = sandbox.run(
        "--metrics", "results.json", "--metrics", "eval.json", "--", PY, "train.py"
    )
    states = {entry["path"]: entry["written_by_run"] for entry in recorded.receipt["metrics"]}
    assert states == {"results.json": True, "eval.json": False}
    assert "3 results" in recorded.err  # the leftover file's value is not counted


def test_an_output_the_run_did_not_write_is_part_of_the_code(sandbox: Sandbox) -> None:
    """--output train.py, never written, hid later edits to train.py."""
    recorded = sandbox.run("--output", "train.py", *TRAIN_COMMAND)
    assert "output train.py was not written by this run, so it counts as code" in recorded.err
    git = recorded.receipt["git"]
    assert git["excluded"] == [".proofofrun", "results.json"]
    assert git["dirty"] is False
    assert sandbox.git("ls-tree", "-r", "--name-only", git["tree"]).split() == [
        "emit.py",
        "train.py",
    ]
    assert sandbox.cli("verify", recorded.receipt["id"])[0] == 0
    report = f"Accuracy 0.8125 {sandbox.tag(recorded.receipt, '@HEAD')}.\n"
    code, out = sandbox.check(report, "--strict")
    assert code == 0, out
    sandbox.write("train.py", TRAIN + "# edited\n")
    sandbox.commit("edit")
    code, out = sandbox.check(report, "--strict")
    assert code == 1 and "WRONG CODE" in out and "differs from HEAD in train.py" in out


def test_a_relative_interpreter_in_another_folder(sandbox: Sandbox) -> None:
    """With -C DIR, a receipt had the packages of another Python, the first one on PATH."""
    interpreter = sandbox.write("env/bin/python", f'#!/bin/sh\nexec "{PY}" "$@"\n')
    interpreter.chmod(0o755)
    for options in ((), ("--python", "env/bin/python")):
        receipt = sandbox.run(*options, "--", "env/bin/python", "-c", "pass").receipt
        assert receipt["environment"]["found_by"] == ("flag" if options else "command")


def test_a_damaged_log_or_package_list_is_replaced(sandbox: Sandbox) -> None:
    """A later run with the same output kept the damaged file and threw the good one away."""
    first = sandbox.train()
    sandbox.store.log_path(first["log"]["sha256"]).write_text("")
    sandbox.store.env_path(first["environment"]["hash"]).write_text("{}")
    assert sandbox.cli("verify")[0] == 1
    second = sandbox.train()
    assert second["log"] == first["log"] and second["environment"] == first["environment"]
    code, out, _ = sandbox.cli("verify")
    assert code == 0, out


def test_files_of_a_killed_run_stay_out_of_a_commit(sandbox: Sandbox, plain: Sandbox) -> None:
    sandbox.train()
    sandbox.write(".proofofrun/printed/.tmp-0123456789ab.txt", "half of the outp")
    sandbox.commit("receipts")
    committed = sandbox.git("ls-files", ".proofofrun").split("\n")
    assert ".proofofrun/.gitignore" in committed and not any(".tmp-" in path for path in committed)
    # One that is there is left as it is, and there is none outside a repository.
    sandbox.write(".proofofrun/.gitignore", "printed/\n")
    sandbox.train()
    assert (sandbox.path / ".proofofrun/.gitignore").read_text() == "printed/\n"
    plain.train()
    assert not (plain.path / ".proofofrun/.gitignore").exists()


def test_a_project_whose_gitignore_has_logs(sandbox: Sandbox) -> None:
    """Many have it. A commit then lacked the logs, and verify failed in every clone."""
    sandbox.write(".gitignore", "*.log\nlogs/\nlog/\n*.out\n")
    recorded = sandbox.run(*TRAIN_COMMAND)
    assert "git ignores" not in recorded.err
    sandbox.commit("receipts")
    committed = sandbox.git("ls-files", ".proofofrun").split("\n")
    stored = [path for path in (sandbox.path / ".proofofrun").rglob("*") if path.is_file()]
    assert sorted(committed) == sorted(str(path.relative_to(sandbox.path)) for path in stored)
    assert len(committed) == 4


@pytest.mark.parametrize(
    ("lines", "what"),
    [
        ("*.json\n", "receipt and the package list"),
        ("*.txt\n", "log"),
        (".*\n", "receipt and the log and the package list"),
        ("env/\n*.log\n", None),
        ("*.json\n!.proofofrun/**\n", None),
        (".proofofrun/\n", None),  # somebody wants it then
        (".proofofrun/printed\n", None),
    ],
)
def test_git_ignores_a_part_of_a_receipt(sandbox: Sandbox, lines: str, what: str | None) -> None:
    sandbox.write(".gitignore", lines)
    err = sandbox.run(*TRAIN_COMMAND).err
    if what is None:
        assert "git ignores" not in err
        return
    assert (
        f"note: git ignores the {what} of this run, because .gitignore has the pattern "
        f"{lines.strip()}. verify needs all of a receipt, also in a clone. To commit it, use git "
        "add -f .proofofrun\n"
    ) in err


def test_every_name_of_a_file_with_secrets(sandbox: Sandbox) -> None:
    """All that the reference lists, because a slip would put a private key in a snapshot."""
    reference = Path(__file__).resolve().parents[1] / "docs" / "reference.md"
    listed = reference.read_text(encoding="utf-8").split("not stored.** The names are")[1]
    names = re.findall(r"`([^`]+)`", listed.split("in any directory")[0])
    assert len(names) == 22
    assert sorted(f"**/{name}" for name in names) == sorted(SECRET_PATTERNS)
    secrets = [f"app/{name.replace('*', 'some')}" for name in names] + [".envrc", "id_rsa"]
    for name in secrets:
        sandbox.write(name, "not a real key\n")
    sandbox.write("credentials/helper.py", "x = 1\n")  # code in a folder with such a name
    tree = sandbox.run("--", PY, "-c", "pass").receipt["git"]["tree"]
    assert sorted(sandbox.git("ls-tree", "-r", "--name-only", tree).split()) == sorted(
        [
            *(f".proofofrun/hashed/{name}" for name in secrets),
            "credentials/helper.py",
            "emit.py",
            "train.py",
        ]
    )


def test_files_that_look_like_secrets_are_hashed_but_not_stored(sandbox: Sandbox) -> None:
    """An untracked .env was stored under a ref that a push sends.

    Leaving such files out hid edits to them, so the tree now
    has a placeholder for each that names a hash of its content.
    """
    sandbox.write("deploy/id_ed25519", "a tracked key that is not real\n")
    sandbox.commit("a key that should never have been committed")
    sandbox.write(".env", "API_KEY=not-a-real-key-1234\n")
    sandbox.write("keys/server.pem", "not a real key either\n")
    for name in (".npmrc", ".pypirc", "credentials.json", "secrets.yaml"):
        sandbox.write(f"cfg/{name}", "token=not-a-real-key-5678\n")
    sandbox.write("notes.txt", "draft\n")
    recorded = sandbox.run(*TRAIN_COMMAND)
    tree = recorded.receipt["git"]["tree"]
    names = sandbox.git("ls-tree", "-r", "--name-only", tree).split()
    assert names == [
        ".proofofrun/hashed/.env",
        ".proofofrun/hashed/cfg/.npmrc",
        ".proofofrun/hashed/cfg/.pypirc",
        ".proofofrun/hashed/cfg/credentials.json",
        ".proofofrun/hashed/cfg/secrets.yaml",
        ".proofofrun/hashed/deploy/id_ed25519",
        ".proofofrun/hashed/keys/server.pem",
        "emit.py",
        "notes.txt",
        "train.py",
    ]
    blob = sandbox.git("hash-object", ".env")
    assert sandbox.git("show", f"{tree}:.proofofrun/hashed/.env") == (
        "proofofrun: the content of this file is not stored, because its name looks like that "
        f"of a secret.\nmode 100644\nblob {blob}"
    )
    # The committed key is not listed: the commit has its content.
    assert (
        "warning: the code snapshot does not store files whose names look like secrets. "
        "It has only a hash of each: .env, cfg/.npmrc, cfg/.pypirc, cfg/credentials.json, "
        "cfg/secrets.yaml and 1 more"
    ) in recorded.err
    assert "note: the stored code snapshot includes 1 untracked file: notes.txt" in recorded.err
    assert recorded.receipt["git"]["hashed_patterns"] == list(SECRET_PATTERNS)
    objects = subprocess.run(
        ["git", "cat-file", "--batch-all-objects", "--batch"],
        cwd=sandbox.path,
        capture_output=True,
        check=True,
    ).stdout
    assert b"not-a-real-key" not in objects and b"not a real key" not in objects
    assert b"a tracked key" in objects  # the commit has it, which is not proofofrun's doing
    report = f"Accuracy 0.8125 {sandbox.tag(recorded.receipt)}.\n"
    assert sandbox.check(report, "--strict")[0] == 0
    assert sandbox.cli("verify")[0] == 0
    # The hash still shows an edit. If the file is not part of the experiment, say so.
    sandbox.write(".env", "API_KEY=another\n")
    code, out = sandbox.check(report, "--strict")
    assert code == 1 and "STALE  0.8125  the code changed after run" in out and ".env" in out
    sandbox.write(".proofofrun/ignore", ".env\n")
    code, out = sandbox.check(report, "--strict")
    assert code == 0 and "changes to .env are not counted" in out, out


def test_an_edit_to_a_tracked_file_named_like_a_secret_is_seen(sandbox: Sandbox) -> None:
    """Changing a tracked .env.example from LR=0.1 to 0.5 passed check."""
    sandbox.write(".env.example", "LR=0.1\n")
    sandbox.commit("config")
    recorded = sandbox.run(*TRAIN_COMMAND)
    assert recorded.receipt["git"]["dirty"] is False
    report = f"Accuracy 0.8125 {sandbox.tag(recorded.receipt)}.\n"
    assert sandbox.check(report, "--strict")[0] == 0
    assert sandbox.check(report.replace("]", "@HEAD]"), "--strict")[0] == 0
    sandbox.write(".env.example", "LR=0.5\n")
    sandbox.commit("lr")
    code, out = sandbox.check(report, "--strict")
    assert code == 1 and "STALE  0.8125  the code changed after run" in out, out
    assert ".env.example" in out


def test_restoring_a_snapshot_leaves_a_secret_file_alone(sandbox: Sandbox) -> None:
    """A placeholder at the file's own path would replace a real .env with a line about it."""
    sandbox.write(".env", "API_KEY=real\n")
    receipt = sandbox.train()
    tree = receipt["git"]["tree"]
    sandbox.write("train.py", "broken\n")
    sandbox.git("checkout", tree, "--", ".")
    assert (sandbox.path / "train.py").read_text(encoding="utf-8") == TRAIN
    assert (sandbox.path / ".env").read_text(encoding="utf-8") == "API_KEY=real\n"
    # The placeholder comes back among the receipts, which are not part of the code.
    assert (sandbox.path / ".proofofrun" / "hashed" / ".env").is_file()
    assert sandbox.train()["git"]["tree"] == tree
    assert sandbox.check(f"Accuracy 0.8125 {sandbox.tag(receipt)}.\n", "--strict")[0] == 0
    assert sandbox.cli("verify")[0] == 0


def test_a_snapshot_restored_where_the_secret_file_does_not_exist(
    sandbox: Sandbox, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The restored placeholder is not the file. It must not count as one in the next run."""
    sandbox.write(".env", "API_KEY=real\n")
    sandbox.write("helper.py", "x = 1\n")
    tree = sandbox.train()["git"]["tree"]
    sandbox.git("clone", "-q", str(sandbox.path), str(tmp_path / "clone"))
    clone = Sandbox(tmp_path / "clone", capsys)
    clone.git("fetch", "-q", "origin", f"{REFS}/*:{REFS}/*")
    clone.git("checkout", tree, "--", ".")
    clone.git("commit", "-q", "-m", "restored")
    assert "helper.py" in clone.git("ls-files") and not (clone.path / ".env").exists()
    receipt = clone.train()
    assert receipt["git"]["dirty"] is False
    names = clone.git("ls-tree", "-r", "--name-only", receipt["git"]["tree"]).split()
    assert names == ["emit.py", "helper.py", "train.py"]
    for suffix in ("", "@HEAD"):
        report = f"Accuracy 0.8125 {clone.tag(receipt, suffix)}.\n"
        code, out = clone.check(report, "--strict")
        assert code == 0, out
    assert clone.cli("verify")[0] == 0


def test_a_number_can_be_tied_to_the_tree_of_a_run(sandbox: Sandbox) -> None:
    """The tree of a run has placeholders already. They have to count as the files."""
    sandbox.write(".env.example", "LR=0.1\n")
    sandbox.commit("config")
    sandbox.write(".env", "API_KEY=first\n")
    first = sandbox.train()
    tree = first["git"]["tree"]
    code, out = sandbox.check(f"Accuracy 0.8125 {sandbox.tag(first, '@' + tree)}.\n", "--strict")
    assert code == 0, out
    sandbox.write(".env", "API_KEY=second\n")
    second = sandbox.train()
    code, out = sandbox.check(f"Accuracy 0.8125 {sandbox.tag(second, '@' + tree)}.\n")
    assert code == 1 and f"WRONG CODE  0.8125  run {second['id'][:12]}" in out
    assert f"which differs from {tree} in .env; run {first['id'][:12]} recorded the same" in out


def test_files_that_git_tracks_and_also_ignores(sandbox: Sandbox) -> None:
    """git add passes over such a file once a private index has lost its entry."""
    files = {"cfg/run.cfg": "steps = 100\n", "cfg/.env.example": "LR=0.1\n"}
    for name, text in files.items():
        sandbox.write(name, text)
    sandbox.write(".gitignore", "cfg/\n")
    sandbox.git("add", "-f", ".gitignore", *files)
    sandbox.git("commit", "-q", "-m", "config")
    # cfg is declared as an output, but the run leaves it alone, so it is part of the code.
    receipt = sandbox.run("--output", "cfg", *TRAIN_COMMAND).receipt
    assert receipt["git"]["dirty"] is False and receipt["git"]["changed_during_run"] == []
    code, out = sandbox.check(f"Accuracy 0.8125 {sandbox.tag(receipt, '@HEAD')}.\n", "--strict")
    assert code == 0, out
    for name, text in files.items():
        sandbox.write(name, "edited\n")
        code, out = sandbox.check(f"Accuracy 0.8125 {sandbox.tag(receipt)}.\n", "--strict")
        assert code == 1 and "STALE" in out and f": {name}\n" in out, out
        sandbox.write(name, text)


def test_a_folder_named_like_a_secret_has_ordinary_code_in_it(sandbox: Sandbox) -> None:
    """The patterns are for names of files. A match with a folder would hide what is in it."""
    sandbox.write(".env.d/settings.py", "x = 1\n")
    sandbox.commit("settings")
    sandbox.write("tls.key/load.py", "y = 1\n")
    receipt = sandbox.train()
    names = sandbox.git("ls-tree", "-r", "--name-only", receipt["git"]["tree"]).split()
    assert names == [".env.d/settings.py", "emit.py", "tls.key/load.py", "train.py"]
    for name in (".env.d/settings.py", "tls.key/load.py"):
        text = (sandbox.path / name).read_text(encoding="utf-8")
        sandbox.write(name, "edited\n")
        code, out = sandbox.check(f"Accuracy 0.8125 {sandbox.tag(receipt)}.\n")
        assert code == 1 and "STALE" in out and f": {name}\n" in out, out
        sandbox.write(name, text)


def test_a_secret_file_outside_a_sparse_checkout(sandbox: Sandbox) -> None:
    """git add fails on a pattern that matches only files outside the checkout."""
    sandbox.write("cfg/.env.example", "LR=0.1\n")
    sandbox.commit("config")
    sandbox.git("sparse-checkout", "init", "--cone")
    assert not (sandbox.path / "cfg").exists()
    receipt = sandbox.train()
    assert receipt["git"]["dirty"] is False
    code, out = sandbox.check(f"Accuracy 0.8125 {sandbox.tag(receipt, '@HEAD')}.\n", "--strict")
    assert code == 0, out


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read any file")
def test_a_secret_file_that_git_cannot_read_is_named(sandbox: Sandbox) -> None:
    path = sandbox.write(".env", "API_KEY=not-a-real-key\n")
    path.chmod(0)
    recorded = sandbox.run(*TRAIN_COMMAND)
    path.chmod(0o600)
    message = "git could not hash some files, so the tree hash does not cover them: .env. git says"
    assert message in recorded.err


def test_a_receipt_from_before_secret_files_were_hashed(sandbox: Sandbox) -> None:
    """Such a receipt lists the names as left out, and its tree has no placeholders."""
    sandbox.write(".env.example", "LR=0.1\n")
    sandbox.commit("config")
    sandbox.write(".env", "API_KEY=first\n")
    receipt = sandbox.train()
    git = dict(receipt["git"])
    excludes = Excludes(tuple(git["excluded"]), (*JUNK_PATTERNS, *SECRET_PATTERNS))
    with Repo(sandbox.path).scratch(store=True) as scratch:
        tree = scratch.snapshot(excludes).tree
    assert sandbox.git("ls-tree", "-r", "--name-only", tree).split() == ["emit.py", "train.py"]
    del git["hashed_patterns"], git["ignored_edits"]
    git.update(tree=tree, tree_after=tree, excluded_patterns=list(excludes.patterns))
    old = sandbox.store.write_receipt({**receipt, "git": git})
    report = f"Accuracy 0.8125 {sandbox.tag(old)}.\n"
    assert sandbox.check(report, "--strict")[0] == 0
    assert sandbox.cli("verify", old["id"])[0] == 0
    sandbox.write(".env", "API_KEY=second\n")
    assert sandbox.check(report, "--strict")[0] == 0


def test_an_edit_during_a_run_is_seen_when_git_is_set_to_ignore_stat(sandbox: Sandbox) -> None:
    """With core.ignoreStat, git marks each file it adds to an index as unchanged from then on."""
    sandbox.git("config", "core.ignoreStat", "true")
    sandbox.write("helper.py", "x = 1\n")
    sandbox.write(".env.example", "LR=0.1\n")
    sandbox.commit("helper")
    sandbox.write("other.py", "y = 1\n")  # not committed, so the first snapshot adds it
    edit = "for name in ('helper.py', 'other.py'): open(name, 'a').write('z = 3\\n')"
    git = sandbox.run("--", PY, "-c", edit).receipt["git"]
    assert git["changed_during_run"] == ["helper.py", "other.py"]


def test_check_and_verify_write_nothing_to_a_repository_with_a_split_index(
    sandbox: Sandbox,
) -> None:
    sandbox.git("config", "core.splitIndex", "true")
    for number in range(40):
        sandbox.write(f"module_{number}.py", f"x = {number}\n")
    sandbox.commit("modules")
    sandbox.train()
    before = sorted((sandbox.path / ".git").rglob("*"))
    for number in range(30):
        sandbox.write(f"module_{number}.py", "x = 'edited'\n")
    sandbox.check("Accuracy 0.8125.\n")
    sandbox.cli("verify")
    assert sorted((sandbox.path / ".git").rglob("*")) == before


@pytest.mark.parametrize("flag", ["--skip-worktree", "--assume-unchanged"])
def test_a_file_git_is_told_to_skip_is_still_hashed(sandbox: Sandbox, flag: str) -> None:
    """With either flag set, a patched train.py gave the HEAD tree."""
    sandbox.git("update-index", flag, "train.py")
    sandbox.write("train.py", TRAIN.replace("< 13", "< 14"))
    recorded = sandbox.run(*TRAIN_COMMAND)
    git = recorded.receipt["git"]
    assert git["tree"] != sandbox.git("rev-parse", "HEAD^{tree}")
    assert git["dirty"] is True and git["changes"] == [{"path": "train.py", "status": "M"}]
    assert (
        "warning: git is set to skip these files (skip-worktree or assume-unchanged), but they "
        "differ from HEAD. The tree hash has them as they are on disk: train.py"
    ) in recorded.err
    value = recorded.receipt["metrics"][0]["values"]["accuracy"]
    code, out = sandbox.check(f"Accuracy {value} {sandbox.tag(recorded.receipt, '@HEAD')}.\n")
    assert code == 1 and "WRONG CODE" in out and "differs from HEAD in train.py" in out, out
    # The user's own index keeps its flag.
    listing = sandbox.git("ls-files", "-v", "train.py")
    assert listing == ("S train.py" if flag == "--skip-worktree" else "h train.py")


def test_a_large_file_that_git_does_not_have_is_named(sandbox: Sandbox) -> None:
    """A 60 MB untracked file grew .git with no warning."""
    (sandbox.path / "big.bin").write_bytes(b"\0" * (10 * 1024 * 1024))
    recorded = sandbox.run(*TRAIN_COMMAND)
    assert (
        "the stored code snapshot includes large files that git does not have yet: big.bin (10 MB)"
    ) in recorded.err
    # A file the run reads must not be declared as an output.
    assert "declare those the run reads with --input, which still records their hash" in (
        recorded.err
    )
    assert "big.bin (10 MB)" in " ".join(recorded.receipt["warnings"])


def test_a_large_file_the_run_writes_is_named(sandbox: Sandbox) -> None:
    """The tree after the run is kept too, so a big file the run wrote is in .git."""
    write = "open('checkpoint.bin', 'wb').write(bytes(10 * 1024 * 1024))"
    recorded = sandbox.run("--", PY, "-c", write)
    assert recorded.receipt["git"]["changed_during_run"] == ["checkpoint.bin"]
    assert (
        "the stored code snapshot includes large files that git does not have yet: "
        "checkpoint.bin (10 MB)"
    ) in recorded.err
    # Declared as an output, it stays out of the snapshot and nothing is said.
    recorded = sandbox.run("--output", "checkpoint.bin", "--", PY, "-c", write)
    assert "large files" not in recorded.err


def test_a_deeply_nested_results_file_is_recorded(sandbox: Sandbox) -> None:
    """Deep nesting crashed after the command had run, and left a log."""
    write = "open('results.json', 'w').write('[' * {0} + '0.5' + ']' * {0})"
    recorded = sandbox.run("--metrics", "results.json", "--", PY, "-c", write.format(5000))
    assert recorded.code == 0
    entry = recorded.receipt["metrics"][0]
    if sys.version_info >= (3, 12):
        ((key, value),) = entry["values"].items()
        assert value == "0.5" and key.count(".") == 4999
    else:  # Python 3.10 and 3.11 read JSON only to about the recursion limit
        assert entry["error"] == "nested too deeply to read"
    recorded = sandbox.run("--metrics", "results.json", "--", PY, "-c", write.format(200_000))
    entry = recorded.receipt["metrics"][0]
    assert entry["error"] == "nested too deeply to read" and entry["values"] == {}
    assert recorded.code == 0
    assert not list(sandbox.store.logs_dir.glob(".tmp-*"))


def test_a_results_file_with_many_numbers_gets_a_warning(sandbox: Sandbox) -> None:
    write = "import json; json.dump({{'v': list(range({}))}}, open('results.json', 'w'))"
    recorded = sandbox.run("--metrics", "results.json", "--", PY, "-c", write.format(201))
    assert "results file results.json has 201 numbers; with that many" in recorded.err
    recorded = sandbox.run("--metrics", "results.json", "--", PY, "-c", write.format(200))
    assert "with that many" not in recorded.err


AFTER_THE_COMMAND = "came after the command had ended, so the receipt is written first"


@pytest.mark.usefixtures("default_signals")
@pytest.mark.parametrize("name", ["SIGTERM", "SIGHUP", "SIGINT"])
@pytest.mark.parametrize("where", ["before the command", "after the command"])
def test_a_stop_signal_leaves_nothing_behind(
    sandbox: Sandbox,
    monkeypatch: pytest.MonkeyPatch,
    temporary_folder: Path,
    where: str,
    name: str,
) -> None:
    """SIGTERM before the handlers were set left a temporary folder.

    After the command it takes a second signal to stop the run.
    """
    signum = getattr(signal, name)
    from proofofrun import gitstate
    from proofofrun import record as recorder

    monkeypatch.setattr(recorder, "_NEW_REQUEST_SECONDS", 0.0)

    def stop() -> None:
        os.kill(os.getpid(), signum)

    if where == "before the command":
        snapshot = gitstate.Scratch.snapshot

        def snapshot_then_stop(self: gitstate.Scratch, excludes: gitstate.Excludes) -> object:
            stop()
            return snapshot(self, excludes)

        monkeypatch.setattr(gitstate.Scratch, "snapshot", snapshot_then_stop)
    else:
        load = recorder.load_metrics

        def load_then_stop(path: Path) -> object:
            stop()
            stop()
            return load(path)

        monkeypatch.setattr(recorder, "load_metrics", load_then_stop)
    code, _, err = sandbox.cli("run", *TRAIN_COMMAND)
    assert code == 128 + signum
    assert f"proofofrun: stopped by {name}; no receipt was written" in err
    assert (f"{name} {AFTER_THE_COMMAND}" in err) is (where == "after the command")
    assert list(temporary_folder.iterdir()) == []
    assert sandbox.store.paths() == []
    assert not list(sandbox.store.logs_dir.glob(".tmp-*"))
    assert signal.getsignal(signum) is DEFAULT_SIGNALS[signum]


def test_other_users_cannot_read_the_temporary_files(
    sandbox: Sandbox, temporary_folder: Path
) -> None:
    usual = os.umask(0)
    try:
        folder = Path(Repo(sandbox.path).temporary_folder())
    finally:
        os.umask(usual)
    assert folder.parent == temporary_folder and folder.stat().st_mode & 0o777 == 0o700
    delete_temporary_folders()
    assert not folder.exists()


def test_a_run_in_another_thread_leaves_the_temporary_files_of_this_one(sandbox: Sandbox) -> None:
    folder = Path(Repo(sandbox.path).temporary_folder())
    codes = []

    def run() -> None:
        codes.append(main(["-C", str(sandbox.path), "run", "--", PY, "-c", "pass"]))

    other = threading.Thread(target=run)
    other.start()
    other.join()
    assert codes == [0] and folder.exists()
    delete_temporary_folders()
    assert not folder.exists()


def test_a_temporary_folder_with_a_relative_path(
    sandbox: Sandbox, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TMPDIR=. did that. git looked for the folder from where it was started."""
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path / "elsewhere")
    monkeypatch.setattr(tempfile, "tempdir", ".")
    recorded = sandbox.run(*TRAIN_COMMAND)
    assert recorded.receipt["git"]["tree"] and "warning" not in recorded.err
    assert sandbox.cli("verify")[0] == 0
    assert list(Path().iterdir()) == []


@pytest.mark.usefixtures("default_signals")
@pytest.mark.parametrize("name", ["SIGTERM", "SIGINT"])
@pytest.mark.parametrize("command", [("run", *TRAIN_COMMAND), ("check", "report.md")])
@pytest.mark.parametrize("moment", ["mkdir", "rmtree"])
def test_a_stop_signal_while_a_temporary_folder_is_made_or_deleted(
    sandbox: Sandbox,
    monkeypatch: pytest.MonkeyPatch,
    temporary_folder: Path,
    moment: str,
    command: tuple[str, ...],
    name: str,
) -> None:
    """It stayed there if the signal came just then, which takes longer on a busy computer."""
    sandbox.train()
    sandbox.write("report.md", "Accuracy 0.8125.\n")
    signum = getattr(signal, name)
    module: Any = os if moment == "mkdir" else shutil
    real = getattr(module, moment)
    stopped: list[str] = []

    def stop_there(path: Any, *args: Any, **options: Any) -> None:
        if not os.path.basename(path).startswith("proofofrun-"):
            return real(path, *args, **options)
        stopped.append(str(path))
        if moment == "mkdir":
            real(path, *args, **options)
        os.kill(os.getpid(), signum)
        if moment == "rmtree":  # each time, also when what is left is deleted at the end
            real(path, *args, **options)

    monkeypatch.setattr(module, moment, stop_there)
    code, _, _ = sandbox.cli(*command)
    assert code == 128 + signum
    assert len(stopped) >= (1 if moment == "mkdir" else 2)
    assert list(temporary_folder.iterdir()) == []
    assert signal.getsignal(signum) is DEFAULT_SIGNALS[signum]


@pytest.mark.usefixtures("default_signals")
@pytest.mark.parametrize("name", ["SIGTERM", "SIGHUP", "SIGINT"])
def test_one_stop_signal_after_the_command_lets_the_receipt_be_written(
    sandbox: Sandbox, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """run stopped at once, and the receipt of a command that had ended was lost.

    SLURM, systemd and timeout signal each process of a run. The command can have ended
    before run gets its own signal, and SLURM and timeout can send it twice.
    """
    signum = getattr(signal, name)
    from proofofrun import record as recorder

    load = recorder.load_metrics

    def load_then_stop(path: Path) -> object:
        for _ in range(3):
            os.kill(os.getpid(), signum)
        return load(path)

    monkeypatch.setattr(recorder, "load_metrics", load_then_stop)
    code, _, err = sandbox.cli("run", *TRAIN_COMMAND)
    assert code == 0, err
    note = f"{name} {AFTER_THE_COMMAND}. To stop that, send it again after 2 seconds"
    assert err.count(f"proofofrun: note: {note}\n") == 1
    ((receipt,), _) = sandbox.store.load_all()
    assert (receipt["exit_code"], receipt["signal"]) == (0, None)
    assert receipt["metrics"][0]["values"]
    assert f"proofofrun: cite it as [run:{receipt['id'][:12]}]" in err
    assert signal.getsignal(signum) is DEFAULT_SIGNALS[signum]
    assert sandbox.cli("verify")[0] == 0


@pytest.mark.usefixtures("default_signals")
@pytest.mark.parametrize("name", ["SIGTERM", "SIGHUP", "SIGINT"])
def test_a_stop_signal_while_the_command_is_being_started_reaches_it(
    sandbox: Sandbox, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """proofofrun said that it had stopped, and the command went on by itself."""
    from proofofrun import runner

    signum = getattr(signal, name)
    children = []

    class SignalledWhenStarted(subprocess.Popen):  # type: ignore[type-arg]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            children.append(self)
            os.kill(os.getpid(), signum)
            time.sleep(0.01)  # the handler has run by now, and Popen has not returned

    fake = SimpleNamespace(Popen=SignalledWhenStarted, PIPE=subprocess.PIPE)
    monkeypatch.setattr(runner, "subprocess", fake)
    code, _, err = sandbox.cli("run", "--", "sleep", "30")
    (child,) = children
    ended_with = child.poll()
    child.kill()
    assert ended_with == -signum, "the command was left running"
    assert code == 128 + signum, err
    ((receipt,), _) = sandbox.store.load_all()
    assert (receipt["exit_code"], receipt["signal"]) == (128 + signum, name)
    default = signal.default_int_handler if name == "SIGINT" else signal.SIG_DFL
    assert signal.getsignal(signum) is default


@pytest.mark.usefixtures("default_signals")
@pytest.mark.parametrize("name", ["SIGTERM", "SIGHUP"])
@pytest.mark.parametrize("where", ["as the receipt is put in place", "as the summary is printed"])
def test_a_stop_signal_after_the_receipt_is_written_names_it(
    sandbox: Sandbox, monkeypatch: pytest.MonkeyPatch, where: str, name: str
) -> None:
    """A receipt in place is complete, so run must not say that none was written."""
    signum = getattr(signal, name)
    from proofofrun import record as recorder

    monkeypatch.setattr(recorder, "_NEW_REQUEST_SECONDS", 0.0)

    def stop() -> None:
        os.kill(os.getpid(), signum)
        os.kill(os.getpid(), signum)

    replace = os.replace
    summary_line = recorder.summary_line

    def replace_then_stop(source: Any, target: Any) -> None:
        replace(source, target)
        if Path(target).parent == sandbox.store.receipts_dir:
            stop()

    def stop_then_summary(receipt: dict[str, Any]) -> str:
        stop()
        return summary_line(receipt)

    with monkeypatch.context() as patch:
        if where == "as the receipt is put in place":
            patch.setattr(os, "replace", replace_then_stop)
        else:
            patch.setattr(recorder, "summary_line", stop_then_summary)
        code, _, err = sandbox.cli("run", *TRAIN_COMMAND)
    (path,) = sandbox.store.paths()
    written = path.name[:12]
    assert code == 128 + signum
    assert f"proofofrun: stopped by {name} after receipt {written} was written" in err
    assert f"proofofrun: cite it as [run:{written}]" in err
    assert "no receipt was written" not in err
    assert not list(sandbox.store.logs_dir.glob(".tmp-*"))
    assert not list(sandbox.store.receipts_dir.glob(".tmp-*"))
    assert signal.getsignal(signum) is signal.SIG_DFL
    assert sandbox.cli("verify")[0] == 0


# A git that every signal reaches. Each call is ended by one, and works when it is repeated.
# Like the real one it leaves its lock file behind if the signal is SIGUSR1.
GIT_THAT_IS_SIGNALLED = """#!/bin/sh
if [ -e '{works}' ]; then
    rm '{works}'
    exec '{git}' "$@"
fi
: > '{works}'
echo >> '{ended}'
[ {name} = USR1 ] && [ -n "$GIT_INDEX_FILE" ] && : > "$GIT_INDEX_FILE.lock"
kill -{name} $$
"""


@pytest.mark.usefixtures("default_signals")
@pytest.mark.parametrize("name", ["TERM", "INT", "HUP", "USR1"])
def test_a_signal_that_ends_the_git_of_run_as_well(
    sandbox: Sandbox, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str
) -> None:
    """The receipt then had no tree for the code after the run, and the snapshot was not kept.

    A Ctrl-C that is typed while run writes the receipt reaches git too, and so does a signal
    that SLURM sends to each process of a job.
    """
    sandbox.write("train.py", (sandbox.path / "train.py").read_text() + "# tweak\n")
    expected = sandbox.train()["git"]
    assert expected["tree_stored"] is True and expected["dirty"] is True
    folder = tmp_path / "bin"
    folder.mkdir()
    ended = tmp_path / "ended"
    script = GIT_THAT_IS_SIGNALLED.format(
        works=tmp_path / "works", ended=ended, git=shutil.which("git"), name=name
    )
    (folder / "git").write_text(script)
    (folder / "git").chmod(0o755)
    with monkeypatch.context() as patch:
        patch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")
        recorded = sandbox.run(*TRAIN_COMMAND)
    assert len(ended.read_text().splitlines()) > 5
    assert recorded.receipt["warnings"] == []
    assert recorded.receipt["git"] == expected


NOT_PASSED_ON = "came before the command started or after it ended, so the command did not get it"


@pytest.mark.usefixtures("default_signals")
@pytest.mark.parametrize("name", ["SIGUSR1", "SIGUSR2"])
@pytest.mark.parametrize(
    "when", ["before the command", "as it is started", "as it exits", "after the command"]
)
def test_a_signal_for_the_command_while_it_is_not_running(
    sandbox: Sandbox, monkeypatch: pytest.MonkeyPatch, when: str, name: str
) -> None:
    """SLURM can send SIGUSR1 or SIGUSR2 before a time limit. Either ended proofofrun.

    Passed on as the command is started, it would end the command before it can handle it.
    """
    signum = getattr(signal, name)
    from proofofrun import gitstate, runner
    from proofofrun import record as recorder

    sent = []

    def send() -> None:
        if not sent:
            sent.append(signum)
            os.kill(os.getpid(), signum)

    if when == "before the command":
        snapshot = gitstate.Scratch.snapshot

        def send_then_snapshot(self: gitstate.Scratch, excludes: gitstate.Excludes) -> object:
            send()
            return snapshot(self, excludes)

        monkeypatch.setattr(gitstate.Scratch, "snapshot", send_then_snapshot)
    elif when == "after the command":
        load = recorder.load_metrics

        def send_then_load(path: Path) -> object:
            send()
            return load(path)

        monkeypatch.setattr(recorder, "load_metrics", send_then_load)
    else:

        class SignalledAtTheStartOrEnd(subprocess.Popen):  # type: ignore[type-arg]
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                if when == "as it is started":
                    send()
                    time.sleep(0.01)  # the handler has run by now, and Popen has not returned

            def wait(self, timeout: float | None = None) -> int:
                code = super().wait(timeout)
                if when == "as it exits":
                    send()
                return code

        fake = SimpleNamespace(Popen=SignalledAtTheStartOrEnd, PIPE=subprocess.PIPE)
        monkeypatch.setattr(runner, "subprocess", fake)
    code, _, err = sandbox.cli("run", *TRAIN_COMMAND)
    assert sent == [signum]
    assert code == 0, err
    assert f"proofofrun: note: {name} {NOT_PASSED_ON}\n" in err
    ((receipt,), _) = sandbox.store.load_all()
    assert (receipt["exit_code"], receipt["signal"]) == (0, None)
    assert signal.getsignal(signum) is DEFAULT_SIGNALS[signum]


def test_the_snapshot_limit_covers_what_the_run_writes(sandbox: Sandbox) -> None:
    """An 11 MiB file the run wrote went into .git despite the limit."""
    write = "import os; open('blob.bin', 'wb').write(os.urandom(2 * 1024 * 1024))"
    recorded = sandbox.run("--snapshot-limit-mb", "1", "--", PY, "-c", write)
    git = recorded.receipt["git"]
    assert git["tree_stored"] is True  # the tree the run started from is small and is kept
    assert "after the run is recorded by its hash only" in recorded.err
    assert sandbox.git("for-each-ref", "--format=%(refname)", REFS) == f"{REFS}/trees/{git['tree']}"
    blob = sandbox.git("hash-object", "blob.bin")
    stored = subprocess.run(["git", "cat-file", "-e", blob], cwd=sandbox.path, check=False)
    assert stored.returncode != 0, "the file the run wrote is in .git"
    assert sandbox.cli("verify")[0] == 0


def test_the_snapshot_limit_and_a_declared_file_that_was_not_written(sandbox: Sandbox) -> None:
    """The file goes back into the tree of the code, with content that was only hashed."""
    sandbox.write("config.yaml", "lr: 1\n")
    write = "import os; open('blob.bin', 'wb').write(os.urandom(2 * 1024 * 1024))"
    recorded = sandbox.run(
        "--snapshot-limit-mb", "1", "--output", "config.yaml", "--", PY, "-c", write
    )
    assert recorded.receipt["git"]["tree_stored"] is False
    assert "after the run is recorded by its hash only" in recorded.err
    assert "git refused" not in recorded.err
    assert sandbox.git("for-each-ref", REFS) == ""
    assert "its content was never stored" in sandbox.cli("verify")[1]


# The command exits at once. The background process it starts prints for a minute, or until
# nobody reads its output any more.
TICKING = "(i=0; while [ $i -lt 600 ]; do echo tick; i=$((i+1)); sleep 0.1; done) & echo started"


def test_a_background_process_that_keeps_printing_does_not_hold_up_the_run(
    sandbox: Sandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    """proofofrun read, and timed, until the background process stopped."""
    from proofofrun import runner

    monkeypatch.setattr(runner, "_GRACE_SECONDS", 5.0)
    started = time.monotonic()
    recorded = sandbox.run("--", "sh", "-c", TICKING)
    took = time.monotonic() - started
    assert recorded.code == 0
    assert took < 40, f"run took {took:.1f}s"
    # The duration is the command's own, not the time spent reading after it.
    assert float(recorded.receipt["duration_seconds"]) < 4.5
    assert "the log stops 1 second after the command did" in recorded.err


@pytest.mark.usefixtures("default_signals")
@pytest.mark.parametrize("name", ["SIGTERM", "SIGINT"])
@pytest.mark.parametrize("when", ["as the command exits", "while the output is read"])
def test_a_signal_after_the_command_exits_stops_the_run(
    sandbox: Sandbox, monkeypatch: pytest.MonkeyPatch, when: str, name: str
) -> None:
    """Once the command had exited, proofofrun passed signals on to nobody.

    It takes two of them, because the command can have died of the first.
    """
    from proofofrun import record as recorder
    from proofofrun import runner

    monkeypatch.setattr(recorder, "_NEW_REQUEST_SECONDS", 0.2)
    signum = getattr(signal, name)
    default = DEFAULT_SIGNALS[signum]
    if when == "while the output is read":
        monkeypatch.setattr(runner, "_GRACE_SECONDS", 30.0)

    def stop() -> None:
        if signal.getsignal(signum) is not default:  # or the run is over, and pytest would get it
            os.kill(os.getpid(), signum)

    ended = []
    timers = [threading.Timer(wait, stop) for wait in (0.4, 0.8)]

    class SignalledWhenDone(subprocess.Popen):  # type: ignore[type-arg]
        def wait(self, timeout: float | None = None) -> int:
            code = super().wait(timeout)
            if not ended:
                ended.append(time.monotonic())
                if when == "as the command exits":
                    os.kill(os.getpid(), signum)
                for timer in timers:
                    timer.start()
            return code

    fake = SimpleNamespace(Popen=SignalledWhenDone, PIPE=subprocess.PIPE)
    monkeypatch.setattr(runner, "subprocess", fake)
    try:
        code, _, err = sandbox.cli("run", "--", "sh", "-c", TICKING)
    finally:
        for timer in timers:
            timer.cancel()
    took = time.monotonic() - ended[0]
    assert code == 128 + signum
    assert f"proofofrun: stopped by {name}; no receipt was written" in err
    assert took < 40, f"run went on for {took:.1f}s"
    assert sandbox.store.paths() == []
    assert not list(sandbox.store.logs_dir.glob(".tmp-*"))
    assert signal.getsignal(signum) is default


def more_than_one_pipe_holds() -> int:
    """Half as much again as a pipe holds.

    proofofrun then waits for its own reader, while the command, whose output two pipes
    can hold, exits before any of it is read.
    """
    ends = os.pipe()
    ask = getattr(fcntl, "F_GETPIPE_SZ", None)
    holds = fcntl.fcntl(ends[0], ask) if ask is not None else 65536
    for end in ends:
        os.close(end)
    return holds * 3 // 2


# Prints as many bytes as its first argument says, then makes the file its second one names.
FILL_THE_PIPES = """
import sys
sys.stdout.write("x" * int(sys.argv[1]))
sys.stdout.flush()
open(sys.argv[2], "w").close()
"""


def started(sandbox: Sandbox, *command: str, **options: Any) -> subprocess.Popen[bytes]:
    """``proofofrun run`` as a process of its own, with pipes for its output."""
    return subprocess.Popen(
        [PY, "-m", "proofofrun", "run", "--", *command],
        cwd=sandbox.path,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        **options,
    )


def test_the_command_gets_the_descriptors_that_are_open(sandbox: Sandbox) -> None:
    """A shell opens one for each <(...), and cat <(echo hi) did not find it.

    None of our own are among them.
    """
    reader, writer = os.pipe()
    os.write(writer, b"hi\n")
    os.close(writer)
    script = """if True:
        import os, sys
        for number in range(3, 200):
            try:
                os.fstat(number)
            except OSError:
                continue
            print(number, open(sys.argv[1]).read(), end="", flush=True)
    """
    name = f"/dev/fd/{reader}"
    with started(sandbox, PY, "-c", script, name, pass_fds=[reader]) as process:
        os.close(reader)
        out, err = process.communicate(timeout=60)
    assert (process.returncode, out) == (0, f"{reader} hi\n".encode()), err


def test_a_reader_that_pauses_gets_all_of_the_output(sandbox: Sandbox, tmp_path: Path) -> None:
    """An earlier version of the copying gave up after 6 s.

    The log and the reader then lost the end of the output, and the exit status was 134.
    """
    size = more_than_one_pipe_holds()
    command = [PY, "-c", FILL_THE_PIPES, str(size), str(tmp_path / "done")]
    with started(sandbox, *command) as process:
        time.sleep(7)
        out, err = process.communicate()
    assert process.returncode == 0, err
    assert out == b"x" * size
    assert b"background process" not in err
    (log,) = sandbox.store.logs_dir.glob("*.txt")
    assert log.read_bytes() == b"x" * size


def test_a_stop_signal_while_the_reader_pauses(sandbox: Sandbox, tmp_path: Path) -> None:
    """The thread that copies the output must not keep a lock that Python needs to exit."""
    done = tmp_path / "done"
    command = [PY, "-c", FILL_THE_PIPES, str(more_than_one_pipe_holds()), str(done)]
    with started(sandbox, *command) as process:
        assert process.stderr is not None
        give_up = time.monotonic() + 30
        while not done.exists() and time.monotonic() < give_up:
            time.sleep(0.05)
        if not done.exists():
            process.communicate()  # reading the output lets the run end
            pytest.skip("the pipes of this system hold too little")
        time.sleep(0.5)
        process.send_signal(signal.SIGTERM)
        time.sleep(2.5)
        assert process.poll() is None, "one signal must not throw the receipt away"
        process.send_signal(signal.SIGTERM)
        code = process.wait(timeout=30)
        err = process.stderr.read().decode()
    assert code == 143, err
    first, second = err.splitlines()
    assert first.startswith(f"proofofrun: note: SIGTERM {AFTER_THE_COMMAND}")
    assert second == "proofofrun: stopped by SIGTERM; no receipt was written"
    assert sandbox.store.paths() == []
    assert not list(sandbox.store.logs_dir.glob(".tmp-*"))


@pytest.mark.parametrize("name", ["HUP", "USR1"])
def test_a_run_under_nohup_survives_the_terminal_closing(sandbox: Sandbox, name: str) -> None:
    """nohup works by ignoring SIGHUP. run put a handler in place, so the command was ended.

    A SIGUSR1 that is ignored when run starts stays ignored in the same way.
    """
    wait = "import time; print('started', flush=True); time.sleep(2); print('finished')"
    command = [PY, "-m", "proofofrun", "run", "--", PY, "-c", wait]
    with subprocess.Popen(
        ["sh", "-c", f'trap "" {name}; exec "$@"', "sh", *command],
        cwd=sandbox.path,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    ) as process:
        assert process.stdout is not None
        assert process.stdout.readline() == b"started\n"
        os.killpg(process.pid, getattr(signal, f"SIG{name}"))
        out, err = process.communicate()
    assert process.returncode == 0, err
    assert out == b"finished\n"
    assert len(sandbox.store.paths()) == 1


def test_a_log_that_cannot_be_written_does_not_hang_the_command(sandbox: Sandbox) -> None:
    """On a full disk the copying stopped, and the command waited for ever on a full pipe."""
    command = [PY, "-m", "proofofrun", "run", "--", PY, "-c", "print('x' * 400_000)"]
    proc = subprocess.run(
        ["sh", "-c", 'ulimit -f 100; exec "$@"', "sh", *command],  # at most 100 blocks a file
        cwd=sandbox.path,
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert proc.stdout == b"x" * 400_000 + b"\n"
    message = "the command finished with exit status 0, but no receipt was written: "
    assert message in proc.stderr.decode()
    assert proc.returncode == 2
    assert sandbox.store.paths() == []
    assert not list(sandbox.store.logs_dir.glob(".tmp-*"))


@pytest.mark.parametrize(
    ("folder", "message"),
    [
        ("envs", "cannot record a run, so the command was not run: "),
        ("receipts", "the command finished with exit status 0, but no receipt was written: "),
    ],
    ids=["before the command", "after it"],
)
def test_a_disk_that_fills_up_leaves_no_half_receipt(
    sandbox: Sandbox, monkeypatch: pytest.MonkeyPatch, folder: str, message: str
) -> None:
    whole = Path.write_bytes

    def half(self: Path, data: bytes) -> int:
        if self.parent.name != folder:
            return whole(self, data)
        whole(self, data[: len(data) // 2])
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(Path, "write_bytes", half)
    code, _, err = sandbox.cli("run", "--", PY, "-c", "print('done')")
    assert code == 2
    assert message in err and "No space left on device" in err
    assert list((sandbox.path / ".proofofrun" / folder).iterdir()) == []


def test_an_error_of_git_after_the_command(
    sandbox: Sandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The exit status was 2 whatever the command had returned, as if it had not run."""

    def fail(*_args: Any) -> None:
        raise GitError("git status failed: no luck")

    monkeypatch.setattr(record, "_results", fail)
    code, _, err = sandbox.cli("run", "--", PY, "-c", "raise SystemExit(7)")
    assert code == 7
    assert (
        "proofofrun: the command finished with exit status 7, but no receipt was written: git "
        "status failed: no luck\n"
    ) in err


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write anywhere")
def test_a_command_whose_run_cannot_be_recorded_is_not_started(sandbox: Sandbox) -> None:
    sandbox.store.logs_dir.mkdir(parents=True)
    sandbox.store.logs_dir.chmod(0o500)
    code, _, err = sandbox.cli("run", "--", PY, "-c", "open('ran', 'w')")
    sandbox.store.logs_dir.chmod(0o700)
    assert code == 2
    assert "proofofrun: cannot record a run, so the command was not run: " in err
    assert not (sandbox.path / "ran").exists()


def test_git_is_told_to_read_patterns_literally(
    sandbox: Sandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    """git --literal-pathspecs sets this variable for its hooks. git add then failed."""
    before = sandbox.train()
    monkeypatch.setenv("GIT_LITERAL_PATHSPECS", "1")
    receipt = sandbox.train()
    assert receipt["git"]["tree"] == before["git"]["tree"]
    assert receipt["warnings"] == []


def test_a_commit_made_during_the_run(sandbox: Sandbox) -> None:
    """The receipt names the commit from before, because the command started on that code."""
    commit = ("git", "commit", "-q", "--allow-empty", "-m", "during the run")
    before = sandbox.git("rev-parse", "HEAD")
    recorded = sandbox.run("--", *commit)
    after = sandbox.git("rev-parse", "HEAD")
    warning = f"HEAD moved during the run, from {before[:12]} to {after[:12]}"
    assert recorded.receipt["git"]["commit"] == before
    assert recorded.receipt["warnings"] == [warning]
    assert f"proofofrun: warning: {warning}\n" in recorded.err
    # The first commit of a branch, or of a repository.
    sandbox.git("checkout", "-q", "--orphan", "other")
    recorded = sandbox.run("--", *commit)
    first = sandbox.git("rev-parse", "HEAD")
    assert recorded.receipt["git"]["commit"] is None
    assert recorded.receipt["warnings"] == [
        f"HEAD moved during the run, from no commit to {first[:12]}"
    ]


def test_a_tracked_results_file_with_staged_changes(sandbox: Sandbox) -> None:
    """The results file is taken out of a private index only. Nothing of the user's moves."""
    sandbox.write("results.json", "{}")
    sandbox.write("out/keep.txt", "committed")
    sandbox.commit("track outputs")
    sandbox.write("results.json", '{"staged": 1}')
    sandbox.git("add", "results.json")
    sandbox.write("results.json", '{"not staged": 2}')
    sandbox.write("out/keep.txt", "edited by hand")

    # What the run writes to out/ is an output. The tracked file that it leaves alone is not.
    script = "import runpy; runpy.run_path('train.py'); open('out/new.txt', 'w').write('x')"
    recorded = sandbox.run("--metrics", "results.json", "--output", "out", "--", PY, "-c", script)

    git = recorded.receipt["git"]
    assert git["changes"] == [{"path": "out/keep.txt", "status": "M"}]
    assert sandbox.git("ls-tree", "-r", "--name-only", git["tree"]) == (
        "emit.py\nout/keep.txt\ntrain.py"
    )
    assert sandbox.git("show", f"{git['tree']}:out/keep.txt") == "edited by hand"
    # The index still holds what the user staged, and the files are where they were.
    assert sandbox.git("show", ":results.json") == '{"staged": 1}'
    assert (sandbox.path / "out" / "keep.txt").read_text() == "edited by hand"
    assert '"accuracy": 0.8125' in (sandbox.path / "results.json").read_text()
    assert sandbox.cli("verify")[0] == 0


def test_a_submodule_is_recorded_by_its_commit_only(sandbox: Sandbox) -> None:
    library = sandbox.path.parent / "library"
    library.mkdir()
    sandbox.git("init", "-q", "-b", "main", cwd=library)
    (library / "lib.py").write_text("FACTOR = 2\n")
    sandbox.git("add", "-A", cwd=library)
    sandbox.git("commit", "-q", "-m", "library", cwd=library)
    sandbox.git(
        "-c", "protocol.file.allow=always", "submodule", "--quiet", "add", str(library), "lib"
    )
    sandbox.commit("add submodule")

    clean = sandbox.run("--", PY, "-c", "pass").receipt
    assert clean["git"]["dirty"] is False and clean["warnings"] == []

    # An uncommitted edit inside the submodule is noticed, but it is not in the tree hash.
    (sandbox.path / "lib" / "lib.py").write_text("FACTOR = 3\n")
    edited = sandbox.run("--", PY, "-c", "pass")
    assert edited.receipt["git"]["dirty"] is True
    assert edited.receipt["git"]["tree"] == clean["git"]["tree"]
    assert edited.receipt["git"]["nested_edits"] == ["lib/lib.py"]
    assert (
        "warning: a git repository inside this one is recorded by its commit only, so the "
        "receipt does not show these uncommitted changes in one: lib/lib.py\n"
    ) in edited.err
    sandbox.write("report.md", "Nothing to check here.\n")
    _, out, _ = sandbox.cli("check", "report.md")
    assert "has uncommitted changes, and check compares only its commit" in out

    # Once it is committed inside the submodule, the tree hash moves.
    sandbox.git("add", "-A", cwd=sandbox.path / "lib")
    sandbox.git("commit", "-q", "-m", "bump", cwd=sandbox.path / "lib")
    bumped = sandbox.run("--", PY, "-c", "pass").receipt
    assert bumped["git"]["tree"] != clean["git"]["tree"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read any file")
def test_a_file_git_cannot_read_is_left_out_with_a_warning(sandbox: Sandbox) -> None:
    locked = sandbox.write("locked.txt", "secret\n")
    locked.chmod(0)
    sandbox.write("new.py", "x = 1\n")
    try:
        recorded = sandbox.run("--", PY, "-c", "pass")
    finally:
        locked.chmod(0o644)
    assert recorded.receipt["warnings"] == [
        "git could not hash some files, so the tree hash does not cover them: locked.txt. git "
        'says: open("locked.txt"): Permission denied'
    ]
    assert "snapshot includes 1 untracked file: new.py\n" in recorded.err
    tree = recorded.receipt["git"]["tree"]
    assert sandbox.git("ls-tree", "-r", "--name-only", tree) == "emit.py\nnew.py\ntrain.py"


def test_a_results_file_with_very_many_numbers_gets_a_warning(sandbox: Sandbox) -> None:
    curve = json.dumps({"loss": [round(1 / (step + 1), 6) for step in range(300)]})
    recorded = sandbox.emit(curve)
    assert len(recorded.receipt["metrics"][0]["values"]) == 300
    assert "warning: results file results.json has 300 numbers" in recorded.err
    assert "[run:<id>#<name>]" in recorded.err
    assert sandbox.emit('{"accuracy": 0.5}').receipt["warnings"] == []


def test_the_ignore_file_keeps_write_ups_out_of_the_code_tree(sandbox: Sandbox) -> None:
    sandbox.write("README.md", "# Project\n")
    sandbox.write("docs/guide.txt", "how to\n")
    sandbox.commit("docs")
    sandbox.write(".proofofrun/ignore", "# not experiment code\n*.md\ndocs/\n")

    first = sandbox.train()
    assert first["git"]["ignored"] == ["*.md", "docs/"]
    assert first["git"]["dirty"] is False
    assert sandbox.git("ls-tree", "-r", "--name-only", first["git"]["tree"]) == "emit.py\ntrain.py"

    # Editing tracked docs and adding new ones changes nothing the receipt covers.
    sandbox.write("README.md", "# Project\n\nNow with results.\n")
    sandbox.write("docs/deep/more.txt", "more\n")
    sandbox.write("report.md", f"Accuracy 0.81 {sandbox.tag(first)}\n")
    second = sandbox.train("--no-snapshot")
    assert second["git"]["dirty"] is False and second["git"]["changes"] == []
    assert second["git"]["tree"] == first["git"]["tree"]
    assert second["git"]["changed_during_run"] == []

    # Nothing of the user's was removed from disk or from their index.
    assert (sandbox.path / "README.md").read_text().endswith("Now with results.\n")
    assert sandbox.git("ls-files") == "README.md\ndocs/guide.txt\nemit.py\ntrain.py"

    # Check and verify agree, and a tag can still name the commit. README.md is
    # tracked, so check says that *.md hides its edit.
    assert first["git"]["ignored_edits"] == [] and second["git"]["ignored_edits"] == ["README.md"]
    commit = first["git"]["commit"]
    code, out, _ = sandbox.cli("check", "report.md")
    assert code == 0, out
    notes = [line for line in out.splitlines() if line.startswith("note:")]
    assert notes == [
        "note: tracked files that differ from HEAD are hidden by ignore patterns: README.md "
        "(pattern *.md). check does not compare these files with the ones a run used"
    ], out
    code, out = sandbox.check(f"Accuracy 0.81 {sandbox.tag(second, '@' + commit)}\n", name="b.md")
    assert code == 0, out
    code, out, _ = sandbox.cli("verify")
    assert code == 0 and out.count("note  the working tree still matches that code tree") == 2

    # Code is still code.
    sandbox.write("train.py", TRAIN + "# edit\n")
    code, out, _ = sandbox.cli("check", "report.md")
    assert code == 1 and "STALE" in out and "train.py" in out


def test_a_results_file_that_git_ignores(sandbox: Sandbox) -> None:
    sandbox.write(".gitignore", "results.json\n")
    sandbox.commit("ignore the results file")
    first = sandbox.train()
    second = sandbox.train()  # results.json exists now, and git ignores it
    for receipt in (first, second):
        assert receipt["warnings"] == []
        assert receipt["git"]["dirty"] is False
        assert receipt["git"]["tree"] == first["git"]["tree"]
        assert receipt["git"]["tree_after"] == first["git"]["tree"]
    code, out, _ = sandbox.cli("verify")
    assert code == 0, out

    report = f"Accuracy 0.81 {sandbox.tag(second)}\n"
    code, out = sandbox.check(report, "--strict")
    assert code == 0, out
    sandbox.write("train.py", TRAIN + "# tweak\n")
    code, out = sandbox.check(report, "--strict")
    assert code == 1
    assert "STALE  0.81" in out and "train.py" in out


WRITES_INTO_OUT = """\
import json
import os
import shutil

os.makedirs("out", exist_ok=True)
with open("out/model.bin", "ab") as handle:
    handle.write(b"weights")
with open("results.json", "w") as handle:
    json.dump({"accuracy": 0.75}, handle)
"""


def test_outputs_and_a_store_that_git_ignores(sandbox: Sandbox) -> None:
    sandbox.write(".gitignore", "out/\n.proofofrun/\n*.json\n")
    # A file that is tracked although its directory is ignored.
    sandbox.write("out/kept.txt", "notes\n")
    sandbox.git("add", "-f", "out/kept.txt")
    sandbox.write("job.py", WRITES_INTO_OUT)
    sandbox.commit("job")
    command = ("--metrics", "results.json", "--output", "out", "--", PY, "job.py")
    first = sandbox.run(*command).receipt
    second = sandbox.run(*command).receipt
    for receipt in (first, second):
        assert receipt["warnings"] == []
        assert receipt["git"]["tree"] == first["git"]["tree"]
        assert receipt["git"]["changed_during_run"] == []
    listed = sandbox.git("ls-tree", "-r", "--name-only", first["git"]["tree"])
    assert listed == ".gitignore\nemit.py\njob.py\nout/kept.txt\ntrain.py"
    code, out, _ = sandbox.cli("verify", second["id"])
    assert code == 0, out
    code, out = sandbox.check(f"Accuracy 0.75 {sandbox.tag(second)}\n", "--strict")
    assert code == 0, out
    assert "note:" not in out


def test_a_declared_path_with_characters_git_treats_as_a_pattern(sandbox: Sandbox) -> None:
    odd = "r\u00e9[su]lt*s?.json"
    lookalike = "r\u00e9slt-s1.json"  # the name above, read as a pattern, would match this
    sandbox.write(".gitignore", "*.json\n!r\u00e9slt-s1.json\n")
    sandbox.commit("ignore results")
    sandbox.write(lookalike, "{}\n")
    recorded = sandbox.emit('{"accuracy": 0.5}', file=odd)
    again = sandbox.emit('{"accuracy": 0.5}', file=odd)
    assert recorded.receipt["warnings"] == [] and again.receipt["warnings"] == []
    assert again.receipt["git"]["excluded"] == [".proofofrun", odd]
    listed = sandbox.git(
        "-c", "core.quotepath=false", "ls-tree", "-r", "--name-only", again.receipt["git"]["tree"]
    )
    assert listed.split("\n") == [".gitignore", "emit.py", lookalike, "train.py"]


@pytest.fixture
def german(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ask git for German messages. It gives them where its translations are installed."""
    monkeypatch.setenv("LC_ALL", "de_DE.UTF-8")
    monkeypatch.setenv("LANGUAGE", "de")


def test_a_translated_git_outside_a_repository(plain: Sandbox, german: None) -> None:
    recorded = plain.run(*TRAIN_COMMAND)
    assert "warning: the code state is not recorded: not a git repository" in recorded.err
    code, out = plain.check(f"Accuracy 0.81 {plain.tag(recorded.receipt)}\n")
    assert code == 0
    assert "note: this is not a git repository, so code changes since the run are unchecked" in out


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read any file")
def test_a_translated_git_and_a_file_it_cannot_read(sandbox: Sandbox, german: None) -> None:
    locked = sandbox.write("locked.txt", "secret\n")
    locked.chmod(0)
    try:
        recorded = sandbox.run("--", PY, "-c", "pass")
    finally:
        locked.chmod(0o644)
    assert recorded.receipt["warnings"] == [
        "git could not hash some files, so the tree hash does not cover them: locked.txt. git "
        'says: open("locked.txt"): Permission denied'
    ]
    assert recorded.receipt["git"]["tree"]


def test_a_script_that_does_not_name_its_interpreter(
    sandbox: Sandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A shell, env and nohup run such a script with sh, and run could not start it."""
    script = sandbox.write("tools/go", 'echo "$0 $1" > out.txt; exit 3\n')
    another = sandbox.write("more tools/go", "#!/bin/sh\nexit 4\n")
    for file in (script, another):
        file.chmod(0o755)
    recorded = sandbox.run("--", "tools/go", "a b")
    assert recorded.code == 3 and recorded.receipt["argv"] == ["tools/go", "a b"]
    assert (sandbox.path / "out.txt").read_text() == "tools/go a b\n"
    # As for a shell, the first on the PATH is the one. Popen goes on to the next.
    monkeypatch.setenv("PATH", f"{another.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("PATH", f"{script.parent}{os.pathsep}{os.environ['PATH']}")
    assert sandbox.run("--", "go", "x").code == 3
    assert (sandbox.path / "out.txt").read_text() == f"{script} x\n"
    # A program for another kind of computer is not one.
    program = sandbox.path / "tools" / "other"
    program.write_bytes(b"\x7fELF\x02\x01\x01" + bytes(200))
    program.chmod(0o755)
    code, _, err = sandbox.cli("run", "--", "tools/other")
    assert code == 126 and "proofofrun: cannot start tools/other: " in err


def test_a_folder_named_in_other_letters_than_on_the_disk(sandbox: Sandbox) -> None:
    """On a Mac, -C MyProject for myproject made a results file look like changed code."""
    other = sandbox.path.parent / "PROJECT"
    if not other.exists():
        pytest.skip("this disk tells the two apart")
    (sandbox.path / "out").mkdir()
    receipt = sandbox.run("-m", "OUT/r.json", "--", PY, "emit.py", "{}", "out/r.json", cwd=other)
    assert receipt.receipt["cwd_in_project"] == "."
    assert [entry["path"] for entry in receipt.receipt["metrics"]] == ["out/r.json"]
    assert receipt.receipt["git"]["changed_during_run"] == []


@pytest.mark.parametrize("folder", ["O'Brien secret", 'a "b" c'])
def test_a_private_receipt_and_a_folder_with_a_quote(sandbox: Sandbox, folder: str) -> None:
    """The part of the path after the quote was left in the warning."""
    python = f"/Users/nobody/{folder}/venv/bin/python"
    recorded = sandbox.train("--private", "--python", python)
    (warning,) = [text for text in recorded["warnings"] if "inspected" in text]
    assert warning.startswith("python could not be inspected")
    assert "nobody" not in json.dumps(recorded)


def test_a_private_receipt_has_no_folders_in_its_messages(
    sandbox: Sandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The path of an Apptainer image and those in two warnings gave the user name away."""
    monkeypatch.setenv("APPTAINER_CONTAINER", "/home/alice/my images/pytorch.sif")
    owned_by_another_user(sandbox, monkeypatch)
    broken = sandbox.path.parent / "my env" / "python3.99"
    broken.parent.mkdir()
    broken.write_text("#!/bin/sh\nexit 1\n")
    broken.chmod(0o755)
    options = ("--python", str(broken), "--", PY, "-c", "pass")
    plain = sandbox.run(*options).receipt
    assert plain["container"]["image"] == "/home/alice/my images/pytorch.sif"
    recorded = sandbox.run("--private", *options)
    receipt = recorded.receipt
    assert receipt["container"]["image"] == "pytorch.sif"
    refused, inspected = receipt["warnings"]
    assert refused.startswith("the code state is not recorded: detected dubious ownership in")
    assert refused.endswith(f"safe.directory {sandbox.path.name}")
    assert inspected.startswith("python3.99 could not be inspected")
    del receipt["argv"]
    assert "/home" not in json.dumps(receipt)
    assert str(sandbox.path.parent) not in json.dumps(receipt)
    # Whoever started the run gets the messages whole.
    assert str(broken) in recorded.err and str(sandbox.path) in recorded.err


def test_what_a_private_receipt_still_contains(sandbox: Sandbox) -> None:
    outside = sandbox.path.parent / "shared-data.csv"
    outside.write_text("x\n1\n")
    (sandbox.path / "sub").mkdir()
    receipt = sandbox.run(
        "--private", "--input", str(outside), "--", PY, "-c", "pass", cwd=sandbox.path / "sub"
    ).receipt
    assert receipt["cwd"] is None
    assert receipt["cwd_in_project"] == "sub"
    assert receipt["git"]["branch"] == "main"
    assert receipt["inputs"][0]["path"] == outside.as_posix()
    assert "/" not in receipt["environment"]["executable"]
    assert receipt["argv"][0] == PY


WRITES_MANY = """\
for index in range(55):
    with open(f"part-{index:02d}.bin", "w") as handle:
        handle.write("x")
"""


def test_long_lists_of_paths_stop_at_fifty(sandbox: Sandbox) -> None:
    for index in range(55):
        sandbox.write(f"notes/n{index:02d}.txt", "note\n")
    sandbox.write("job.py", WRITES_MANY)
    recorded = sandbox.run("--", PY, "job.py")
    git = recorded.receipt["git"]
    assert len(git["changes"]) == 50 and git["changes_omitted"] == 6  # 55 notes and job.py
    assert len(git["changed_during_run"]) == 50 and git["changed_during_run_omitted"] == 5
    assert "and 50 more" in recorded.err
