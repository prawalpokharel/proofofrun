"""Small pieces: results files, file hashes, the matching rule, the runner."""

from __future__ import annotations

import hashlib
import io
import os
import stat
import subprocess
import sys
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from proofofrun import envinfo
from proofofrun.check import (
    BySize,
    Exempt,
    Value,
    can_be_negative,
    looks_like_setting,
    match,
    nearest,
    reads_as_change,
    receipt_values,
)
from proofofrun.gitstate import GitError, is_ignored
from proofofrun.hashing import describe, look, sha256_file, signature, version_of
from proofofrun.metrics import _flatten, _Literal, load_metrics, parse_metrics
from proofofrun.numbers import parse_report
from proofofrun.outputs import History, could_mix, files_left, files_written, shared_results
from proofofrun.record import _Input, find_project
from proofofrun.runner import CommandStartError, find_command, run_and_log

PY = sys.executable

# --- results files -----------------------------------------------------------------------


def test_results_are_flattened_with_dotted_names() -> None:
    values, notes = parse_metrics(
        '{"accuracy": 0.9120, "loss": {"final": 1e-3, "curve": [1, 2.50]}, "name": "x", "ok": true}'
    )
    assert values == {
        "accuracy": "0.9120",  # kept as written, trailing zero and all
        "loss.final": "1e-3",
        "loss.curve.0": "1",
        "loss.curve.1": "2.50",
    }
    assert notes == []


def test_a_bare_number_or_list_is_a_results_file_too() -> None:
    assert parse_metrics("42")[0] == {"value": "42"}
    assert parse_metrics("[0.5, -7]")[0] == {"0": "0.5", "1": "-7"}


def test_a_results_file_with_too_many_numbers() -> None:
    values, notes = parse_metrics(f'{{"curve": {list(range(10_003))}}}')
    assert len(values) == 10_000 and list(values.items())[-1] == ("curve.9999", "9999")
    assert notes == ["only the first 10000 of 10003 numbers were kept"]


def test_nan_and_infinity_are_left_out_with_a_note() -> None:
    values, notes = parse_metrics('{"loss": NaN, "accuracy": 0.5, "best": -Infinity}')
    assert values == {"accuracy": "0.5"}
    assert notes == [
        "2 value(s) left out because they are NaN, infinite or out of range (loss, best)"
    ]


def test_a_number_too_large_to_be_a_result_is_left_out() -> None:
    values, notes = parse_metrics('{"accuracy": 0.5, "junk": 1e+99999999, "tiny": 2E-5000}')
    assert values == {"accuracy": "0.5"}
    assert notes == [
        "2 value(s) left out because they are NaN, infinite or out of range (junk, tiny)"
    ]
    # A receipt written by something else may still contain one. It backs nothing.
    receipt = {
        "id": "a" * 64,
        "argv": ["train", "--lr", "1e9999999"],
        "metrics": [
            {
                "path": "r.json",
                "written_by_run": True,
                "values": {"a": "0.5", "b": "1e+99999999", "c": "NaN"},
            }
        ],
    }
    assert [value.label for value in receipt_values(receipt)] == ["a"]


def test_two_numbers_with_the_same_dotted_name() -> None:
    values, notes = parse_metrics('{"a.b": 1, "a": {"b": 2}, "c": 3}')
    assert values == {"a.b": "2", "c": "3"}
    assert notes == [
        "1 name(s) are used for more than one number once nested names are joined "
        "with dots (a.b); the last value was kept"
    ]


def test_a_key_that_comes_twice_in_one_object() -> None:
    """Python keeps the last one, and the first was gone without a word."""
    text = '{"accuracy": 0.1, "n": 5, "accuracy": 0.9, "by": [{"f1": 1}, {"f1": 2, "f1": 3}]}'
    values, notes = parse_metrics(text)
    assert values == {"accuracy": "0.9", "n": "5", "by.0.f1": "1", "by.1.f1": "3"}
    assert notes == [
        "2 name(s) come more than once in the same object (f1, accuracy); the last value was kept"
    ]


def test_unusable_results_files(tmp_path: Path) -> None:
    broken = tmp_path / "broken.json"
    broken.write_text("accuracy: 0.9")
    values, notes = load_metrics(broken)
    assert values is None and notes[0].startswith("not valid JSON")
    values, notes = load_metrics(tmp_path / "absent.json")
    assert values is None and notes[0].startswith("cannot read")


# --- file hashes -------------------------------------------------------------------------


def test_a_file_is_described_by_its_sha256_and_size(tmp_path: Path) -> None:
    target = tmp_path / "data.bin"
    target.write_bytes(b"abc" * 1000)
    expected = hashlib.sha256(b"abc" * 1000).hexdigest()
    assert sha256_file(target) == (expected, 3000)
    assert describe(target) == {"kind": "file", "sha256": expected, "bytes": 3000}
    assert describe(tmp_path / "absent") == {"kind": "missing"}


def make_tree(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


def test_a_directory_hash_covers_names_and_contents(tmp_path: Path) -> None:
    files = {"a.txt": "one", "sub/b.txt": "two", "sub/deep/c.txt": "three"}
    first = describe(make_tree(tmp_path / "first", files))
    # The same files written in another order give the same hash.
    second = describe(make_tree(tmp_path / "second", dict(reversed(files.items()))))
    assert first == second
    assert (first["kind"], first["files"], first["bytes"]) == ("dir", 3, 11)

    changed = describe(make_tree(tmp_path / "changed", {**files, "sub/b.txt": "TWO"}))
    renamed = describe(make_tree(tmp_path / "renamed", {"a.txt": "one", "sub/x.txt": "two"}))
    added = describe(make_tree(tmp_path / "added", {**files, "d.txt": ""}))
    hashes = {first["sha256"], changed["sha256"], renamed["sha256"], added["sha256"]}
    assert len(hashes) == 4


def test_a_directory_hash_leaves_out_what_git_and_proofofrun_keep(tmp_path: Path) -> None:
    """``--input ..`` has the project in it, and the receipt of the run is written there last."""
    root = make_tree(tmp_path / "data", {"a.txt": "one", "project/b.txt": "two"})
    before = describe(root)
    kept = (".proofofrun/receipts/1.json", ".git/index", "__pycache__/a.cpython-312.pyc")
    make_tree(root, {f"{place}{name}": "x" for place in ("", "project/") for name in kept})
    assert describe(root) == before


def test_a_symlink_is_recorded_by_its_target_and_not_followed(tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("large file elsewhere")
    root = make_tree(tmp_path / "data", {"a.txt": "one"})
    os.symlink(outside, root / "link.txt")
    before = describe(root)
    assert (before["files"], before["bytes"]) == (1, 3)
    outside.write_text("changed")  # the target's content is not part of the hash
    assert describe(root) == before
    (root / "link.txt").unlink()
    os.symlink(tmp_path / "elsewhere.txt", root / "link.txt")
    assert describe(root)["sha256"] != before["sha256"]


def next_tick() -> None:
    """Wait until the clock that Linux stamps files with has moved on, which takes up to 10 ms."""
    time.sleep(0.03)


def test_a_symlink_to_a_folder_is_recorded_by_its_target_too(tmp_path: Path) -> None:
    """``train -> v1`` in a dataset, which somebody points at v2."""
    root = make_tree(tmp_path / "data", {"v1/a.txt": "one", "v2/a.txt": "two"})
    os.symlink("v1", root / "train")
    before, stamps = describe(root), signature(root)
    assert (before["files"], before["bytes"]) == (2, 6)  # and none of them twice
    assert stamps is not None and sorted(stamps) == ["train", "v1/a.txt", "v2/a.txt"]
    next_tick()
    (root / "train").unlink()
    os.symlink("v2", root / "train")
    assert describe(root)["sha256"] != before["sha256"]
    assert signature(root) != stamps


def test_signature_changes_when_a_file_is_rewritten_with_the_same_content(tmp_path: Path) -> None:
    target = tmp_path / "results.json"
    assert signature(target) is None
    target.write_text('{"accuracy": 0.5}')
    first = signature(target)
    assert signature(target) == first
    info = os.stat(target)
    next_tick()
    target.write_text('{"accuracy": 0.5}')
    os.utime(target, ns=(info.st_atime_ns, info.st_mtime_ns + 1_000_000_000))
    assert signature(target) != first
    # Also when the size and the modification time are the old ones, as cp -p leaves them.
    os.utime(target, ns=(info.st_atime_ns, info.st_mtime_ns))
    assert os.stat(target).st_mtime_ns == info.st_mtime_ns
    assert signature(target) != first


def test_a_link_and_a_file_with_the_same_text_are_two_versions(tmp_path: Path) -> None:
    """The version of a link comes from its target, and a file can contain just that name."""
    (tmp_path / "link").mkdir()
    (tmp_path / "file").mkdir()
    os.symlink("b", tmp_path / "link" / "a")
    (tmp_path / "file" / "a").write_text("b", encoding="utf-8")
    (link,), (file,) = (look(tmp_path / name)[1] for name in ("link", "file"))
    assert file[2].startswith(version_of(file))
    assert version_of(link) == f"link {version_of(file)}"


@pytest.mark.parametrize(
    ("declared", "command", "expected"),
    [
        ("data", "touch data/a data/b", []),
        ("data", "cp data/a t && cat t > data/a && rm t", []),
        ("data", "printf two > data/a && touch data/b", ["a"]),
        ("data", "touch data/a && printf 1 > data/new", ["+new"]),
        ("data", "rm data/a && touch data/b", ["a"]),
        ("data", "mv data/a data/c", ["a", "+c"]),
        ("data", "ln -sfn b data/link", ["link"]),
        ("data", "rm data/link && ln -s a data/link", []),
        ("data", "rm data/link && printf a > data/link", ["link"]),
        ("data", "ln -s nowhere data/new", ["+new"]),
        ("data", "mkfifo data/pipe", []),  # no file, so the hash of data does not cover it
        ("data", "chmod 000 data/a", ["a"]),
        ("data", "rm -r data", ["a", "b", "link"]),
        ("data", "rm -r data && printf one > data", ["", "a", "b", "link"]),
        ("data/a", "touch data/a", []),
        ("data/a", "printf two > data/a", [""]),
        ("data/a", "printf three > data/a", [""]),
        ("data/a", "rm data/a", [""]),
        ("data/a", "rm data/a && mkdir data/a", [""]),
        ("empty", "touch empty", []),
        ("empty", "rmdir empty", [""]),
        ("empty", "rmdir empty && touch empty", [""]),
        ("gone", "touch gone", []),
    ],
)
def test_what_counts_as_a_changed_input(
    tmp_path: Path, declared: str, command: str, expected: list[str]
) -> None:
    """The receipt also named files that had only been touched or written again as they were.

    A file that was not there before has a plus sign.
    """
    if os.geteuid() == 0 and "chmod" in command:
        pytest.skip("root can read every file")
    make_tree(tmp_path / "data", {"a": "one", "b": "one"})
    os.symlink("a", tmp_path / "data" / "link")
    (tmp_path / "empty").mkdir()
    project = find_project(tmp_path)
    read = _Input(declared, tmp_path / declared, [], project, private=False)
    next_tick()
    subprocess.run(["sh", "-c", command], cwd=tmp_path, check=True)
    found = read.changed(project).items()
    assert [name if was_there else f"+{name}" for name, was_there in found] == expected


def test_signature_of_a_directory_sees_a_file_inside_change(tmp_path: Path) -> None:
    root = make_tree(tmp_path / "out", {"a.txt": "one", "sub/b.txt": "two"})
    first = signature(root)
    (root / "sub" / "c.txt").write_text("new")
    assert signature(root) != first


# --- the matching rule -------------------------------------------------------------------


def result(label: str, recorded: str) -> Value:
    """A value from a results file, as check reads it from a receipt."""
    entry = {"path": "results.json", "written_by_run": True, "values": {label: recorded}}
    (value,) = receipt_values({"id": "r" * 64, "argv": [], "metrics": [entry]})
    return value


def backs(written: str, recorded: str, label: str = "metric", named: bool = True) -> str | None:
    """How a recorded value backs a number as written, or None.

    By default the tag names the value, so only the rounding rules apply.
    """
    (number,) = (n for n in parse_report(f"value {written} here").numbers if n.skip is None)
    return match(number, result(label, recorded), named=named)


@pytest.mark.parametrize(
    ("written", "recorded", "expected"),
    [
        # Half a unit in the last digit written, either side.
        ("0.81", "0.8125", ""),
        ("0.81", "0.8149", ""),
        ("0.81", "0.805", ""),
        ("0.81", "0.815", ""),
        ("0.81", "0.8151", None),
        ("0.81", "0.8049", None),
        ("0.82", "0.8125", None),
        ("0.8", "0.8125", ""),
        ("0.9", "0.8125", None),
        ("0.8125", "0.8125", ""),
        ("0.81250", "0.8125", ""),
        ("0.8126", "0.8125", None),
        ("160", "160", ""),
        ("160", "160.4", ""),
        ("161", "160", None),
        ("1,234,567", "1234567", ""),
        ("3e-4", "0.0003", ""),
        ("3e-4", "0.000314", ""),
        ("3e-4", "0.00034", None),  # rounds to 3e-4, but is 13% away
        ("3e-4", "0.0004", None),
        # One significant digit is held to two-digit precision: within 5%.
        ("8k", "8192", ""),
        ("2x", "1.96", ""),
        ("1x", "0.8125", None),
        ("1%", "0.8125", None),
        ("+1%", "0.8125", None),
        ("1%", "0.0103", "as a fraction"),
        ("1%", "0.012", None),
        ("0%", "0.004", None),  # a zero has to be exact
        ("0%", "0", ""),
        ("0.0", "0.04", None),
        # A percentage may be recorded as a percentage or as a fraction.
        ("81%", "81.25", ""),
        ("81%", "0.8125", "as a fraction"),
        ("81.3%", "0.8125", "as a fraction"),
        ("81.2%", "0.8125", "as a fraction"),
        ("81.4%", "0.8125", None),
        ("12 percent", "0.1249", "as a fraction"),
        # k, M and B scale the number and its precision.
        ("12k", "12345", ""),
        ("12k", "12.3", None),  # 12k is 12,000, never 12
        ("12k", "12600", None),
        ("1.2M", "1234567", ""),
        ("1.2M", "1260000", None),
        ("3B", "2900000000", ""),
        # So does a word, but the file can also have the number in millions.
        ("7.3 million", "7300000", ""),
        ("7.3 million", "7.31", "in millions"),
        ("7.3 million", "7400000", None),
        ("1.2 Billion", "1234567890", ""),
        ("12 thousand", "12", "in thousands"),
        # Signs.
        ("-0.5", "-0.5", ""),
        ("+0.5", "0.5", ""),
        ("-0.5", "0.5", None),
        ("+0.5", "-0.5", None),
        ("0.5", "-0.5", "the recorded value is negative"),
        ("3.5x", "3.52", ""),
    ],
)
def test_matching(written: str, recorded: str, expected: str | None) -> None:
    assert backs(written, recorded) == expected


@pytest.mark.parametrize(
    ("written", "label", "recorded", "expected"),
    [
        # Without a name, a change or a ratio matches only a value whose key says it is one.
        ("+1%", "weight_decay", "0.01", None),
        ("+1%", "accuracy_gain", "0.01", "as a fraction"),
        ("20% fewer", "error_reduction", "0.2", "as a fraction"),
        ("20% fewer", "epochs", "20", None),
        ("3.0x faster", "epoch", "3.0", None),
        ("3.0x faster", "speedup", "3.02", ""),
        ("rose by 1.5", "recall", "1.5", None),
        ("rose by 1.5", "recallDelta", "1.5", ""),
        ("+0.5", "metric", "0.5", None),
        ("+0.5", "f1_diff_vs_base", "0.5", ""),
        ("-0.5", "log_likelihood", "-0.5", ""),  # a minus sign alone is a level
        # ... a percentage never matches a whole number, which is a count or a setting ...
        ("0%", "warmup_steps", "0", None),
        ("160%", "n_test", "160", None),
        ("0%", "error_rate", "0.0", ""),
        ("81%", "accuracy", "81.25", ""),
        ("81%", "accuracy_pct", "81", None),
        # ... a plus sign alone may also be in front of a level that could be negative ...
        ("+0.42", "pearson_r", "0.42", ""),
        ("+0.42", "slope", "0.42", ""),
        ("+0.42", "accuracy", "0.42", None),
        ("0.42 higher", "pearson_r", "0.42", None),
        ("+0.42 higher", "pearson_r", "0.42", None),
        # ... and a level is matched as before.
        ("0.81", "accuracy", "0.8125", ""),
        ("12k", "tokens_per_second", "12010", ""),
    ],
)
def test_without_a_name_a_change_or_a_percentage_needs_the_right_kind_of_value(
    written: str, label: str, recorded: str, expected: str | None
) -> None:
    assert backs(written, recorded, label, named=False) == expected


def test_a_name_in_the_tag_overrides_the_kind_of_value() -> None:
    """A tag that names the value says which number is meant, so the kind does not matter."""
    assert backs("+1%", "0.01", "weight_decay") == "as a fraction"
    assert backs("81%", "81", "accuracy_pct") == ""
    assert backs("3.0x faster", "3.0", "epoch") == ""


def test_which_keys_read_as_changes_and_settings() -> None:
    changes = ["acc_delta", "speedup", "f1Gain", "improvement", "rel.ratio", "loss_vs_base"]
    # Said in two words, or with a comparative beside a word for a measure.
    changes += ["speed_up", "speedUp", "tokens_saved", "cost-savings", "times_faster", "faster"]
    changes += ["pct_lower", "percentLess", "points_higher", "worse_by"]
    levels = ["accuracy", "eval_loss", "train_steps_per_second", "weight_decay", "n_test"]
    levels += ["ci_lower", "lower_bound", "higher_is_better", "best", "overall", "dropout"]
    assert [key for key in changes if not reads_as_change(key)] == []
    assert [key for key in levels if reads_as_change(key)] == []
    signed = ["pearson_r", "spearman", "test.slope", "corrCoef", "cohen_kappa", "r.zscore"]
    assert [key for key in signed if not can_be_negative(key)] == []
    assert [key for key in levels if can_be_negative(key)] == []
    settings = ["config.n_test", "args.anything", "hparams.lr", "seed", "batch_size", "epochs"]
    assert all(looks_like_setting(key) for key in settings)
    assert looks_like_setting("temp", frozenset({"temp"}))  # named like a flag of the run
    for key in ("accuracy", "metrics.f1", "n_test", "eval_samples", "train_loss"):
        assert not looks_like_setting(key), key


def test_what_a_receipt_can_vouch_for() -> None:
    receipt = {
        "id": "a" * 64,
        "argv": ["python", "train.py", "--lr", "0.05", "--epochs=20", "seed=3", "7", "-v", "x1"],
        "duration_seconds": "12.345",
        "metrics": [
            {"path": "results.json", "written_by_run": True, "values": {"accuracy": "0.9"}},
            {"path": "old.json", "written_by_run": False, "values": {"accuracy": "0.99"}},
        ],
    }
    seen = [(value.kind, value.label, value.text) for value in receipt_values(receipt)]
    assert seen == [
        ("result", "accuracy", "0.9"),
        ("stale-result", "accuracy", "0.99"),
        ("argument", "--lr", "0.05"),
        ("argument", "--epochs", "20"),
        ("argument", "seed", "3"),
        ("argument", "#6", "7"),
    ]  # the run time is recorded, but it backs nothing


def from_command_line(written: str, argument: str) -> str | None:
    (number,) = (n for n in parse_report(f"value {written} here").numbers if n.skip is None)
    return match(number, Value("r" * 64, "argument", "--flag", None, argument, Decimal(argument)))


@pytest.mark.parametrize(
    ("written", "argument", "expected"),
    [
        # A setting is stated, not measured, so it has to be equal.
        ("0.05", "0.05", ""),
        ("0.050", "0.05", ""),
        ("3e-4", "0.0003", ""),
        ("20", "20", ""),
        ("50k", "50000", ""),
        ("50k", "50", None),  # 50k is 50,000
        ("50,000", "50000", ""),
        ("0.1", "0.05", None),
        ("0.05", "0.051", None),
        ("20", "20.4", None),
        # A change or a percentage is a result, never a setting.
        ("+20", "20", None),
        ("20%", "20", None),
        ("20%", "0.2", None),
    ],
)
def test_command_line_values_must_be_equal(
    written: str, argument: str, expected: str | None
) -> None:
    assert from_command_line(written, argument) == expected


def test_values_near_a_number_are_found_by_their_size() -> None:
    """Comparing every number with every value took 20 s for 100 runs and 300 numbers."""
    long = "0.1234567890123456789012345678901234567890"
    recorded = [
        *("0", "-0.0", "0.5", "-0.5", "0.4999", "0.455", "0.54", "1e-9", "1e30", "-1e-30"),
        *("20", "0.2", "0.204", "-0.2", "19.6", "3100", "3.1", "3.1e6", "2", "2.1", "0.02"),
        *(long, long[:30], "0.5", "50", "95", "105", "0.95", *["7"] * 5, "0.5"),
    ]
    values = [result(f"metric{index}", text) for index, text in enumerate(recorded)]
    found = BySize(values)
    text = f"0.0 0.5 -0.5 +0.5 50% 20% 3.1k 0.1 0.12 2.0x {long} 1.0 77.7, 3.1 million, 0.2 points"
    text += ". It fell by 20.5%, a drop of 0.2, to 1e30 and 0.3."
    numbers = [number for number in parse_report(text).numbers if number.skip is None]
    assert len(numbers) == 19
    for number in numbers:
        near = found.near(number)
        for capped, named in ((True, True), (True, False), (False, True)):
            hits = [value for value in values if match(number, value, capped, named) is not None]
            assert hits == [v for v in near if match(number, v, capped, named) is not None]
        assert nearest(number, found.beside(number)) == nearest(number, values)
    texts = [value.text for value in found.near(numbers[1])]  # 0.5
    assert texts == ["0.5", "-0.5", "0.4999", "0.455", "0.54", "0.5", "0.5"]


def test_nearest_only_suggests_a_close_result() -> None:
    values = receipt_values(
        {
            "id": "a" * 64,
            "argv": ["python", "train.py", "--lr", "0.9"],
            "metrics": [{"path": "r.json", "written_by_run": True, "values": {"accuracy": "0.8"}}],
        }
    )
    (close,) = (n for n in parse_report("got 0.93").numbers)
    (far,) = (n for n in parse_report("got 12%").numbers)
    hint = nearest(close, values)
    assert hint is not None and hint.label == "accuracy"  # not the command-line 0.9
    assert nearest(far, values) is None


def a_run(
    month: int,
    outputs: tuple[str, ...] = (),
    results: tuple[str, ...] = (),
    inputs: tuple[str, ...] = (),
    kept: tuple[str, ...] = (),
    code: tuple[str, ...] = (),
    changed: tuple[str, ...] = (),
) -> dict[str, Any]:
    """The parts of a receipt that say what a run read and wrote.

    ``code`` has the source files that the run wrote, each as ``path=content``, and ``changed``
    the other files that git tracks and that changed in a declared directory.
    """
    versions = [
        [dict(zip(("path", "blob"), item.split("="), strict=True)) for item in files]
        for files in (code, changed)
    ]

    def wrote(path: str) -> dict[str, Any]:
        return {"path": path, "kind": "file" if "." in path else "dir", "written_by_run": True}

    return {
        "id": f"{month:064x}",
        "started_at": f"2026-{month:02d}-01T00:00:00.000000Z",
        "ended_at": f"2026-{month:02d}-02T00:00:00.000000Z",
        "inputs": [{"path": path} for path in inputs],
        "outputs": [wrote(path) for path in outputs],
        "metrics": [{**wrote(path), "values": {"accuracy": "0.9"}} for path in results],
        "git": {"kept": list(kept), "generated": versions[0], "changed_outputs": versions[1]},
    }


def counted(
    receipt: dict[str, Any],
    receipts: list[dict[str, Any]],
    *paths: str,
    had: str | None = None,
    now: str | None = None,
    during: bool = False,
) -> tuple[list[str], set[str]]:
    """Which of ``paths`` count against a receipt.

    ``had`` is the receipt's tree and ``now`` the one it is compared with, each a list of
    ``path=content``. Without them, both have every path, with content that no run wrote.
    """

    def listing(text: str | None) -> dict[str, str]:
        if text is None:
            return dict.fromkeys(paths, "by hand")
        return dict(item.split("=") for item in text.split())

    exempt = Exempt(set(), receipts)
    return exempt.counted(paths, receipt, lambda: listing(had), lambda: listing(now), during)


def test_an_output_is_exempt_only_from_the_run_that_first_wrote_it_on() -> None:
    early, writer, late = a_run(1), a_run(2, outputs=("model.bin",)), a_run(3)
    runs = [early, writer, late]
    assert counted(early, runs, "model.bin") == (["model.bin"], set())
    assert counted(writer, runs, "model.bin") == ([], set())
    assert counted(late, runs, "model.bin") == ([], set())
    assert counted(late, runs, "model.bin.bak") == (["model.bin.bak"], set())


def test_git_cannot_list_the_tree_of_a_run() -> None:
    """That is an error, unless a file counts whatever the tree has."""

    def fails() -> dict[str, str]:
        raise GitError("not a tree object")

    reader, other = a_run(1, inputs=("exp",)), a_run(1)
    writer = a_run(2, outputs=("exp/gen.py", "exp/a.csv"))
    exempt = Exempt(set(), [reader, writer])
    for path in ("exp/gen.py", "exp/a.csv", "by-hand.csv"):
        assert exempt.counted([path], reader, fails, fails) == ([path], set())
    assert exempt.counted(["exp/a.csv", "by-hand.csv"], other, fails, fails)[0] == ["by-hand.csv"]
    with pytest.raises(GitError):
        exempt.counted(["exp/a.csv"], other, fails, fails)


def test_a_source_file_is_an_output_only_as_a_run_left_it() -> None:
    """One run with --output train.py hid the edits to it from every receipt."""
    early = a_run(1)
    writer = a_run(2, outputs=("gen.py",), code=("gen.py=one",))
    again = a_run(4, outputs=("gen.py",), code=("gen.py=two",))
    late = a_run(5)
    runs = [early, writer, late, again]
    path = "gen.py"
    assert counted(writer, runs, path, had="", now="gen.py=one") == ([], set())  # its output
    assert counted(writer, runs, path, had="", now="gen.py=edited") == ([path], set())
    # Runs may replace it and delete it, and write it where there was none.
    for had, now in (("gen.py=one", "gen.py=two"), ("gen.py=two", ""), ("", "gen.py=one")):
        assert counted(late, runs, path, had=had, now=now) == ([], set()), (had, now)
    # An edit by hand counts, and so does a run that replaces what somebody wrote by hand.
    for had, now in (
        ("gen.py=one", "gen.py=edited"),
        ("gen.py=mine", "gen.py=two"),
        ("", "gen.py=x"),
    ):
        assert counted(late, runs, path, had=had, now=now) == ([path], set()), (had, now)
    assert counted(early, runs, path, had="gen.py=mine", now="gen.py=one") == ([path], set())
    # A receipt from before the hashes were recorded cannot show that a run wrote it.
    old = a_run(2, outputs=("gen.py",))
    assert counted(late, [old, late], path, had="gen.py=one", now="gen.py=two") == ([path], set())


def rewrote(month: int, path: str, was: str | None, now: str) -> dict[str, Any]:
    """A run that found a file as ``was`` and left it as ``now``."""
    run = a_run(month, outputs=(path,))
    run["git"]["generated"] = [{"path": path, "was": was, "blob": now}]
    return run


def test_a_source_file_that_somebody_wrote_is_code_whatever_runs_make_of_it() -> None:
    """A patch that a run had applied did not count, because runs had made both versions."""
    path = "train.py"
    tidied, patched = rewrote(2, path, "mine", "tidy"), rewrote(4, path, "tidy", "patched")
    again, reworked = rewrote(6, path, "patched", "twice"), rewrote(8, path, "edited", "reworked")
    back = rewrote(10, path, "reworked", "mine")
    runs = [back, reworked, again, patched, tidied]  # in any order

    def good(run: dict[str, Any], had: str | None, now: str | None) -> bool:
        trees = ["" if content is None else f"{path}={content}" for content in (had, now)]
        return counted(run, runs, path, had=trees[0], now=trees[1]) == ([], set())

    # For another run, each version is a change to each other one.
    versions = ("mine", "tidy", "patched", "twice", "edited", "reworked", None)
    for run in (a_run(1), a_run(5), a_run(12)):
        for had in versions:
            for now in versions:
                assert had == now or not good(run, had, now), (had, now)
    # For the run that made it, the file is an output, but only as that run left it.
    for run, had, left in ((tidied, "mine", "tidy"), (patched, "tidy", "patched")):
        for now in versions:
            assert now == had or good(run, had, now) == (now == left), (left, now)
    assert good(back, "reworked", "mine") and not good(back, "reworked", "tidy")


def test_a_script_that_runs_make_from_nothing_more_than_once() -> None:
    path = "gen.py"
    runs = [
        rewrote(2, path, None, "one"),
        rewrote(4, path, "edited", "one"),  # it does not come from the edit
        rewrote(5, path, "one", "two"),
        rewrote(6, path, "edited", "three"),
    ]

    def good(month: int, had: str, now: str) -> bool:
        results = [
            counted(a_run(month), order, path, had=f"{path}={had}", now=now)
            for order in (runs, runs[::-1])
        ]
        assert results[0] == results[1]
        return results[0] == ([], set())

    assert good(3, "one", "gen.py=two") and good(3, "one", "") and good(7, "two", "gen.py=one")
    # Runs may also replace it for the one that made it.
    assert counted(runs[0], runs, path, had="", now="gen.py=two") == ([], set())
    assert not good(3, "one", "gen.py=three") and not good(7, "three", "")
    assert not good(3, "one", "gen.py=edited") and not good(3, "edited", "gen.py=one")
    # Once somebody has deleted the edited one, a run makes the third version from nothing.
    runs += [rewrote(8, path, None, "three"), rewrote(10, path, None, "edited")]
    assert good(3, "one", "gen.py=three") and good(9, "three", "gen.py=one")
    assert not good(7, "three", "gen.py=one")  # that run had it as it was made of the edit
    # What somebody wrote stays code. A run cannot have made it up, unless by chance.
    assert not good(3, "one", "gen.py=edited") and not good(11, "edited", "gen.py=one")
    # The first run that made a version is the one that counts.
    runs.append(rewrote(12, path, None, "one"))
    assert good(3, "one", "gen.py=two") and not good(1, "one", "gen.py=two")


def test_a_script_that_a_run_restores_after_somebody_deleted_it() -> None:
    """The numbers from before passed for each version that runs made of it after that."""
    path = "train.py"
    runs = [rewrote(4, path, None, "mine"), rewrote(6, path, "mine", "patched")]
    count = {
        month: counted(a_run(month), runs, path, had="train.py=mine", now="train.py=patched")
        for month in (2, 5)
    }
    assert count[2] == ([path], set())
    # Nobody can tell this one from a run after which train.py was made by a generator.
    assert count[5] == ([], set())


@pytest.mark.parametrize(("path", "source"), [("gen.py", None), ("a.ipynb", "mine")])
def test_a_source_file_during_a_run_as_a_later_run_makes_it(path: str, source: str | None) -> None:
    first, run = rewrote(2, path, source, "one"), a_run(4)
    had, now = f"{path}=one", f"{path}=two"
    for month, count in ((4, []), (6, [path])):
        runs = [first, run, rewrote(month, path, "one", "two")]
        assert counted(run, runs, path, had=had, now=now, during=True) == (count, set())
        assert counted(run, runs, path, had=had, now=now) == ([], set())


def test_a_notebook_that_runs_execute_in_place() -> None:
    """That changes its outputs, so it does not count for the runs that have an earlier one."""
    path = "a.ipynb"
    first, second = rewrote(2, path, "mine", "one"), rewrote(6, path, "one", "two")
    third = rewrote(8, path, "edited", "three")
    runs = [first, second, third]

    def good(run: dict[str, Any], had: str, now: str) -> bool:
        return counted(run, runs, path, had=f"{path}={had}", now=f"{path}={now}") == ([], set())

    between, last = a_run(4), a_run(10)
    assert good(between, "one", "two") and good(first, "mine", "two")
    # It is a change if somebody wrote one of them, if there was an edit in between, or if the
    # notebook is as a run had left it before.
    for had, now in (("mine", "one"), ("one", "mine"), ("one", "edited"), ("one", "three")):
        assert not good(between, had, now), (had, now)
    assert not good(last, "two", "one")
    # A later run can leave it like that once more. But what somebody wrote is never that.
    runs += [rewrote(11, path, "two", "one"), rewrote(12, path, "one", "mine")]
    assert good(last, "two", "one") and not good(last, "two", "mine")
    # A run that was going on when this one started can have written it since.
    second["started_at"] = "2026-03-01T00:00:00.000000Z"
    assert good(between, "one", "two")
    second["ended_at"] = "2026-03-02T00:00:00.000000Z"
    assert not good(between, "one", "two")


def test_a_notebook_that_a_run_also_makes_from_nothing() -> None:
    """Then it does not come from the one that somebody wrote, as others do."""
    path = "a.ipynb"
    runs = [rewrote(4, path, "mine", "one"), rewrote(8, path, "mine", "two")]

    def good() -> bool:
        return counted(a_run(6), runs, path, had="a.ipynb=one", now="a.ipynb=two") == ([], set())

    assert good()
    for month in (2, 5):  # before the first of these runs or after it
        runs.append(rewrote(month, path, None, "one"))
        assert not good(), month
        runs.pop()


def test_a_notebook_that_a_later_run_puts_back() -> None:
    """After that, an edit passed for the work of runs, because they had left both versions."""
    path = "a.ipynb"
    executed, back = rewrote(4, path, "edited", "one"), rewrote(6, path, "one", "mine")
    for month, during in ((2, False), (4, True)):
        for runs in ([executed], [executed, back]):
            run = a_run(month)
            count = counted(run, runs, path, had="a.ipynb=mine", now="a.ipynb=one", during=during)
            assert count == ([path], set()), (month, len(runs))
    # A run after that had it as a run left it.
    again = rewrote(10, path, "mine", "one")
    runs = [executed, back, again]
    assert counted(a_run(8), runs, path, had="a.ipynb=mine", now="a.ipynb=one") == ([], set())


def test_what_a_later_run_wrote_is_left_out_if_the_earlier_run_did_not_have_it() -> None:
    early = a_run(1)
    runs = [early, a_run(2, outputs=("data.csv", "model.bin"))]
    paths = ("model.bin", "data.csv")
    assert counted(early, runs, *paths, had="data.csv=1") == (["data.csv"], set())


def test_the_results_file_of_a_later_run_is_left_out_with_a_note() -> None:
    """With committed results files, each run made the one before it stale."""
    early, reader = a_run(1), a_run(1, inputs=("results/2.json",))
    later = a_run(2, results=("results/2.json",))
    assert counted(early, [early, later], "results/2.json") == ([], {"results/2.json"})
    # One that read the file says so with --input, and then a change to it counts.
    assert counted(reader, [reader, later], "results/2.json") == (["results/2.json"], set())
    # So does a results file that no numbers were read from, such as --metrics train.py.
    later["metrics"][0]["values"] = {}
    assert counted(early, [early, later], "results/2.json") == (["results/2.json"], set())


def test_a_declared_input_counts_also_when_an_earlier_run_wrote_it() -> None:
    first = a_run(1, results=("before.json",))
    reader = a_run(2, inputs=("before.json", "state"), outputs=("state",))
    runs = [first, reader]
    assert counted(reader, runs, "before.json") == (["before.json"], set())
    assert counted(reader, runs, "state/step.bin") == ([], set())  # its own output as well
    assert counted(a_run(3), runs, "before.json") == ([], set())  # not declared as an input


def test_code_in_a_declared_directory_is_not_an_output() -> None:
    run = a_run(2, outputs=("exp",), kept=("exp/train.py", "exp/data.csv"))
    paths = ("exp/train.py", "exp/data.csv", "exp/model.bin")
    assert counted(run, [run], *paths) == (["exp/train.py", "exp/data.csv"], set())
    # For an earlier run that declared the directory as well, a data file that the later
    # run wrote there is not code either. A source file is.
    early = a_run(1, outputs=("exp",), kept=("exp/data.csv", "exp/plot.py"))
    later = a_run(2, outputs=("exp",), code=("exp/plot.py=two",))
    paths = ("exp/data.csv", "exp/plot.py")
    assert counted(early, [early, later], *paths) == (["exp/plot.py"], set())


def test_what_a_run_wrote_in_a_directory() -> None:
    early, late = a_run(1), a_run(3)
    # git lists a repository that the run cloned as one folder.
    writer = a_run(2, outputs=("exp",), kept=("exp/data.csv",), code=("exp/vendor=one",))
    runs = [early, writer, late]
    paths = ("exp/model.bin", "exp/conf.yaml", "exp/data.csv", "exp/vendor", "exp/v")
    wrote = {"created": {"model.bin": "1"}, "changed": {"data.csv": "2"}}
    writer["outputs"][0]["wrote"] = {**wrote, "deleted": ["vendor/lib/x.txt"]}
    now = "exp/vendor=one"
    left = ["exp/conf.yaml", "exp/data.csv", "exp/v"]
    assert counted(late, runs, *paths, had="", now=now) == (left, set())
    assert counted(early, runs, *paths, had="exp/model.bin=1", now=now)[0] == [
        "exp/model.bin",
        "exp/conf.yaml",
        "exp/data.csv",
        "exp/v",
    ]
    # A receipt that does not name the files, because there were too many, stands for all of
    # them except the code.
    writer["outputs"][0]["wrote"] = None
    assert counted(late, runs, *paths, had="", now=now) == (["exp/data.csv"], set())


def test_a_tracked_file_that_runs_left_in_a_declared_directory() -> None:
    """Any version that no run left is one that somebody made, whoever made the others."""
    path = "exp/conf.yaml"
    early = a_run(1, outputs=("exp",), kept=(path,))
    other = a_run(1)  # this one did not declare the directory
    writer = a_run(2, outputs=("exp",), changed=(f"{path}=two",))
    late, again = a_run(3), a_run(4, outputs=("exp",), changed=(f"{path}=four",))
    runs = [early, other, writer, late, again]
    noted, counts, silent = ([], {path}), ([path], set()), ([], set())
    one, two, four, edited = (f"{path}={text}" for text in ("one", "two", "four", "edited"))
    for receipt, had, now, expected in (
        (early, one, two, noted),
        (early, one, four, noted),
        (early, one, edited, counts),
        (early, one, "", counts),
        (early, "", edited, silent),  # created later
        (other, one, two, counts),
        (writer, "", edited, silent),  # its own output
        (late, two, four, noted),
        (late, two, one, counts),
        (late, two, edited, counts),
    ):
        assert counted(receipt, runs, path, had=had, now=now) == expected, (receipt, had, now)

    # While two runs are going on, one can see what the other has not finished writing.
    assert counted(late, runs, path, had=two, now=edited, during=True) == counts
    late["ended_at"] = again["started_at"]
    assert counted(late, runs, path, had=two, now=edited, during=True) == noted
    assert counted(late, runs, path, had=two, now=edited) == counts

    # Receipts do not say which version a run left if the file is large or was not tracked,
    # if the run declared it by its own name, or if they are from before this was recorded.
    plain = a_run(2, outputs=("exp",))
    assert counted(late, [plain, late, again], path, had=two, now=edited) == silent


def wrote(name: str, start: int, end: int, sha256: str = "a", **more: Any) -> dict[str, Any]:
    """The part of a receipt that says which results file a run wrote, and when."""
    results = {"path": "results.json", "kind": "file", "sha256": sha256, "written_by_run": True}
    return {
        "id": name,
        "argv": ["train", name],
        "started_at": f"2026-12-23T10:00:{start:02d}.000000Z",
        "ended_at": f"2026-12-23T10:00:{end:02d}.000000Z",
        "metrics": [results],
        **more,
    }


def test_two_runs_that_left_the_same_results_at_the_same_time() -> None:
    first, second = wrote("one", 1, 9), wrote("two", 3, 5)
    pair = {("one", "results.json"): "two", ("two", "results.json"): "one"}
    assert shared_results([first, second]) == pair
    # Not one after the other, not with other results, and not in two folders.
    assert shared_results([first, wrote("two", 10, 12)]) == {}
    assert shared_results([first, wrote("two", 3, 5, "b")]) == {}
    # A run reads its results after its command has ended, and the next one can have begun.
    reads = wrote("one", 1, 9, recorded_at="2026-12-23T10:00:11.000000Z")
    assert shared_results([reads, wrote("two", 10, 12)]) == pair
    assert shared_results([reads, wrote("two", 12, 13)]) == {}
    here = {"cwd": "/a/project", "cwd_in_project": "."}
    sub = {"cwd": "/a/project/sub", "cwd_in_project": "sub"}
    there = {"cwd": "/b/project", "cwd_in_project": "."}
    assert shared_results([wrote("one", 1, 9, **here), wrote("two", 3, 5, **sub)]) == pair
    assert shared_results([wrote("one", 1, 9, **here), wrote("two", 3, 5, **there)]) == {}
    # A run that the other one started is a part of it.
    outer, inner = {"nesting": "a" * 12}, {"nesting": f"{'a' * 12}/{'b' * 12}"}
    beside = {"nesting": f"{'a' * 12}/{'c' * 12}"}
    assert not could_mix(wrote("one", 1, 9, **outer), wrote("two", 3, 5, **inner))
    assert could_mix(wrote("one", 1, 9, **beside), wrote("two", 3, 5, **inner))
    # MPI starts the same command several times, and one of them writes the results.
    same = {"argv": ["train"], "git": {"tree": "t"}}
    assert not could_mix(wrote("one", 1, 9, **same), wrote("two", 3, 5, **same))
    assert could_mix(wrote("one", 1, 9, **same), wrote("two", 3, 5, argv=["train"], git=None))
    # A run is compared with all that were still going on, not only with the one before it.
    many = [wrote("one", 1, 9), wrote("two", 2, 3), wrote("three", 5, 6)]
    assert shared_results(many)[("three", "results.json")] == "one"


def test_files_written_between_two_signatures(monkeypatch: pytest.MonkeyPatch) -> None:
    old = {"same": (1, 1, 1, 1), "changed": (1, 1, 1, 2), "deleted": (1, 1, 1, 3)}
    new = {"same": (1, 1, 1, 1), "changed": (2, 1, 1, 2), "sub/new": (1, 1, 1, 4)}
    files = [("file", name, hashlib.sha256(name.encode()).hexdigest()) for name in new]
    versions = {name: sha256[:16] for _, name, sha256 in files}

    def some(*names: str) -> dict[str, str]:
        return {name: versions[name] for name in names}

    wrote = {"created": some("sub/new"), "changed": some("changed"), "deleted": ["deleted"]}
    assert files_left(old, new, files, list) == (wrote, some("same"))
    everything = {"created": versions, "changed": {}, "deleted": []}
    assert files_left(None, new, files, list) == (everything, {})
    assert files_left({"": (1, 1, 1, 1)}, new, files, list) == (everything, {})  # was a file
    # The directory cannot be read.
    unknown = {"created": {"sub/new": None}, "changed": {"changed": None}, "deleted": ["deleted"]}
    assert files_left(old, new, [], list) == (unknown, {})
    assert files_written({"wrote": wrote}) == {**some("sub/new", "changed"), "deleted": None}
    assert files_written({"wrote": None}) is None and files_written({}) is None
    monkeypatch.setattr("proofofrun.outputs.MAX_OTHERS", 0)
    assert files_left(old, new, files, list) == (wrote, None)
    monkeypatch.setattr("proofofrun.outputs.MAX_WROTE", 3)
    assert files_left(old, new, files, list) == (wrote, None)
    monkeypatch.setattr("proofofrun.outputs.MAX_WROTE", 2)
    assert files_left(old, new, files, list) == (None, None)


def test_who_made_a_file() -> None:
    """Of runs that overlap, the one that started first found it as it was before them all."""

    def wrote(run: str, started: int, ended: int, **what: Any) -> dict[str, Any]:
        files = {"created": {}, "changed": {}, "deleted": [], **what}
        entry = {"path": "out", "kind": "dir", "sha256": "0" * 64, "written_by_run": True}
        when = {"started_at": str(started), "ended_at": str(ended)}
        return {"id": run, **when, "outputs": [{**entry, "wrote": files}], "metrics": []}

    deletes, makes = wrote("a", 2, 9, deleted=["x"]), wrote("b", 3, 5, created={"x": "1", "y": "1"})
    history = History([deletes, makes], str)
    assert history.made("out/x", "1", "") is False and history.made("out/y", "1", "") is True
    assert history.replaced("out", "1", "") is True
    # The run that deleted it is the one that is looked at, or it had not started yet.
    assert history.made("out/x", "1", "a") is True and history.replaced("out", "1", "a") is False
    # What went on already then can have made it before that.
    assert history.made("out/y", "4", "") is None and history.replaced("out", "4", "a") is True
    assert history.made("out/y", "5", "") is False and history.replaced("out", "5", "a") is False


def test_ignore_patterns() -> None:
    # What a run declared and wrote is an output. What it only declared is not.
    receipt = a_run(1, outputs=("out", "/data/elsewhere", "train.py", "plots"), results=("r.json",))
    for entry in receipt["outputs"][2:]:
        entry["written_by_run"] = False
    exempt = Exempt({"docs/report.md"}, [receipt])
    outside = ["train.py", "plots/curve.png", "docs/other.md", "train.log"]
    inside = [
        "docs/report.md",
        "r.json",
        "out/model.bin",
        ".proofofrun/receipts/x.json",
        "pkg/__pycache__/m.cpython-312.pyc",
    ]
    assert exempt.counted(inside + outside, receipt, dict, dict) == (outside, set())
    # Ignore patterns are applied apart from that, so check can say what they hide.
    patterns = ["*.log", "checkpoints/", "notes/*.md"]
    covered = ("train.log", "logs/deep/run.log", "checkpoints/step-10/model.bin", "notes/idea.md")
    for path in covered:
        assert is_ignored(path, patterns), path
    for path in ("outline.txt", "results.json.bak", "notes.md", "train.py"):
        assert not is_ignored(path, patterns), path


# --- the runner --------------------------------------------------------------------------


def run(tmp_path: Path, *argv: str) -> tuple[object, bytes]:
    log_path = tmp_path / "run.log"
    with open(log_path, "wb") as log:
        outcome = run_and_log(list(argv), str(tmp_path), log)
    return outcome, log_path.read_bytes()


def test_stdout_and_stderr_both_reach_the_log(tmp_path: Path, capfd: pytest.CaptureFixture) -> None:
    code = "import sys; print('to stdout'); sys.stdout.flush(); print('to stderr', file=sys.stderr)"
    outcome, log = run(tmp_path, PY, "-c", code)
    assert (outcome.exit_code, outcome.signal, outcome.output_left_open) == (0, None, False)
    assert sorted(log.decode().splitlines()) == ["to stderr", "to stdout"]


def test_a_large_output_is_logged_whole(tmp_path: Path) -> None:
    code = "import sys; sys.stdout.write('0123456789abcdef' * 200000)"
    outcome, log = run(tmp_path, PY, "-c", code)
    assert outcome.exit_code == 0
    assert log == b"0123456789abcdef" * 200000


def test_exit_status_and_signals(tmp_path: Path) -> None:
    outcome, _ = run(tmp_path, PY, "-c", "raise SystemExit(7)")
    assert (outcome.exit_code, outcome.signal) == (7, None)
    outcome, _ = run(tmp_path, "sh", "-c", "kill -KILL $$")
    assert (outcome.exit_code, outcome.signal) == (137, "SIGKILL")


def test_a_background_process_cannot_hang_the_run(tmp_path: Path) -> None:
    started = time.monotonic()
    outcome, log = run(tmp_path, "sh", "-c", "sleep 60 & echo started")
    elapsed = time.monotonic() - started
    assert outcome.exit_code == 0 and outcome.output_left_open is True
    assert log == b"started\n"
    assert elapsed < 40, f"waited {elapsed:.1f}s for a process the command left behind"


def test_a_background_process_that_keeps_printing_cannot_hang_the_run(tmp_path: Path) -> None:
    """The reader waited for a second of silence that never came."""
    ticking = (
        "(i=0; while [ $i -lt 600 ]; do echo tick; i=$((i+1)); sleep 0.1; done) & echo started"
    )
    started = time.monotonic()
    outcome, log = run(tmp_path, "sh", "-c", ticking)
    returned = time.monotonic_ns()
    elapsed = time.monotonic() - started
    assert outcome.exit_code == 0 and outcome.output_left_open is True
    assert b"started\n" in log
    assert elapsed < 40, f"waited {elapsed:.1f}s for a process the command left behind"
    # The end time is when the command exited, about a second before reading stopped.
    assert returned - outcome.ended.ns >= 900_000_000


def test_what_waits_in_the_pipe_after_the_deadline_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Our own output took the first line only when the command had long ended."""
    done = tmp_path / "done"

    class Slow(io.BytesIO):
        def write(self, chunk: Any) -> int:
            if not self.getvalue():
                give_up = time.monotonic() + 60
                while not done.exists() and time.monotonic() < give_up:
                    time.sleep(0.05)
                time.sleep(2)
            return super().write(chunk)

    slow = Slow()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(slow))
    outcome, log = run(tmp_path, "sh", "-c", "echo first; sleep 0.5; echo second; : > done")
    assert (outcome.exit_code, outcome.output_left_open) == (0, False)
    assert log == slow.getvalue() == b"first\nsecond\n"


def test_a_command_that_cannot_start(tmp_path: Path) -> None:
    with pytest.raises(CommandStartError) as missing:
        run(tmp_path, "no-such-command-proofofrun")
    assert missing.value.exit_code == 127
    script = tmp_path / "script.sh"
    script.write_text("#!/bin/sh\necho hi\n")
    script.chmod(script.stat().st_mode & ~(stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH))
    with pytest.raises(CommandStartError) as denied:
        run(tmp_path, str(script))
    assert denied.value.exit_code == 126


def test_the_file_that_a_command_starts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The first on the PATH that may be executed, seen from the folder of the command."""
    for name, mode in (
        ("a/tool", 0o644),
        ("b/tool", 0o755),
        ("c/tool", 0o755),
        ("d/python3", 0o755),
    ):
        file = tmp_path / name
        file.parent.mkdir()
        file.write_text(f"#!/bin/sh\necho {name}\n")
        file.chmod(mode)
    (tmp_path / "d" / "tool").mkdir()
    here = str(tmp_path)
    environ = {"PATH": os.pathsep.join(["d", "none", "a", "b", "c"])}
    assert find_command("tool", here, environ) == f"{here}/b/tool"
    assert find_command("a/tool", here, environ) is None  # it may not be executed
    assert find_command("c/tool", here, environ) == f"{here}/c/tool"
    assert find_command("tool", f"{here}/c", {"PATH": ":b"}) == f"{here}/c/tool"
    assert find_command("sh", here, {}) == "/bin/sh"
    monkeypatch.setenv("PATH", environ["PATH"], prepend=os.pathsep)
    assert run(tmp_path, "tool")[1] == b"b/tool\n"
    assert envinfo.find_python(["./job"], None, here) == (f"{here}/d/python3", "path")
    assert envinfo.find_python(["python3", "x.py"], None, here) == (f"{here}/d/python3", "command")


def test_a_script_whose_interpreter_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It was called a command that is not there. Often a virtual environment was moved."""

    def failure(name: str) -> tuple[int, str]:
        with pytest.raises(CommandStartError) as error:
            run(tmp_path, name)
        return error.value.exit_code, str(error.value)

    script = tmp_path / "job.sh"
    script.write_bytes(b"#!/no/such/python -B\n")
    script.chmod(0o755)
    names = "its first line names /no/such/python, which does not exist"
    assert failure("./job.sh") == (126, f"cannot start ./job.sh: {names}")
    assert failure(str(script)) == (126, f"cannot start {script}: {names}")
    assert failure("job.sh") == (127, "command not found: job.sh")  # it is not on PATH
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    assert failure("job.sh") == (126, f"cannot start job.sh: {names}")
    script.write_bytes(b"#! /bin/sh\r\necho hi\r\n")  # the line endings of Windows
    assert failure("./job.sh") == (
        126,
        "cannot start ./job.sh: its first line names /bin/sh\r, which does not exist",
    )

    def no_loader(*args: Any, **options: Any) -> None:
        raise FileNotFoundError(2, "No such file or directory")

    monkeypatch.setattr("proofofrun.runner.subprocess.Popen", no_loader)
    script.write_bytes(b"\x7fELF")
    assert failure("./job.sh") == (
        126,
        "cannot start ./job.sh: the file is there, but the loader that it needs is not",
    )


def test_flattening_a_results_file_does_not_recurse() -> None:
    """A file nested 5,000 deep raised RecursionError after a run."""
    root: object = _Literal("0.5")
    for _ in range(5000):
        root = [root]
    values: dict[str, str] = {}
    _flatten(root, values, [], [])
    ((key, value),) = values.items()
    assert value == "0.5" and key.count(".") == 4999
