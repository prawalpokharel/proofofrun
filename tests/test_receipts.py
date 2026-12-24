"""Receipt ids, the canonical form they are computed from, and the store on disk."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from conftest import PY, TRAIN, TRAIN_COMMAND, Sandbox
from proofofrun.hashing import describe
from proofofrun.receipts import (
    SCHEMA,
    ReceiptError,
    Store,
    canonical_bytes,
    digest,
    one_line,
    receipt_id,
    shape_problem,
)

E_ACUTE = "\N{LATIN SMALL LETTER E WITH ACUTE}"


def body(**extra: object) -> dict[str, object]:
    """The smallest receipt that proofofrun accepts."""
    return {
        "schema": SCHEMA,
        "argv": ["python", "train.py"],
        "started_at": "2026-01-01",
        "ended_at": "2026-01-01",
        "duration_seconds": "0.000",
        "exit_code": 0,
        "inputs": [],
        "outputs": [],
        "metrics": [],
        "log": {"sha256": "0" * 64, "bytes": 0},
        "host": {},
        **extra,
    }


def test_canonical_form_has_sorted_keys_no_spaces_and_utf8() -> None:
    value = {"b": [1, "x", None, True], "a": {E_ACUTE: "caf" + E_ACUTE}}
    expected = '{"a":{"' + E_ACUTE + '":"caf' + E_ACUTE + '"},"b":[1,"x",null,true]}'
    assert canonical_bytes(value) == expected.encode("utf-8")
    assert digest({"b": 1, "a": 2}) == hashlib.sha256(b'{"a":2,"b":1}').hexdigest()


def test_key_order_does_not_change_the_id() -> None:
    assert digest({"a": 1, "b": {"c": 2, "d": 3}}) == digest({"b": {"d": 3, "c": 2}, "a": 1})


def test_floats_are_refused() -> None:
    with pytest.raises(TypeError, match="float at"):
        canonical_bytes({"metrics": {"accuracy": 0.1}})
    with pytest.raises(TypeError, match="non-string key"):
        canonical_bytes({1: "a"})


def test_the_id_covers_everything_but_itself(tmp_path: Path) -> None:
    store = Store(tmp_path / ".proofofrun")
    receipt = store.write_receipt(body())
    assert receipt["id"] == receipt_id(receipt) == digest(body())
    assert store.receipt_path(receipt["id"]).is_file()
    assert store.load_file(store.receipt_path(receipt["id"])) == receipt
    other = store.write_receipt(body(exit_code=1))
    assert other["id"] != receipt["id"]


def test_an_edited_receipt_is_refused(tmp_path: Path) -> None:
    store = Store(tmp_path / ".proofofrun")
    receipt = store.write_receipt(body(exit_code=1))
    path = store.receipt_path(receipt["id"])
    path.write_text(path.read_text().replace('"exit_code": 1', '"exit_code": 0'))
    with pytest.raises(ReceiptError, match="edited after it was written"):
        store.load_file(path)
    receipts, rejected = store.load_all()
    assert receipts == [] and len(rejected) == 1


def test_a_receipt_under_another_name_is_refused(tmp_path: Path) -> None:
    store = Store(tmp_path / ".proofofrun")
    receipt = store.write_receipt(body())
    renamed = store.receipts_dir / ("0" * 64 + ".json")
    store.receipt_path(receipt["id"]).rename(renamed)
    with pytest.raises(ReceiptError, match="file name does not match"):
        store.load_file(renamed)


def test_other_files_are_not_receipts(tmp_path: Path) -> None:
    store = Store(tmp_path / ".proofofrun")
    store.receipts_dir.mkdir(parents=True)
    broken = store.receipts_dir / "broken.json"
    broken.write_text("{not json")
    with pytest.raises(ReceiptError, match="not valid JSON"):
        store.load_file(broken)
    broken.write_text('["a list"]')
    with pytest.raises(ReceiptError, match="not a receipt"):
        store.load_file(broken)
    unknown = store.write_receipt({"schema": "something/else"})
    with pytest.raises(ReceiptError, match="unknown receipt schema"):
        store.load_file(store.receipt_path(unknown["id"]))


MISSING_OUTPUT = {"path": "out", "kind": "missing", "written_by_run": True}


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"metrics": [{"kind": "file", "sha256": "0" * 64, "bytes": 1}]}, "metrics[0].path"),
        ({"exit_code": "0"}, "exit_code is not a whole number"),
        ({"recorded_at": 5}, "recorded_at is not text"),
        ({"argv": []}, "argv is empty"),
        ({"argv": ["sleep", 5]}, "argv is not a list of text"),
        ({"git": {"tree": "a" * 40}}, "git.tree_stored is missing"),
        ({"git": {"tree": "a" * 39}}, "git.tree is not a git hash"),
        ({"outputs": [{"path": "out", "kind": "file"}]}, "outputs[0].sha256 is missing"),
        ({"outputs": [{"path": "out", "kind": ["file"]}]}, "outputs[0].kind is not text"),
        (
            {"inputs": [{"path": "data", "kind": "missing", "without": "all"}]},
            "inputs[0].without is not a list of paths",
        ),
        (
            {"inputs": [{"path": "data", "kind": "missing", "read_at": 5}]},
            "inputs[0].read_at is not text",
        ),
        (
            {"inputs": [{"path": "data", "kind": "missing", "written_by_run": "no"}]},
            "inputs[0].written_by_run is not true or false",
        ),
        (
            {"inputs": [{"path": "data", "kind": "missing", "changed_during_run": True}]},
            "inputs[0].changed_during_run is not a list of paths",
        ),
        (
            {"inputs": [{"path": "data", "kind": "missing", "added_during_run": "new"}]},
            "inputs[0].added_during_run is not a list of paths",
        ),
        (
            {"inputs": [{"path": "data", "kind": "missing", "listing": ["a.txt"]}]},
            "inputs[0].listing is not a table of files with the version of each",
        ),
        (
            {"outputs": [{**MISSING_OUTPUT, "deleted_by_run": "yes"}]},
            "outputs[0].deleted_by_run is not true or false",
        ),
        (
            {"outputs": [{**MISSING_OUTPUT, "others": ["a.txt"]}]},
            "outputs[0].others is not a table of files with the version of each",
        ),
        (
            {"outputs": [{**MISSING_OUTPUT, "others": {"a.txt": 5}}]},
            "outputs[0].others is not a table of files with the version of each",
        ),
        *(
            (
                {"outputs": [{**MISSING_OUTPUT, "wrote": wrote}]},
                "outputs[0].wrote is not a table of the files that were created, changed and "
                "deleted",
            )
            for wrote in (
                ["a.txt"],
                {"created": {}, "changed": {}},
                {"created": {}, "changed": {}, "deleted": [], "moved": []},
                {"created": {"a.txt": 5}, "changed": {}, "deleted": []},
                {"created": {}, "changed": ["a.txt"], "deleted": []},
                {"created": {}, "changed": {}, "deleted": {"a.txt": "0"}},
            )
        ),
        ({"duration_seconds": "soon"}, "duration_seconds is not a number"),
        ({"warnings": None}, "warnings is not a list of text"),
        ({"host": {"gpus": None}}, "host.gpus is not a list of objects"),
        ({"host": {"gpus": [{"memory": "8 GB"}]}}, "host.gpus[0].name is missing"),
    ],
)
def test_a_receipt_with_missing_fields_is_refused(
    tmp_path: Path, change: dict[str, object], problem: str
) -> None:
    """A valid id over a hand-made body crashed verify with a KeyError."""
    store = Store(tmp_path / ".proofofrun")
    receipt = store.write_receipt(body(**change))
    with pytest.raises(ReceiptError, match="not a usable receipt") as caught:
        store.load_file(store.receipt_path(receipt["id"]))
    assert problem in str(caught.value)


def test_a_hash_where_a_receipt_has_none(sandbox: Sandbox) -> None:
    """Only that of a file or a folder is looked at, when the receipt is read and later."""
    receipt = dict(sandbox.train("--output", "gone"))
    del receipt["id"]
    receipt["outputs"] = [{**MISSING_OUTPUT, "path": "results.json", "sha256": 5}]
    sandbox.store.write_receipt(receipt)
    sandbox.write("results.json", "{}")
    code, out, _ = sandbox.cli("verify")
    assert code == 1 and "note  output results.json was missing when the run ended" in out


def test_a_hand_made_receipt_fails_verify_and_check_without_a_crash(sandbox: Sandbox) -> None:
    receipt = dict(sandbox.train())
    del receipt["id"]
    del receipt["metrics"][0]["path"]
    forged = sandbox.store.write_receipt(receipt)
    code, out, _ = sandbox.cli("verify", forged["id"][:12])
    assert code == 1
    assert "not a usable receipt (metrics[0].path is missing)" in out
    code, out = sandbox.check("Accuracy 0.81.\n")
    assert code == 1 and "BAD RECEIPT" in out and "metrics[0].path is missing" in out


@pytest.mark.parametrize("depth", [900, 5000, 200_000])
def test_a_receipt_that_is_nested_too_deeply_is_refused(plain: Sandbox, depth: int) -> None:
    """Python gives up on such a file, and list, check and verify ended with a traceback."""
    plain.train()
    name = "a" * 64
    text = f'{{"id": "{name}", "x": {"[" * depth}{"]" * depth}}}'
    plain.store.receipt_path(name).write_text(text)
    plain.write("report.md", "Accuracy 0.8125.\n")
    for command in (("list",), ("verify",), ("check", "report.md"), ("show", name)):
        code, out, err = plain.cli(*command)
        assert code == (2 if command[0] == "show" else 1)
        assert f"{name}.json: " in out + err


def test_a_damaged_package_list_fails_verify(plain: Sandbox) -> None:
    receipt = plain.train()
    path = plain.store.env_path(receipt["environment"]["hash"])
    for text in ("not JSON", "[]", "{}", '{"version": 1.5}', "[" * 200_000):
        path.write_text(text)
        code, out, _ = plain.cli("verify")
        assert code == 1
        assert "FAIL  the stored package list no longer matches the environment hash" in out, text
    path.unlink()
    code, out, _ = plain.cli("verify")
    assert code == 0
    assert "note  the package list for the recorded environment is not in the store" in out


@pytest.mark.parametrize("field", ["tree", "tree_after", "commit"])
def test_a_hash_in_a_receipt_cannot_be_an_option_for_git(sandbox: Sandbox, field: str) -> None:
    """With --output=FILE for a tree, check emptied that file through git diff-tree."""
    victim = sandbox.path.parent / "victim.txt"
    victim.write_text("precious\n")
    receipt = copy.deepcopy(sandbox.train())
    sandbox.store.receipt_path(receipt["id"]).unlink()
    receipt["git"].update({"changed_during_run_omitted": 1, field: f"--output={victim}"})
    sandbox.store.write_receipt(receipt)
    sandbox.write("report.md", "Accuracy 0.8125.\n")
    for command in (("check", "report.md"), ("verify",), ("list",)):
        code, out, _ = sandbox.cli(*command)
        assert code == 1 and f"git.{field} is not a git hash" in out, out
        assert victim.read_text() == "precious\n", command


@pytest.mark.parametrize("name", ["a\0b", "\ud800"], ids=["NUL", "half a character"])
def test_a_path_that_no_file_can_have(sandbox: Sandbox, name: str) -> None:
    """The system takes no such name, and check and verify ended with a traceback."""
    real = sandbox.run("--input", "train.py", *TRAIN_COMMAND).receipt
    sandbox.store.receipt_path(real["id"]).unlink()
    git = real["git"]
    lists = ("excluded", "excluded_patterns", "hashed_patterns", "kept")
    parts: list[dict[str, Any]] = [{"git": {**git, field: [name]}} for field in lists]
    for field in ("generated", "changed_outputs", "changed_during_run_versions"):
        parts.append({"git": {**git, field: [{"path": name, "was": None, "blob": "a" * 40}]}})
    parts.append({"inputs": [{**real["inputs"][0], "path": name}]})
    for wrote in ({"created": {name: "0"}}, {"changed": {name: "0"}}, {"deleted": [name]}):
        wrote = {"created": {}, "changed": {}, "deleted": [], **wrote}
        parts.append({"metrics": [{**real["metrics"][0], "wrote": wrote}]})
    for part in parts:
        sandbox.store.write_receipt(
            {key: value for key, value in {**real, **part}.items() if key != "id"}
        )
    sandbox.write("report.md", "Accuracy 0.8125.\n")
    for command in (("check", "report.md"), ("verify",), ("list",)):
        code, out, _ = sandbox.cli(*command)
        assert code == 1
        assert out.count(" is not a path)") == 4 and out.count(" is not a list of paths)") == 4
        assert (
            out.count(" is not a table of the files that were created, changed and deleted)") == 3
        )


def test_a_path_that_is_too_long_for_git(sandbox: Sandbox) -> None:
    real = sandbox.train()
    sandbox.store.receipt_path(real["id"]).unlink()
    body = {key: value for key, value in real.items() if key != "id"}
    body["git"] = {**real["git"], "excluded": ["x" * 3_000_000]}
    forged = sandbox.store.write_receipt(body)
    name = forged["id"][:12]
    code, out = sandbox.check(f"Accuracy 0.8125 {sandbox.tag(forged, '@HEAD')}.\n")
    assert code == 1 and f"WRONG CODE  0.8125  the code tree of run {name} could not be" in out
    code, out = sandbox.check(f"Accuracy 0.8125 {sandbox.tag(forged)}.\n", "--strict")
    assert code == 1 and f"NOT CHECKED  the code tree of run {name} could not be compared" in out
    code, out, _ = sandbox.cli("verify")
    assert code == 1 and "could not be checked: git could not be started" in out


MISSING = object()


def places(node: Any, path: tuple[Any, ...] = ()) -> Iterator[tuple[Any, ...]]:
    """Where each value in a JSON document is, as the keys and indexes that lead to it."""
    if isinstance(node, (dict, list)):
        for key, value in node.items() if isinstance(node, dict) else enumerate(node):
            yield (*path, key)
            yield from places(value, (*path, key))


def altered(real: dict[str, Any], part: str, value: Any) -> Iterator[dict[str, Any]]:
    """Receipts that proofofrun accepts, with ``value`` where one part of a real one had others.

    In the first, every place in the part that can have the value has it. In the second,
    the whole part is replaced.
    """
    body = copy.deepcopy(real)
    found = 0
    for path in [*reversed(list(places({part: real[part]}))), (part,)]:
        if path == (part,):
            if found:
                yield body
            body = copy.deepcopy(real)
        attempt = copy.deepcopy(body)
        holder: Any = attempt
        try:
            for key in path[:-1]:
                holder = holder[key]
            if value is MISSING:
                del holder[path[-1]]
            else:
                holder[path[-1]] = value
        except (IndexError, KeyError):
            continue  # gone with something that was removed before
        if shape_problem(attempt) is None:
            body, found = attempt, found + 1
            if path == (part,):
                yield body


def test_no_hand_made_receipt_stops_a_command_half_way(sandbox: Sandbox, plain: Sandbox) -> None:
    """A null or a list in an unexpected place ended show, verify or check with a traceback."""
    sandbox.write("data.csv", "1\n")
    sandbox.write("exp/train.py", TRAIN)
    sandbox.write("exp/state.txt", "1")
    sandbox.commit("experiment")
    sandbox.write("notes.txt", "not committed\n")
    write = (
        "import runpy; runpy.run_path('exp/train.py'); open('exp/model.bin', 'w').write('x'); "
        "open('exp/plot.py', 'w').write('x = 1'); open('exp/state.txt', 'w').write('2'); "
        "open('other.txt', 'w').write('x')"
    )
    options = ("--input", "data.csv", "--output", "exp", "--image", "sha256:1", "--name", "one")
    real = sandbox.run(*options, "--metrics", "results.json", "--", PY, "-c", write).receipt
    real["host"]["gpus"] = [{"name": "A100", "memory": "40 GB", "driver": "550"}]
    assert real["git"]["kept"] == ["exp/train.py"] and real["git"]["changes"]
    assert [entry["path"] for entry in real["git"]["generated"]] == ["exp/plot.py"]
    assert [entry["path"] for entry in real["git"]["changed_outputs"]] == ["exp/state.txt"]
    (other,) = real["git"]["changed_during_run_versions"]
    assert [other["path"]] == real["git"]["changed_during_run"] == ["other.txt"]
    # The same from a clean checkout whose code is not here, as in a clone.
    absent = copy.deepcopy(real)
    absent["git"].update(dirty=False, commit="c" * 40, tree="a" * 40, tree_after="a" * 40)
    assert shape_problem(real) is None and shape_problem(absent) is None

    accepted: dict[str, str] = {}
    parts = [(real, part) for part in sorted(set(real) - {"id", "schema"})]
    for receipt, part in [*parts, (absent, "git")]:
        for value in (MISSING, None, True, -1, 10**400, "-x", "a\0b\ud800", [], ["-x"], {}, [{}]):
            for body in altered(receipt, part, value):
                accepted[sandbox.store.write_receipt(body)["id"]] = part
                if part != "git":
                    plain.store.write_receipt(body)
    assert len(accepted) > 30

    def finishes(box: Sandbox, *command: str) -> None:
        code, out, err = box.cli(*command)
        assert code in (0, 1) and out and not err, err

    sandbox.write("report.md", "".join(f"Accuracy 0.8125 [run:{id}]\n\n" for id in accepted))
    finishes(sandbox, "check", "report.md")
    finishes(sandbox, "check", "--strict", "report.md")
    finishes(sandbox, "list")
    finishes(sandbox, "verify", *(id for id, part in accepted.items() if part == "git"))
    finishes(plain, "verify")  # outside a repository, so that fifty of them take a second
    for identifier in accepted:
        code, out, err = sandbox.cli("show", identifier)
        assert code == 0 and out.startswith(f"receipt {identifier}\n"), err


def test_control_characters_in_a_receipt_do_not_reach_the_terminal(sandbox: Sandbox) -> None:
    """An escape sequence in a name could rewrite what the terminal shows, such as FAILED."""
    hostile = "x\x1b[2K\rOK\nOK  1 receipt verified\x9b1A\x07\x7f"
    receipt = copy.deepcopy(sandbox.train())
    sandbox.store.receipt_path(receipt["id"]).unlink()
    receipt.update(name=hostile, argv=["sh", "-c", hostile], warnings=[hostile])
    receipt["metrics"][0].update(path=hostile)
    identifier = sandbox.store.write_receipt(receipt)["id"]
    forged = identifier[:12]
    sandbox.write("report.md", f"Accuracy 0.8125 [run:{forged}], 0.99 [run:{forged}]\n")
    for command in ("list", f"show {forged}", "verify", "check --strict -v report.md"):
        code, out, err = sandbox.cli(*command.split())
        assert code in (0, 1) and not err
        assert [char for char in out + err if one_line(char) != char and char != "\n"] == []
        assert "\nOK  1 receipt verified" not in out
        assert r"x\x1b[2K\rOK\nOK  1 receipt verified\x9b1A\x07\x7f" in out, command
    # Programs that read the JSON get the text as it is. A terminal does not, though JSON
    # itself asks for no escape for DEL and for what comes after it.
    _, shown, _ = sandbox.cli("show", forged, "--json")
    assert json.loads(shown)["name"] == hostile
    _, checked, _ = sandbox.cli("check", "--json", "report.md")
    assert hostile in json.loads(checked)["findings"][0]["message"]
    stored = sandbox.store.receipt_path(identifier).read_text(encoding="utf-8")
    assert json.loads(stored)["name"] == hostile
    everything = shown + checked + stored
    assert [char for char in everything if one_line(char) != char and char != "\n"] == []


@pytest.mark.parametrize("kind", ["missing", "dir"])
def test_a_results_entry_that_is_not_a_file_cannot_carry_numbers(
    sandbox: Sandbox, kind: str
) -> None:
    """A hand-written entry with values backed a number in check --strict."""
    sandbox.write("resdir/a.txt", "a\n")
    receipt = dict(sandbox.train())
    del receipt["id"]
    if kind == "missing":
        entry = {"path": "results.json", "kind": "missing", "written_by_run": True}
    else:
        entry = {"path": "resdir", **describe(sandbox.path / "resdir"), "written_by_run": True}
    receipt["metrics"] = [{**entry, "values": {"accuracy": "0.99"}}]
    forged = sandbox.store.write_receipt(receipt)
    problem = f"metrics[0] has values, but its kind is {kind}, and only a file has any"
    code, out, _ = sandbox.cli("verify", forged["id"][:12])
    assert code == 1 and problem in out, out
    code, out = sandbox.check(f"Accuracy 0.99 [run:{forged['id'][:12]}].\n", "--strict")
    assert code == 1 and "BAD RECEIPT" in out and problem in out, out


def test_receipts_are_found_by_id_prefix_or_file(tmp_path: Path) -> None:
    store = Store(tmp_path / ".proofofrun")
    receipt = store.write_receipt(body())
    identifier = receipt["id"]
    assert store.resolve(identifier) == receipt
    assert store.resolve(identifier[:6]) == receipt
    assert store.resolve(identifier[:12].upper()) == receipt
    assert store.resolve(str(store.receipt_path(identifier))) == receipt
    with pytest.raises(ReceiptError, match="too short"):
        store.resolve(identifier[:5])
    with pytest.raises(ReceiptError, match="not a receipt id"):
        store.resolve("latest")
    with pytest.raises(ReceiptError, match="no receipt with id"):
        store.resolve("0" * 12 if not identifier.startswith("0" * 12) else "1" * 12)
    with pytest.raises(ReceiptError, match="no such receipt file"):
        store.resolve("missing/receipt.json")


def test_an_ambiguous_prefix_is_refused(tmp_path: Path) -> None:
    store = Store(tmp_path / ".proofofrun")
    first = store.write_receipt(body())
    # A second file whose name starts with the same six digits.
    twin = store.receipts_dir / (first["id"][:6] + "f" * 58 + ".json")
    twin.write_text("{}")
    with pytest.raises(ReceiptError, match="ambiguous"):
        store.resolve(first["id"][:6])


def test_receipts_load_oldest_first(tmp_path: Path) -> None:
    store = Store(tmp_path / ".proofofrun")
    late = store.write_receipt(body(started_at="2026-03-01T00:00:00.000000Z"))
    early = store.write_receipt(body(started_at="2026-01-01T00:00:00.000000Z"))
    receipts, rejected = store.load_all()
    assert [item["id"] for item in receipts] == [early["id"], late["id"]]
    assert rejected == []


# The one-liner docs/reference.md gives for recomputing an id without proofofrun.
RECIPE = (
    "import hashlib, json, sys; r = json.load(open(sys.argv[1], encoding='utf-8')); r.pop('id'); "
    "print(hashlib.sha256(json.dumps(r, sort_keys=True, separators=(',', ':'), "
    "ensure_ascii=False).encode('utf-8', 'surrogatepass')).hexdigest())"
)


def recomputed(path: Path) -> str:
    proc = subprocess.run(
        [PY, "-I", "-c", RECIPE, str(path)], capture_output=True, text=True, check=True
    )
    return proc.stdout.strip()


def test_the_recipe_is_the_one_in_the_reference() -> None:
    reference = Path(__file__).resolve().parents[1] / "docs" / "reference.md"
    assert f'python3 -c "{RECIPE}"' in reference.read_text(encoding="utf-8")


def test_the_id_can_be_recomputed_without_proofofrun(sandbox: Sandbox) -> None:
    sandbox.write("caf" + E_ACUTE + ".py", "print('ok')\n")
    receipt = sandbox.run("--name", "na" + E_ACUTE, "--", PY, "caf" + E_ACUTE + ".py").receipt
    path = sandbox.store.receipt_path(receipt["id"])
    assert recomputed(path) == receipt["id"]
    # The stored file is plain JSON with the id inside it.
    assert json.loads(path.read_text(encoding="utf-8"))["id"] == receipt["id"]


def test_an_argument_that_is_not_utf8(sandbox: Sandbox) -> None:
    """The recipe failed on a receipt that verify accepts."""
    argument = os.fsdecode(b"caf\xe9")
    receipt = sandbox.run("--", PY, "-c", "pass", argument).receipt
    assert receipt["argv"][-1] == argument
    path = sandbox.store.receipt_path(receipt["id"])
    assert '"caf\\udce9"' in path.read_text(encoding="utf-8")  # valid UTF-8, and valid JSON
    assert recomputed(path) == receipt["id"]
    assert sandbox.cli("verify")[0] == 0
    # Receipts written before this have the raw bytes, and still load.
    path.write_bytes(
        path.read_bytes().replace(b"\\udce9", argument[-1].encode(errors="surrogatepass"))
    )
    assert sandbox.store.load_file(path) == receipt
