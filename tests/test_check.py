"""`proofofrun check`: tracing numbers to receipts, and judging the receipts."""

from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest

from conftest import PY, TRAIN, Sandbox
from proofofrun.check import TreeJudge
from proofofrun.gitstate import GitError, Repo, Scratch
from proofofrun.snippet import AGENT_SNIPPET

PATCHED = TRAIN.replace("% 16 < 13", "% 16 < 14")  # scores 0.875 where TRAIN scores 0.8125


def test_numbers_are_traced_with_or_without_a_tag(sandbox: Sandbox) -> None:
    receipt = sandbox.train(args=("--lr", "0.05"))
    report = f"""\
# Results

Accuracy is 0.81 {sandbox.tag(receipt)} on 160 test items, final loss 0.231.
With learning rate 0.05 {sandbox.tag(receipt, "#lr")}, that is 81.25% correct.
"""
    code, out = sandbox.check(report, "--verbose")
    assert code == 0, out
    assert "report.md:3:13  ok  0.81  accuracy = 0.8125 in results.json" in out
    assert "report.md:3:40  ok  160  n_test = 160 in results.json, no tag (add [run:" in out
    assert "0.231  loss.final = 0.2314 in results.json" in out
    assert "0.05  command-line value --lr = 0.05" in out
    assert "81.25%  accuracy = 0.8125 in results.json (as a fraction)" in out
    assert (
        "5 numbers checked against 1 receipt: 5 traced (3 without a tag), 0 with a problem." in out
    )
    assert out.rstrip().endswith("OK")


def test_a_command_line_value_backs_only_a_tag_that_names_it(sandbox: Sandbox) -> None:
    """A threshold or a seed on the command line is not a result."""
    receipt = sandbox.train(args=("--lr", "0.9"))
    name = receipt["id"][:12]
    hint = (
        f"run {name} has command-line value --lr = 0.9, which backs a number only through "
        f"a tag that names it: [run:{name}#lr]"
    )
    code, out = sandbox.check(f"Accuracy 0.90 {sandbox.tag(receipt)}.\n")
    assert code == 1 and "MISMATCH  0.90" in out and hint in out
    code, out = sandbox.check("Accuracy 0.90.\n")
    assert code == 1 and "NO RECEIPT  0.90" in out and hint in out
    for key in ("#lr", "#--lr"):
        code, out = sandbox.check(f"Learning rate 0.9 {sandbox.tag(receipt, key)}.\n")
        assert code == 0, out


def test_a_rough_number_is_not_backed_by_a_distant_value(sandbox: Sandbox) -> None:
    """Four lines that passed check --strict when a command-line value could back any number."""
    receipt = sandbox.train(args=("--min-accuracy", "0.9"))
    tag = sandbox.tag(receipt)
    named = sandbox.tag(receipt, "#accuracy")
    report = (
        f"a +1% improvement {tag}\n"
        f"1x faster {named}\n"
        f"accuracy 0.90 {tag}\n"
        f"Accuracy rose by +1% {named}\n"
    )
    code, out = sandbox.check(report, "--strict")
    assert code == 1, out
    # A change with no value named like one is not backed at all.
    assert out.count("TOO ROUGH") == 2 and "MISMATCH  +1%" in out and "MISMATCH  0.90" in out
    assert (
        "report.md:2:1  TOO ROUGH  1x  1x has one significant digit, so a value has to be "
        "within 5% of it to back it; accuracy = 0.8125 in results.json is not. "
        "Write the number with more digits"
    ) in out
    assert "4 numbers checked against 1 receipt: 0 traced, 4 with a problem." in out
    # A rough number that is close is fine.
    code, out = sandbox.check(f"Accuracy 0.8 {tag}, 160 items {tag}.\n", "--strict")
    assert code == 0, out


def test_numbers_that_matched_unrelated_values_by_chance(sandbox: Sandbox) -> None:
    """Five invented numbers passed --strict by matching other values."""
    results = (
        '{"weight_decay": 0.01, "epochs": 20, "warmup": 0, '
        '"train_steps_per_second": 11.942, "n_test": 160, "accuracy": 0.8125}'
    )
    receipt = sandbox.emit(results).receipt
    tag = sandbox.tag(receipt)
    lines = [
        f"a +1% improvement {tag}",
        f"20% fewer errors {tag}",
        f"0% diverged {tag}",
        f"12k tokens/s {tag}",
        f"160% of the old figure {tag}",
    ]
    for options in ((), ("--strict",)):
        code, out = sandbox.check("\n\n".join(lines) + "\n", *options)
        assert code == 1, out
        assert "5 numbers checked against 1 receipt: 0 traced, 5 with a problem." in out, out
    # The real numbers still pass, and so does a change whose key says it is one.
    gain = sandbox.emit('{"accuracy": 0.8125, "accuracy_gain": 0.031}').receipt
    report = f"accuracy 0.81 {sandbox.tag(gain)}, a +3.1% gain {sandbox.tag(gain)}\n"
    code, out = sandbox.check(report, "--strict")
    assert code == 0, out


def test_a_change_matched_only_by_a_level_says_why(sandbox: Sandbox) -> None:
    receipt = sandbox.emit('{"accuracy": 0.8125}').receipt
    name = receipt["id"][:12]
    reason = (
        f"0.81 matches accuracy = 0.8125 in results.json (run {name}), but 0.81 reads as a "
        "change or a ratio and that name does not (delta, gain, ratio and speedup would). If "
        f"that is the value you mean, name it in the tag: [run:{name}#accuracy]\n"
    )
    for options in ((), ("--strict",)):
        code, out = sandbox.check(f"accuracy rose by 0.81 [run:{name}]\n", *options)
        assert code == 1 and f"MISMATCH  0.81  {reason}" in out, out
        code, out = sandbox.check("accuracy rose by 0.81\n", *options)
        assert code == 1 and f"NO RECEIPT  0.81  {reason}" in out, out
    code, out = sandbox.check(f"accuracy rose by 0.81 [run:{name}#accuracy]\n", "--strict")
    assert code == 0, out


def test_a_percentage_matched_only_by_a_whole_number_says_why(sandbox: Sandbox) -> None:
    """0% was called too rough for a warmup of exactly 0."""
    receipt = sandbox.emit('{"epochs": 20, "diverged": 0, "done": 100}').receipt
    name = receipt["id"][:12]
    for text, key, value in (("20%", "epochs", 20), ("0%", "diverged", 0), ("100%", "done", 100)):
        reason = (
            f"{text} matches {key} = {value} in results.json (run {name}), but a whole number is "
            "usually a count or a setting, and not a percentage. If that is the value you mean, "
            f"name it in the tag: [run:{name}#{key}]\n"
        )
        code, out = sandbox.check(f"That is {text} of them [run:{name}].\n")
        assert code == 1 and f"MISMATCH  {text}  {reason}" in out, out
        code, out = sandbox.check(f"That is {text} of them.\n")
        assert code == 1 and f"NO RECEIPT  {text}  {reason}" in out, out
        code, out = sandbox.check(f"That is {text} of them [run:{name}#{key}].\n", "--strict")
        assert code == 0, out


def test_a_plus_sign_in_front_of_a_level(sandbox: Sandbox) -> None:
    """A correlation of +0.42 is a level, and an accuracy of +0.42 is not."""
    receipt = sandbox.emit('{"pearson_r": 0.4213, "accuracy": 0.7125}').receipt
    tag = sandbox.tag(receipt)
    code, out = sandbox.check(f"The correlation is +0.42 {tag}.\n", "--strict")
    assert code == 0, out
    for text in ("The correlation is +0.42 higher", "The accuracy is +0.71"):
        code, out = sandbox.check(f"{text} {tag}.\n")
        assert code == 1 and "reads as a change or a ratio" in out, out


# Names that programs write and that a tag has to be able to carry.
HARD_NAMES = {
    "macro avg": {"f1-score": 0.101},
    "recall@10": 0.102,
    "top@5 of 10": 0.103,
    "layers[0]": {"acc": 0.104},
    "a]b": 0.105,
    "two\nlines": 0.106,
    "  padded  ": 0.107,
    "acc@": 0.108,
    "@home": 0.109,
    "f1 @ k": 0.111,
    "a#b": 0.112,
    "[run:abcdef]": 0.113,
    "acc@main": 0.114,
    "\u7cbe\u5ea6": 0.115,
    "": 0.116,
}


def test_every_tag_that_check_suggests_works(sandbox: Sandbox) -> None:
    """A suggested tag with a space or an @ in its name was not read as a tag."""
    receipt = sandbox.emit(json.dumps(HARD_NAMES)).receipt
    values = receipt["metrics"][0]["values"]
    assert len(values) == len(HARD_NAMES)
    report = [f"It rose by {value} {sandbox.tag(receipt)}.\n\n" for value in values.values()]
    code, out = sandbox.check("".join(report))
    tags = [
        line.split("name it in the tag: ")[1] for line in out.splitlines() if "MISMATCH" in line
    ]
    assert code == 1 and len(tags) == len(values), out
    assert f"[run:{receipt['id'][:12]}#layers(0).acc]" in tags
    for suffix in ("", "@HEAD", "@main"):
        report = [
            f"It rose by {value} {tag[:-1]}{suffix}].\n\n"
            for value, tag in zip(values.values(), tags, strict=True)
        ]
        code, out = sandbox.check("".join(report), "--strict")
        assert code == 0 and "note:" not in out, out


def test_a_name_with_an_at_sign_or_a_commit_after_it(sandbox: Sandbox) -> None:
    receipt = sandbox.emit('{"recall@10": 0.551, "recall": 0.902, "ndcg": 0.333}').receipt

    def checked(value: str, name: str) -> tuple[int, str]:
        return sandbox.check(f"It is {value} {sandbox.tag(receipt, '#' + name)}.\n", "--strict")

    assert checked("0.551", "recall@10")[0] == 0
    assert checked("0.551", "recall@10@HEAD")[0] == 0
    assert checked("0.902", "recall@HEAD")[0] == 0
    # No value has this name, so the part after the @ is a commit, and there is none.
    code, out = checked("0.902", "recall@5")
    assert code == 1 and "UNKNOWN COMMIT  0.902  '5' is not a commit or tree" in out, out
    code, out = checked("0.551", "precision@10")
    assert code == 1 and "no result or command-line value named 'precision@10'" in out, out

    sandbox.write("train.py", TRAIN + "# edited\n")
    commit = receipt["git"]["commit"]
    code, out = checked("0.551", "recall@10")
    assert code == 1 and "STALE" in out, out
    assert checked("0.551", f"recall@10@{commit}")[0] == 0
    sandbox.commit("edit")
    code, out = checked("0.551", "recall@10@HEAD")
    assert code == 1 and "WRONG CODE" in out, out


def test_a_tag_with_the_square_brackets_of_a_name(sandbox: Sandbox) -> None:
    """The first ] ends the tag, so a name is written with round ones."""
    receipt = sandbox.emit('{"layers[0].acc": 0.8125}').receipt
    code, out = sandbox.check(f"Accuracy 0.8125 {sandbox.tag(receipt, '#layers[0].acc')}.\n")
    assert code == 1
    assert (
        "has no result or command-line value named 'layers[0'; write the square brackets in a "
        "name as round ones"
    ) in out
    code, out = sandbox.check(f"Accuracy 0.8125 {sandbox.tag(receipt, '#layers(0).acc')}.\n")
    assert code == 0, out
    receipt = sandbox.emit('{"losses": [0.5, 0.25]}').receipt
    code, out = sandbox.check(f"The loss is 0.25 {sandbox.tag(receipt, '#losses[1]')}.\n")
    assert code == 1 and "and an item of a list as in losses.0" in out, out
    code, out = sandbox.check(f"The loss is 0.25 {sandbox.tag(receipt, '#losses.1')}.\n")
    assert code == 0, out


def test_a_commit_that_git_cannot_be_asked_about(sandbox: Sandbox) -> None:
    """A NUL in the place of a commit ended check with a traceback.

    check does not read a report that has one now.
    """
    receipt = sandbox.train()
    repo = Repo(sandbox.path)
    assert repo.resolve_commit("HEAD") and repo.resolve_tree("HEAD")
    for name in ("v1" + chr(0), "--all", ""):
        assert repo.resolve_commit(name) is None and repo.resolve_tree(name) is None, name
    code, out = sandbox.check(f"Accuracy 0.8125 {sandbox.tag(receipt, '@--all')}.\n")
    assert code == 1 and "UNKNOWN COMMIT  0.8125  '--all' is not a commit" in out, out


def test_git_fails_while_the_code_is_compared(
    sandbox: Sandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A full disk is enough for that, and a report passed, with --strict as well."""
    receipts = [sandbox.train(), sandbox.train()]
    tries: list[Any] = []

    def fail(self: Scratch, excludes: Any) -> None:
        tries.append(excludes)
        raise GitError("git add failed: No space left on device")

    monkeypatch.setattr(Scratch, "snapshot", fail)
    report = "\n\n".join(f"Accuracy 0.8125 {sandbox.tag(r, '#accuracy')}." for r in receipts)
    texts = [
        f"the code tree of run {receipt['id'][:12]} could not be compared "
        "(git add failed: No space left on device)\n"
        for receipt in receipts
    ]
    code, out = sandbox.check(report)
    assert code == 0 and all(f"note: {text}" in out for text in texts), out
    assert len(tries) == 1
    code, out = sandbox.check(report, "--strict")
    assert code == 1 and all(f"NOT CHECKED  {text}" in out for text in texts), out
    assert "note: the code tree" not in out
    code, out = sandbox.check(report, "--strict", "--json")
    assert code == 1 and [text + "\n" for text in json.loads(out)["unchecked"]] == texts


def test_a_code_tree_with_a_part_that_is_gone(sandbox: Sandbox) -> None:
    """It was taken for a tree that was never stored here, and --strict passed."""
    sandbox.write("pkg/sub/model.py", "a = 1\n")
    receipt = sandbox.train()
    sandbox.write("pkg/sub/model.py", "a = 2\n")
    report = f"Accuracy 0.8125 {sandbox.tag(receipt)}\n"
    assert "STALE  0.8125" in sandbox.check(report)[1]
    lost = sandbox.git("rev-parse", f"{receipt['git']['tree']}:pkg/sub")
    (sandbox.path / ".git" / "objects" / lost[:2] / lost[2:]).unlink()
    failure = f"the code tree of run {receipt['id'][:12]} could not be compared (git diff-tree"
    code, out = sandbox.check(report)
    assert code == 0 and f"note: {failure}" in out, out
    code, out = sandbox.check(report, "--strict")
    assert code == 1 and f"NOT CHECKED  {failure}" in out, out


@pytest.mark.parametrize("place", ["Scratch.blobs", "TreeJudge.replaced", "Scratch.tree_without"])
def test_git_fails_after_the_first_comparison(
    sandbox: Sandbox, monkeypatch: pytest.MonkeyPatch, place: str
) -> None:
    """What it has found by then still counts, and without a finding nothing is certain."""
    receipt = sandbox.train()
    sandbox.run("--output", "plot.txt", "--", PY, "-c", "open('plot.txt', 'w').write('x')")
    report = f"Accuracy 0.8125 {sandbox.tag(receipt)}\n"
    code, out = sandbox.check(report, "--strict")
    assert code == 0, out

    def fail(*args: Any, **options: Any) -> None:
        raise GitError("git failed")

    owner, name = place.split(".")
    if name == "tree_without":  # it gives None then
        monkeypatch.setattr(Scratch, name, lambda *args, **options: None)
    else:
        monkeypatch.setattr({"Scratch": Scratch, "TreeJudge": TreeJudge}[owner], name, fail)
    code, out = sandbox.check(report, "--strict")
    assert code == 1
    assert f"NOT CHECKED  the code tree of run {receipt['id'][:12]} could not be compared (" in out
    if name != "tree_without":
        sandbox.write("train.py", TRAIN + "# edited\n")
        code, out = sandbox.check(report)
        assert code == 1 and f"changed after run {receipt['id'][:12]}: train.py" in out, out


def test_git_cannot_list_all_that_changed_during_a_run(
    sandbox: Sandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The receipt has the first fifty. What the others are is not known then."""
    monkeypatch.setattr("proofofrun.codestate.MAX_VERSIONS", 50)
    write = "for index in range(55): open(f'part-{index:02d}.txt', 'w').write('x')"
    sandbox.write("job.py", f"{TRAIN}\n{write}\n")
    receipt = sandbox.run("--metrics", "results.json", "--", PY, "job.py").receipt
    assert receipt["git"]["changed_during_run_omitted"] == 5
    sandbox.write(".proofofrun/ignore", "part-*.txt\n")
    report = f"Accuracy 0.8125 {sandbox.tag(receipt)}\n"
    assert sandbox.check(report)[0] == 0

    def fail(*args: Any, **options: Any) -> None:
        raise GitError("git failed")

    monkeypatch.setattr(Scratch, "diff", fail)
    code, out = sandbox.check(report)
    assert code == 1 and "5 more paths the receipt does not list" in out, out


def test_a_tag_that_names_a_value_needs_a_number(sandbox: Sandbox) -> None:
    """Wrong numbers with such a tag passed --strict: check left them out as labels or code."""
    values = '{"best_epoch": 7, "step": 1200, "accuracy": 0.9231}'
    run = sandbox.emit(values).receipt["id"][:12]
    code, out = sandbox.check(
        f"The best checkpoint was epoch 10 [run:{run}#best_epoch].\n"
        f"Training stopped at step 9900 [run:{run}#step], and epoch 7 [run:{run}#best_epoch].\n",
        "--strict",
    )
    assert code == 1
    assert f"MISMATCH  10  run {run} has best_epoch = 7 in results.json, which does not" in out
    assert f"MISMATCH  9900  run {run} has step = 1200 in results.json, which does not" in out
    assert "3 numbers checked against 1 receipt: 1 traced, 2 with a problem.\n" in out

    # Numbers that check does not read at all.
    report = (
        f"Accuracy 0.923 [run:{run}#accuracy], or `0.99` [run:{run}#accuracy].\n\n"
        f"The two were 10:45 [run:{run}#step].\n"
    )
    notes = [
        f"report.md: line {line}: check reads no number for the tag [run:{run}#{name}]. Put a tag "
        "directly after its number, on the same line, and one for each number. A number in code "
        "is not read"
        for line, name in ((1, "accuracy"), (3, "step"))
    ]
    code, out = sandbox.check(report, "--strict")
    assert code == 1 and all(f"NOT CHECKED  {note}\n" in out for note in notes), out
    code, out = sandbox.check(report)
    assert code == 0 and all(f"note: {note}\n" in out for note in notes), out


def test_a_tag_without_a_name_can_stand_alone(sandbox: Sandbox) -> None:
    """It can cite a run for a whole table or sentence, so --strict takes it. A note names it."""
    run = sandbox.emit('{"accuracy": 0.9231}').receipt["id"][:12]
    report = f"Accuracy is 0.923 [run:{run}].\n\nTable 2 [run:{run}] has more.\n"
    code, out = sandbox.check(report, "--strict")
    note = "tag has no name, and no number before it that check reads\n"
    assert code == 0 and f"note: report.md: line 3: 1 {note}" in out, out
    code, out = sandbox.check(f"{report}\nThe model did well [run:{run}].\n", "--strict")
    note = "tags have no name, and no number before them that check reads\n"
    assert code == 0 and f"note: report.md: line 3, 5: 2 {note}" in out, out


def test_percentage_points_and_confidence_intervals(sandbox: Sandbox) -> None:
    """check refused the correct wording of a gain, and the level of every interval."""
    values = '{"delta": 0.0408, "gain": 3.27, "acc": 0.931, "low": 0.89, "high": 0.947, "n": 812}'
    run = sandbox.emit(values).receipt["id"][:12]
    good = (
        f"Accuracy rose by 4.1 percentage points [run:{run}#delta], or 4.1 pp [run:{run}#delta],\n"
        f"a 4.08-point gain [run:{run}#delta]. The other rose by 3.3 points [run:{run}#gain].\n"
        f"It is 0.931 [run:{run}#acc] (95% CI 0.89 [run:{run}#low] to 0.947 [run:{run}#high])\n"
        f"on 812 [run:{run}#n] data points.\n"
    ).replace("a 4.08-point gain", "a gain of 4.08 points")
    code, out = sandbox.check(good, "--strict")
    assert code == 0 and "8 numbers checked against 1 receipt: 8 traced" in out, out
    code, out = sandbox.check(f"It rose by 4.2 percentage points [run:{run}#delta].\n")
    assert code == 1 and "MISMATCH  4.2" in out
    # Other units do not turn a fraction into a percentage.
    code, out = sandbox.check(f"It took 4.1 tokens [run:{run}#delta].\n")
    assert code == 1 and "MISMATCH  4.1" in out


def test_a_directive_with_a_short_id(sandbox: Sandbox) -> None:
    """run=3 meant any run whose id starts with a 3."""
    receipt = sandbox.train()
    report = "<!-- proofofrun: run={} -->\nAccuracy 0.8125\n"
    code, out = sandbox.check(report.format(receipt["id"][:5]))
    assert code == 1
    assert f"0.8125  receipt id {receipt['id'][:5]} is too short (use 6+ digits)\n" in out
    code, out = sandbox.check(report.format(receipt["id"][:6]), "--strict")
    assert code == 0, out


def test_a_report_cannot_write_to_the_terminal(sandbox: Sandbox) -> None:
    """Reports come from other people as well, and check prints parts of them."""
    receipt = sandbox.train()
    hostile = "\x1b(0\x1b7\x07OK"
    report = (
        f"Accuracy 0.9 {sandbox.tag(receipt, '#' + hostile)} and 0.8 [run:{hostile}]\n\n"
        f"Accuracy 0.8125 {sandbox.tag(receipt, '@' + hostile)}\n\n"
        f"<!-- proofofrun: {hostile} -->\n"
    )
    code, out = sandbox.check(report, "-v")
    assert code == 1 and "\x1b" not in out and "\x07" not in out
    shown = r"\x1b(0\x1b7\x07OK"
    assert f"no result or command-line value named '{shown}'" in out, out
    assert f"'[run:{shown}]' is not a valid receipt tag" in out, out
    assert f"UNKNOWN COMMIT  0.8125  '{shown}' is not a commit" in out, out


def test_strict_wants_a_name_when_two_keys_match(sandbox: Sandbox) -> None:
    """The more keys can match a number, the likelier a coincidence."""
    receipt = sandbox.emit('{"accuracy": 0.8125, "f1": 0.8077}').receipt
    tag = sandbox.tag(receipt)
    code, out = sandbox.check(f"accuracy 0.81 {tag}\n", "--strict")
    assert code == 1
    assert (
        f"NO NAME  0.81  0.81 matches accuracy and f1 in run {tag[5:17]}; name the one you "
        f"mean, as in [run:{tag[5:17]}#accuracy]"
    ) in out
    assert sandbox.check(f"accuracy 0.81 {tag}\n")[0] == 0  # without --strict it passes
    assert sandbox.check(f"accuracy 0.81 {sandbox.tag(receipt, '#accuracy')}\n", "--strict")[0] == 0
    assert sandbox.check(f"accuracy 0.8125 {tag}\n", "--strict")[0] == 0  # only one matches


WAITS = """\
import json, os, sys, time
started, go, results = sys.argv[1:]
open(started, "w").close()
while not os.path.exists(go):
    time.sleep(0.02)
if results != "none":
    with open("results.json", "w") as handle:
        handle.write(results)
"""


@pytest.mark.parametrize("results", ["none", '{"accuracy": 0.33}'])
def test_two_runs_at_once_that_share_a_results_file(
    sandbox: Sandbox, tmp_path: Path, results: str
) -> None:
    """A run that wrote nothing had the numbers of another one, and check --strict passed them."""
    sandbox.write("wait.py", WAITS)
    sandbox.commit("wait")
    started, go = tmp_path / "started", tmp_path / "go"
    command = [PY, "wait.py", str(started), str(go), results]
    with subprocess.Popen(
        [PY, "-m", "proofofrun", "run", "-m", "results.json", "--", *command],
        cwd=sandbox.path,
        stderr=subprocess.PIPE,
        text=True,
    ) as process:
        while not started.exists():
            assert process.poll() is None
            time.sleep(0.02)
        second = sandbox.emit('{"accuracy": 0.4375}')
        go.write_text("")
        _, err = process.communicate()
    names = [receipt["id"][:12] for receipt in sandbox.store.load_all()[0]]
    first, other = names  # in the order in which they started
    assert other == second.receipt["id"][:12] and "warning" not in second.err
    warning = (
        f"run {other} wrote results.json as well while this command ran, so one of the two "
        "receipts can have the numbers of the other run. Give each run a results file of its own"
    )
    assert f"proofofrun: warning: {warning}\n" in err
    if results != "none":
        # The first run wrote the file after the second had ended, so each has its own numbers.
        report = f"0.33 [run:{first}#accuracy] and 0.4375 [run:{other}#accuracy]\n"
        assert sandbox.check(report, "--strict")[0] == 0
        return
    code, out = sandbox.check(f"0.4375 [run:{first}#accuracy]\n0.4375 [run:{other}]\n0.4375\n")
    assert code == 1
    assert (
        f"report.md:1:1  TWO WRITERS  0.4375  runs {first} and {other} were going on at the same "
        "time, and both left the same results.json, so one of them can have the numbers of the "
        "other; give each run a results file of its own and run them again\n"
    ) in out
    assert f"report.md:2:1  TWO WRITERS  0.4375  runs {other} and {first} were going on" in out
    assert "report.md:3:1  TWO WRITERS  0.4375  runs " in out
    # A run by itself settles it, and check then says so.
    again = sandbox.emit('{"accuracy": 0.4375}').receipt["id"][:12]
    code, out = sandbox.check(f"0.4375 [run:{first}#accuracy]\n")
    assert code == 1 and f"run {again} recorded the same value and has no problem" in out
    assert sandbox.check("0.4375\n")[0] == 0


def test_a_run_inside_a_run_can_share_its_results_file(sandbox: Sandbox) -> None:
    inner = [PY, "-m", "proofofrun", "run", "-m", "results.json", "--"]
    inner += [PY, "emit.py", '{"accuracy": 0.4375}', "results.json"]
    script = f"import subprocess, sys; sys.exit(subprocess.call({inner!r}))"
    code, _, err = sandbox.cli("run", "-m", "results.json", "--", PY, "-c", script)
    assert code == 0 and "warning" not in err
    receipts, _ = sandbox.store.load_all()
    outside, inside = receipts
    assert inside["nesting"].startswith(outside["nesting"] + "/")
    tags = " ".join(f"0.4375 {sandbox.tag(receipt, '#accuracy')}" for receipt in receipts)
    code, out = sandbox.check(f"{tags}\n", "--strict")
    assert code == 0, out


WRITES_SPLITS = """\
import json, sys
for split, accuracy in zip(("train", "test"), sys.argv[2:]):
    with open(f"{split}.json", "w") as handle:
        json.dump({"accuracy": float(accuracy), "epochs": 7}, handle)
"""


def test_a_name_that_two_results_files_have(sandbox: Sandbox) -> None:
    """The accuracy on the training data passed as the one on the test data."""
    sandbox.write("splits.py", WRITES_SPLITS)
    sandbox.commit("splits")
    files = ("-m", "train.json", "-m", "test.json")
    recorded = sandbox.run(*files, "--", PY, "splits.py", "--epochs=10", "0.9512", "0.8123")
    run = recorded.receipt["id"][:12]
    assert (
        "note: accuracy is 0.9512 in train.json and 0.8123 in test.json. In a tag, put the file "
        f"before such a name: [run:{run}#<file>:<name>]"
    ) in recorded.err

    report = f"Test accuracy 0.951 [run:{run}#accuracy]\n"
    code, out = sandbox.check(report, "--strict")
    assert code == 1
    assert (
        f"NO NAME  0.951  accuracy is more than one value of run {run}: accuracy = 0.9512 in "
        f"train.json and accuracy = 0.8123 in test.json; say which, as in [run:{run}"
        "#train.json:accuracy]"
    ) in out
    assert sandbox.check(report)[0] == 0  # without --strict it passes
    code, out = sandbox.check(f"Test accuracy 0.951 [run:{run}#test.json:accuracy]\n", "--strict")
    assert code == 1
    assert "MISMATCH" in out and "accuracy = 0.8123 in test.json, which does not round" in out
    good = (
        f"Test {{}} [run:{run}#test.json:accuracy], training {{}} [run:{run}#train.json:accuracy],"
        f" stopped after 7 of 10 epochs [run:{run}#argv:epochs]\n"
    )
    assert sandbox.check(good.format(0.812, 0.951), "--strict")[0] == 0
    # A tag without a name is not enough either if both numbers fit.
    close = sandbox.run(*files, "--", PY, "splits.py", "-", "0.9512", "0.9514")
    code, out = sandbox.check(f"Accuracy 0.951 {sandbox.tag(close.receipt)}\n", "--strict")
    assert code == 1
    assert "0.951 matches accuracy = 0.9512 in train.json and accuracy = 0.9514 in test.json" in out
    # Two files with the same number leave no doubt about it.
    same = sandbox.run(*files, "--", PY, "splits.py", "-", "0.75", "0.75")
    assert "in train.json and" not in same.err
    code, out = sandbox.check(f"0.75 {sandbox.tag(same.receipt, '#accuracy')}\n", "--strict")
    assert code == 0, out


def test_a_result_comes_before_an_option_of_the_same_name(sandbox: Sandbox) -> None:
    """A run with --epochs 200 stopped after 37, and "200 epochs [run:...#epochs]" passed."""
    values = '{"threshold": 0.35, "epochs": 37}'
    command = (PY, "emit.py", values, "r.json", "--threshold", "0.5", "--epochs=200", "--lr", "0.1")
    run = sandbox.run("-m", "r.json", "--", *command).receipt["id"][:12]
    good = (
        f"With 0.1 [run:{run}#lr] and at most 200 epochs [run:{run}#argv:epochs], training stopped "
        f"after 37 epochs [run:{run}#epochs]. The best threshold is 0.35 [run:{run}#threshold], "
        f"not 0.5 [run:{run}#--threshold].\n"
    )
    code, out = sandbox.check(good, "--strict")
    assert code == 0 and "5 traced" in out, out
    for wrong, name in ((f"200 epochs [run:{run}#epochs]", "epochs"), ("0.5", "threshold")):
        number, _, _ = wrong.partition(" ")
        code, out = sandbox.check(f"It is {number} [run:{run}#{name}].\n", "--strict")
        has = {"epochs": "37", "threshold": "0.35"}[name]
        assert code == 1
        assert f"MISMATCH  {number}  run {run} has {name} = {has} in r.json, which does not" in out
        assert (
            f"run {run} has command-line value --{name} = {number}, which backs a number only "
            f"through a tag that names it: [run:{run}#argv:{name}]\n"
        ) in out


def test_strict_wants_a_name_for_a_setting_copied_into_the_results(sandbox: Sandbox) -> None:
    """An invented "42 GB" passed because the results file had seed 42."""
    results = '{"config": {"seed": 42, "batch_size": 32}, "metrics": {"accuracy": 0.8125}}'
    receipt = sandbox.emit(results).receipt
    tag = sandbox.tag(receipt)
    code, out = sandbox.check(f"Each run used 42 GB of memory {tag}.\n", "--strict")
    assert code == 1
    assert (
        "42 matches config.seed = 42 in results.json, which looks like a setting; a setting "
        f"backs a number only through a tag that names it: [run:{tag[5:17]}#config.seed]"
    ) in out
    named = sandbox.tag(receipt, "#config.batch_size")
    code, out = sandbox.check(f"A batch size of 32 {named}, accuracy 0.81 {tag}.\n", "--strict")
    assert code == 0, out


def test_a_later_run_that_writes_a_file_does_not_hide_its_edits_from_earlier_runs(
    sandbox: Sandbox,
) -> None:
    """--output train.py on a later run hid a stale receipt."""
    receipt = sandbox.train()
    sandbox.write("train.py", (sandbox.path / "train.py").read_text() + "# edited\n")
    sandbox.commit("edit")
    report = f"accuracy 0.8125 {sandbox.tag(receipt)}\n"
    assert "STALE" in sandbox.check(report)[1]
    touch = "import os; os.utime('train.py')"
    later = sandbox.run("--output", "train.py", "--", PY, "-c", touch).receipt
    assert later["outputs"][0]["written_by_run"] is True
    code, out = sandbox.check(report)
    assert code == 1 and "STALE  0.8125  the code changed after run" in out, out


def test_an_ignore_pattern_that_hides_an_edit_to_tracked_code_is_named(sandbox: Sandbox) -> None:
    """With train.py in .proofofrun/ignore, a patched run looked clean."""
    sandbox.write(".proofofrun/ignore", "train.py\n")
    sandbox.write("train.py", (sandbox.path / "train.py").read_text() + "# patched\n")
    recorded = sandbox.run("--metrics", "results.json", "--", PY, "train.py")
    assert (
        "tracked files that differ from HEAD are left out of the tree hash by "
        ".proofofrun/ignore: train.py (pattern train.py). The receipt does not show these edits"
    ) in recorded.err
    report = f"accuracy 0.8125 {sandbox.tag(recorded.receipt, '@HEAD')}\n"
    code, out = sandbox.check(report, "--strict")
    # The pattern hides the edit from the tree hash, so check can only say so.
    assert code == 0, out
    assert (
        "note: tracked files that differ from HEAD are hidden by ignore patterns: train.py "
        "(pattern train.py). check does not compare these files with the ones a run used"
    ) in out
    assert recorded.receipt["git"]["ignored_edits"] == ["train.py"]
    # With the patch reverted, the receipt still says what the pattern hid.
    sandbox.git("checkout", "--", "train.py")
    code, out = sandbox.check(report, "--strict")
    assert code == 0 and "differ from HEAD" not in out, out
    run = recorded.receipt["id"][:12]
    assert (
        f"note: run {run}: ignore patterns hid edits to tracked files during the run: train.py. "
        "The code tree does not show those edits"
    ) in out


def test_an_edited_report_is_not_named_as_hidden_code(sandbox: Sandbox) -> None:
    """With *.md in .proofofrun/ignore, each check of an edited write-up named the write-up."""
    sandbox.write(".proofofrun/ignore", "*.md\n")
    sandbox.write("report.md", "Accuracy\n")
    sandbox.write("prompt.md", "Be brief.\n")
    sandbox.commit("write-up")
    tag = sandbox.tag(sandbox.train())
    code, out = sandbox.check(f"Accuracy is 0.81 {tag}.\n")
    assert (code, "note:" in out) == (0, False), out
    sandbox.write("prompt.md", "Be long.\n")
    code, out = sandbox.check(f"Accuracy is 0.81 {tag}.\n")
    assert code == 0 and "hidden by ignore patterns: prompt.md (pattern *.md). check" in out, out


def test_a_number_from_a_different_run_than_the_one_cited(sandbox: Sandbox) -> None:
    first = sandbox.emit('{"accuracy": 0.71}').receipt
    second = sandbox.emit('{"accuracy": 0.84}').receipt
    code, out = sandbox.check(f"Ours: 0.84 {sandbox.tag(first)}\n")
    assert code == 1
    assert "MISMATCH  0.84" in out
    assert f"run {first['id'][:12]} recorded no value that rounds to 0.84" in out
    assert "(nearest: accuracy = 0.71 in results.json)" in out
    code, out = sandbox.check(f"Ours: 0.84 {sandbox.tag(second)}\n")
    assert code == 0, out


def test_the_hint_names_a_result_and_not_a_setting_that_is_nearer(sandbox: Sandbox) -> None:
    settings = ("--low", "0.92", "--high", "0.94")
    sandbox.run("-m", "r.json", "--", PY, "emit.py", '{"accuracy": 0.8125}', "r.json", *settings)
    code, out = sandbox.check("Ours: 0.93\n")
    assert code == 1 and "(nearest: accuracy = 0.8125 in r.json, run " in out, out


def test_a_tag_can_name_the_result(sandbox: Sandbox) -> None:
    receipt = sandbox.emit('{"train": {"accuracy": 0.99}, "test": {"accuracy": 0.81}}').receipt
    code, out = sandbox.check(f"Test accuracy 0.81 {sandbox.tag(receipt, '#test.accuracy')}\n")
    assert code == 0, out
    # The right number under the wrong name is a mismatch. The message said that the run
    # recorded no value that rounds to 0.99, and train.accuracy does.
    run = receipt["id"][:12]
    code, out = sandbox.check(f"Test accuracy 0.99 {sandbox.tag(receipt, '#test.accuracy')}\n")
    has = f"run {run} has test.accuracy = 0.81 in results.json"
    assert code == 1 and f"MISMATCH  0.99  {has}, which does not round to 0.99" in out, out
    code, out = sandbox.check(f"Test accuracy 0.81 {sandbox.tag(receipt, '#test.acc')}\n")
    assert code == 1 and "has no result or command-line value named 'test.acc'" in out


def test_several_values_with_the_name_in_a_tag(sandbox: Sandbox) -> None:
    write = (
        "import json, sys\nfor n in '12': json.dump({'lr': int(n) / 10}, open(n + '.json', 'w'))"
    )
    sandbox.write("write.py", write)
    sandbox.commit("add a script")
    files = ("--metrics", "1.json", "--metrics", "2.json")
    receipt = sandbox.run(*files, "--", PY, "write.py", "--lr", "0.3").receipt
    code, out = sandbox.check(f"The rate was 0.4 {sandbox.tag(receipt, '#lr')}\n")
    assert code == 1
    for has in ("lr = 0.1 in 1.json", "lr = 0.2 in 2.json"):
        assert has in out, out
    assert "and none of them rounds to 0.4" in out and "command-line value" not in out
    # Two tags after one number: the first one counts, and check says so of the other one.
    second = sandbox.tag(receipt, "#nothing")
    code, out = sandbox.check(f"Rates of 0.1 to 0.5 {sandbox.tag(receipt, '#lr')} {second}\n")
    assert code == 1 and "none of them rounds to 0.5" in out and "named 'nothing'" not in out
    assert f"note: report.md: line 1: check reads no number for the tag {second}. Put" in out


def test_a_derived_number_needs_its_own_run(sandbox: Sandbox) -> None:
    """A difference is not in either run's results. A script that computes it can be recorded."""
    sandbox.write(
        "compare.py",
        "import json\n"
        "a = json.load(open('before.json'))['accuracy']\n"
        "b = json.load(open('after.json'))['accuracy']\n"
        "json.dump({'gain_points': round(100 * (b - a), 2)}, open('gain.json', 'w'))\n",
    )
    sandbox.commit("add the comparison")
    before = sandbox.emit('{"accuracy": 0.8125}', file="before.json").receipt
    after = sandbox.emit('{"accuracy": 0.875}', file="after.json").receipt
    report = (
        f"Accuracy went from 81.25% {sandbox.tag(before)} to 87.5% {sandbox.tag(after)}, "
        "a gain of +6.25 points"
    )
    code, out = sandbox.check(report + ".\n")
    assert code == 1 and "NO RECEIPT  +6.25" in out

    compared = sandbox.run(
        "--input", "before.json", "--input", "after.json", "--metrics", "gain.json",
        "--", PY, "compare.py",
    )  # fmt: skip
    assert compared.receipt["metrics"][0]["values"] == {"gain_points": "6.25"}
    code, out = sandbox.check(f"{report} {sandbox.tag(compared.receipt)}.\n", "--strict")
    assert code == 0, out


def test_unknown_and_ambiguous_tags(sandbox: Sandbox) -> None:
    sandbox.train()
    code, out = sandbox.check("Accuracy 0.81 [run:000000000000]\n")
    assert code == 1
    assert "UNKNOWN RECEIPT  0.81  there is no receipt 000000000000" in out


def test_no_receipts_at_all(sandbox: Sandbox) -> None:
    code, out = sandbox.check("Accuracy is 0.93.\n")
    assert code == 1
    assert "NO RECEIPT  0.93" in out
    assert "note: no receipts found in" in out
    # A report with nothing to check passes.
    code, out = sandbox.check("We describe the method in Section 2.\n")
    assert code == 0
    assert "0 numbers checked against 0 receipts" in out and "Not checked: 1 label." in out


def test_strict_mode_requires_a_tag(sandbox: Sandbox) -> None:
    receipt = sandbox.train()
    report = f"Accuracy 0.81 {sandbox.tag(receipt)} on 160 items.\n"
    assert sandbox.check(report)[0] == 0
    code, out = sandbox.check(report, "--strict")
    assert code == 1
    assert "NO TAG  160  matches n_test = 160 in results.json but has no tag; add [run:" in out
    assert "0.81" not in out.split("NO TAG")[0]


def test_a_failed_run_does_not_back_a_number(sandbox: Sandbox) -> None:
    sandbox.write(
        "crash.py",
        'import json\nwith open("results.json", "w") as handle:\n'
        '    json.dump({"accuracy": 0.99}, handle)\nraise SystemExit(3)\n',
    )
    sandbox.commit()
    recorded = sandbox.run("--metrics", "results.json", "--", PY, "crash.py")
    assert recorded.code == 3
    code, out = sandbox.check(f"Accuracy 0.99 {sandbox.tag(recorded.receipt)}\n")
    assert code == 1
    assert "FAILED RUN  0.99" in out and "failed (exit status 3)" in out
    # Without a tag it is still that run, and still a failure.
    code, out = sandbox.check("Accuracy 0.99\n")
    assert code == 1 and "FAILED RUN  0.99" in out


def test_results_left_over_from_before_the_run_do_not_count(sandbox: Sandbox) -> None:
    sandbox.write("results.json", '{"accuracy": 0.97}')  # typed by hand, or from an unrecorded run
    recorded = sandbox.run("--metrics", "results.json", "--", PY, "-c", "print('wrote nothing')")
    entry = recorded.receipt["metrics"][0]
    assert entry["written_by_run"] is False and entry["values"] == {"accuracy": "0.97"}
    assert "warning: results file results.json was not written by this run" in recorded.err
    assert "0 results" in recorded.err

    for report in (f"Accuracy 0.97 {sandbox.tag(recorded.receipt)}\n", "Accuracy 0.97\n"):
        code, out = sandbox.check(report)
        assert code == 1
        assert "LEFTOVER RESULT  0.97" in out
        assert "did not write that file" in out


def test_code_changed_after_the_run_makes_the_receipt_stale(sandbox: Sandbox) -> None:
    receipt = sandbox.train()
    name = receipt["id"][:12]
    report = f"Accuracy 0.81 {sandbox.tag(receipt)}\n"
    assert sandbox.check(report)[0] == 0

    sandbox.write("train.py", TRAIN + "# refactor\n")
    code, out = sandbox.check(report)
    assert code == 1
    assert f"STALE  0.81  the code changed after run {name}: train.py" in out

    # Committing the change does not make the old run current.
    sandbox.commit("refactor")
    code, out = sandbox.check(report)
    assert code == 1 and "STALE  0.81" in out

    # Running again does, and the checker points at the new receipt.
    rerun = sandbox.train()
    code, out = sandbox.check(report)
    assert code == 1
    assert f"; run {rerun['id'][:12]} recorded the same value and has no problem" in out
    code, out = sandbox.check(f"Accuracy 0.81 {sandbox.tag(rerun)}\n")
    assert code == 0, out
    # An untagged number is traced to the run that is still current.
    code, out = sandbox.check("Accuracy 0.81\n", "--verbose")
    assert code == 0 and f"add [run:{rerun['id'][:12]}]" in out


def test_a_stale_number_can_be_pinned_to_the_code_it_was_measured_on(sandbox: Sandbox) -> None:
    commit = sandbox.git("rev-parse", "HEAD")
    clean = sandbox.train()
    sandbox.write("train.py", TRAIN + "# local edit, never committed\n")
    dirty = sandbox.train()
    # A script added after both runs. Neither used it, but proofofrun cannot know that.
    sandbox.write("plot.py", "print('figure')\n")

    code, out = sandbox.check(f"Accuracy 0.8125 {sandbox.tag(clean)}\n")
    assert code == 1 and "STALE" in out and "plot.py" in out
    assert "note: a STALE number was measured on code that has changed since." in out
    assert "[run:<id>@<commit>]" in out
    assert "List a file in .proofofrun/ignore only if it cannot affect a result" in out

    # Saying which commit the number is about settles it, for as long as that is true.
    code, out = sandbox.check(f"Accuracy 0.8125 {sandbox.tag(clean, '@' + commit[:12])}\n")
    assert code == 0, out
    # A run on uncommitted code can be pinned to the tree it recorded.
    tree = dirty["git"]["tree"]
    code, out = sandbox.check(f"Accuracy 0.8125 {sandbox.tag(dirty, '@' + tree[:12])}\n")
    assert code == 0, out
    # It is not the commit, and saying so is caught.
    code, out = sandbox.check(f"Accuracy 0.8125 {sandbox.tag(dirty, '@' + commit[:12])}\n")
    assert code == 1 and "WRONG CODE" in out


def test_new_and_deleted_files_make_a_receipt_stale_too(sandbox: Sandbox) -> None:
    sandbox.write("util.py", "X = 1\n")
    sandbox.commit()
    receipt = sandbox.train()
    report = f"Accuracy 0.81 {sandbox.tag(receipt)}\n"
    sandbox.write("extra.py", "Y = 2\n")
    code, out = sandbox.check(report)
    assert code == 1 and "STALE" in out and "extra.py" in out
    (sandbox.path / "extra.py").unlink()
    assert sandbox.check(report)[0] == 0
    (sandbox.path / "util.py").unlink()
    code, out = sandbox.check(report)
    assert code == 1 and "STALE" in out and "util.py" in out


def test_what_does_not_make_a_receipt_stale(sandbox: Sandbox) -> None:
    receipt = sandbox.train()
    report = f"Accuracy 0.81 {sandbox.tag(receipt)}\n"
    # The write-up itself, results the run declared, and the receipt store.
    sandbox.write("results.json", '{"accuracy": 0.5}')
    sandbox.write(".proofofrun/notes.txt", "anything")
    assert sandbox.check(report + "\nA paragraph added later.\n")[0] == 0
    # Committing the write-up and the receipts changes HEAD but not the code.
    sandbox.commit("add report and receipts")
    assert sandbox.check(report)[0] == 0

    # Any other file counts, unless a pattern says it does not.
    sandbox.write("docs/notes.md", "thoughts\n")
    code, out = sandbox.check(report)
    assert code == 1 and "docs/notes.md" in out
    assert sandbox.check(report, "--ignore", "docs")[0] == 0
    assert sandbox.check(report, "--ignore", "*.md")[0] == 0
    sandbox.write(".proofofrun/ignore", "docs/\n")
    assert sandbox.check(report)[0] == 0


def test_several_reports_at_once(sandbox: Sandbox) -> None:
    receipt = sandbox.train()
    sandbox.write("a.md", f"Accuracy 0.81 {sandbox.tag(receipt)}\n")
    sandbox.write("b.md", "Accuracy 0.99\n")
    code, out, _ = sandbox.cli("check", "a.md", "b.md")
    assert code == 1
    assert "b.md:1:10  NO RECEIPT  0.99" in out and "a.md:" not in out
    code, _, err = sandbox.cli("check", "a.md", "absent.md")
    assert code == 2 and "absent.md: no such file" in err


@pytest.mark.parametrize(
    ("text", "left_out"),
    [
        ("Use 12.5 threads.\n", True),
        (f"Use 12.5 threads.\n\n{AGENT_SNIPPET}", True),  # it has tags in code, as examples
        ("```\n0.81 [run:3fa9c1d2a0b4]\n```\nUse 12.5 threads.\n", True),
        ("Accuracy is 12.5 TAG.\n", False),
        ("Accuracy is 12.5 [run:3fa.\n", False),  # cut off
        ("<!-- proofofrun: run=ID -->\nAccuracy is 12.5.\n", False),
        ("```\ncode\n\nAccuracy is 12.5 TAG.\n", False),  # nobody closes the block
    ],
)
def test_which_reports_have_no_tag(sandbox: Sandbox, text: str, left_out: bool) -> None:
    """A commit hook gets every Markdown file of a commit, and most of them cite no run."""
    receipt = sandbox.train()
    text = text.replace("TAG", sandbox.tag(receipt)).replace("ID", receipt["id"])
    assert sandbox.check(text, "--strict")[0] == 1
    code, out = sandbox.check(text, "--strict", "--skip-untagged")
    if left_out:
        assert out == (
            "note: left out, because it has no [run:...] tag: report.md\n"
            "0 numbers checked against 0 receipts: 0 traced, 0 with a problem.\nOK\n"
        )
    else:
        assert "left out" not in out
    assert code == (0 if left_out else 1)


def test_a_report_without_a_tag_can_have_any_encoding(sandbox: Sandbox) -> None:
    tag = sandbox.tag(sandbox.train())
    report = sandbox.path / "report.md"
    for text, expected in (("caf\xe9 12.5\n", 0), (f"caf\xe9 12.5 {tag}\n", 2)):
        report.write_bytes(text.encode("latin-1"))
        code, _, err = sandbox.cli("check", "--strict", "--skip-untagged", "report.md")
        assert (code, "is not UTF-8 text" in err) == (expected, expected == 2)


def test_a_report_that_is_left_out_can_be_code(sandbox: Sandbox) -> None:
    """A prompt is a Markdown file too. If it is not checked, an edit to it has to count."""
    sandbox.write("prompt.md", "Be brief.\n")
    sandbox.commit("prompt")
    tag = sandbox.tag(sandbox.train())
    sandbox.write("prompt.md", "Be long.\n")
    sandbox.write("report.md", f"Accuracy is 0.81 {tag}.\n")
    named = ("check", "report.md", "prompt.md")
    assert sandbox.cli(*named)[0] == 0
    code, out, _ = sandbox.cli(*named, "--skip-untagged")
    assert code == 1
    assert "report.md:1:13  STALE  0.81  the code changed after run" in out
    assert "note: left out, because it has no [run:...] tag: prompt.md\n" in out
    code, out, _ = sandbox.cli(*named, "--skip-untagged", "--json")
    payload = json.loads(out)
    assert (code, payload["ok"], payload["receipts"]) == (1, False, 1)
    assert "left out, because it has no [run:...] tag: prompt.md" in payload["notes"]


def test_the_hook_for_pre_commit(sandbox: Sandbox) -> None:
    """pre-commit gives the Markdown files of a commit to the entry in this file."""
    hooks = (Path(__file__).resolve().parents[1] / ".pre-commit-hooks.yaml").read_text()
    entry = re.search(r"^  entry: proofofrun (.+)$", hooks, re.M)
    assert entry is not None and "\n  types: [markdown]\n" in hooks
    changed = "git diff --cached --name-only --diff-filter=ACMR -z -- '*.md'"
    command = f'{changed} | xargs -0 "{PY}" -m proofofrun {entry.group(1)}'
    sandbox.write(".git/hooks/pre-commit", f"#!/bin/sh\n{command}\n").chmod(0o755)
    sandbox.write(".proofofrun/ignore", "*.md\n")
    tag = sandbox.tag(sandbox.train())

    def commit(name: str, text: str) -> tuple[int, str]:
        sandbox.write(name, text)
        sandbox.git("add", "-A")
        command = ["git", "commit", "-q", "-m", name]
        done = subprocess.run(command, cwd=sandbox.path, capture_output=True, text=True)
        return done.returncode, done.stdout + done.stderr

    assert commit("README.md", "Use 12.5 threads.\n")[0] == 0
    code, out = commit("my report.md", f"Accuracy is 0.93 {tag}.\n")
    assert code == 1 and "my report.md:1:13  MISMATCH  0.93  run" in out
    code, out = commit("my report.md", f"Accuracy is 0.81 {tag} on 160 test items.\n")
    assert code == 1 and "  NO TAG  160  " in out  # as with --strict
    assert commit("my report.md", f"Accuracy is 0.81 {tag}.\n")[0] == 0


def test_a_report_in_another_encoding_with_the_same_digits(sandbox: Sandbox) -> None:
    """A dash of Windows-1252 was lost, so -0.1234 passed for a recorded 0.1234."""
    tag = sandbox.tag(sandbox.emit('{"loss": 0.1234}').receipt, "#loss")
    (sandbox.path / "report.md").write_bytes(f"One\nIt is \u20130.1234 {tag}".encode("cp1252"))
    code, out, err = sandbox.cli("check", "--strict", "report.md")
    assert (code, out) == (2, "")
    assert "report.md: this is not UTF-8 text, so its numbers cannot be checked" in err
    assert "line 2 is the first with other bytes" in err


@pytest.mark.parametrize("encoding", ["utf-16", "utf-16-le", "utf-32"])
def test_a_report_that_is_not_utf_8(sandbox: Sandbox, encoding: str) -> None:
    """No number was found in it, so check passed it."""
    (sandbox.path / "report.md").write_bytes("Accuracy 0.93, a +12% gain.\n".encode(encoding))
    code, out, err = sandbox.cli("check", "--strict", "report.md")
    assert (code, out) == (2, "")
    assert "report.md: this is not UTF-8 text, so its numbers cannot be checked" in err


def test_files_with_a_byte_order_mark(sandbox: Sandbox) -> None:
    """Some editors put one at the start. The front matter after it was taken for text."""
    receipt = sandbox.train()
    text = f"---\nversion: 0.77\n---\n\nAccuracy 0.81 {sandbox.tag(receipt)}.\n"
    (sandbox.path / "report.md").write_bytes(text.encode("utf-8-sig"))
    sandbox.write("notes.txt", "x\n")
    (sandbox.path / ".proofofrun" / "ignore").write_bytes(b"\xef\xbb\xbfnotes.txt\n")
    code, out, _ = sandbox.cli("check", "--strict", "report.md")
    assert code == 0 and "1 number checked" in out, out


def baseline_and_patch(sandbox: Sandbox) -> tuple[str, dict, str, dict]:
    """Commit A with a run, then commit B (a patch) with a run."""
    commit_a = sandbox.git("rev-parse", "HEAD")
    run_a = sandbox.train()
    sandbox.write("train.py", PATCHED)
    commit_b = sandbox.commit("patch")
    run_b = sandbox.train()
    assert run_a["metrics"][0]["values"]["accuracy"] == "0.8125"
    assert run_b["metrics"][0]["values"]["accuracy"] == "0.875"
    return commit_a, run_a, commit_b, run_b


def test_a_tag_can_say_which_commit_the_number_is_about(sandbox: Sandbox) -> None:
    commit_a, run_a, _commit_b, run_b = baseline_and_patch(sandbox)
    tag_a = sandbox.tag(run_a, "@" + commit_a[:10])
    tag_b = sandbox.tag(run_b)

    # The baseline run is older than the code, but the report says it is about commit A.
    code, out = sandbox.check(f"Baseline 0.8125 {tag_a}, patched 0.875 {tag_b}.\n")
    assert code == 0, out
    # Without that claim the same receipt is stale.
    code, out = sandbox.check(f"Baseline 0.8125 {sandbox.tag(run_a)}.\n")
    assert code == 1 and "STALE" in out

    # A "baseline" number that was really measured on the patched code.
    wrong = sandbox.tag(run_b, "@" + commit_a[:10])
    code, out = sandbox.check(f"Baseline 0.875 {wrong}.\n")
    assert code == 1
    assert "WRONG CODE  0.875" in out
    assert f"which differs from {commit_a[:10]} in train.py" in out

    # Branch names and tags work as well as commit ids.
    sandbox.git("tag", "baseline", commit_a)
    code, out = sandbox.check(f"Baseline 0.8125 {sandbox.tag(run_a, '@baseline')}.\n")
    assert code == 0, out
    code, out = sandbox.check(f"Baseline 0.8125 {sandbox.tag(run_a, '@main')}.\n")
    assert code == 1 and "WRONG CODE" in out

    code, out = sandbox.check(f"Baseline 0.8125 {sandbox.tag(run_a, '@no-such-rev')}.\n")
    assert code == 1
    assert "UNKNOWN COMMIT  0.8125  'no-such-rev' is not a commit or tree in this repository" in out


def test_a_directive_can_set_the_commit_for_a_section(sandbox: Sandbox) -> None:
    commit_a, run_a, _commit_b, run_b = baseline_and_patch(sandbox)
    report = f"""\
## Baseline
<!-- proofofrun: commit={commit_a} -->
Accuracy 0.8125 on 160 items.

## Patched
<!-- proofofrun: commit=HEAD -->
Accuracy 0.875.
"""
    code, out = sandbox.check(report, "--verbose")
    assert code == 0, out
    assert f"add [run:{run_a['id'][:12]}]" in out and f"add [run:{run_b['id'][:12]}]" in out

    # Swap the numbers and both sections are wrong.
    swapped = report.replace("0.8125", "X").replace("0.875", "0.8125").replace("X", "0.875")
    code, out = sandbox.check(swapped)
    assert code == 1
    assert out.count("WRONG CODE") == 2


def test_a_dirty_run_is_not_the_commit_it_started_from(sandbox: Sandbox) -> None:
    """The case from the incident log: a baseline job that ran with the patch still applied."""
    commit_a = sandbox.git("rev-parse", "HEAD")
    sandbox.write("train.py", PATCHED)  # the patch is in the working tree, not committed
    leftover = sandbox.train()
    assert leftover["git"]["commit"] == commit_a  # the commit alone looks right

    code, out = sandbox.check(f"Baseline 0.875 {sandbox.tag(leftover, '@' + commit_a)}.\n")
    assert code == 1
    assert "WRONG CODE  0.875" in out and "train.py" in out

    sandbox.git("checkout", "--", "train.py")
    honest = sandbox.train()
    code, out = sandbox.check(f"Baseline 0.8125 {sandbox.tag(honest, '@' + commit_a)}.\n")
    assert code == 0, out


def test_an_edited_receipt_is_reported_and_backs_nothing(sandbox: Sandbox) -> None:
    receipt = sandbox.train()
    path = sandbox.store.receipt_path(receipt["id"])
    path.write_text(path.read_text().replace('"0.8125"', '"0.9125"'))

    code, out = sandbox.check(f"Accuracy 0.91 {sandbox.tag(receipt)}\n")
    assert code == 1
    assert "BAD RECEIPT  " in out and "the file was edited after it was written" in out
    assert "UNKNOWN RECEIPT  0.91" in out
    # Even a report with no numbers fails while a receipt is broken.
    code, out = sandbox.check("Nothing to see.\n")
    assert code == 1 and "BAD RECEIPT" in out


def test_json_output(sandbox: Sandbox) -> None:
    receipt = sandbox.train()
    sandbox.write("report.md", f"Accuracy 0.81 {sandbox.tag(receipt)}, later 0.93.\n")
    code, out, _ = sandbox.cli("check", "report.md", "--json")
    assert code == 1
    payload = json.loads(out)
    assert payload["ok"] is False and payload["receipts"] == 1
    first, second = payload["findings"]
    assert first == {
        "path": "report.md",
        "line": 1,
        "col": 10,
        "text": "0.81",
        "status": "ok",
        "message": "accuracy = 0.8125 in results.json",
        "receipt": receipt["id"],
        "warning": None,
        "cited": True,
    }
    assert (second["text"], second["status"], second["receipt"]) == ("0.93", "no-receipt", None)


def test_check_writes_nothing_to_the_repository(sandbox: Sandbox) -> None:
    receipt = sandbox.train()
    sandbox.write("train.py", TRAIN + "# changed, so check has a new tree to hash\n")
    sandbox.write("report.md", f"Accuracy 0.81 {sandbox.tag(receipt)}\n")
    sandbox.git("status")
    objects = sandbox.git("count-objects", "-v")
    refs = sandbox.git("for-each-ref")
    index = (sandbox.path / ".git" / "index").read_bytes()

    assert sandbox.cli("check", "report.md")[0] == 1
    assert sandbox.cli("verify")[0] == 0

    assert sandbox.git("count-objects", "-v") == objects
    assert sandbox.git("for-each-ref") == refs
    assert (sandbox.path / ".git" / "index").read_bytes() == index


def test_a_declared_output_that_no_run_wrote_is_still_code(sandbox: Sandbox) -> None:
    receipt = sandbox.train()
    report = f"Accuracy 0.81 {sandbox.tag(receipt)}\n"
    # A later run names a source file as its output and never writes it.
    mistaken = sandbox.run("--output", "train.py", "--", PY, "-c", "pass")
    assert "warning: output train.py was not written by this run" in mistaken.err
    assert sandbox.check(report, "--strict")[0] == 0

    sandbox.write("train.py", TRAIN + "# tweak\n")
    code, out = sandbox.check(report, "--strict")
    assert code == 1
    assert "STALE  0.81" in out and "train.py" in out


def test_the_hint_names_only_a_run_whose_code_was_compared(sandbox: Sandbox) -> None:
    # A run on uncommitted code whose snapshot was not kept.
    sandbox.write("train.py", TRAIN + "# local edit\n")
    unstored = sandbox.train("--no-snapshot")
    sandbox.write("train.py", TRAIN)
    stored = sandbox.train()
    sandbox.write("train.py", TRAIN + "# another edit\n")

    code, out = sandbox.check(f"Accuracy 0.81 {sandbox.tag(stored)}\n")
    assert code == 1
    assert f"STALE  0.81  the code changed after run {stored['id'][:12]}: train.py" in out
    assert "has no problem" not in out
    # Cited on its own, the other run passes, with a note that nothing was compared.
    code, out = sandbox.check(f"Accuracy 0.81 {sandbox.tag(unstored)}\n")
    assert code == 0
    assert "which is not stored in this repository, so code changes since the run are unch" in out


def test_a_number_no_result_could_be_is_not_a_crash(sandbox: Sandbox) -> None:
    sandbox.train()
    code, out = sandbox.check("The value 3e+99999999 and accuracy 0.81.\n", "--verbose")
    assert code == 0, out
    assert "skipped  3e+99999999  out-of-range" in out
    assert "Not checked: 1 out-of-range." in out


def test_an_ignore_pattern_added_after_a_run_is_named(sandbox: Sandbox) -> None:
    """A pattern added later cleared STALE without a word."""
    receipt = sandbox.train()
    sandbox.write("train.py", TRAIN + "# edited\n")
    sandbox.commit("edit")
    report = f"Accuracy 0.8125 {sandbox.tag(receipt)}.\n"
    code, out = sandbox.check(report, "--strict")
    assert code == 1 and "STALE" in out
    sandbox.write(".proofofrun/ignore", "train.py\n")
    code, out = sandbox.check(report, "--strict")
    assert code == 0, out
    assert (
        f"note: run {receipt['id'][:12]}: changes to train.py are not counted, because an "
        "ignore pattern covers them that the run did not record"
    ) in out
    # A run made with the pattern in place recorded it, so there is nothing to name.
    later = sandbox.train()
    sandbox.write("train.py", TRAIN + "# edited again\n")
    code, out = sandbox.check(f"Accuracy 0.8125 {sandbox.tag(later)}.\n", "--strict")
    assert code == 0 and "not counted" not in out, out


def test_a_report_that_ends_inside_a_code_block_says_so(sandbox: Sandbox) -> None:
    receipt = sandbox.train()
    code, out = sandbox.check("Accuracy 0.81.\n\n```\nAccuracy 0.99.\n")
    assert code == 0, out
    assert "note: report.md: line 3: the code block that starts here is never closed" in out
    assert "1 number checked" in out and "0.99" not in out
    # Under --strict a part that was never read fails the check.
    for opened in ("```", "<pre>", "<!--"):
        report = f"Accuracy 0.81 {sandbox.tag(receipt)}.\n\n{opened}\nAccuracy 0.99.\n"
        code, out = sandbox.check(report, "--strict")
        assert code == 1, out
        assert "NOT CHECKED  report.md: line 3: the " in out and "never closed" in out
        assert out.rstrip().endswith("FAILED")


def test_a_tag_that_matches_several_receipts() -> None:
    from proofofrun.check import Checker

    receipts = [{"id": "abcdef" + digit * 58, "metrics": []} for digit in "12"]
    checker = Checker(receipts, None, lambda path: False, strict=False)
    assert checker.resolve("abcdef1")[0] is receipts[0]
    assert checker.resolve("abcdef") == (
        None,
        "receipt id abcdef matches 2 receipts; write more of it",
    )


def test_directives_in_a_report(sandbox: Sandbox) -> None:
    receipt = sandbox.train()
    name = receipt["id"][:12]
    report = f"""\
<!-- proofofrun: off -->
The method section mentions 0.5 and 64.
<!-- proofofrun: on -->
An invented 0.77. <!-- proofofrun: ignore -->
<!-- proofofrun: run={name} -->
Accuracy 0.81 on 160 items, and an invented 0.93.
<!-- proofofrun: run= -->
"""
    code, out = sandbox.check(report, "--strict", "--verbose")
    assert code == 1
    assert "ignored  0.5  a proofofrun directive says to ignore it" in out
    assert "ignored  0.77  a proofofrun directive says to ignore it" in out
    assert "report.md:6:10  ok  0.81  accuracy = 0.8125 in results.json" in out
    assert "report.md:6:18  ok  160  n_test = 160 in results.json" in out
    assert f"MISMATCH  0.93  run {name} recorded no value that rounds to 0.93" in out
    assert "3 numbers checked against 1 receipt: 2 traced, 1 with a problem." in out
    assert "Not checked: 3 ignored by directive." in out


def test_a_command_that_only_touches_a_leftover_results_file(sandbox: Sandbox) -> None:
    """A known gap: written means touched, so the old number counts."""
    sandbox.write("results.json", '{"accuracy": 0.97}')
    touched = sandbox.run(
        "--metrics", "results.json", "--", PY, "-c", "import os; os.utime('results.json')"
    ).receipt
    assert touched["metrics"][0]["written_by_run"] is True
    code, out = sandbox.check(f"Accuracy 0.97 {sandbox.tag(touched)}\n", "--strict")
    assert code == 0, out


def test_a_receipt_without_a_code_tree_in_a_repository(plain: Sandbox) -> None:
    receipt = plain.train()  # recorded before the project was a git repository
    assert receipt["git"] is None
    plain.git("init", "-q", "-b", "main")
    plain.commit("now it is one")
    name = receipt["id"][:12]

    code, out = plain.check(f"Accuracy 0.81 {plain.tag(receipt)}\n")
    assert code == 0
    assert f"note: run {name} recorded no code tree, so code changes since the run are" in out
    # Naming a commit asks for more than such a receipt can show.
    code, out = plain.check(f"Accuracy 0.81 {plain.tag(receipt, '@HEAD')}\n")
    assert code == 1
    assert (
        f"WRONG CODE  0.81  run {name} recorded no code tree, so it cannot be tied to HEAD" in out
    )
