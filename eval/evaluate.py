"""Score the number rules of `proofofrun check` against labelled numbers in real write-ups.

usage: python eval/evaluate.py DOCS_DIR [RULES_FILE]

Fetches the documents listed in corpus.tsv into DOCS_DIR, once. A document whose SHA-256
no longer matches the one it was labelled at is left out, because its line numbers may
have moved. Each remaining document goes through the installed proofofrun parser, or
through RULES_FILE, an earlier copy of proofofrun's numbers.py such as those in
eval/rules/. The numbers it would check are compared with labels.tsv.

Labels: R a result, S a setting or a fact about the setup, N not a quantity (a name, an
id, a version, a date, code), x not a result and not split further, because no version
of the rules checked it. A checked x counts as N. A result counts as missed when it is
not checked.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import sys
import urllib.request
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SETS = ("tune", "heldout", "fresh")


def fetch(url: str, path: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "proofofrun-eval"})
    with urllib.request.urlopen(request, timeout=60) as response:
        path.write_bytes(response.read())


def load_parser(rules: Path | None) -> Callable[[str], Any]:
    """``parse_report`` from the installed proofofrun, or from an earlier copy of its rules."""
    if rules is None:
        from proofofrun.numbers import parse_report

        return parse_report
    spec = importlib.util.spec_from_file_location("earlier_rules", rules)
    if spec is None or spec.loader is None:
        sys.exit(f"cannot load {rules}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up by name
    spec.loader.exec_module(module)
    return module.parse_report


def main(docs: Path, rules: Path | None = None) -> int:
    parse_report = load_parser(rules)
    docs.mkdir(parents=True, exist_ok=True)
    with open(HERE / "corpus.tsv", encoding="utf-8") as handle:
        corpus = list(csv.DictReader(handle, delimiter="\t"))
    with open(HERE / "labels.tsv", encoding="utf-8") as handle:
        labels = {
            (row["name"], int(row["line"]), int(row["col"])): row["label"]
            for row in csv.DictReader(handle, delimiter="\t")
        }

    checked = {name: Counter() for name in SETS}
    missed = Counter()
    results = Counter()
    unlabelled = Counter()
    documents = Counter()
    for entry in corpus:
        name, path = entry["name"], docs / f"{entry['name']}.md"
        if not path.exists():
            fetch(entry["url"], path)
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            print(f"left out {name}: it has changed since it was labelled")
            continue
        documents[entry["set"]] += 1
        found = {}
        for number in parse_report(data.decode("utf-8", errors="replace")).numbers:
            found[(name, number.line, number.col)] = number.skip is None and not number.ignored
        for key, is_checked in found.items():
            if not is_checked:
                continue
            label = labels.get(key)
            if label is None:
                unlabelled[entry["set"]] += 1
                continue
            checked[entry["set"]]["N" if label == "x" else label] += 1
        for key, label in labels.items():
            if key[0] == name and label == "R":
                results[entry["set"]] += 1
                if not found.get(key):
                    missed[entry["set"]] += 1

    print(f"{'set':8} {'docs':>4} {'checked':>7} {'R':>5} {'S':>5} {'N':>5} {'N share':>7}  missed")
    for name in SETS:
        counts = checked[name]
        total = sum(counts.values())
        share = 100 * counts["N"] / total if total else 0.0
        print(
            f"{name:8} {documents[name]:4} {total:7} {counts['R']:5} {counts['S']:5} "
            f"{counts['N']:5} {share:6.1f}%  {missed[name]} of {results[name]}"
        )
        if unlabelled[name]:
            print(f"         {unlabelled[name]} checked numbers have no label")
    return 0


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) == 3 else None))
