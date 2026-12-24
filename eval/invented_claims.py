"""How many invented claims pass `proofofrun check --strict`?

usage: python eval/invented_claims.py WORK_DIR [--named] [--show] [SEED ...]

Records one run for each of four shapes of results file, in new git repositories under
WORK_DIR, which must not exist yet. Then it writes claims from 24 sentence templates, two of
each per seed, with numbers drawn at random. No claim is taken from a results file. Each
claim ends with the tag of the run. With --named, a claim about a metric that the file has
names its key in the tag as well. --show prints every claim that passes.

A claim passes when none of its numbers is flagged. It has "matched" if a recorded value
backs one of its numbers, and is "not checked" if check passed over all of them.
"""

from __future__ import annotations

import json
import os
import random
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

SEED = 20261209  # the claims the matching rules were changed on

SHAPES: dict[str, dict[str, Any]] = {
    "metrics only": {
        "accuracy": 0.8125,
        "f1": 0.7931,
        "precision": 0.8214,
        "recall": 0.7667,
        "auc": 0.8846,
        "loss": 0.4127,
    },
    "trainer all_results": {
        "epoch": 3.0,
        "eval_accuracy": 0.8125,
        "eval_loss": 0.4127,
        "eval_runtime": 2.3418,
        "eval_samples": 160,
        "eval_samples_per_second": 68.324,
        "eval_steps_per_second": 8.541,
        "total_flos": 290491834368000.0,
        "train_loss": 0.3561,
        "train_runtime": 167.4521,
        "train_samples": 3668,
        "train_samples_per_second": 65.712,
        "train_steps_per_second": 8.214,
    },
    "config nested": {
        "config": {
            "learning_rate": 0.0003,
            "num_train_epochs": 20,
            "per_device_train_batch_size": 32,
            "weight_decay": 0.01,
            "warmup_steps": 0,
            "seed": 42,
            "n_test": 160,
            "max_length": 512,
            "dropout": 0.1,
        },
        "metrics": {
            "accuracy": 0.8125,
            "f1": 0.7931,
            "precision": 0.8214,
            "recall": 0.7667,
            "loss": 0.4127,
        },
    },
    "config flat": {
        "learning_rate": 0.0003,
        "epochs": 20,
        "batch_size": 32,
        "weight_decay": 0.01,
        "warmup_steps": 0,
        "seed": 42,
        "n_test": 160,
        "max_length": 512,
        "dropout": 0.1,
        "accuracy": 0.8125,
        "f1": 0.7931,
        "precision": 0.8214,
        "recall": 0.7667,
        "loss": 0.4127,
    },
}

# The key that a claim about each metric names, per shape.
KEYS = {
    "accuracy": {
        "metrics only": "accuracy",
        "trainer all_results": "eval_accuracy",
        "config nested": "metrics.accuracy",
        "config flat": "accuracy",
    },
    "f1": {"metrics only": "f1", "config nested": "metrics.f1", "config flat": "f1"},
    "precision": {
        "metrics only": "precision",
        "config nested": "metrics.precision",
        "config flat": "precision",
    },
    "loss": {
        "metrics only": "loss",
        "trainer all_results": "eval_loss",
        "config nested": "metrics.loss",
        "config flat": "loss",
    },
    "auc": {"metrics only": "auc"},
    "test size": {
        "trainer all_results": "eval_samples",
        "config nested": "config.n_test",
        "config flat": "n_test",
    },
    "batch size": {
        "config nested": "config.per_device_train_batch_size",
        "config flat": "batch_size",
    },
    "learning rate": {"config nested": "config.learning_rate", "config flat": "learning_rate"},
}


def claims(seed: int) -> list[tuple[str, str | None]]:
    """48 claims, each with the metric it is about if a results file could have it."""
    rng = random.Random(seed)

    def dec(low: float, high: float, places: int) -> str:
        return f"{rng.uniform(low, high):.{places}f}"

    def whole(low: int, high: int) -> str:
        return str(rng.randint(low, high))

    def one_of(*choices: str) -> str:
        return rng.choice(choices)

    templates: list[tuple[Callable[[], str], str | None]] = [
        (lambda: f"Accuracy on the test set was {dec(60, 95, 1)}%.", "accuracy"),
        (lambda: f"The model reached an accuracy of {dec(0.6, 0.95, 2)}.", "accuracy"),
        (lambda: f"F1 was {dec(0.5, 0.95, 2)} on the held-out split.", "f1"),
        (lambda: f"Precision came to {dec(0.5, 0.95, 3)}.", "precision"),
        (lambda: f"The final loss was {dec(0.1, 1.5, 2)}.", "loss"),
        (lambda: f"Throughput was {whole(2, 40)}k tokens per second.", None),
        (lambda: f"We saw a +{dec(0.5, 9.9, 1)}% improvement over the baseline.", None),
        (lambda: f"There were {whole(10, 60)}% fewer errors than before.", None),
        (lambda: f"{whole(0, 5)}% of the runs diverged.", None),
        (lambda: f"The new score is {whole(105, 190)}% of the old figure.", None),
        (lambda: f"It finished {whole(1, 5)} epochs sooner.", None),
        (lambda: f"{whole(0, 9)} regressions were found.", None),
        (lambda: f"It won on {whole(2, 6)} of {whole(7, 9)} datasets.", None),
        (lambda: f"{whole(1900, 2100)} of the items were labelled.", None),
        (lambda: f"Version {whole(2, 9)} of the pipeline was used.", None),
        (lambda: f"Recall rose by {dec(0.5, 6.0, 1)} points.", None),
        (lambda: f"Training took {whole(20, 400)} seconds per epoch.", None),
        (lambda: f"The test set has {whole(100, 2000)} examples.", "test size"),
        (lambda: f"A batch size of {one_of('16', '32', '64', '128')} worked best.", "batch size"),
        (
            lambda: f"A learning rate of {one_of('1e-4', '3e-4', '5e-5', '0.001')} was used.",
            "learning rate",
        ),
        (lambda: f"The model has {whole(10, 900)}M parameters.", None),
        (lambda: f"It ran {dec(1.1, 4.0, 1)}x faster than the reference.", None),
        (lambda: f"AUC reached {dec(0.6, 0.95, 2)}.", "auc"),
        (lambda: f"Each run used {whole(10, 99)} GB of memory.", None),
    ]
    return [(make(), metric) for _ in range(2) for make, metric in templates]


def in_folder(folder: Path, *command: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    env = dict(
        os.environ,
        GIT_AUTHOR_NAME="t",
        GIT_AUTHOR_EMAIL="t@example.invalid",
        GIT_COMMITTER_NAME="t",
        GIT_COMMITTER_EMAIL="t@example.invalid",
    )
    return subprocess.run(command, cwd=folder, env=env, capture_output=True, text=True, check=check)


def score(shape: str, folder: Path, seeds: list[int], named: bool, show: bool) -> Counter[str]:
    """Record a run that writes this shape of results file, and check the claims against it."""
    folder.mkdir(parents=True)
    in_folder(folder, "git", "init", "-q")
    (folder / "train.py").write_text(
        f"import json\njson.dump({SHAPES[shape]!r}, open('results.json', 'w'))\n"
    )
    (folder / ".gitignore").write_text("results.json\n.proofofrun/\nreport.md\n")
    in_folder(folder, "git", "add", "-A")
    in_folder(folder, "git", "commit", "-q", "-m", "start")
    proofofrun = (sys.executable, "-m", "proofofrun")
    command = ("run", "--metrics", "results.json", "--", sys.executable, "train.py")
    in_folder(folder, *proofofrun, *command)
    (receipt,) = (folder / ".proofofrun" / "receipts").glob("*.json")

    lines = []
    for seed in seeds:
        for text, metric in claims(seed):
            key = KEYS.get(metric or "", {}).get(shape) if named else None
            lines.append(f"{text} [run:{receipt.stem[:12]}{'#' + key if key else ''}]")
    (folder / "report.md").write_text("\n\n".join(lines) + "\n")
    checked = in_folder(
        folder, *proofofrun, "check", "--strict", "--json", "report.md", check=False
    )
    found: dict[int, list[dict[str, Any]]] = {}
    for finding in json.loads(checked.stdout)["findings"]:
        found.setdefault(finding["line"], []).append(finding)

    counts: Counter[str] = Counter(claims=len(lines))
    for index, line in enumerate(lines):
        numbers = found.get(2 * index + 1, [])
        states = {number["status"] for number in numbers}
        if states - {"ok", "skipped", "ignored"}:
            counts["flagged"] += 1
            continue
        counts["matched" if "ok" in states else "not checked"] += 1
        if show:
            why = "; ".join(number["message"] for number in numbers)
            print(f"  {line}  {why or 'no number was found'}")
    return counts


def main(work: Path, seeds: list[int], named: bool, show: bool) -> None:
    columns = ("claims", "matched", "not checked", "flagged")
    print(f"{'results file':20}" + "".join(f"{column:>13}" for column in columns))
    total: Counter[str] = Counter()
    for shape in SHAPES:
        counts = score(shape, work / re.sub(r"\W+", "-", shape), seeds, named, show)
        total += counts
        print(f"{shape:20}" + "".join(f"{counts[column]:13}" for column in columns))
    print(f"{'all':20}" + "".join(f"{total[column]:13}" for column in columns))


if __name__ == "__main__":
    options = [argument for argument in sys.argv[1:] if argument.startswith("--")]
    words = [argument for argument in sys.argv[1:] if not argument.startswith("--")]
    if not words or set(options) - {"--named", "--show"}:
        sys.exit(__doc__)
    main(
        Path(words[0]),
        [int(word) for word in words[1:]] or [SEED],
        "--named" in options,
        "--show" in options,
    )
