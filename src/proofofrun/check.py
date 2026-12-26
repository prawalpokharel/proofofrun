"""Check a write-up: every number has to trace back to a receipt.

For each number the checker asks three questions. Did a run record a value
that rounds to it? Did that run succeed and write the result itself? And was
that run made from the code the report is about, which is the code as it is
now unless the report names a commit?
"""

from __future__ import annotations

import contextlib
import re
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from decimal import Decimal, InvalidOperation
from functools import cached_property
from itertools import pairwise
from pathlib import Path
from typing import Any

from .codestate import BY_ITS_OWN_NAME, about_errors, hidden_edits, outside
from .gitstate import (
    EMPTY_TREES,
    REF_PREFIX,
    Errors,
    Excludes,
    GitError,
    Repo,
    Scratch,
    covered,
    is_ignored,
    is_source,
    recorded_excludes,
)
from .hashing import is_junk
from .numbers import Citation, Number, measurable, parse_report
from .outputs import Outputs, Writer, recorded_at, shared_results, written_paths
from .receipts import MIN_PREFIX, STORE_DIRNAME, listed, short
from .record import Project, read_ignore_file, stored_path

OK_STATES = frozenset({"ok", "skipped", "ignored"})

_ARGUMENT = re.compile(
    r"^(?:(?P<name>-{0,2}[A-Za-z_][\w.\-]*)=)?"
    r"(?P<value>[+\-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+\-]?\d+)?)$"
)
_WHOLE = re.compile(r"[+\-]?\d+")
_OPTION_DASHES = re.compile(r"^(argv:|)-+")
# A word in a key that says the value is a change or a ratio: acc_delta, speedup, f1_gain,
# times_faster. Two words may make it: speed_up.
_CHANGE_KEY = re.compile(
    r"(?:delta|diff|difference|change|gain|improve|improvement|lift|uplift|increase|decrease"
    r"|reduce|reduction|drop|rise|jump|decline|boost|speedup|slowdown|ratio|relative|vs|versus"
    r"|margin|over)"
    r"(?:s|d|ed|ped)?|faster|slower|fewer|cheaper|sav(?:ed|ings?)"
)
# These say so only beside a word for a measure: percent_lower, but not ci_lower.
_COMPARATIVES = frozenset(
    ("more", "less", "lower", "higher", "smaller", "larger", "shorter", "longer", "better", "worse")
)
_MEASURES = frozenset(("percent", "pct", "percentage", "times", "x", "points", "pts", "pp", "by"))
# A quantity that can be negative, so people may write a plus sign before a level of it.
_SIGNED_TEXT = """
corr correlation correlations corrcoef pearson pearsonr spearman spearmanr kendall kendalltau
tau rho mcc kappa coef coeff coefficient coefficients slope intercept bias skew skewness
zscore tstat effect
"""
_SIGNED_KEYS = frozenset(_SIGNED_TEXT.split())
# Sections that hold a run's settings when it copies them into its results file.
_CONFIG_TEXT = """
config configs cfg conf args arguments argv hparams hyperparams hyperparameters
hyper_parameters params parameters settings options opts flags training_args train_args
trainer_args model_args data_args setup
"""
CONFIG_SECTIONS = frozenset(_CONFIG_TEXT.split())
# Keys that name a setting even outside such a section.
_SETTING_TEXT = """
lr learning_rate base_lr batch_size bs train_batch_size eval_batch_size micro_batch_size
global_batch_size per_device_train_batch_size per_device_eval_batch_size epoch epochs
num_epochs n_epochs num_train_epochs max_epochs seed random_seed weight_decay wd warmup
warmup_steps warmup_ratio warmup_epochs dropout max_length max_seq_length max_len seq_len
sequence_length max_steps num_steps total_steps gradient_accumulation_steps grad_accum
momentum beta1 beta2 adam_beta1 adam_beta2 eps epsilon adam_epsilon temperature top_p top_k
num_beams label_smoothing hidden_size hidden_dim d_model num_layers n_layers n_layer layers
num_heads n_heads n_head heads embedding_dim patience gamma alpha lambda max_grad_norm
grad_clip num_workers image_size img_size resolution k n_estimators max_depth n_neighbors
"""
SETTING_NAMES = frozenset(_SETTING_TEXT.split())


@dataclass(frozen=True)
class Value:
    """One number a receipt can vouch for."""

    receipt: str
    kind: str  # "result", "stale-result" or "argument"
    label: str
    file: str | None
    text: str
    number: Decimal
    change: bool = False  # the key says it is a change or a ratio
    signed: bool = False  # the key names a quantity that can be negative, as a correlation can
    setting: bool = False  # the key says it is a setting the run copied into its results
    whole: bool = False  # written as a whole number, as counts and settings are
    alone: bool = True  # its name in a tag stands for no other number

    @cached_property
    def name(self) -> str:
        """What a tag calls this value. Both ``lr`` and ``--lr`` name the option ``--lr``."""
        name = in_tag(self.label)
        return name.lstrip("-") if self.kind == "argument" else name

    @cached_property
    def full_name(self) -> str:
        """The name with the results file before it, or with argv for the command line."""
        place = "argv" if self.kind == "argument" else in_tag(self.file or "")
        return f"{place}:{self.name}"

    @property
    def tag(self) -> str:
        """The tag that names this value, and no other."""
        name = self.name if self.alone else self.full_name
        return f"[run:{short(self.receipt)}#{name}]"

    def describe(self) -> str:
        if self.kind == "argument":
            return f"command-line value {self.label} = {self.text}"
        return f"{self.label} = {self.text} in {self.file}"


def in_tag(label: str) -> str:
    """The name of a value as it is written in a tag.

    A square bracket would end the tag, so a tag has round ones, and a tag is on one line.
    """
    return " ".join(label.replace("[", "(").replace("]", ")").split())


def _key_words(label: str) -> list[str]:
    """The words of a key, and each two that follow each other as one: speed, up, speedup."""
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", label)
    words = [word for word in re.split(r"[^a-z0-9]+", spaced.lower()) if word]
    return words + [first + second for first, second in pairwise(words)]


def reads_as_change(label: str) -> bool:
    """Does the key name a change or a ratio, as acc_delta, speedup or gainOverBaseline do?"""
    words = _key_words(label)
    return any(_CHANGE_KEY.fullmatch(word) for word in words) or (
        not _COMPARATIVES.isdisjoint(words) and not _MEASURES.isdisjoint(words)
    )


def can_be_negative(label: str) -> bool:
    """Does the key name a signed quantity, as a correlation or a slope is?"""
    return not _SIGNED_KEYS.isdisjoint(_key_words(label))


def looks_like_setting(label: str, arguments: frozenset[str] = frozenset()) -> bool:
    """Is the value a setting: under config or args, named like lr or seed, or a flag's name?"""
    parts = label.split(".")
    if any(part.lower() in CONFIG_SECTIONS for part in parts[:-1]):
        return True
    last = parts[-1].lower().replace("-", "_")
    return last in SETTING_NAMES or last in arguments


def receipt_values(receipt: dict[str, Any]) -> list[Value]:
    """The numbers a receipt can back: results the run declared, and its command line.

    The run time is in the receipt but is left out here. It is an arbitrary
    number, and a write-up's "0.1" should not pass because a run took 0.06 s.
    """
    identifier = receipt["id"]
    values: list[Value] = []
    arguments: list[tuple[str, str]] = []
    argv = receipt.get("argv", [])
    for index in range(1, len(argv)):
        match = _ARGUMENT.match(argv[index])
        if not match:
            continue
        name = match.group("name")
        previous = argv[index - 1]
        if name is None and index >= 2 and previous.startswith("-") and "=" not in previous:
            name = previous
        arguments.append((name or f"#{index}", match.group("value")))
    flags = frozenset(
        name.lstrip("-").lower().replace("-", "_") for name, _ in arguments if name[:1] != "#"
    )

    def keep(kind: str, label: str, file: str | None, text: str) -> None:
        with contextlib.suppress(InvalidOperation):
            number = Decimal(text)
            if not measurable(number):
                return
            result = kind != "argument"
            values.append(
                Value(
                    identifier,
                    kind,
                    label,
                    file,
                    text,
                    number,
                    change=result and reads_as_change(label),
                    signed=result and can_be_negative(label),
                    setting=result and looks_like_setting(label, flags),
                    whole=_WHOLE.fullmatch(text.strip()) is not None,
                )
            )

    for entry in receipt.get("metrics", []):
        kind = "result" if entry.get("written_by_run") else "stale-result"
        for key, text in entry.get("values", {}).items():
            keep(kind, key, entry.get("path"), str(text))
    for name, text in arguments:
        keep("argument", name, None, text)
    # A name stands for a result if there is one, and otherwise for an option.
    results: dict[str, set[Decimal]] = {}
    for value in values:
        if value.kind != "argument":
            results.setdefault(value.name, set()).add(value.number)
    return [
        replace(value, alone=value.name not in results)
        if value.kind == "argument"
        else replace(value, alone=len(results[value.name]) == 1)
        for value in values
    ]


def _slack(number: Number, capped: bool = True) -> Decimal:
    """How far a recorded value may be from the number as written.

    Rounding allows half a unit in the last written digit. A number with one
    significant digit is held to the precision of a two-digit one, within 5% of
    what is written, or "1x" would stand for anything from 0.5 to 1.5. A zero
    has to be exact.
    """
    half = number.quantum / 2
    return min(half, abs(number.value) / 20) if capped else half


def _targets(number: Number, capped: bool = True) -> list[tuple[Decimal, Decimal, str]]:
    """What the written number could mean, each with the slack it allows.

    A suffix scales the number: 12k is 12,000 and never 12. With 7.3 million the results
    file can also have the 7.3, under a key such as params_millions.
    """
    slack = _slack(number, capped)
    if number.scale != 1:
        scaled = (number.value * number.scale, slack * number.scale, "")
        if number.scale_word:
            return [scaled, (number.value, slack, f"in {number.scale_word}s")]
        return [scaled]
    targets = [(number.value, slack, "")]
    if number.percent or (number.points and abs(number.value) <= 100):
        targets.append((number.value / 100, slack / 100, "as a fraction"))
    return targets


def match(number: Number, value: Value, capped: bool = True, named: bool = False) -> str | None:
    """How ``value`` backs ``number``: a note (possibly empty), or None if it does not.

    A result backs a number when it differs from it by at most half a unit in
    the last digit that was written, and by at most 5% of the number. A
    command-line value is a setting, not a measurement, so it has to be equal,
    and it never backs a number written with a sign or as a percentage.

    Unless the tag names the value, two more rules apply. A number written as a
    change or a ratio (+3.1, 20% fewer, 2x) is backed only by a value whose key
    says it is one. A percentage is never backed by a whole number, which is a
    count or a setting: 20% is not 20 epochs.
    """
    if value.kind == "argument":
        if number.signed or number.percent:
            return None
        wanted = [target for target, _, _ in _targets(number)]
        return "" if value.number in wanted else None
    if not named and (_wrong_kind(number, value) or (number.percent and value.whole)):
        return None
    for target, tolerance, note in _targets(number, capped):
        if abs(value.number - target) <= tolerance:
            return note
        if not number.signed and value.number < 0 and abs(-value.number - target) <= tolerance:
            return "the recorded value is negative"
    return None


def _wrong_kind(number: Number, value: Value) -> bool:
    """Is the number written as a change or a ratio, while the key does not say it is one?

    A plus sign alone is also how people write a level that could have been negative,
    such as a correlation of +0.42.
    """
    return number.change and not value.change and not (number.plus_only and value.signed)


def usable(values: list[Value], key: str | None) -> list[Value]:
    """The values a tag can draw on.

    A command-line value only backs a number whose tag names it, as in
    ``[run:<id>#lr]``. Otherwise any value on the command line, a threshold
    or a seed, would vouch for a number that happens to equal it. The name can
    have the results file before it, as in ``test.json:accuracy``.

    A result comes before an option of the same name. A run that was given
    ``--epochs 200`` and stopped early can record 37 as its epochs. Then ``argv:epochs``
    names the option.
    """
    if key is None:
        return [value for value in values if value.kind != "argument"]
    name = in_tag(key)
    results = [
        value
        for value in values
        if value.kind != "argument" and name in (value.name, value.full_name)
    ]
    if any(value.kind == "result" for value in results):
        return results
    return results + options(values, name)


def options(values: list[Value], key: str) -> list[Value]:
    """The command-line values that a name in a tag can stand for: ``lr`` or ``argv:lr``."""
    name = _OPTION_DASHES.sub(r"\1", in_tag(key))
    return [
        value
        for value in values
        if value.kind == "argument" and name in (value.name, value.full_name)
    ]


def setting(number: Number, values: list[Value]) -> Value | None:
    """A named command-line value equal to ``number``, which only a tag naming it can use."""
    for value in values:
        named_argument = value.kind == "argument" and not value.label.startswith("#")
        if named_argument and match(number, value) is not None:
            return value
    return None


def _name_it(value: Value) -> str:
    return (
        f"; run {short(value.receipt)} has {value.describe()}, which backs a number only "
        f"through a tag that names it: {value.tag}"
    )


def imprecise(number: Number, values: list[Value], named: bool = False) -> Value | None:
    """A result that rounds to ``number`` but is more than 5% away from it.

    Only a number with one significant digit, or a zero, can have one.
    """
    for value in values:
        if value.kind == "result" and match(number, value, False, named) is not None:
            return value
    return None


def needs_name(number: Number, values: list[Value]) -> Value | None:
    """A result that backs ``number`` only if the tag names it, because of its kind."""
    for value in values:
        if value.kind == "result" and match(number, value, named=True) is not None:
            return value
    return None


def _wants_name(number: Number, value: Value) -> str:
    """Why ``value``, which needs_name found, does not back ``number`` as it stands."""
    seen = f"{number.text} matches {value.describe()} (run {short(value.receipt)}), but "
    if _wrong_kind(number, value):
        seen += (
            f"{number.text} reads as a change or a ratio and that name does not (delta, gain, "
            "ratio and speedup would)"
        )
    else:
        seen += "a whole number is usually a count or a setting, and not a percentage"
    return f"{seen}. If that is the value you mean, name it in the tag: {value.tag}"


def ambiguous(key: str, values: list[Value], hits: list[Value], run: str) -> str:
    """Why --strict does not take the name in a tag, or "" if it stands for one number.

    Two results files of a run can have a value of that name.
    """
    if len({value.number for value in values if value.kind == "result"}) < 2:
        return ""
    shown = listed([value.describe() for value in values], 2, " and ")
    return f"{key} is more than one value of run {run}: {shown}; say which, as in {hits[0].tag}"


def unnamed(number: Number, hits: list[Value], run: str) -> str:
    """Why --strict wants this number's tag to name its value, or "" if it does not.

    Two cases: more than one value backs the number, so a reader cannot tell which
    one the text means, or the value looks like a setting the run copied into its
    results file, which a made-up number can match by chance.
    """
    labels = sorted({value.label for value in hits})
    if len(labels) > 1:
        extra = len(labels) - 2
        shown = " and ".join(labels[:2]) + (f" and {extra} more" if extra > 0 else "")
        tag = next(value.tag for value in hits if value.label == labels[0])
        return f"{number.text} matches {shown} in run {run}; name the one you mean, as in {tag}"
    if len({value.number for value in hits}) > 1:
        shown = listed([value.describe() for value in hits], 2, " and ")
        return (
            f"{number.text} matches {shown} in run {run}; name the one you mean, as in "
            f"{hits[0].tag}"
        )
    settings = [value for value in hits if value.setting]
    if settings:
        return (
            f"{number.text} matches {settings[0].describe()}, which looks like a setting; a "
            f"setting backs a number only through a tag that names it: {settings[0].tag}"
        )
    return ""


def _too_rough(number: Number, value: Value, where: str = "") -> str:
    if number.value == 0:
        need = f"{number.text} is a zero, so only a value of exactly zero backs it"
    else:
        need = (
            f"{number.text} has one significant digit, so a value has to be within 5% of it "
            "to back it"
        )
    return f"{need}; {value.describe()}{where} is not. Write the number with more digits"


def nearest(number: Number, values: list[Value]) -> Value | None:
    """The recorded result closest to a number nothing matched, if any is close."""
    best: Value | None = None
    best_gap: Decimal | None = None
    for value in values:
        if value.kind != "result":
            continue
        for target, tolerance, _ in _targets(number):
            size = max(abs(target), tolerance * 2)
            gap = abs(value.number - target) / size if size else abs(value.number - target)
            if best_gap is None or gap < best_gap:
                best, best_gap = value, gap
    if best is None or best_gap is None or best_gap > Decimal("0.25"):
        return None
    return best


class BySize:
    """Values that can be looked up by their size.

    Most numbers in a report are far from most values. With 100 runs of 100 values each,
    comparing all of them took longer than everything else that check does.
    """

    def __init__(self, values: Iterable[Value]) -> None:
        self.values = list(values)
        sizes = [value.number for value in self.values]
        self._order = sorted(range(len(sizes)), key=sizes.__getitem__)
        self._sizes = [sizes[index] for index in self._order]

    def near(self, number: Number) -> list[Value]:
        """All that can match ``number``, and some that do not, in the order they came in."""
        found: set[int] = set()
        for target, slack, _ in _targets(number, capped=False):
            # More than the slack, because the limits are rounded to 28 digits.
            reach = 2 * slack + abs(target) / 10**20
            for middle in (target, -target):  # match takes -0.3 for a drop of 0.3
                first = bisect_left(self._sizes, middle - reach)
                found.update(self._order[first : bisect_right(self._sizes, middle + reach)])
        return [self.values[index] for index in sorted(found)]

    def beside(self, number: Number) -> list[Value]:
        """The next smaller and the next larger value. One of them is the nearest."""
        found: set[int] = set()
        for target, _, _ in _targets(number):
            place = bisect_left(self._sizes, target)
            for size in self._sizes[max(0, place - 1) : place + 1]:
                found.add(self._order[bisect_left(self._sizes, size)])  # the first of its size
        return [self.values[index] for index in sorted(found)]


# The files of a tree, each with its git blob id.
_Listing = Callable[[], dict[str, str]]


def _has(tree: _Listing, path: str) -> bool:
    """Is this file in a tree? It counts as there if git cannot list the tree."""
    try:
        return path in tree()
    except GitError:
        return True


def _overlap(writer: Writer, receipt: dict[str, Any]) -> bool:
    """Were these two runs going on at the same time?

    That of ``receipt`` began when it read its inputs, before the command started, and it ended
    when it had looked at its files again.
    """
    read = [entry["read_at"] for entry in receipt["inputs"] if "read_at" in entry]
    began = min([receipt["started_at"], *read])
    return writer.started <= recorded_at(receipt) and began <= writer.ended


def _made_meanwhile(path: str, writers: list[Writer], receipt: dict[str, Any]) -> bool:
    """Can a run that was going on at the same time have made this file?

    The first of them to start found it there if somebody else had made it before.
    """
    then = [writer for writer in writers if _overlap(writer, receipt)]
    first = min(then, key=lambda writer: writer.started, default=None)
    return first is not None and path not in first.found


class Exempt:
    """Which changed paths say nothing about a receipt's code: write-ups, outputs and junk.

    What a run declared as an input counts for it, unless it wrote that itself, or other runs
    added it to a folder later. A path that a run only declared stays code for every run, so a
    mistyped ``--output train.py`` hides nothing. For the rest it depends on the name of the
    file.

    For a file whose name says that it is code, and for a repository, the receipts say which
    version each run found and which it left. If runs made it from nothing, it is an output,
    and they may replace it. If somebody wrote it, it is code, and any change to it counts,
    whether a run made that or not. There are two exceptions:

    - The run rewrote it itself. Then it may be as that run left it.
    - It is a notebook, which changes each time that a run executes it in place. Then it may
      also be as a later run left it.

    What somebody wrote stays that if a run puts it back later, and what a run made of an edit
    comes from the edit.

    Any other file that a run declared and wrote is its output. A change to it does not
    count for that run, or for any run after it. For the runs before that one it counts,
    with three exceptions:

    - The earlier run's tree does not have the file, so it was created later.
    - The file is in a directory that the earlier run declared and wrote to itself.
    - The later run declared it as a results file and read numbers from it.

    If git tracks a file in a declared directory and it changes during the run, nobody can
    tell whether the run wrote it or somebody edited it meanwhile. The receipt says which
    version the run left. Any other version is one that somebody made, and that counts for
    every run but those that wrote the file. ``check`` prints a note about such a file where
    a change to it does not count, and about the results files above.

    Ignore patterns are applied separately, because check reports what they hide.
    """

    def __init__(self, reports: set[str], receipts: list[dict[str, Any]]) -> None:
        self.reports = reports
        self.outputs = Outputs(receipts)

    def _runs_did_it(
        self,
        path: str,
        receipt: dict[str, Any],
        own: dict[str, Any] | None,
        before: _Listing,
        after: _Listing,
        until: str | None,
    ) -> bool:
        """Is this change to the code one that recorded runs made, and that does not count?

        ``own`` says what the run of the receipt itself did to the file, if it wrote it. Runs
        that started after ``until`` cannot have made the change.
        """
        try:
            old, new = before().get(path), after().get(path)
        except GitError:
            return False
        if old is None and new is None:
            return False
        if own is not None:
            old = own["blob"]  # the tree of the run has the file as it was before that
            if new == old:
                return True
        since = receipt["started_at"]
        if self.outputs.generated(path, old, since) and self.outputs.generated(path, new, until):
            return True
        # Somebody wrote the file, so it is code, whatever runs made of it. But a notebook
        # changes each time that a run executes it.
        return path.endswith(".ipynb") and self.outputs.remade(path, old, new, since, until)

    def always(self, path: str) -> bool:
        """Is ``path`` a write-up, junk or in the store? Those count for no receipt."""
        return path in self.reports or is_junk(path) or path.split("/")[0] == STORE_DIRNAME

    def counted(
        self,
        paths: Iterable[str],
        receipt: dict[str, Any],
        before: _Listing,
        after: _Listing,
        during: bool = False,
    ) -> tuple[list[str], set[str]]:
        """The paths whose change counts for ``receipt``, and those to name in a note.

        ``before`` lists the receipt's tree, and ``after`` the tree it is compared with. If
        that is the one at the end of the same run, ``during`` is true. It is an error if git
        cannot list one of them, unless there is a change that counts in any case.
        """
        failure: GitError | None = None
        wrote = {path for path, _ in written_paths(receipt)}
        inputs = {entry["path"] for entry in receipt["inputs"]}
        own = {entry["path"]: entry for entry in receipt["git"].get("generated", [])}
        # A run that started after this one cannot have made a change during it.
        until = recorded_at(receipt) if during else None
        count: list[str] = []
        rewritten: set[str] = set()
        for path in paths:
            if self.always(path):
                continue
            read = path not in wrote and covered(path, inputs)
            if is_source(path) or self.outputs.has_code(path):
                there = read and _has(before, path)
                mine = own.get(path)
                if there or not self._runs_did_it(path, receipt, mine, before, after, until):
                    count.append(path)
                continue
            writers = self.outputs.writers_of(path)
            if path in wrote or any(writer.receipt == receipt["id"] for writer in writers):
                continue
            if until is not None:
                writers = [each for each in writers if each.started <= until]
            if not writers:
                count.append(path)
                continue
            if read:
                # Other runs can have added it to a folder that this one read. It was not there
                # when this one started, so it is no part of the input, as verify says too.
                if _has(before, path) or (during and not _made_meanwhile(path, writers, receipt)):
                    count.append(path)
                continue
            early = any(writer.started <= receipt["started_at"] for writer in writers)
            in_doubt = all(path in writer.versions for writer in writers)
            if early and not in_doubt:
                continue
            edited = False
            try:
                if path not in before():
                    continue  # it was created later
                edited = in_doubt and not self.outputs.left(path, after().get(path))
            except GitError as error:
                failure = error
                continue
            if edited and during:
                # A run that was going on at the same time can have been writing it.
                edited = not any(_overlap(writer, receipt) for writer in writers)
            if edited:
                count.append(path)
            elif early or covered(path, wrote):
                if in_doubt:
                    rewritten.add(path)
            elif any(writer.numbers for writer in writers):
                rewritten.add(path)
            else:
                count.append(path)
        if failure is not None and not count:
            raise failure
        return count, rewritten


@dataclass
class Aside:
    """Changes that do not count against a receipt, but that check names in a note."""

    hidden: set[str] = field(default_factory=set)  # covered by a pattern the run did not record
    rewritten: set[str] = field(default_factory=set)  # outputs that the run may have read
    absent: set[str] = field(default_factory=set)  # secrets that git does not track

    def add(self, other: Aside) -> None:
        self.hidden |= other.hidden
        self.rewritten |= other.rewritten
        self.absent |= other.absent


@dataclass
class Verdict:
    state: str  # "same", "differs", "unknown" or "bad-rev"
    paths: list[str] = field(default_factory=list)
    aside: Aside = field(default_factory=Aside)


class TreeJudge:
    """Compares the tree a receipt was made from with the tree a report is about."""

    def __init__(
        self,
        repo: Repo,
        scratch: Scratch,
        exempt: Exempt,
        patterns: list[str] | None = None,
        recorded: set[str] | None = None,
    ) -> None:
        self.repo = repo
        self.scratch = scratch
        self.exempt = exempt
        self.patterns = list(patterns or [])
        self.recorded = recorded or set()  # the trees of runs
        # Once current() was called: what git could not hash, and what to say about it.
        self.left_out: list[str] = []
        self.errors: list[str] = []
        self.notes: list[str] = []  # what does not keep check from comparing the code
        self._current: str | None = None
        self._failure: GitError | None = None

    def current(self) -> str:
        """The tree of the project as it is now."""
        if self._failure is not None:
            raise self._failure  # it can take minutes to find out that the disk is full
        if self._current is None:
            excludes = Excludes(paths=(STORE_DIRNAME,))
            try:
                snapshot = self.scratch.snapshot(excludes)
                if snapshot.errors:
                    changes = self.repo.changes(excludes)
                    errors = self.scratch.errors(snapshot, changes, self.patterns)
                    self.left_out = errors.names
                    self.notes = about_errors(Errors(rules=errors.rules), "", "")
                    errors.rules = []
                    effect = "check does not see an edit to one"
                    self.errors = about_errors(errors, effect, "check can compare it wrongly")
            except GitError as error:
                self._failure = error
                raise
            self._current = snapshot.tree
        return self._current

    def _available(self, git: dict[str, Any], excludes: Excludes) -> bool:
        """Is the receipt's tree in this repository, or can it be rebuilt from its commit?"""
        if self.scratch.has_tree(git["tree"]):
            return True
        commit = git.get("commit")
        if commit and self.repo.resolve_commit(commit):
            return self.scratch.tree_without(commit, excludes) == git["tree"]
        return False

    def _sort(
        self,
        changed: list[str],
        receipt: dict[str, Any],
        before: _Listing,
        after: _Listing,
        during: bool = False,
    ) -> Verdict:
        """Sort out which of the paths that changed between two trees count for a receipt."""
        paths, rewritten = self.exempt.counted(changed, receipt, before, after, during)
        hidden = {path for path in paths if is_ignored(path, self.patterns)}
        paths = [path for path in paths if path not in hidden]
        rewritten = {path for path in rewritten if not is_ignored(path, self.patterns)}
        return Verdict("differs" if paths else "same", paths, Aside(hidden, rewritten))

    def during(self, receipt: dict[str, Any]) -> Verdict:
        """What changed while the run was in progress, its outputs left out."""
        git = receipt["git"]
        paths = list(git.get("changed_during_run", []))
        omitted = git.get("changed_during_run_omitted") or 0
        tree, tree_after = git["tree"], git.get("tree_after")
        if not tree_after:
            return Verdict("differs" if paths else "unknown", paths)
        if not paths:
            return Verdict("same")
        try:
            before, after = self.scratch.blobs(tree), self.scratch.blobs(tree_after)
            if omitted:  # the receipt names only the first of them
                paths, omitted = self.scratch.diff(tree, tree_after), 0
        except GitError:
            # A clone does not have these trees. The receipt has the versions of more files
            # than it names.
            versions = git.get("changed_during_run_versions", [])
            if len(versions) < len(paths):
                return Verdict("differs", paths)
            omitted -= len(versions) - len(paths)
            paths = [entry["path"] for entry in versions]
            before = {entry["path"]: entry["was"] for entry in versions if entry["was"]}
            after = {entry["path"]: entry["blob"] for entry in versions if entry["blob"]}
        verdict = self._sort(paths, receipt, lambda: before, lambda: after, during=True)
        if omitted:
            verdict.state = "differs"
            verdict.paths.append(f"{omitted} more paths the receipt does not list")
        return verdict

    def replaced(self, git: dict[str, Any], base: str) -> set[str]:
        """Tracked files that count as output of a run, but that somebody may have edited.

        They changed during the run, in a directory that it declared, and in ``base`` they
        are not as they were when it started.
        """
        was = {
            entry["path"]: entry["was"]
            for entry in git.get("changed_outputs", [])
            if entry.get("was")
            and not self.exempt.always(entry["path"])
            and not is_ignored(entry["path"], self.patterns)
        }
        if not was:
            return set()
        excludes = recorded_excludes(git)
        excludes = replace(excludes, kept=excludes.kept.union(was))
        tree = self.scratch.tree_without(base, excludes, recorded=base in self.recorded)
        there = self.scratch.blobs(tree) if tree else {}
        return {path for path, blob in was.items() if there.get(path) != blob}

    def compare(self, receipt: dict[str, Any], claim: str | None) -> Verdict:
        base = self.current() if claim is None else self.repo.resolve_tree(claim)
        if base is None:
            return Verdict("bad-rev")
        verdict = self._compare(receipt, base)
        try:
            verdict.aside.rewritten |= self.replaced(receipt["git"], base)
        except GitError:
            if verdict.state != "differs":
                raise
        return verdict

    def _compare(self, receipt: dict[str, Any], base: str) -> Verdict:
        """Compare the tree of a receipt with ``base``.

        The verdict is "unknown" only if this repository does not have the receipt's tree.
        """
        git = receipt["git"]
        excludes = recorded_excludes(git)
        target = self.scratch.tree_without(base, excludes, recorded=base in self.recorded)
        if target is None:
            raise GitError(f"git cannot read tree {base[:10]}")
        if target == git["tree"]:
            return Verdict("same")
        if not self._available(git, excludes):
            return Verdict("unknown")
        verdict = self._sort(
            self.scratch.diff(git["tree"], target),
            receipt,
            lambda: self.scratch.blobs(git["tree"]),
            lambda: self.scratch.blobs(target),
        )
        secret = [path for path in verdict.paths if excludes.hashes_only(path)]
        if secret:
            # A .env that git never had is missing from every commit and every clone. That
            # says nothing about the code. One with another content does.
            there = self.scratch.blobs(target)
            absent = {
                path
                for path in secret
                if path not in there and not self.repo.in_commit(git.get("commit"), path)
            }
            verdict.aside.absent |= absent
            verdict.paths = [path for path in verdict.paths if path not in absent]
            verdict.state = "differs" if verdict.paths else "same"
        return verdict


@dataclass
class Finding:
    """What the checker concluded about one number."""

    path: str
    line: int
    col: int
    text: str
    status: str
    message: str = ""
    receipt: str | None = None
    warning: str | None = None
    cited: bool = False

    @property
    def problem(self) -> bool:
        return self.status not in OK_STATES

    def as_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "line": self.line,
            "col": self.col,
            "text": self.text,
            "status": self.status,
            "message": self.message,
            "receipt": self.receipt,
            "warning": self.warning,
            "cited": self.cited,
        }


@dataclass
class CheckResult:
    findings: list[Finding] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    receipts: int = 0
    # What check could not do, which fails it with --strict: read a part of a report, such
    # as everything after an unclosed code block, find the number of a tag that names a
    # value, or compare the code of a run with the code as it is now.
    unchecked: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return (
            not self.problems
            and not self.unchecked
            and not any(finding.problem for finding in self.findings)
        )


def _where_to_get(git: dict[str, Any]) -> str:
    """The command that can bring the code of a run here, for the end of a sentence."""
    if git.get("commit") and not git["dirty"]:
        return f"; git fetch origin {git['commit']} gets it if the remote has that commit"
    if git["tree_stored"]:
        name = f"{REF_PREFIX}{git['tree']}"
        return f"; git fetch origin {name}:{name} gets it if the snapshot was pushed"
    return ""


class Checker:
    def __init__(
        self,
        receipts: list[dict[str, Any]],
        judge: TreeJudge | None,
        exempt: Exempt,
        strict: bool,
        no_repo: str = "this is not a git repository",
        patterns: list[str] | None = None,
    ) -> None:
        self.receipts = receipts
        self.judge = judge
        self.no_repo = no_repo
        self.exempt = exempt
        self.patterns = list(patterns or [])
        self.strict = strict
        # Per receipt: the changes that did not count, which check names in a note.
        self.aside: dict[str, Aside] = {}
        self.values = {receipt["id"]: receipt_values(receipt) for receipt in receipts}
        self.shared = shared_results(receipts)
        self.order = {receipt["id"]: index for index, receipt in enumerate(receipts)}
        self._by_size: dict[str | None, tuple[BySize, BySize]] = {}
        self._health: dict[tuple[str, str | None], tuple[str | None, str, str | None]] = {}

    def resolve(self, prefix: str) -> tuple[dict[str, Any] | None, str]:
        if len(prefix) < MIN_PREFIX:  # a directive can have one, and a tag cannot
            return None, f"receipt id {prefix} is too short (use {MIN_PREFIX}+ digits)"
        found = [receipt for receipt in self.receipts if receipt["id"].startswith(prefix)]
        if len(found) == 1:
            return found[0], ""
        if not found:
            return None, f"there is no receipt {prefix}"
        return None, f"receipt id {prefix} matches {len(found)} receipts; write more of it"

    def by_size(self, run: str | None = None) -> tuple[BySize, BySize]:
        """The values of a run, or of all runs with the newest first, and only the results."""
        if run not in self._by_size:
            runs = [receipt["id"] for receipt in reversed(self.receipts)] if run is None else [run]
            values = [value for name in runs for value in self.values[name]]
            results = [value for value in values if value.kind == "result"]
            self._by_size[run] = BySize(values), BySize(results)
        return self._by_size[run]

    def health(
        self, receipt: dict[str, Any], claim: str | None
    ) -> tuple[str | None, str, str | None]:
        """(problem kind, message, warning) for a receipt against the code the report means.

        There is a warning if the code could not be compared. With --strict it fails the check.
        """
        key = (receipt["id"], claim)
        if key not in self._health:
            self._health[key] = self._judge_receipt(receipt, claim)
        return self._health[key]

    def standing(
        self, receipt: dict[str, Any], value: Value, claim: str | None
    ) -> tuple[str | None, str, str | None]:
        """The health of a receipt, and whether the value is sure to be from its run."""
        other = self.shared.get((receipt["id"], value.file or ""))
        problem, message, warning = self.health(receipt, claim)
        if problem is None and other is not None:
            message = (
                f"runs {short(receipt['id'])} and {short(other)} were going on at the same time, "
                f"and both left the same {value.file}, so one of them can have the numbers of the "
                "other; give each run a results file of its own and run them again"
            )
            return "two-writers", message, None
        return problem, message, warning

    def _judge_receipt(
        self, receipt: dict[str, Any], claim: str | None
    ) -> tuple[str | None, str, str | None]:
        name = short(receipt["id"])
        if receipt.get("exit_code") != 0:
            return "failed-run", f"run {name} failed (exit status {receipt.get('exit_code')})", None
        git = receipt.get("git")
        if self.judge is None:
            if claim:
                message = f"{self.no_repo}, so run {name} cannot be tied to {claim}"
                return "wrong-tree", message, None
            return None, "", f"{self.no_repo}, so code changes since the run are unchecked"
        if not git:
            if claim:
                message = f"run {name} recorded no code tree, so it cannot be tied to {claim}"
                return "wrong-tree", message, None
            message = (
                f"run {name} recorded no code tree, so code changes since the run are unchecked"
            )
            return None, "", message
        aside = self.aside.setdefault(receipt["id"], Aside())
        during = self.judge.during(receipt)
        aside.add(during.aside)
        if during.paths:
            moved = listed(during.paths)
            message = (
                f"the working tree changed while run {name} was in progress ({moved}), "
                "so the receipt cannot say which version produced the numbers; if these are "
                "outputs, rerun with --output or list them in .proofofrun/ignore"
            )
            if any(path in git.get("kept", []) for path in during.paths):
                message += BY_ITS_OWN_NAME
            return "changed-during-run", message, None
        tree = git["tree"][:10]
        try:
            verdict = self.judge.compare(receipt, claim)
        except GitError as error:
            failure = f"the code tree of run {name} could not be compared ({error})"
            if claim:
                return "wrong-tree", f"{failure}, so it cannot be tied to {claim}", None
            return None, "", failure
        aside.add(verdict.aside)
        if verdict.state == "bad-rev":
            return "unknown-rev", f"{claim!r} is not a commit or tree in this repository", None
        if verdict.state == "differs":
            if claim:
                message = (
                    f"run {name} was made from tree {tree}, which differs from {claim} "
                    f"in {listed(verdict.paths)}"
                )
                return "wrong-tree", message, None
            return "stale", f"the code changed after run {name}: {listed(verdict.paths)}", None
        if verdict.state == "unknown":
            if claim:
                message = (
                    f"run {name} was made from tree {tree}, which is not {claim}; that tree is "
                    "not stored here, so the differing files cannot be listed"
                )
                return "wrong-tree", message, None
            if self.judge.repo.cut_off(git):
                warning = (
                    f"run {name} was made on commit {git['commit'][:10]}, which this shallow "
                    "clone does not have, so code changes since the run are unchecked; "
                    "git fetch --unshallow gets it"
                )
                return None, "", warning
            warning = (
                f"run {name} was made from tree {tree}, which is not stored in this "
                f"repository, so code changes since the run are unchecked{_where_to_get(git)}"
            )
            return None, "", warning
        if git["tree"] in EMPTY_TREES:
            warning = (
                f"the code tree of run {name} is empty, so code changes since the run are unchecked"
            )
            return None, "", warning
        return None, "", None

    def _named_by(
        self, receipt: dict[str, Any], citation: Citation | None
    ) -> tuple[str | None, str | None]:
        """The name and the commit in a tag.

        Names can have an @ in them, as recall@10 does. So a value with exactly the name in
        the tag comes first, and only then is the part after the last @ taken for a commit.
        """
        if citation is None:
            return None, None
        whole = citation.name
        if whole is None:
            return None, citation.rev
        values = self.values[receipt["id"]]
        if citation.rev and not usable(values, whole) and usable(values, citation.key):
            return citation.key, citation.rev
        return whole, None

    def judge_number(self, number: Number, path: str) -> Finding:
        finding = Finding(path, number.line, number.col, number.text, "ok")
        if number.ignored:
            finding.status, finding.message = "ignored", "a proofofrun directive says to ignore it"
            return finding
        if number.skip:
            finding.status, finding.message = "skipped", number.skip
            return finding
        citation = number.citation
        cited = citation.receipt if citation else number.default_run
        if cited:
            finding.cited = True
            receipt, error = self.resolve(cited)
            if receipt is None:
                finding.status, finding.message = "unknown-receipt", error
                return finding
            key, rev = self._named_by(receipt, citation)
            return self._judge_cited(number, finding, receipt, key, rev or number.claim)
        return self._judge_uncited(number, finding, number.claim)

    def _judge_cited(
        self,
        number: Number,
        finding: Finding,
        receipt: dict[str, Any],
        key: str | None,
        claim: str | None,
    ) -> Finding:
        name = short(receipt["id"])
        finding.receipt = receipt["id"]
        recorded, results = self.by_size(receipt["id"])
        values = usable(recorded.near(number) if key is None else recorded.values, key)
        if key is not None and not values:
            finding.status = "mismatch"
            finding.message = f"run {name} has no result or command-line value named {key!r}"
            if "[" in key:
                finding.message += (
                    "; write the square brackets in a name as round ones, and an item of a list "
                    "as in losses.0"
                )
            return finding
        by_name = key is not None
        fresh = [value for value in values if value.kind != "stale-result"]
        hits = [
            (value, note)
            for value in fresh
            if (note := match(number, value, named=by_name)) is not None
        ]
        if not hits:
            leftover = [
                value
                for value in values
                if value.kind == "stale-result" and match(number, value, named=by_name) is not None
            ]
            if leftover:
                finding.status = "stale-output"
                finding.message = (
                    f"{number.text} matches {leftover[0].describe()}, but run {name} did not "
                    "write that file; it was left over from before the run"
                )
                return finding
            finding.status = "mismatch"
            other_kind = needs_name(number, fresh) if key is None else None
            if other_kind is not None:
                finding.message = _wants_name(number, other_kind)
                return finding
            rough = imprecise(number, fresh, by_name)
            if rough is not None:
                finding.status = "imprecise"
                finding.message = _too_rough(number, rough)
                return finding
            if key is not None and fresh:
                has = listed([value.describe() for value in fresh])
                which = "which does not round" if len(fresh) == 1 else "and none of them rounds"
                finding.message = f"run {name} has {has}, {which} to {number.text}"
                option = setting(number, options(recorded.values, key))
                if option is not None and option not in fresh:
                    finding.message += _name_it(option)
                return finding
            finding.message = f"run {name} recorded no value that rounds to {number.text}"
            named_setting = setting(number, recorded.near(number)) if key is None else None
            near = nearest(number, results.beside(number)) if key is None else None
            if named_setting is not None:
                finding.message += _name_it(named_setting)
            elif near is not None:
                finding.message += f" (nearest: {near.describe()})"
            return finding
        value, note = min(
            hits,
            key=lambda hit: (hit[0].kind != "result", (receipt["id"], hit[0].file) in self.shared),
        )
        problem, message, warning = self.standing(receipt, value, claim)
        if problem:
            finding.status, finding.message = problem, message
            other = self._healthy_alternative(number, claim, receipt["id"], key)
            if other is not None:
                finding.message += (
                    f"; run {short(other)} recorded the same value and has no problem"
                )
            return finding
        if self.strict:
            backing = [hit for hit, _ in hits]
            reason = (
                unnamed(number, backing, name)
                if key is None
                else ambiguous(key, fresh, backing, name)
            )
            if reason:
                finding.status, finding.message = "unnamed", reason
                return finding
        finding.message = value.describe() + (f" ({note})" if note else "")
        finding.warning = warning
        return finding

    def _healthy_alternative(
        self, number: Number, claim: str | None, skip: str, key: str | None
    ) -> str | None:
        """Another receipt that backs the number and passes every check, newest first."""
        for receipt in reversed(self.receipts):
            if receipt["id"] == skip:
                continue
            recorded, _ = self.by_size(receipt["id"])
            for value in usable(recorded.near(number) if key is None else recorded.values, key):
                if value.kind == "stale-result":
                    continue
                if match(number, value, named=key is not None) is None:
                    continue
                problem, _, warning = self.standing(receipt, value, claim)
                if problem is None and warning is None:  # or the code was not compared
                    return receipt["id"]
        return None

    def _judge_uncited(self, number: Number, finding: Finding, claim: str | None) -> Finding:
        candidates = []
        leftover: Value | None = None
        fresh: list[Value] = []
        recorded, results = self.by_size()
        near = recorded.near(number)  # those of the newest run first, so that a hint names it
        for value in usable(near, None):
            note = match(number, value)
            if value.kind == "stale-result":
                if note is not None and leftover is None:
                    leftover = value
                continue
            fresh.append(value)
            if note is None:
                continue
            place = self.order[value.receipt]
            receipt = self.receipts[place]
            problem, message, warning = self.standing(receipt, value, claim)
            rank = (2 if problem else 1 if warning else 0, -place)
            candidates.append((rank, receipt, value, note, problem, message, warning))
        if not candidates:
            if leftover is not None:
                finding.status = "stale-output"
                finding.receipt = leftover.receipt
                finding.message = (
                    f"{number.text} matches {leftover.describe()}, but run "
                    f"{short(leftover.receipt)} did not write that file; it was left over "
                    "from before the run"
                )
                return finding
            finding.status = "no-receipt"
            other_kind = needs_name(number, fresh)
            if other_kind is not None:
                finding.receipt = other_kind.receipt
                finding.message = _wants_name(number, other_kind)
                return finding
            rough = imprecise(number, fresh)
            if rough is not None:
                finding.status = "imprecise"
                finding.receipt = rough.receipt
                finding.message = _too_rough(number, rough, f" (run {short(rough.receipt)})")
                return finding
            finding.message = f"no run recorded a value that rounds to {number.text}"
            named_setting = setting(number, near)
            closest = nearest(number, results.beside(number))
            if named_setting is not None:
                finding.message += _name_it(named_setting)
            elif closest is not None:
                finding.message += f" (nearest: {closest.describe()}, run {short(closest.receipt)})"
            return finding
        _, receipt, value, note, problem, message, warning = min(candidates, key=lambda c: c[0])
        name = short(receipt["id"])
        finding.receipt = receipt["id"]
        described = value.describe() + (f" ({note})" if note else "")
        if problem:
            finding.status = problem
            finding.message = f"{message}; {number.text} matches {described} there"
        elif self.strict:
            finding.status = "uncited"
            finding.message = f"matches {described} but has no tag; add [run:{name}]"
        else:
            finding.message = f"{described}, no tag (add [run:{name}])"
            finding.warning = warning
        return finding


def _edits_now(
    repo: Repo,
    patterns: list[str],
    receipts: list[dict[str, Any]],
    exempt: Exempt,
    left_out: list[str],
) -> list[str]:
    """Notes about edits in the working tree that no verdict can show.

    They are edits to tracked files that an ignore pattern hides, and edits inside a
    submodule or a clone, of which a tree has only the commit. The patterns are the
    project's own and those that any receipt recorded. The write-ups that are being checked
    are not code, with or without a pattern, so an edit to one is not named. ``left_out`` is
    what git could not hash, which check names apart from these.
    """
    every = list(patterns)
    for receipt in receipts:
        for pattern in (receipt.get("git") or {}).get("ignored", []):
            if pattern not in every:
                every.append(pattern)
    excludes = Excludes(paths=(STORE_DIRNAME,), ignore=tuple(every))
    try:
        seen, hidden = repo.split_changes(excludes)
        hidden = [change for change in hidden if change.path not in exempt.reports]
        nested = outside(repo.nested_edits(seen, excludes), left_out)
        written = exempt.outputs.writers_of
        nested = [path for path in nested if is_source(path) or not written(path)]
    except GitError as error:
        return [f"edits that an ignore pattern hides could not be listed ({error})"]
    notes = []
    if hidden:
        notes.append(
            "tracked files that differ from HEAD are hidden by ignore patterns: "
            f"{hidden_edits(hidden, every)}. check does not compare these files with the ones a "
            "run used"
        )
    if nested:
        notes.append(
            "a git repository inside this one has uncommitted changes, and check compares only "
            f"its commit with the one a run used: {listed(nested)}"
        )
    return notes


def _notes_on(receipts: list[dict[str, Any]], asides: dict[str, Aside]) -> list[str]:
    """What a reader has to know about receipts that back a number, though nothing failed.

    Runs with the same note share it, so that a report about twenty runs does not get
    twenty lines.
    """
    shared: dict[str, list[str]] = {}
    later: set[str] = set()
    earlier: list[str] = []

    def add(receipt: dict[str, Any], text: str) -> None:
        shared.setdefault(text, []).append(short(receipt["id"]))

    for receipt in receipts:
        git = receipt.get("git") or {}
        aside = asides.get(receipt["id"], Aside())
        if git.get("ignored_edits"):
            add(
                receipt,
                "ignore patterns hid edits to tracked files during the run: "
                f"{listed(git['ignored_edits'])}. The code tree does not show those edits",
            )
        if git.get("nested_edits"):
            add(
                receipt,
                "a git repository inside this one had uncommitted changes during the run: "
                f"{listed(git['nested_edits'])}. The code tree has only the commit of that "
                "repository",
            )
        if git and not git.get("tree_after"):
            add(
                receipt,
                "the working tree could not be hashed after the run, so an edit made while it "
                "was in progress would not show",
            )
        if git.get("left_out"):
            add(
                receipt,
                f"git could not hash some files before the run: {listed(git['left_out'])}. The "
                "code tree has each as git saw it last, or not at all",
            )
        if aside.hidden:
            add(
                receipt,
                f"changes to {listed(sorted(aside.hidden))} are not counted, because an ignore "
                "pattern covers them that the run did not record",
            )
        if aside.absent:
            add(
                receipt,
                f"{listed(sorted(aside.absent))} is missing from the code it is compared with. "
                "That is not counted, because git did not track it at the time, and a snapshot "
                "never has the content of a file with such a name",
            )
        if aside.rewritten:
            later |= aside.rewritten
            earlier.append(short(receipt["id"]))
    notes = [f"run {listed(runs)}: {text}" for text, runs in shared.items()]
    if later:
        notes.append(
            f"run {listed(earlier)}: changes to {listed(sorted(later))} are not counted, "
            "because each counts as output of a recorded run. If one of these runs read such a "
            "file, declare it with --input and run it again"
        )
    return notes


class ReportError(Exception):
    """A report that cannot be checked."""


def _read_report(path: Path, shown: str) -> str:
    """The text of a report, which has to be UTF-8.

    In UTF-16, which PowerShell can write, no number would be found, and check would pass the
    report. In Windows-1252 the digits are the same, but a minus sign or a dash would be lost.
    """
    problem = f"{shown}: this is not UTF-8 text, so its numbers cannot be checked"
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as error:
        line = error.object.count(b"\n", 0, error.start) + 1
        raise ReportError(f"{problem} (line {line} is the first with other bytes)") from None
    if "\0" in text:
        raise ReportError(problem)
    return text


def cites_a_run(path: Path, shown: str) -> bool:
    """Is there a ``[run:...]`` tag in this report, or a comment that names a run?

    One in code is an example and does not count. A tag that is cut off counts, and so does
    one in a part that cannot be read, because check has something to say about both.
    """
    raw = path.read_bytes()
    if b"[run:" not in raw and b"proofofrun:" not in raw:
        return False  # whatever its encoding is
    text = _read_report(path, shown)
    report = parse_report(text)
    return report.cites or bool(report.unclosed and "[run:" in text)


def _about_idle_tags(idle: list[tuple[int, Citation]]) -> tuple[list[str], list[str]]:
    """What to say about the tags that name a value but have no number, and about the others.

    A tag without a name can cite the run for a whole sentence, so it needs no number.
    """
    named = [
        f"line {line}: check reads no number for the tag {citation.text}. Put a tag directly "
        "after its number, on the same line, and one for each number. A number in code is not read"
        for line, citation in idle
        if citation.name
    ]
    lines = [str(line) for line, citation in idle if not citation.name]
    if not lines:
        return named, []
    if len(lines) == 1:
        about = f"line {lines[0]}: 1 tag has no name, and no number before it that check reads"
    else:
        about = (
            f"line {listed(list(dict.fromkeys(lines)))}: {len(lines)} tags have no name, and no "
            "number before them that check reads"
        )
    return named, [about]


def check_reports(
    reports: list[Path],
    project: Project,
    cwd: Path,
    strict: bool = False,
    ignore: list[str] | None = None,
) -> CheckResult:
    """Check each report against the project's receipts.

    Report paths are taken relative to ``cwd`` and shown as they were given.
    """
    result = CheckResult()
    receipts, rejected = project.store.load_all()
    result.receipts = len(receipts)
    result.problems.extend(rejected)
    if not receipts and not rejected:
        result.notes.append(f"no receipts found in {project.store.receipts_dir}")

    inside = {stored_path(str(report), cwd, project)[0] for report in reports}
    patterns = read_ignore_file(project) + project.spelled(ignore or [])
    exempt = Exempt(inside, receipts)

    with contextlib.ExitStack() as stack:
        judge: TreeJudge | None = None
        if project.repo is not None:
            scratch = stack.enter_context(project.repo.scratch(store=False))
            recorded = {receipt["git"]["tree"] for receipt in receipts if receipt.get("git")}
            judge = TreeJudge(project.repo, scratch, exempt, patterns, recorded)
        checker = Checker(receipts, judge, exempt, strict, project.why_no_repo(), patterns)
        for report in reports:
            shown = str(report)
            parsed = parse_report(_read_report(cwd / report, shown))
            result.notes.extend(f"{shown}: {note}" for note in parsed.notes)
            named, others = _about_idle_tags(parsed.idle)
            result.notes.extend(f"{shown}: {note}" for note in others)
            unread = [f"{shown}: {note}" for note in parsed.unclosed + named]
            (result.unchecked if strict else result.notes).extend(unread)
            for number in parsed.numbers:
                result.findings.append(checker.judge_number(number, shown))
    if strict:
        backed = [finding.warning for finding in result.findings if finding.warning]
        result.unchecked.extend(dict.fromkeys(backed))
    if judge is not None:
        (result.unchecked if strict else result.notes).extend(judge.errors)
        result.notes += judge.notes
        result.notes += _edits_now(judge.repo, patterns, receipts, exempt, judge.left_out)
    used = {finding.receipt for finding in result.findings if finding.receipt}
    backing = [receipt for receipt in receipts if receipt["id"] in used]
    result.notes.extend(_notes_on(backing, checker.aside))
    return result
