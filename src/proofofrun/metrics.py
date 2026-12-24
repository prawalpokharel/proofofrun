"""Pull the numbers out of a results file the run declared.

Numbers are kept as the text the file contained, so ``0.9120`` stays
``0.9120`` and nothing is lost to floating point.
"""

from __future__ import annotations

import json
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from .numbers import measurable

MAX_VALUES = 10_000


class _Literal(str):
    """A JSON number, kept as written."""

    __slots__ = ()


class _NonFinite:
    """NaN or an infinity, which a receipt cannot hold."""


def _flatten(root: Any, out: dict[str, str], dropped: list[str], clashes: list[str]) -> None:
    """Collect the numeric leaves of ``root``, in document order.

    It keeps its own stack, so a file nested thousands of levels deep is read
    like any other.
    """
    stack: list[tuple[str, Any]] = [("", root)]
    while stack:
        prefix, node = stack.pop()
        name = prefix or "value"
        if isinstance(node, _Literal):
            try:
                usable = measurable(Decimal(node))
            except InvalidOperation:
                usable = False
            if not usable:
                dropped.append(name)
                continue
            if name in out and name not in clashes:
                clashes.append(name)
            out[name] = str(node)
        elif isinstance(node, _NonFinite):
            dropped.append(name)
        elif isinstance(node, (dict, list)):
            items = node.items() if isinstance(node, dict) else enumerate(node)
            children = [(f"{prefix}.{key}" if prefix else str(key), value) for key, value in items]
            stack.extend(reversed(children))


def parse_metrics(text: str) -> tuple[dict[str, str], list[str]]:
    """Flatten a JSON document into ``{"a.b.0": "1.5"}`` plus notes about what was left out.

    Only numeric leaves are kept. Nested keys are joined with dots and list
    items are numbered from zero.
    """
    repeated: dict[str, None] = {}  # keys, each once and in order

    def read_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        found = dict(pairs)
        if len(found) < len(pairs):
            counts = Counter(name for name, _ in pairs)
            repeated.update((name, None) for name, count in counts.items() if count > 1)
        return found

    data = json.loads(
        text,
        parse_float=_Literal,
        parse_int=_Literal,
        parse_constant=lambda _name: _NonFinite(),
        object_pairs_hook=read_object,
    )
    values: dict[str, str] = {}
    dropped: list[str] = []
    clashes: list[str] = []
    _flatten(data, values, dropped, clashes)
    notes: list[str] = []
    if dropped:
        shown = ", ".join(dropped[:5])
        notes.append(
            f"{len(dropped)} value(s) left out because they are NaN, infinite or "
            f"out of range ({shown})"
        )
    if repeated:
        shown = ", ".join(list(repeated)[:5])
        notes.append(
            f"{len(repeated)} name(s) come more than once in the same object ({shown}); the "
            "last value was kept"
        )
    if clashes:
        shown = ", ".join(clashes[:5])
        notes.append(
            f"{len(clashes)} name(s) are used for more than one number once nested names "
            f"are joined with dots ({shown}); the last value was kept"
        )
    if len(values) > MAX_VALUES:
        kept = dict(list(values.items())[:MAX_VALUES])
        notes.append(f"only the first {MAX_VALUES} of {len(values)} numbers were kept")
        values = kept
    return values, notes


def load_metrics(path: Path) -> tuple[dict[str, str] | None, list[str]]:
    """Read a results file. Returns ``(None, [reason])`` when it cannot be used."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        # Without the path, which the text of an OSError has.
        return None, [f"cannot read ({getattr(error, 'strerror', None) or error})"]
    try:
        return parse_metrics(text)
    except ValueError as error:
        return None, [f"not valid JSON ({error})"]
    except RecursionError:
        # Python's JSON reader gives up on arrays or objects nested this deep.
        return None, ["nested too deeply to read"]
