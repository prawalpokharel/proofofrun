"""Receipts: canonical form, content-addressed ids and the on-disk store.

A receipt is a JSON object. Its id is the SHA-256 of its canonical form with
the ``id`` field left out. The canonical form has sorted keys, no whitespace
and UTF-8 text. Receipts never hold floating-point values (times, durations
and metrics are strings), so the canonical form is the same in any language.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
from collections.abc import Callable
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

SCHEMA = "proofofrun/receipt/1"
STORE_DIRNAME = ".proofofrun"
SHORT_ID = 12
MIN_PREFIX = 6
# The start of the name of a file that is not complete yet.
UNFINISHED = ".tmp-"
_IGNORED_BY_GIT = f"""\
# Written by proofofrun. A run that is killed can leave such files here.
{UNFINISHED}*
"""
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")
# JSON text can have DEL and the control characters after it as they are, and halves of a
# character, which Python reads for a byte that is not UTF-8.
_NOT_FOR_JSON = re.compile("[\x7f-\x9f\ud800-\udfff]")


class ReceiptError(Exception):
    """A receipt is missing, ambiguous or does not match its id."""


def _check_plain(obj: Any, where: str) -> None:
    """Refuse anything whose JSON text could differ between implementations."""
    if obj is None or isinstance(obj, (str, bool, int)):
        return
    if isinstance(obj, float):
        raise TypeError(f"float at {where}: receipts store numbers as strings or integers")
    if isinstance(obj, dict):
        for key, value in obj.items():
            if not isinstance(key, str):
                raise TypeError(f"non-string key at {where}")
            _check_plain(value, f"{where}.{key}")
        return
    if isinstance(obj, (list, tuple)):
        for index, value in enumerate(obj):
            _check_plain(value, f"{where}[{index}]")
        return
    raise TypeError(f"{type(obj).__name__} at {where} cannot be stored in a receipt")


_KINDS = frozenset({"file", "dir", "missing", "unreadable", "special"})
_HEX = re.compile(r"[0-9a-f]+")


def _is_hash(value: Any, *lengths: int) -> bool:
    return isinstance(value, str) and len(value) in lengths and _HEX.fullmatch(value) is not None


def _is_count(value: Any) -> bool:
    # True is an int to Python, but not to a receipt.
    return isinstance(value, int) and not isinstance(value, bool)


def _is_texts(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _is_path(value: Any) -> bool:
    """Can a file have this name? Only a receipt that was written by hand has another one."""
    try:
        return isinstance(value, str) and b"\0" not in os.fsencode(value)
    except UnicodeEncodeError:
        return False


def _is_paths(value: Any) -> bool:
    return isinstance(value, list) and all(_is_path(item) for item in value)


def _is_listing(value: Any, or_none: bool = False) -> bool:
    if not isinstance(value, dict) or not _is_paths(list(value)):
        return False
    return _is_texts([text for text in value.values() if not (or_none and text is None)])


def _is_wrote(value: Any) -> bool:
    if not isinstance(value, dict) or value.keys() != {"created", "changed", "deleted"}:
        return False
    # There is no version if the directory could not be read.
    listings = all(_is_listing(value[part], or_none=True) for part in ("created", "changed"))
    return listings and _is_paths(value["deleted"])


def _are_objects(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, dict) for item in value)


# What a field of a receipt has to be, in words, and the test for it.
_Rule = tuple[str, Callable[[Any], bool]]
_TEXT: _Rule = ("text", lambda value: isinstance(value, str))
_COUNT: _Rule = ("a whole number", _is_count)
_FLAG: _Rule = ("true or false", lambda value: isinstance(value, bool))
_OBJECT: _Rule = ("an object", lambda value: isinstance(value, dict))
_TEXTS: _Rule = ("a list of text", _is_texts)
_OBJECTS: _Rule = ("a list of objects", _are_objects)
# These are handed to git and to the system, which refuse any other text.
_PATH: _Rule = ("a path", _is_path)
_PATHS: _Rule = ("a list of paths", _is_paths)
_LISTING: _Rule = ("a table of files with the version of each", _is_listing)
_WROTE: _Rule = ("a table of the files that were created, changed and deleted", _is_wrote)
# Hashes from a receipt are handed to git and become part of file names, so nothing but a
# hash is accepted. A git hash is a SHA-1, or a SHA-256 in a repository made that way.
_SHA256: _Rule = ("a SHA-256 hash", lambda value: _is_hash(value, 64))
_GIT_HASH: _Rule = ("a git hash", lambda value: _is_hash(value, 40, 64))

_RECEIPT = {
    "started_at": _TEXT,
    "ended_at": _TEXT,
    "duration_seconds": _TEXT,
    "exit_code": _COUNT,
    "argv": _TEXTS,
    "inputs": _OBJECTS,
    "outputs": _OBJECTS,
    "metrics": _OBJECTS,
    "log": _OBJECT,
    "host": _OBJECT,
}
# Receipts written before the last two were added do not have them.
_RECEIPT_OPTIONAL = {"warnings": _TEXTS, "nesting": _TEXT, "recorded_at": _TEXT}
_RECEIPT_NULLABLE = {
    "tool": _TEXT,
    "name": _TEXT,
    "cwd": _TEXT,
    "cwd_in_project": _TEXT,
    "signal": _TEXT,
    "git": _OBJECT,
    "environment": _OBJECT,
    "container": _OBJECT,
}
_LOG = {"sha256": _SHA256, "bytes": _COUNT}
_GIT = {
    "tree": _GIT_HASH,
    "tree_stored": _FLAG,
    "dirty": _FLAG,
    "changes": _OBJECTS,
    "changes_omitted": _COUNT,
    "changed_during_run": _TEXTS,
    "changed_during_run_omitted": _COUNT,
    "excluded": _PATHS,
    "excluded_patterns": _PATHS,
    "ignored": _TEXTS,
}
# Receipts written before these were added do not have them.
_GIT_OPTIONAL = {
    "ignored_edits": _TEXTS,
    "hashed_patterns": _PATHS,
    "kept": _PATHS,
    "generated": _OBJECTS,
    "changed_outputs": _OBJECTS,
    "changed_during_run_versions": _OBJECTS,
    "nested_edits": _TEXTS,
    "left_out": _TEXTS,
}
# The tree after the run is null if it could not be hashed.
_GIT_NULLABLE = {"commit": _GIT_HASH, "branch": _TEXT, "tree_after": _GIT_HASH}
_CHANGE = {"path": _TEXT, "status": _TEXT}
# A file before and after the run. Null stands for no such file.
_VERSION = {"path": _PATH, "blob": _GIT_HASH}
_GENERATED_NULLABLE = {"was": _GIT_HASH}
_CHANGED_NULLABLE = {"was": _GIT_HASH, "blob": _GIT_HASH}
_ENVIRONMENT = {
    "hash": _SHA256,
    "python_version": _TEXT,
    "implementation": _TEXT,
    "executable": _TEXT,
    "found_by": _TEXT,
    "packages": _COUNT,
}
_HOST_OPTIONAL = {"gpus": _OBJECTS}
_HOST_NULLABLE = {
    "hostname": _TEXT,
    "system": _TEXT,
    "release": _TEXT,
    "machine": _TEXT,
    "cpu": _TEXT,
    "cpu_count": _COUNT,
    "memory_bytes": _COUNT,
}
_CONTAINER_NULLABLE = {
    "runtime": _TEXT,
    "image": _TEXT,
    "image_source": _TEXT,
    "container_id": _TEXT,
}
_ENTRY = {"path": _PATH, "kind": _TEXT}


def _field_problem(
    holder: dict[str, Any],
    where: str,
    required: dict[str, _Rule],
    optional: dict[str, _Rule] | None = None,
    nullable: dict[str, _Rule] | None = None,
) -> str | None:
    """The first field that is missing or is not what it has to be.

    An optional field can be missing. A nullable one can also be null.
    """
    optional, nullable = optional or {}, nullable or {}
    for name, (what, is_right) in {**required, **optional, **nullable}.items():
        if name not in holder:
            if name in required:
                return f"{where}{name} is missing"
        elif not (is_right(holder[name]) or (holder[name] is None and name in nullable)):
            return f"{where}{name} is not {what}"
    return None


def _entry_problem(entry: dict[str, Any], group: str, where: str) -> str | None:
    """What is wrong with one input, output or results file."""
    problem = _field_problem(entry, f"{where}.", _ENTRY, {"error": _TEXT})
    if problem:
        return problem
    kind = entry["kind"]
    if kind not in _KINDS:
        return f"{where}.kind is not one that proofofrun writes"
    if kind in ("file", "dir"):
        problem = _field_problem(entry, f"{where}.", _LOG)
    if not problem and group == "inputs":
        # The outputs that are in this folder, which its hash does not cover, and what somebody
        # else changed or added while the command ran.
        optional = {
            "read_at": _TEXT,
            "without": _PATHS,
            "written_by_run": _FLAG,
            "changed_during_run": _PATHS,
            "added_during_run": _PATHS,
        }
        problem = _field_problem(entry, f"{where}.", {}, optional, {"listing": _LISTING})
    if not problem and group != "inputs":
        # Null stands for too many files to list, or for a private receipt.
        nullable = {"wrote": _WROTE, "others": _LISTING}
        required = {"written_by_run": _FLAG}
        optional = {"created_by_run": _FLAG, "deleted_by_run": _FLAG}
        problem = _field_problem(entry, f"{where}.", required, optional, nullable)
    if problem or group != "metrics":
        return problem
    values = entry.get("values")
    if not isinstance(values, dict) or not _is_texts(list(values.values())):
        return f"{where}.values is not a table of numbers written as text"
    if values and kind != "file":
        # Values come only from a file the run left behind. A missing file or a directory
        # with numbers was written by hand.
        return f"{where} has values, but its kind is {kind}, and only a file has any"
    return None


def shape_problem(receipt: dict[str, Any]) -> str | None:
    """What a receipt lacks for proofofrun to read it, or None.

    The id only shows that a receipt was not edited after it was written. A receipt can
    still be written by hand, and it can come from somebody else. This keeps such a file
    from stopping list, check or verify half way, or from handing git something other
    than a hash.
    """
    problem = _field_problem(receipt, "", _RECEIPT, _RECEIPT_OPTIONAL, _RECEIPT_NULLABLE)
    if problem:
        return problem
    if not receipt["argv"]:
        return "argv is empty"
    try:
        float(receipt["duration_seconds"])
    except ValueError:
        return "duration_seconds is not a number"
    git, environment, container = (
        receipt.get(name) for name in ("git", "environment", "container")
    )
    problem = _field_problem(receipt["log"], "log.", _LOG) or _field_problem(
        receipt["host"], "host.", {}, _HOST_OPTIONAL, _HOST_NULLABLE
    )
    for index, gpu in enumerate([] if problem else receipt["host"].get("gpus", [])):
        problem = problem or _field_problem(gpu, f"host.gpus[{index}].", {"name": _TEXT})
    if git is not None:
        problem = problem or _field_problem(git, "git.", _GIT, _GIT_OPTIONAL, _GIT_NULLABLE)
        for index, change in enumerate([] if problem else git["changes"]):
            problem = problem or _field_problem(change, f"git.changes[{index}].", _CHANGE)
        for group, nullable in (
            ("generated", _GENERATED_NULLABLE),
            ("changed_outputs", _CHANGED_NULLABLE),
            ("changed_during_run_versions", _CHANGED_NULLABLE),
        ):
            for index, entry in enumerate([] if problem else git.get(group, [])):
                problem = problem or _field_problem(
                    entry, f"git.{group}[{index}].", _VERSION, None, nullable
                )
    if environment is not None:
        problem = problem or _field_problem(environment, "environment.", _ENVIRONMENT)
    if container is not None:
        problem = problem or _field_problem(container, "container.", {}, None, _CONTAINER_NULLABLE)
    for group in ("inputs", "outputs", "metrics"):
        for index, entry in enumerate(receipt[group]):
            problem = problem or _entry_problem(entry, group, f"{group}[{index}]")
    return problem


def canonical_bytes(obj: Any) -> bytes:
    """Serialise ``obj`` the one way that ids are computed from."""
    try:
        _check_plain(obj, "$")
        text = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    except RecursionError as error:
        raise TypeError("nested too deeply") from error
    return text.encode("utf-8", "surrogatepass")


def digest(obj: Any) -> str:
    return hashlib.sha256(canonical_bytes(obj)).hexdigest()


def receipt_id(receipt: dict[str, Any]) -> str:
    """The id a receipt should have, computed from everything but ``id``."""
    body = {key: value for key, value in receipt.items() if key != "id"}
    return digest(body)


def short(identifier: str | None) -> str:
    return (identifier or "")[:SHORT_ID]


def listed(names: list[str], limit: int = 4, between: str = ", ", omitted: int = 0) -> str:
    """The first of them, and how many more there are. ``omitted`` are missing in ``names``."""
    shown = between.join(names[:limit])
    extra = max(0, len(names) - limit) + omitted
    return f"{shown} and {extra} more" if extra else shown


def is_absolute(stored: str) -> bool:
    """Is a path in a receipt one outside the project? It can come from another system."""
    return PurePosixPath(stored).is_absolute() or PureWindowsPath(stored).is_absolute()


def one_line(text: str) -> str:
    """``text`` with its control characters written out, as in ``\\n``.

    A receipt or a report can come from somebody else. An escape sequence in one could
    otherwise change what the terminal shows, for example hide that a check failed.
    """
    return _CONTROL.sub(lambda found: ascii(found.group())[1:-1], text)


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{UNFINISHED}{secrets.token_hex(6)}")
    try:
        temporary.write_bytes(data)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def as_json(obj: Any, sort_keys: bool = True, ensure_ascii: bool = True) -> str:
    """``obj`` as indented JSON that any reader can open and any terminal can show.

    A lone surrogate, which stands for a byte that is not UTF-8 in an argument or a file
    name, is written as an escape. So is a control character: JSON has escapes only for some.
    """
    text = json.dumps(obj, sort_keys=sort_keys, indent=2, ensure_ascii=ensure_ascii)
    return _NOT_FOR_JSON.sub(lambda found: f"\\u{ord(found.group()):04x}", text)


def _pretty(obj: Any) -> bytes:
    return (as_json(obj, ensure_ascii=False) + "\n").encode("utf-8")


def read_json(path: Path) -> Any:
    """The JSON document in a file. Raises ValueError if there is none that can be read."""
    try:
        return json.loads(path.read_bytes().decode("utf-8", "surrogatepass"))
    except RecursionError as error:
        raise ValueError("nested too deeply") from error


class Store:
    """The ``.proofofrun`` directory of one project."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    @property
    def receipts_dir(self) -> Path:
        return self.root / "receipts"

    @property
    def logs_dir(self) -> Path:
        """What the commands printed. Many projects tell git to ignore logs/ and *.log."""
        return self.root / "printed"

    @property
    def envs_dir(self) -> Path:
        return self.root / "envs"

    def prepare(self, in_git: bool) -> None:
        """Make the folders that a run writes to. Raises OSError if that fails."""
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.receipts_dir.mkdir(parents=True, exist_ok=True)
        ignore = self.root / ".gitignore"
        if in_git and not os.path.lexists(ignore):
            _write_atomic(ignore, _IGNORED_BY_GIT.encode())

    def receipt_path(self, identifier: str) -> Path:
        return self.receipts_dir / f"{identifier}.json"

    def log_path(self, sha256: str) -> Path:
        return self.logs_dir / f"{sha256}.txt"

    def env_path(self, sha256: str) -> Path:
        return self.envs_dir / f"{sha256}.json"

    def write_receipt(self, body: dict[str, Any]) -> dict[str, Any]:
        """Store ``body`` under the id its content gives it and return the receipt."""
        body = {key: value for key, value in body.items() if key != "id"}
        receipt = dict(body, id=digest(body))
        _write_atomic(self.receipt_path(receipt["id"]), _pretty(receipt))
        return receipt

    def write_env(self, description: dict[str, Any]) -> str:
        """Store a package list under its own hash and return that hash.

        One that is there already is replaced, in case somebody has edited it.
        """
        sha256 = digest(description)
        _write_atomic(self.env_path(sha256), _pretty(description))
        return sha256

    def read_env(self, sha256: str) -> dict[str, Any] | None:
        """The package list stored under this hash, or None if it no longer has that hash."""
        try:
            description = read_json(self.env_path(sha256))
            intact = isinstance(description, dict) and digest(description) == sha256
        except (OSError, ValueError, TypeError):
            return None
        return description if intact else None

    def load_file(self, path: Path) -> dict[str, Any]:
        """Read one receipt file and refuse it if its content does not hash to its id."""
        try:
            receipt = read_json(path)
        except OSError as error:
            raise ReceiptError(f"{path}: cannot read ({error.strerror or error})") from error
        except ValueError as error:
            raise ReceiptError(f"{path}: not valid JSON ({error})") from error
        if not isinstance(receipt, dict) or not isinstance(receipt.get("id"), str):
            raise ReceiptError(f"{path}: not a receipt (no id)")
        try:
            expected = receipt_id(receipt)
        except TypeError as error:
            raise ReceiptError(f"{path}: not a receipt ({error})") from error
        if receipt["id"] != expected:
            raise ReceiptError(
                f"{path}: content does not match its id "
                f"(id says {short(receipt['id'])}, content hashes to {short(expected)}); "
                "the file was edited after it was written"
            )
        if path.parent == self.receipts_dir and path.stem != receipt["id"]:
            raise ReceiptError(f"{path}: file name does not match the receipt id")
        if receipt.get("schema") != SCHEMA:
            raise ReceiptError(f"{path}: unknown receipt schema {receipt.get('schema')!r}")
        problem = shape_problem(receipt)
        if problem:
            raise ReceiptError(f"{path}: not a usable receipt ({problem})")
        return receipt

    def paths(self) -> list[Path]:
        if not os.path.isdir(self.receipts_dir):
            return []
        return sorted(
            path
            for path in self.receipts_dir.glob("*.json")
            if path.is_file() and not path.name.startswith(".")
        )

    def load_all(self) -> tuple[list[dict[str, Any]], list[str]]:
        """Every valid receipt, oldest first, plus a message for each rejected file."""
        receipts: list[dict[str, Any]] = []
        rejected: list[str] = []
        for path in self.paths():
            try:
                receipts.append(self.load_file(path))
            except ReceiptError as error:
                rejected.append(str(error))
        receipts.sort(key=lambda item: (str(item.get("started_at", "")), item["id"]))
        return receipts, rejected

    def resolve(self, reference: str, base: Path | None = None) -> dict[str, Any]:
        """Find a receipt by id, id prefix or file path. A relative path starts at ``base``."""
        candidate = Path(reference)
        if candidate.suffix == ".json" or os.sep in reference or "/" in reference:
            if base is not None:
                candidate = base / candidate
            if not candidate.is_file():
                raise ReceiptError(f"{reference}: no such receipt file")
            return self.load_file(candidate)
        prefix = reference.lower()
        if not prefix or any(char not in "0123456789abcdef" for char in prefix):
            raise ReceiptError(f"{reference!r} is not a receipt id (expected hex digits)")
        if len(prefix) < MIN_PREFIX:
            raise ReceiptError(f"receipt id {reference!r} is too short (use {MIN_PREFIX}+ digits)")
        matches = [path for path in self.paths() if path.stem.startswith(prefix)]
        if not matches:
            raise ReceiptError(f"no receipt with id {reference} in {self.receipts_dir}")
        if len(matches) > 1:
            names = ", ".join(short(path.stem) for path in matches[:4])
            raise ReceiptError(f"receipt id {reference} is ambiguous ({names})")
        return self.load_file(matches[0])
