"""Command line for proofofrun."""

from __future__ import annotations

import argparse
import os
import shlex
import sys
from collections import Counter
from pathlib import Path
from typing import Any, TextIO

from . import __version__
from .check import CheckResult, ReportError, check_reports, cites_a_run
from .gitstate import GitError
from .receipts import STORE_DIRNAME, ReceiptError, Store, as_json, listed, one_line, short
from .record import (
    DEFAULT_SNAPSHOT_LIMIT,
    Interrupted,
    Project,
    RunRequest,
    discard,
    find_project,
    metric_count,
    record,
    stop_cleanly,
)
from .snippet import AGENT_SNIPPET
from .verify import Known, Verification, verify

PROBLEM_LABELS = {
    "no-receipt": "NO RECEIPT",
    "uncited": "NO TAG",
    "unnamed": "NO NAME",
    "unknown-receipt": "UNKNOWN RECEIPT",
    "mismatch": "MISMATCH",
    "imprecise": "TOO ROUGH",
    "stale-output": "LEFTOVER RESULT",
    "failed-run": "FAILED RUN",
    "wrong-tree": "WRONG CODE",
    "stale": "STALE",
    "changed-during-run": "CHANGED DURING RUN",
    "two-writers": "TWO WRITERS",
    "unknown-rev": "UNKNOWN COMMIT",
}


def _print(text: str, out: TextIO | None = None) -> None:
    stream = sys.stdout if out is None else out
    try:
        print(text, file=stream)
    except UnicodeEncodeError:
        # The terminal does not take every character, or the text has half a character.
        encoding = stream.encoding or "ascii"
        print(text.encode(encoding, "backslashreplace").decode(encoding), file=stream)


def _say(text: str, out: TextIO | None = None) -> None:
    """Print one line."""
    _print(one_line(text), out)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="proofofrun",
        description=(
            "Write a receipt for every experiment run, and check that each number "
            "in a write-up traces back to one."
        ),
        epilog="Documentation: https://github.com/prawalpokharel/proofofrun",
    )
    parser.add_argument("--version", action="version", version=f"proofofrun {__version__}")
    parser.add_argument("-C", dest="directory", metavar="DIR", help="act as if started in DIR")
    commands = parser.add_subparsers(dest="action", metavar="COMMAND")

    run = commands.add_parser(
        "run",
        help="run a command and write a receipt for it",
        usage="proofofrun run [options] -- COMMAND [ARG ...]",
    )
    run.add_argument(
        "-m",
        "--metrics",
        action="append",
        default=[],
        metavar="FILE",
        help="JSON file the command writes its result numbers to (repeatable)",
    )
    run.add_argument(
        "-i",
        "--input",
        action="append",
        default=[],
        metavar="PATH",
        help="file or directory the command reads; its hash is recorded (repeatable)",
    )
    run.add_argument(
        "-o",
        "--output",
        action="append",
        default=[],
        metavar="PATH",
        help="file or directory the command writes; its hash is recorded (repeatable)",
    )
    run.add_argument("-n", "--name", help="a label for this run, for people")
    run.add_argument(
        "--python",
        metavar="EXE",
        help="interpreter whose packages to record (default: the command's own, "
        "otherwise the first python3 on PATH)",
    )
    run.add_argument(
        "--image",
        metavar="ID",
        help="container image id to record (PROOFOFRUN_IMAGE is read as well)",
    )
    run.add_argument(
        "--no-snapshot",
        action="store_true",
        help="record the code tree's hash without storing its content in git",
    )
    run.add_argument(
        "--snapshot-limit-mb",
        type=int,
        metavar="N",
        default=DEFAULT_SNAPSHOT_LIMIT // (1024 * 1024),
        help="do not store the code tree when uncommitted files exceed N MB (default: %(default)s)",
    )
    run.add_argument(
        "--private",
        action="store_true",
        help="store hashes of the host name and the container id, and leave the working "
        "directory and the interpreter's path out of the receipt",
    )
    run.add_argument("command", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)

    check = commands.add_parser(
        "check", help="check that the numbers in a write-up trace back to a receipt"
    )
    check.add_argument("reports", nargs="+", metavar="REPORT", help="Markdown file to check")
    check.add_argument(
        "--strict",
        action="store_true",
        help="also require a [run:...] tag on every number, and the name of the value in it "
        "where the number matches several, and fail if the code of a run or a part of a report "
        "could not be checked",
    )
    check.add_argument(
        "--ignore",
        action="append",
        default=[],
        metavar="GLOB",
        help="path pattern whose changes do not make a receipt stale (repeatable)",
    )
    check.add_argument(
        "--skip-untagged",
        action="store_true",
        help="leave out the reports that have no [run:...] tag, as if they were not named",
    )
    check.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="also list the numbers that passed and the ones that were skipped",
    )
    check.add_argument("--json", action="store_true", help="print the result as JSON")

    verify_parser = commands.add_parser(
        "verify", help="re-hash what a receipt recorded and confirm its code tree still exists"
    )
    verify_parser.add_argument(
        "receipts",
        nargs="*",
        metavar="RECEIPT",
        help="receipt id, id prefix or file (default: every receipt)",
    )

    commands.add_parser("list", help="list the receipts in this project")

    show = commands.add_parser("show", help="show one receipt")
    show.add_argument("receipt", metavar="RECEIPT", help="receipt id, id prefix or file")
    show.add_argument("--json", action="store_true", help="print the receipt as stored")

    commands.add_parser("snippet", help="print instructions to give a coding agent")
    return parser


def _action_of(argv: list[str]) -> str | None:
    """The subcommand named in ``argv``, without fully parsing it."""
    index = 0
    while index < len(argv):
        word = argv[index]
        if word == "-C":
            index += 2
        elif word.startswith("-"):
            index += 1
        else:
            return word
    return None


def _cmd_run(args: argparse.Namespace, cwd: Path, command: list[str]) -> int:
    if not command:
        _say("proofofrun: give the command to run after --", sys.stderr)
        return 2
    request = RunRequest(
        argv=command,
        cwd=cwd,
        inputs=args.input,
        outputs=args.output,
        metrics=args.metrics,
        name=args.name,
        python=args.python,
        image=args.image,
        snapshot=not args.no_snapshot,
        snapshot_limit=max(args.snapshot_limit_mb, 0) * 1024 * 1024,
        private=args.private,
    )
    _, code = record(request, sys.stderr)
    return code


def _summarise_check(result: CheckResult) -> list[str]:
    checked = [item for item in result.findings if item.status not in ("skipped", "ignored")]
    problems = [item for item in checked if item.problem]
    skipped = Counter(item.message for item in result.findings if item.status == "skipped")
    ignored = sum(1 for item in result.findings if item.status == "ignored")
    lines = []
    left_out = [f"{count} {reason}" for reason, count in sorted(skipped.items())]
    if ignored:
        left_out.append(f"{ignored} ignored by directive")
    untagged = sum(1 for item in checked if not item.problem and not item.cited)
    traced = f"{len(checked) - len(problems)} traced"
    if untagged:
        traced += f" ({untagged} without a tag)"
    line = (
        f"{len(checked)} number{'' if len(checked) == 1 else 's'} checked against "
        f"{result.receipts} receipt{'' if result.receipts == 1 else 's'}: "
        f"{traced}, {len(problems)} with a problem."
    )
    if left_out:
        line += f" Not checked: {', '.join(left_out)}."
    lines.append(line)
    if result.ok:
        lines.append("OK")
    else:
        lines.append("FAILED")
    return lines


def _cmd_check(args: argparse.Namespace, cwd: Path) -> int:
    reports = [Path(report) for report in args.reports]
    for report in reports:
        if not (cwd / report).is_file():
            _say(f"proofofrun: {report}: no such file", sys.stderr)
            return 2
    untagged: list[str] = []
    if args.skip_untagged:
        untagged = [str(report) for report in reports if not cites_a_run(cwd / report, str(report))]
        reports = [report for report in reports if str(report) not in untagged]
    if reports:
        project = find_project(cwd)
        result = check_reports(reports, project, cwd, strict=args.strict, ignore=args.ignore)
    else:
        result = CheckResult()
    if untagged:
        result.notes.append(f"left out, because it has no [run:...] tag: {listed(untagged)}")
    if args.json:
        payload = {
            "ok": result.ok,
            "receipts": result.receipts,
            "problems": result.problems,
            "unchecked": result.unchecked,
            "notes": result.notes,
            "findings": [finding.as_dict() for finding in result.findings],
        }
        _print(as_json(payload, sort_keys=False))
        return 0 if result.ok else 1

    for problem in result.problems:
        _say(f"BAD RECEIPT  {problem}")
    for part in result.unchecked:
        _say(f"NOT CHECKED  {part}")
    warnings: list[str] = []
    for finding in result.findings:
        where = f"{finding.path}:{finding.line}:{finding.col}"
        if finding.problem:
            label = PROBLEM_LABELS.get(finding.status, finding.status.upper())
            _say(f"{where}  {label}  {finding.text}  {finding.message}")
        elif args.verbose:
            _say(f"{where}  {finding.status}  {finding.text}  {finding.message}")
        if finding.warning and finding.warning not in [*warnings, *result.unchecked]:
            warnings.append(finding.warning)
    if any(finding.status == "stale" for finding in result.findings):
        warnings.append(
            "a STALE number was measured on code that has changed since. Run it again, or say "
            "which version it is about with [run:<id>@<commit>]. List a file in "
            ".proofofrun/ignore only if it cannot affect a result: a pattern there hides real "
            "code changes as well"
        )
    for note in [*result.notes, *warnings]:
        _say(f"note: {note}")
    for line in _summarise_check(result):
        _say(line)
    return 0 if result.ok else 1


def _print_verification(result: Verification) -> None:
    receipt = result.receipt
    if receipt is None:
        _say(f"receipt {result.reference}")
    else:
        _say(f"receipt {short(receipt['id'])}  {shlex.join(receipt.get('argv', []))}")
    marks = {"ok": "ok  ", "fail": "FAIL", "note": "note"}
    for line in result.lines:
        _say(f"  {marks[line.status]}  {line.text}")


def _cmd_verify(args: argparse.Namespace, project: Project, cwd: Path) -> int:
    references = list(args.receipts)
    others, _ = project.store.load_all()
    if not references:
        # Oldest first, as `list` prints them. A file that is no longer a valid
        # receipt comes after those, so that it is still reported.
        valid = [project.store.receipt_path(receipt["id"]) for receipt in others]
        broken = [path for path in project.store.paths() if path not in valid]
        references = [str(path) for path in valid + broken]
        if not references:
            _say(f"proofofrun: no receipts in {project.store.receipts_dir}", sys.stderr)
            return 2
    known = Known(others, project)
    failed = 0
    for reference in references:
        result = verify(reference, project, known, cwd)
        _print_verification(result)
        if not result.ok:
            failed += 1
    total = len(references)
    if failed:
        _say(f"FAILED  {failed} of {total} receipt{'' if total == 1 else 's'} did not verify")
        return 1
    _say(f"OK  {total} receipt{'' if total == 1 else 's'} verified")
    return 0


def _cmd_list(project: Project) -> int:
    receipts, rejected = project.store.load_all()
    for receipt in receipts:
        git = receipt.get("git")
        if git:
            code = f"{git['tree'][:10]} {'dirty' if git['dirty'] else 'clean'}"
        else:
            code = "no code tree    "
        count = metric_count(receipt)
        name = f"({receipt['name']}) " if receipt.get("name") else ""
        _say(
            f"{short(receipt['id'])}  {str(receipt.get('started_at', ''))[:19]}Z  "
            f"exit {receipt.get('exit_code')!s:<3}  {code}  {count:>3} result"
            f"{' ' if count == 1 else 's'}  {name}{shlex.join(receipt.get('argv', []))}"
        )
    for message in rejected:
        _say(f"BAD RECEIPT  {message}")
    if not receipts and not rejected:
        _say(f"no receipts in {project.store.receipts_dir}")
    return 1 if rejected else 0


def _gigabytes(count: Any) -> str:
    try:
        return f"{count / 1024**3:.1f} GB"
    except (TypeError, OverflowError):  # not recorded, or a number that no machine has
        return "memory unknown"


def _cmd_show(args: argparse.Namespace, project: Project, cwd: Path) -> int:
    receipt = project.store.resolve(args.receipt, cwd)
    if args.json:
        _print(as_json(receipt))
        return 0
    rows: list[tuple[str, str]] = [
        ("tag", f"[run:{short(receipt['id'])}]"),
        ("command", shlex.join(receipt.get("argv", []))),
        ("directory", str(receipt.get("cwd") or receipt.get("cwd_in_project"))),
        ("started", f"{receipt.get('started_at')}  ({receipt.get('duration_seconds')} s)"),
        (
            "exit",
            str(receipt.get("exit_code"))
            + (f" ({receipt['signal']})" if receipt.get("signal") else ""),
        ),
    ]
    if receipt.get("name"):
        rows.insert(1, ("name", receipt["name"]))
    git = receipt.get("git")
    if git:
        changes = [f"{change['status']} {change['path']}" for change in git["changes"]]
        more = git.get("changes_omitted") or 0
        state = f"dirty: {listed(changes, 6, omitted=more)}" if git["dirty"] else "clean"
        commit = git["commit"][:10] if git.get("commit") else "none"
        stored = "" if git.get("tree_stored") else ", content not stored"
        rows.append(("code", f"commit {commit}, tree {git['tree'][:10]} ({state}){stored}"))
        if git.get("ignored"):
            rows.append(("", f"the tree leaves out: {listed(git['ignored'], 6)}"))
        if git.get("changed_during_run"):
            more = git.get("changed_during_run_omitted") or 0
            changed = listed(git["changed_during_run"], 6, omitted=more)
            rows.append(("", f"changed during the run: {changed}"))
    else:
        rows.append(("code", "not recorded"))
    environment = receipt.get("environment")
    if environment:
        rows.append(
            (
                "python",
                f"{environment['implementation']} {environment['python_version']}, "
                f"{environment['packages']} packages, environment {short(environment['hash'])} "
                f"(found by {environment['found_by']})",
            )
        )
    else:
        rows.append(("python", "not recorded"))
    host = receipt.get("host") or {}
    gpus = ", ".join(gpu.get("name", "?") for gpu in host.get("gpus", [])) or "no GPU seen"
    rows.append(
        (
            "host",
            f"{host.get('hostname')}, {host.get('system')} {host.get('release')} "
            f"{host.get('machine')}, {host.get('cpu') or 'CPU model unknown'}, "
            f"{host.get('cpu_count')} CPUs, {_gigabytes(host.get('memory_bytes'))}, {gpus}",
        )
    )
    container = receipt.get("container")
    if container:
        identifier = container.get("container_id") or ""
        if not identifier.startswith("sha256:"):  # a private receipt stores a hash of it
            identifier = short(identifier)
        image = container.get("image")
        rows.append(
            (
                "container",
                (container.get("runtime") or "unknown runtime")
                + (f", id {identifier}" if identifier else "")
                + (f", image {image}" if image else ", image not recorded"),
            )
        )
    for label, key in (("input", "inputs"), ("output", "outputs")):
        for entry in receipt.get(key, []):
            detail = entry["kind"]
            if entry.get("sha256"):
                detail += f", sha256 {short(entry['sha256'])}"
            if entry.get("deleted_by_run"):
                detail += ", deleted by this run"
            elif key == "outputs" and not entry.get("written_by_run"):
                detail += ", NOT written by this run"
            for how in ("created", "changed", "deleted"):
                count = len((entry.get("wrote") or {}).get(how, ()))
                if count:
                    detail += f", {count} {'file' if count == 1 else 'files'} {how}"
            if entry.get("without"):
                detail += ", without " + ", ".join(entry["without"])
            if key == "inputs" and entry.get("written_by_run"):
                detail += ", written by this run as well"
            rows.append((label, f"{entry['path']}  ({detail})"))
    for entry in receipt.get("metrics", []):
        note = "" if entry.get("written_by_run") else "  (NOT written by this run)"
        rows.append(("results", f"{entry['path']}{note}"))
        for name, value in entry.get("values", {}).items():
            rows.append(("", f"  {name} = {value}"))
    log = receipt.get("log") or {}
    log_name = Store(Path(STORE_DIRNAME)).log_path(str(log.get("sha256"))).as_posix()
    rows.append(("log", f"{log_name}  ({log.get('bytes')} bytes)"))
    for warning in receipt.get("warnings", []):
        rows.append(("warning", warning))
    _say(f"receipt {receipt['id']}")
    for label, text in rows:
        _say(f"  {label:<10} {text}")
    return 0


def main(argv: list[str] | None = None) -> int:
    if sys.stderr is None:
        # Started with stderr closed. Messages must not end up in the command's output.
        sys.stderr = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
    try:
        try:
            return _dispatch(argv)
        finally:
            if sys.stdout is not None:
                sys.stdout.flush()
    except BrokenPipeError:
        # Whoever read the output went away, as head does once it has its lines. 141 is
        # what a shell reports for a command that the broken pipe killed.
        discard(sys.stdout)
        discard(sys.stderr)
        return 141


def _dispatch(argv: list[str] | None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    command: list[str] = []
    if _action_of(arguments) == "run" and "--" in arguments:
        split = arguments.index("--")
        command = arguments[split + 1 :]
        arguments = arguments[:split]
    args = parser.parse_args(arguments)
    if args.action is None:
        parser.print_help()
        return 2
    try:
        cwd = Path(args.directory).resolve() if args.directory else Path.cwd()
    except FileNotFoundError:
        _say("proofofrun: the current directory does not exist any more", sys.stderr)
        return 2
    if not os.path.isdir(cwd):
        _say(f"proofofrun: {cwd}: not a directory", sys.stderr)
        return 2
    try:
        if args.action == "run":
            if command and args.command:
                _say("proofofrun: put the whole command after --", sys.stderr)
                return 2
            return _cmd_run(args, cwd, command or args.command)
        if args.action == "snippet":
            _print(AGENT_SNIPPET.rstrip("\n"))
            return 0
        with stop_cleanly():  # check and verify have a temporary folder to remove
            if args.action == "check":
                return _cmd_check(args, cwd)
            project = find_project(cwd)
            if args.action == "verify":
                return _cmd_verify(args, project, cwd)
            if args.action == "list":
                return _cmd_list(project)
            if args.action == "show":
                return _cmd_show(args, project, cwd)
    except (ReceiptError, ReportError, GitError) as error:
        _say(f"proofofrun: {error}", sys.stderr)
        return 2
    except BrokenPipeError:
        raise
    except OSError as error:  # a report that only its owner can read, for example
        shown = f"{error.filename}: {error.strerror}" if error.filename else str(error)
        _say(f"proofofrun: {shown}", sys.stderr)
        return 2
    except Interrupted as stop:
        return 128 + stop.signum
    except KeyboardInterrupt:
        return 130
    parser.error(f"unknown command {args.action!r}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
