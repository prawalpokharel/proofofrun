"""Find the numbers in a Markdown write-up, and the receipt tags beside them.

The rules for what counts as a number that needs a receipt are deliberately
simple and are listed in the README. Text that is not prose (code, comments,
link targets, dates, versions) is blanked out before numbers are looked for.
A number that is found and then left out is reported as skipped with a reason.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal

# Past these a "number" is not a result anyone measured, and arithmetic on it can fail.
MAX_EXPONENT = 1000
MAX_DIGITS = 400

MINUS_SIGN = "\N{MINUS SIGN}"
EN_DASH = "\N{EN DASH}"
TIMES = "\N{MULTIPLICATION SIGN}"
MICRO = "\N{MICRO SIGN}"
SECTION = "\N{SECTION SIGN}"

# [run:3fa9c1d2a0b4]  [run:3fa9c1d2a0b4#test.accuracy]  [run:3fa9c1d2a0b4@v1.0]
CITATION = re.compile(
    r"\[run:(?P<id>[0-9a-fA-F]{6,64})"
    r"(?:#(?P<key>[^\]\s@]+))?"
    r"(?:@(?P<rev>[^\]\s]+))?\]"
)
_BROKEN_CITATION = re.compile(r"\[run:[^\]\n]*\]?")
_DIRECTIVE = re.compile(r"^\s*proofofrun:(.*)$", re.S)
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
# Script, style, pre and textarea blocks: Markdown passes them through as raw HTML
# up to the line that closes one of them.
_RAW_HTML_OPEN = re.compile(r"^ {0,3}<(script|pre|style|textarea)(?=[\s>]|$)", re.I)
_RAW_HTML_CLOSE = re.compile(r"</(?:script|pre|style|textarea)>", re.I)
_CODE_SPAN = re.compile(r"(?<!`)(`+)(?!`)(.+?)(?<!`)\1(?!`)")
_FOOTNOTE_DEFINITION = re.compile(r"^ {0,3}\[\^[^\]]+\]:")
# [label]: destination "optional title", and nothing else on the line.
_LINK_DEFINITION = re.compile(
    r"^ {0,3}\[[^\]]+\]:\s*(?:<[^<>]*>|\S+)(?:\s+(?:\"[^\"]*\"|'[^']*'|\([^()]*\)))?\s*$"
)
_LINK_TARGET = re.compile(r"\]\([^)\n]*\)")
_LINK_REFERENCE = re.compile(r"\]\[[^\]\n]*\]")
_FOOTNOTE_REFERENCE = re.compile(r"\[\^[^\]\n]+\]")
_HTML_TAG = re.compile(r"</?[A-Za-z][A-Za-z0-9\-]*(?:\s[^<>\n]*)?/?>")
_AUTOLINK = re.compile(r"<[A-Za-z][A-Za-z0-9+.\-]*:[^>\s]*>")
_URL = re.compile(r"\b(?:https?://|www\.)[^\s<>\]]+")
_EMAIL = re.compile(r"\b[\w.+\-]+@[\w\-]+(?:\.[\w\-]+)+\b")
_NUMERIC_REFERENCE = re.compile(rf"\[\s*\d+(?:\s*[,{EN_DASH}\-]\s*\d+)*\s*\]")
_LIST_MARKER = re.compile(r"^(\s*(?:>\s*)*)\d+[.)](?=\s)")
_HEADING_NUMBER = re.compile(r"^( {0,3}#{1,6}\s+)\d+(?:\.\d+)*\.?(?=\s|:(?!\d)|$)")
_MONTH = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
_NOT_PROSE = [
    # Dates and times.
    re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+\-]\d{2}:?\d{2})?"),
    re.compile(r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b"),
    re.compile(r"\b(?:19|20)\d{2}-(?:0[1-9]|1[0-2])\b(?![-/]\d)"),
    re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b"),
    re.compile(rf"\b{_MONTH}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+\d{{4}})?\b"),
    re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTH}\.?(?:,?\s+\d{{4}})?\b"),
    re.compile(rf"\b{_MONTH}\.?,?\s+\d{{4}}\b"),
    re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?(?:\s?[AaPp][Mm])?\b"),
    # Versions: v2, v1.4, 1.2.3, and dotted addresses.
    re.compile(r"\b[vV]\d+(?:\.\d+)*\b"),
    re.compile(r"(?<![\w.])\d+(?:\.\d+){2,}(?!\w|\.\d)"),
    # Paper ids: arXiv:2406.17557, doi 10.1093/abc.
    re.compile(r"\barXiv:?\s?\d{4}\.\d{4,5}(?:v\d+)?\b", re.I),
    re.compile(r"\b10\.\d{4,9}/[^\s\])>]+"),
    # Commit ids and other hex strings that mix letters and digits. 1234567e-3 is a number.
    re.compile(
        r"(?<![\w.])(?!\d+e[+\-" + MINUS_SIGN + r"]\d)"
        r"(?=[0-9a-f]*[a-f])(?=[0-9a-f]*\d)[0-9a-f]{7,64}(?!\w|\.\d)"
    ),
]
_TABLE_RULE = re.compile(r"^\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?\s*$")
# Headers of a column that numbers the rows.
_INDEX_HEADERS = frozenset({"#", "no", "no."})
# A table cell that holds only a count: 7, 4/9, or 4 (21%).
_COUNT_CELL = re.compile(r"\d+(?:\s*/\s*\d+)?(?:\s*\([^()]*\))?")

_MINUS = "-" + MINUS_SIGN + EN_DASH
_NUMBER = re.compile(
    rf"(?P<sign>[+{re.escape(_MINUS)}])?"
    r"(?:(?P<int>\d{1,3}(?:,\d{3})+(?!\d|,\d)|\d+)(?:\.(?P<frac>\d+))?|\.(?P<onlyfrac>\d+))"
    rf"(?:[eE](?P<exp>[+\-{MINUS_SIGN}]?\d+)(?!\w|\.\d))?"
)
_PERCENT = re.compile(r"\s?%|\s+per\s?cent\b", re.I)
_SUFFIX = re.compile(rf"[A-Za-z{MICRO}{TIMES}]+")
_COMPARISON = "(?:>=|<=|==|~=|>|<|\N{GREATER-THAN OR EQUAL TO}|\N{LESS-THAN OR EQUAL TO})"
_WORD_BEFORE = re.compile(rf"([A-Za-z{SECTION}]+)\.?[ \t]{{0,2}}(?:{_COMPARISON}[ \t]{{0,2}})?$")
# Suffixes that give a model's or a memory's size: 8B, 405b, 300M, 80GB.
_SIZE_SUFFIXES = frozenset({"B", "b", "M", "GB", "G"})
_ADJACENT = re.compile(r"[\s*_)\]%]*")
# What may come before a sign for it to be a sign, and not a range or a hyphen.
_BEFORE_SIGN = frozenset(" \t([{|:=,;~<>*_\"'/$") | frozenset(
    "\N{ALMOST EQUAL TO}\N{LESS-THAN OR EQUAL TO}\N{GREATER-THAN OR EQUAL TO}"
    "\N{PLUS-MINUS SIGN}\N{MULTIPLICATION SIGN}"
)

# A number that directly follows one of these words is a label: Table 2, seed 42.
# Then software and hardware, whose number is a version or a model: Python 3.12,
# RTX 4090. Then licences: Apache 2.0.
_LABEL_TEXT = """
table tables tab figure figures fig figs section sections sec equation equations eq eqs
appendix chapter step steps listing algorithm experiment experiments run runs seed seeds
fold folds epoch layer layers stage phase version line lines page pages issue pr no item
part task trial iteration round top gpu class
python pytorch torch tensorflow jax numpy cuda cudnn opset ubuntu debian macos windows linux git
rocm triton transformers vllm onnxruntime tensorrt nccl mlperf rtx gtx
apache license licence attribution
"""
LABEL_WORDS = frozenset(_LABEL_TEXT.split()) | {SECTION}
# Model families. The number after one is part of the name only when it looks like a
# version (Llama 3.1, Claude 3.5) or a size (Mistral 7B). "Sonnet 72.6" is a result.
_MODEL_TEXT = """
claude sonnet opus haiku gpt gemini gemma llama codellama qwen qwq mistral mixtral phi grok
deepseek olmo falcon yi glm kimi nemotron granite starcoder internlm
"""
MODEL_WORDS = frozenset(_MODEL_TEXT.split())
SCALES = {"k": 10**3, "K": 10**3, "M": 10**6, "B": 10**9}

# Skip reasons. A "soft" one is checked after all when a tag directly follows the number.
SOFT_SKIPS = frozenset({"small-integer", "year"})


@dataclass
class Citation:
    """A ``[run:...]`` tag in the text."""

    receipt: str
    key: str | None
    rev: str | None
    start: int
    end: int
    text: str


@dataclass
class Number:
    """One number as written, and what the text says about it."""

    line: int
    col: int
    text: str
    value: Decimal
    quantum: Decimal
    start: int = 0
    end: int = 0
    percent: bool = False
    scale: int = 1
    signed: bool = False
    skip: str | None = None
    ignored: bool = False
    citation: Citation | None = None
    default_run: str | None = None
    claim: str | None = None
    source: str = ""


@dataclass
class Report:
    numbers: list[Number] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass
class _State:
    off: bool = False
    ignore_next: bool = False
    default_run: str | None = None
    claim: str | None = None
    fence: str | None = None
    fence_line: int = 0
    raw_html: str | None = None
    raw_html_line: int = 0
    in_comment: bool = False
    comment_line: int = 0
    percent_columns: frozenset[int] | None = None
    index_columns: frozenset[int] = frozenset()


def measurable(value: Decimal) -> bool:
    """Is ``value`` a finite number of a size that results have?"""
    return value.is_finite() and abs(value.adjusted()) <= MAX_EXPONENT


def _blank(buffer: list[str], start: int, end: int) -> None:
    for index in range(max(start, 0), min(end, len(buffer))):
        buffer[index] = " "


def _blank_all(buffer: list[str], pattern: re.Pattern[str]) -> None:
    for match in pattern.finditer("".join(buffer)):
        _blank(buffer, match.start(), match.end())


def _apply_directive(body: str, state: _State, line: int, notes: list[str]) -> bool:
    """Apply one ``<!-- proofofrun: ... -->`` comment. Returns True for ``ignore``."""
    ignore = False
    for word in body.split():
        name, _, value = word.partition("=")
        if word == "off":
            state.off = True
        elif word == "on":
            state.off = False
        elif word == "ignore":
            ignore = True
        elif name == "run" and "=" in word:
            state.default_run = value.lower() or None
        elif name in ("commit", "tree") and "=" in word:
            state.claim = value or None
        else:
            notes.append(f"line {line}: unknown proofofrun directive {word!r}")
    return ignore


def _strip_comments(buffer: list[str], state: _State, line: int, notes: list[str]) -> bool:
    """Blank out HTML comments and act on directives. Returns True if the line says ignore."""
    text = "".join(buffer)
    ignore = False
    position = 0
    if state.in_comment:
        close = text.find("-->")
        if close < 0:
            _blank(buffer, 0, len(buffer))
            return False
        _blank(buffer, 0, close + 3)
        state.in_comment = False
        position = close + 3
    # Whichever starts first wins: a comment quoted in a code span is text, and
    # a backtick inside a comment is part of the comment.
    while True:
        opened = text.find("<!--", position)
        if opened < 0:
            break
        span = _CODE_SPAN.search(text, position)
        if span and span.start() < opened:
            position = span.end()
            continue
        close = text.find("-->", opened + 4)
        if close < 0:
            _blank(buffer, opened, len(buffer))
            state.in_comment = True
            state.comment_line = line
            break
        directive = _DIRECTIVE.match(text[opened + 4 : close])
        if directive and _apply_directive(directive.group(1), state, line, notes):
            ignore = True
        _blank(buffer, opened, close + 3)
        position = close + 3
    return ignore


def _split_cells(masked: str) -> list[tuple[int, int]]:
    """Column spans of a pipe-table row, as (start, end) offsets."""
    text = masked.replace("\\|", "  ")
    bars = [index for index, char in enumerate(text) if char == "|"]
    if not bars:
        return []
    edges = list(bars)
    if text[: bars[0]].strip():
        edges.insert(0, -1)
    if text[bars[-1] + 1 :].strip():
        edges.append(len(text))
    return [(edges[i] + 1, edges[i + 1]) for i in range(len(edges) - 1)]


def _column_of(cells: list[tuple[int, int]], offset: int) -> int | None:
    for index, (start, end) in enumerate(cells):
        if start <= offset < end:
            return index
    return None


def _char(text: str, index: int) -> str:
    return text[index] if 0 <= index < len(text) else " "


def _unit_of_number(text: str, end: int) -> bool:
    """Are the letters that end at ``end`` a unit right after a number, as in 2x or 100s?"""
    index = end
    while index > 0 and text[index - 1].isalpha():
        index -= 1
    return index < end and _char(text, index - 1).isdigit()


def _looks_like_version(value: Decimal, fraction: str) -> bool:
    """1 to 19 with at most one decimal place: the 3.5 in Claude 3.5, the 2 in Llama 2."""
    return len(fraction) <= 1 and 1 <= value < 20


def _tokens(masked: str, original: str, line: int) -> list[Number]:
    found: list[Number] = []
    for match in _NUMBER.finditer(masked):
        sign = match.group("sign")
        start = match.start()
        end = match.end()
        skip: str | None = None
        signed = False

        if sign:
            before_sign = _char(masked, start - 1)
            if before_sign in _BEFORE_SIGN or before_sign == "^":
                signed = True
            else:
                # "ResNet-50" is a name. "0.91-0.93", "2x-3x" and "100s\N{EN DASH}300s" are
                # ranges. Neither is a sign.
                if before_sign.isalpha() and sign == "-" and not _unit_of_number(masked, start):
                    skip = "identifier"
                start += 1
        before = _char(masked, start - 1)
        two_before = _char(masked, start - 2)
        if skip is None:
            if (
                before.isalpha()
                or (before == "_" and two_before.isalnum())
                or (before == "/" and two_before.isalpha())
            ):
                skip = "identifier"  # F1, fp16, seed_3, django/37057
            elif before == "#":
                skip = "reference"
            elif before == "^" or (before in "{(" and two_before == "^"):
                skip = "exponent"

        integer = (match.group("int") or "").replace(",", "")
        fraction = match.group("frac") or match.group("onlyfrac") or ""
        exponent_text = (match.group("exp") or "0").replace(MINUS_SIGN, "-")
        oversized = len(integer) + len(fraction) > MAX_DIGITS or len(exponent_text) > 6
        exponent = 0 if oversized else int(exponent_text)
        if oversized or abs(exponent) > MAX_EXPONENT:
            skip = skip or "out-of-range"  # 3e+99999999, or a thousand digits in a row
            integer, fraction, exponent = "0", "", 0
        value = Decimal(f"{integer or '0'}.{fraction or '0'}").scaleb(exponent)
        quantum = Decimal(1).scaleb(exponent - len(fraction))
        if signed and sign in _MINUS:
            value = -value

        percent = False
        scale = 1
        multiplier = False
        unit = False
        tail = masked[end:]
        percent_match = _PERCENT.match(tail)
        suffix_match = _SUFFIX.match(tail)
        if percent_match:
            percent = True
            end += percent_match.end()
        elif suffix_match:
            suffix = suffix_match.group()
            if _char(tail, suffix_match.end()).isdigit():
                skip = skip or "identifier"  # 2x2, 4K60
            elif suffix.lower() in ("st", "nd", "rd", "th") and not fraction:
                skip = skip or "ordinal"
            elif suffix in ("x", "X", TIMES):
                multiplier = True
                end += len(suffix)
            elif suffix in SCALES:
                scale = SCALES[suffix]
                end += len(suffix)
            else:
                unit = True
            after = tail[len(suffix) : len(suffix) + 2]
            if (suffix in SCALES or suffix == "b") and after[:1] == "-" and after[1:].isalpha():
                skip = skip or "compound"  # 7B-Instruct, 100k-token
        elif tail[:1] == "-" and tail[1:2].isalpha() and not fraction:
            skip = skip or "compound"  # 3-layer, 10-shot
        elif tail[:1] == "^":
            skip = skip or "exponent"

        sized = suffix_match is not None and suffix_match.group() in _SIZE_SUFFIXES
        if skip is None and not signed and not percent and not multiplier:
            # The rest of a name: Qwen2.5-7B and Llama-2-13B after a hyphen, Llama 3.1 405b
            # and H100 80GB after a space, and a size alone in brackets, as in Qwen3 (4B).
            previous = found[-1] if found else None
            if previous is not None and previous.skip in ("identifier", "label"):
                gap = masked[previous.end : start]
                if gap == "-" or (sized and gap in (" ", "  ", "\t")):
                    skip = "identifier"
            if (
                skip is None
                and sized
                and _char(masked, start - 1) == "("
                and _char(masked, match.end() + len(suffix_match.group())) == ")"
            ):
                skip = "identifier"
        if skip is None and not signed and not percent and not multiplier:
            word = _WORD_BEFORE.search(masked[:start])
            name = word.group(1).lower() if word else ""
            if name in LABEL_WORDS:
                skip = "label"  # Table 2, Section 3.2, seed 42
            elif name in MODEL_WORDS and (
                sized or (not match.group("exp") and _looks_like_version(value, fraction))
            ):
                skip = "label"  # Llama 3.1, Mistral 7B, but not Sonnet 72.6

        bare = not (fraction or match.group("exp") or percent or signed or multiplier)
        if skip is None and bare and scale == 1:
            whole = int(integer or "0")
            grouped = "," in (match.group("int") or "")
            if whole < 10:
                skip = "small-integer"
            elif 1900 <= whole <= 2100 and not grouped and not unit:
                skip = "year"

        found.append(
            Number(
                line=line,
                col=start + 1,
                text=original[start:end],
                value=value,
                quantum=quantum,
                start=start,
                end=end,
                percent=percent,
                scale=scale,
                signed=signed,
                skip=skip,
                source=original.strip(),
            )
        )
    return found


def _mask_line(original: str) -> tuple[str, list[Citation], list[str]]:
    """Blank out everything on a line that is not prose, and collect its tags."""
    buffer = list(original)
    _blank_all(buffer, _CODE_SPAN)
    text = "".join(buffer)
    if _FOOTNOTE_DEFINITION.match(text):
        _blank(buffer, 0, text.index("]:") + 2)
    elif _LINK_DEFINITION.match(text):
        _blank(buffer, 0, len(buffer))
    citations: list[Citation] = []
    for match in CITATION.finditer("".join(buffer)):
        citations.append(
            Citation(
                receipt=match.group("id").lower(),
                key=match.group("key"),
                rev=match.group("rev"),
                start=match.start(),
                end=match.end(),
                text=match.group(),
            )
        )
        _blank(buffer, match.start(), match.end())
    broken: list[str] = []
    for match in _BROKEN_CITATION.finditer("".join(buffer)):
        broken.append(match.group())
        _blank(buffer, match.start(), match.end())
    for pattern in (
        _LINK_TARGET,
        _LINK_REFERENCE,
        _FOOTNOTE_REFERENCE,
        _AUTOLINK,
        _HTML_TAG,
        _URL,
        _EMAIL,
        _NUMERIC_REFERENCE,
    ):
        _blank_all(buffer, pattern)
    for pattern in (_LIST_MARKER, _HEADING_NUMBER):
        match = pattern.match("".join(buffer))
        if match:
            _blank(buffer, match.end(1), match.end())
    for pattern in _NOT_PROSE:
        _blank_all(buffer, pattern)
    return "".join(buffer), citations, broken


def _bind(numbers: list[Number], citations: list[Citation], masked: str) -> None:
    """Give each tag the numbers written before it, back to the previous tag."""
    floor = 0
    for citation in sorted(citations, key=lambda item: item.start):
        for number in numbers:
            if not floor <= number.start < citation.start:
                continue
            adjacent = _ADJACENT.fullmatch(masked[number.end : citation.start]) is not None
            if number.skip is None or (number.skip in SOFT_SKIPS and adjacent):
                number.citation = citation
                number.skip = None
        floor = citation.end


def _closes_fence(marker: str, line: str, opened: str) -> bool:
    rest = line.strip()[len(marker) :]
    return marker[0] == opened[0] and len(marker) >= len(opened) and not rest.strip()


def _opens_fence(line: str) -> str | None:
    """The marker of the code fence this line opens, if it opens one."""
    fence = _FENCE.match(line)
    if fence is None:
        return None
    marker = fence.group(1)
    if marker[0] == "`" and "`" in line[fence.end() :]:
        return None  # ```json``` in a sentence is a code span, not the start of a block
    return marker


def _front_matter_end(lines: list[str]) -> int:
    """The index of the line that closes YAML front matter, or -1 when there is none."""
    if not lines or lines[0].strip() != "---":
        return -1
    for index in range(1, len(lines)):
        if lines[index].strip() in ("---", "..."):
            return index
    return -1


def _is_table_rule(masked: str) -> bool:
    return "-" in masked and "|" in masked and _TABLE_RULE.match(masked) is not None


def parse_report(text: str) -> Report:
    """Every number in a Markdown document, in order, with its tag and skip reason."""
    report = Report()
    state = _State()
    lines = text.splitlines()
    front_matter_end = _front_matter_end(lines)
    for index, original in enumerate(lines):
        line = index + 1
        if index <= front_matter_end:
            continue
        if state.fence is not None:
            fence = _FENCE.match(original)
            if fence and _closes_fence(fence.group(1), original, state.fence):
                state.fence = None
            continue
        if state.raw_html is not None:
            if _RAW_HTML_CLOSE.search(original):
                state.raw_html = None
            continue
        opened = None if state.in_comment else _opens_fence(original)
        if opened is not None:
            state.fence, state.fence_line = opened, line
            continue
        raw = None if state.in_comment else _RAW_HTML_OPEN.match(original)
        if raw is not None:
            if not _RAW_HTML_CLOSE.search(original, raw.end()):
                state.raw_html, state.raw_html_line = raw.group(1).lower(), line
            continue

        buffer = list(original)
        ignore_here = _strip_comments(buffer, state, line, report.notes)
        stripped = "".join(buffer)
        if not stripped.strip():
            if ignore_here:
                state.ignore_next = True  # a directive on a line of its own covers the next one
            if not original.strip():
                state.percent_columns = None
                state.index_columns = frozenset()
            continue
        ignored = state.off or ignore_here or state.ignore_next
        state.ignore_next = False

        masked, citations, broken = _mask_line(stripped)
        for item in broken:
            report.notes.append(f"line {line}: {item!r} is not a valid receipt tag")

        cells = _split_cells(masked) if "|" in masked else []
        if cells:
            if _is_table_rule(masked):
                continue
            following = lines[index + 1] if index + 1 < len(lines) else ""
            if _is_table_rule(following):
                # A header row names the columns. It does not report results.
                state.percent_columns = frozenset(
                    column
                    for column, (start, end) in enumerate(cells)
                    if "%" in masked[start:end] or "percent" in masked[start:end].lower()
                )
                state.index_columns = frozenset(
                    column
                    for column, (start, end) in enumerate(cells)
                    if masked[start:end].strip().lower() in _INDEX_HEADERS
                )
                continue
        else:
            state.percent_columns = None
            state.index_columns = frozenset()

        numbers = _tokens(masked, stripped, line)
        if cells and state.percent_columns is not None:  # a row in the body of a table
            for number in numbers:
                column = _column_of(cells, number.start)
                if column is None:
                    continue
                if column in state.index_columns:
                    number.skip = "row-number"  # | 12 | in a column headed #
                    continue
                if column in state.percent_columns:
                    number.percent = True
                cell_start, cell_end = cells[column]
                if number.skip == "small-integer" and _COUNT_CELL.fullmatch(
                    masked[cell_start:cell_end].strip()
                ):
                    number.skip = None  # a count in a results table: | 4/9 |
        _bind(numbers, citations, masked)
        for number in numbers:
            number.ignored = ignored
            number.claim = state.claim
            if number.citation is None and number.skip is None:
                number.default_run = state.default_run
        report.numbers.extend(numbers)
    # Markdown lets both of these run to the end of the file. Say so, because
    # everything after them was left out.
    if state.fence is not None:
        report.notes.append(
            f"line {state.fence_line}: the code block that starts here is never closed, "
            "so nothing after it was checked"
        )
    if state.raw_html is not None:
        report.notes.append(
            f"line {state.raw_html_line}: the <{state.raw_html}> block that starts here is never "
            "closed, so nothing after it was checked"
        )
    if state.in_comment:
        report.notes.append(
            f"line {state.comment_line}: the comment that starts here is never closed, "
            "so nothing after it was checked"
        )
    return report
