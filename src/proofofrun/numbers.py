"""Find the numbers in a Markdown write-up, and the receipt tags beside them.

The rules for what counts as a number that needs a receipt are deliberately
simple and are listed in docs/reference.md. Text that is not prose (code, comments,
link targets, dates, versions) is blanked out before numbers are looked for.
A number that is found and then left out is reported as skipped with a reason.
"""

from __future__ import annotations

import re
import unicodedata
from collections import deque
from dataclasses import dataclass, field, replace
from decimal import Decimal
from itertools import pairwise

# Past these a "number" is not a result anyone measured, and arithmetic on it can fail.
MAX_EXPONENT = 1000
MAX_DIGITS = 400
# Only this much of a line before a number is searched for the word in front of it, and this much
# after it, so a line of thousands of numbers is read in linear time.
_LOOK_BEHIND = 80
_LOOK_AHEAD = 256

MINUS_SIGN = "\N{MINUS SIGN}"
EN_DASH = "\N{EN DASH}"
PLUS_MINUS = "\N{PLUS-MINUS SIGN}"
TIMES = "\N{MULTIPLICATION SIGN}"
MICRO = "\N{MICRO SIGN}"
MU = "\N{GREEK SMALL LETTER MU}"  # which looks the same
SECTION = "\N{SECTION SIGN}"
FULL_STOP = "\N{IDEOGRAPHIC FULL STOP}"  # the one of Chinese and Japanese
_ACCENT = re.compile("[\u0300-\u036f]")  # one that is a character of its own, after its letter

# [run:3fa9c1d2a0b4]  [run:3fa9c1d2a0b4@v1.0]  [run:3fa9c1d2a0b4#test.accuracy]
# [run:3fa9c1d2a0b4#test.accuracy@v1.0]. A name can have spaces and an @ in it: recall@10.
# The limits keep a long line of unfinished tags fast to read.
CITATION = re.compile(
    r"\[run:(?P<id>[0-9a-fA-F]{6,64})"
    r"(?:#(?P<name>(?:(?!\[run:)[^\]\n]){1,500})|@(?P<rev>[^\]\s]{1,500}))?\]"
)
# Up to its bracket if it has one, otherwise up to a space: the text after it is prose.
_BROKEN_CITATION = re.compile(r"\[run:(?:[^\[\]\n]*\]|[^\[\]\s]*)")
_DIRECTIVE = re.compile(r"^\s*proofofrun:(.*)$", re.S)
_FENCE = re.compile(r"`{3,}|~{3,}")
# What comes before the text of a line: spaces, and a > for each quote it is in.
_LEAD = re.compile(r"\s*(?:>\s*)*")
# Script, style, pre and textarea blocks: Markdown passes them through as raw HTML
# up to the line that closes one of them.
_RAW_HTML_OPEN = re.compile(r"^ {0,3}<(script|pre|style|textarea)(?=[\s>]|$)", re.I)
_RAW_HTML_CLOSE = re.compile(r"</(?:script|pre|style|textarea)>", re.I)
# What follows is written as Markdown defines it. Text that only resembles it is shown to the
# reader, as in [M1](accuracy 0.99) and "loss <baseline 0.81, but >0.25", so it is read.
_FOOTNOTE_DEFINITION = re.compile(r"^ {0,3}\[\^[^\s\]]+\]:")
_FOOTNOTE_REFERENCE = re.compile(r"\[\^[^\s\[\]]+\]")
_TITLE = r"(?:\"[^\"]*\"|'[^']*'|\([^()]*\))"
# [label]: destination "optional title", and nothing else on the line.
_LINK_DEFINITION = re.compile(
    rf"^ {{0,3}}\[(?P<label>[^\]]+)\]:\s*(?:<[^<>]*>|\S+)(?:\s+{_TITLE})?\s*$"
)
_LINK_REFERENCE = re.compile(r"\]\[(?P<label>[^\]\n]*)\]")
# ](destination "optional title"). The destination has no space, and its brackets come in pairs.
_IN_BRACKETS = r"\((?:[^\s()\\]|\\.|\((?:[^\s()\\]|\\.)*\))*\)"
_LINK_TARGET = re.compile(
    rf"(?<!\\)\]\(\s*(?:(?:<[^<>\n]*>|(?!<)(?:[^\s()\\]|\\.|{_IN_BRACKETS})+)"
    rf"(?:\s+{_TITLE})?\s*)?\)"
)
_HTML_TAG = re.compile(
    r"(?<!\\)<(?:/[A-Za-z][A-Za-z0-9\-]*\s*|[A-Za-z][A-Za-z0-9\-]*"
    r"(?:\s+[A-Za-z_:][A-Za-z0-9_.:\-]*(?:\s*=\s*(?:[^\s\"'=<>`]+|'[^']*'|\"[^\"]*\"))?)*"
    r"\s*/?)>"
)
_AUTOLINK = re.compile(r"(?<!\\)<[A-Za-z][A-Za-z0-9+.\-]{1,31}:[^<>\s]*>")
_HTML_SUBSCRIPT = re.compile(r"(?<=[A-Za-z])<sub>\s*\d+(?::\d+)?\s*</sub>", re.I)  # AP<sub>50</sub>
_HTML_SPACE = re.compile(r"&(?:nbsp|thinsp|ensp|emsp|#160|#8201|#8239|#x(?:a0|2009|202f));", re.I)
_BACKTICKS = re.compile(r"`+")
# What decides which backticks are the ends of inline code. A backslash takes away the
# meaning of the character after it, and a backtick in a comment or a tag is a part of that.
_BEFORE_CODE = re.compile(rf"\\.|`+|<!--|{_HTML_TAG.pattern}|{_AUTOLINK.pattern}")
# HTML that ends a paragraph when it starts a line. Other tags are a part of the text.
_HTML_BLOCK = re.compile(
    r"<(?:[!?]|/?(?:address|article|aside|base|basefont|blockquote|body|caption|center|col|colgroup|dd|"
    r"details|dialog|dir|div|dl|dt|fieldset|figcaption|figure|footer|form|frame|frameset|h[1-6]|"
    r"head|header|hr|html|iframe|legend|li|link|main|menu|menuitem|nav|noframes|ol|optgroup|"
    r"option|p|param|pre|script|search|section|style|summary|table|tbody|td|textarea|tfoot|th|"
    r"thead|title|tr|track|ul)(?=[\s/>]|$))",
    re.I,
)
# An address ends where the characters of another script start. In Chinese no space follows it.
# In a table it can be a "|" that does.
_URL = re.compile("\\b(?:https?://|www\\.)(?:(?![<>\\]|])[!-~\u00c0-\u024f])+")
# The part before the @ has at most 64 characters. Without a limit, a long line of digits
# and full stops would be searched for an @ from each of them.
_EMAIL = re.compile(r"\b[\w.+\-]{1,64}@(?:[\w\-]+\.)+[A-Za-z]{2,}\b")  # not mAP@0.5
_NUMERIC_REFERENCE = re.compile(rf"\[\s*\d+(?:\s*[,{EN_DASH}\-]\s*\d+)*\s*\]")
_LIST_MARKER = re.compile(r"^(\s*(?:>\s*)*)\d+[.)](?=\s)")
# Any item of a list, with what comes before its text.
_ITEM = re.compile(r"(?P<lead>\s*(?:>\s*)*)(?:[-+*]|(?P<number>\d{1,9})[.)])(?:\s+|$)")
# Lines after which a new paragraph starts: a heading, a rule, the underline of a heading.
_BREAK = re.compile(r"\s*(?:>\s*)*(?:#{1,6}(?:\s|$)|(?:=+|(?:[-*_]\s*){2,})$)")
_HEADING_NUMBER = re.compile(r"^( {0,3}#{1,6}\s+)\d+(?:\.\d+)*\.?(?=\s|:(?!\d)|$)")
_MONTH = (
    r"(?:(?:January|February|March|April|May|June|July|August|September|October|November"
    r"|December)\b|(?:Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept?|Oct|Nov|Dec)\b\.?)"
)
_DAY = r"(?:0?[1-9]|[12]\d|3[01])"
_MONTH_NUMBER = r"(?:0?[1-9]|1[0-2])"
_YEAR = r"(?:19|20)\d{2}"
# 5, 5th, 5-7. The 12 of "12-15%" is no day, nor is its 15.
_DAYS = rf"{_DAY}(?:st|nd|rd|th)?(?:\s?[{EN_DASH}\-]\s?{_DAY}(?:st|nd|rd|th)?)?(?![{EN_DASH}\-]\d)"
# A date or a time does not go on like this. In "May 12.5%" and "Top-1:45%" it is a result.
_ENDS = r"\b(?!\s?%|[.:]\d)"
# A date in Chinese, Japanese or Korean: 2026年12月4日, 12月4日, 2026年12月, 2026년 12월 4일.
_YEAR_THERE = rf"{_YEAR}\s?[年년]\s?"
_MONTH_THERE = rf"{_MONTH_NUMBER}\s?[月월]"
_DATE_THERE = re.compile(
    rf"(?<!\d)(?:(?:{_YEAR_THERE})?{_MONTH_THERE}\s?{_DAY}\s?[日일号號]|{_YEAR_THERE}{_MONTH_THERE})"
)
_NOT_PROSE = [
    # Paper ids: arXiv:2406.17557, doi 10.1093/abc. But 10.1234/9.8765 is two results.
    re.compile(r"\barXiv:?\s?\d{4}\.\d{4,5}(?:v\d+)?\b", re.I),
    # In 10.1109/5.18626 the first part is that of the IEEE.
    re.compile(
        r"(?:\bdoi:?\s?|(?<![\w.])(?=10\.1109/)|(?<![\w.])(?!10\.\d+/\d{1,3}\.\d{1,4}(?!\w|[./\-]\w)))"
        r"10\.\d{4,9}/[^\s\])>|]+",
        re.I,
    ),
    # Dates and times. In 81/85/83 there is no month, so those are three results.
    re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+\-]\d{2}:?\d{2})?"),
    re.compile(rf"\b{_YEAR}[-/]{_MONTH_NUMBER}[-/]{_DAY}{_ENDS}"),
    re.compile(rf"\b{_YEAR}-(?:0[1-9]|1[0-2]){_ENDS}(?![-/]\d)"),
    re.compile(
        rf"(?<![\w/.])(?:{_DAY}/{_MONTH_NUMBER}|{_MONTH_NUMBER}/{_DAY})/(?:{_YEAR}|\d\d){_ENDS}"
        r"(?!/\d)"
    ),
    re.compile(rf"\b{_MONTH}\s+{_DAYS}(?:,?\s+{_YEAR})?{_ENDS}"),
    re.compile(rf"(?<![\w.]){_DAYS}\s+{_MONTH}(?:,?\s+{_YEAR}{_ENDS})?"),
    re.compile(rf"\b{_MONTH},?\s+{_YEAR}{_ENDS}"),
    re.compile(
        r"(?<![\w.@:])(?<![A-Za-z]-)(?:[01]?\d|2[0-3]):[0-5]\d(?::[0-5]\d)?(?:\s?[AaPp][Mm])?"
        + _ENDS
    ),
    re.compile(
        rf"(?<![\w.@:/+\-{MINUS_SIGN}{EN_DASH}])(?:0?[1-9]|1[0-2])(?:\s?[\-{EN_DASH}]\s?(?:0?[1-9]|1[0-2]))?"
        r"\s?(?:[ap]m\b|[AP]M\b|[ap]\.m\.)"
    ),
    # Versions: v2, v1.4, 1.2.3, and dotted addresses. A V100 is a GPU.
    re.compile(r"\b(?!V100\b)[vV]\d+(?:\.\d+)*\b"),
    re.compile(r"(?<![\w.])\d+(?:\.\d+){2,}(?!\w|\.\d)"),
    # Commit ids and other hex strings that mix letters and digits. 1234567e-3 is a number.
    re.compile(
        r"(?<![\w.])(?!\d+e[+\-" + MINUS_SIGN + r"]\d)"
        r"(?=[0-9a-f]*[a-f])(?=[0-9a-f]*\d)[0-9a-f]{7,64}(?!\w|\.\d)"
    ),
]
_TABLE_RULE = re.compile(r"\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?")
# Headers of a column that numbers the rows. Under "#" every number is a row
# number. "No" can also mean the answer no, so a column headed "No" or "No." is
# taken to number the rows only while its cells count 1, 2, 3.
_HASH_HEADERS = frozenset({"#"})
_PERCENT_HEADER = re.compile(r"%|percent|pct", re.I)
_COUNTING_HEADERS = frozenset({"no", "no."})
# A number in a column that one of these heads is a label, as it is after the word: version 2.1.
_VERSION_HEADERS = frozenset({"version", "section"})
# So is a whole number in a column that one of these heads: seed 42.
_LABEL_HEADERS = frozenset({"seed", "fold", "epoch", "layer"})
# These can head results as well, such as the steps and the tasks that an agent got right, a mean
# over classes, or the seconds of a run. They label the rows only in the first column.
_FIRST_LABEL_TEXT = "step stage phase round iteration trial run experiment task class id"
_FIRST_LABEL_HEADERS = frozenset(_FIRST_LABEL_TEXT.split())
# Beside this one, ID stands for in distribution.
_OUT_OF_DISTRIBUTION = re.compile(r"\bOOD\b", re.I)
# A table cell that holds only a count, without the marks of bold text and formulas in it:
# 7, 4/9, or 4 (21%).
_COUNT_CELL = re.compile(r"\d+(?:\s*/\s*\d+)?(?:\s*\([^()]*\))?")
_MARKS = re.compile(r"[*_$~{}]|\\[a-z]+(?=\{)")

_MINUS = "-" + MINUS_SIGN + EN_DASH
_THIN_SPACE = "[\u00a0\u2009\u202f]"  # or a no-break space
# 12,345, in a formula also 12{,}345 and 12\,345, and 12 345 with a thin space.
_NUMBER = re.compile(
    rf"(?P<sign>[+{re.escape(_MINUS)}])?"
    rf"(?:(?P<int>\d{{1,3}}(?P<gap>,|\{{,\}}|\\,|{_THIN_SPACE})\d{{3}}(?:(?P=gap)\d{{3}}){{0,5}}"
    r"(?!\d|(?P=gap)\d)|\d+)(?:\.(?P<frac>\d+))?|\.(?P<onlyfrac>\d+))"
    rf"(?:[eE](?P<exp>[+\-{MINUS_SIGN}]?\d+)(?!\w|\.\d))?"
)
_NOT_DIGITS = re.compile(r"\D+")
# Bold text or a formula can end between a number and its percent sign, and so can a tag,
# which is blank by now: **92.3**%, $92.3$%, $\mathbf{92.3}\%$, <b>92.3</b>%.
_PERCENT = re.compile(r"[*_$})]{0,4}\s{0,9}%|(?:\s+|-)per\s?cent\b|\s?pct\b", re.I)
# 4.1 percentage points: the results file can have 4.1 or 0.041.
_POINTS = re.compile(r"[ \t\-]{0,2}(?:percentage[ \t\-]points?|points?|pts?|ppt?)\b", re.I)
# The name before an @, which a number can end: recall@10, F1@5. In 0.81@0.5 there is none.
_NAME_WITH_AT = re.compile(r"[A-Za-z]\w*[)*_]*@$")
# The thresholds that the mAP of a detector is averaged over: 0.5:0.95, .50:.05:.95, mAP50:95.
_IOU_RANGE = re.compile(
    r"(?:(?<![\d.])0?\.50?(?::0?\.05)?:0?\.95|(?<=[Aa][Pp])(?:@|\$?_)?[\[{]?50:95)(?![\d%]|\.\d)"
)
# The index of a name in a formula: AP$_{50}$, F_{0.5}, \mathrm{AP}_{75}. In 0.93_{0.02} it is an
# error, and in \uparrow_{2.3} a change. Then a threshold after an @, as in mAP@IoU=0.5. In
# Recall@K=0.62 it is the result, and so it is in MAP@R=0.62, which is the name of a metric.
_IN_NAME = re.compile(
    r"(?:(?<![\w.\\])[A-Za-z]\w*|\\(?!(?:[a-z]*arrow|pm|mp|[a-z]*triangle[a-z]*)(?![a-z]))[A-Za-z]+)"
    r"[})]{0,3}\$?_\{$"
    r"|@(?:[tgdc]?IoU|OKS|FPPI|FM?R|F[PN]R|T[PN]R|F[AR]R|FDR|TAR|EER|thr|thresh|threshold|tau"
    r"|alpha|eps|rec|recall|prec|precision|sens|sensitivity|spec|specificity|conf|confidence"
    r"|cov|coverage)=$",
    re.I,
)
# How many of something it looks at is a whole number: Recall@K=10, NDCG@top=5.
_AT_COUNT = re.compile(r"@(?:[kn]|top-?[kn]?|rank|epochs?|steps?|iters?|shots?|samples?)=$", re.I)
# What is between the two numbers of a range, 10-20% or 10 to 20%, and before an error.
_BETWEEN = re.compile(
    rf"[*_$]{{0,3}}(?:(?P<dash>[\-{EN_DASH}{MINUS_SIGN}])|[ \t]{{1,2}}to[ \t]{{1,2}}"
    rf"|[ \t]{{0,2}}\$?(?:\+/[\-{MINUS_SIGN}]|{PLUS_MINUS}|\\pm)\$?[ \t]{{0,2}})[*_$]{{0,3}}"
)
_RATIO_SIGN = re.compile(rf"(?:[xX{TIMES}]|\\times)$")
_EQUATIONS = frozenset({"eq", "eqs", "equation", "equations"})
_CURRENCY = frozenset("$\N{EURO SIGN}\N{POUND SIGN}\N{YEN SIGN}")
# After a percentage these make it the level of an interval: 95% CI, 95% bootstrap CI.
_LEVEL_OF = re.compile(
    r"[ \t\-]{0,2}(?:(?:bootstrap(?:ped)?|percentile|normal|exact|Wilson|binomial|score|posterior"
    r"|two-sided|one-sided|paired|Student(?:'s)?[ \-]t|t-based|Clopper-Pearson|BCa)[ \t]{1,2}){0,2}"
    r"(?:CIs?|HDIs?|(?:(?:confidence|credible|credibility|prediction)[ \t]{1,2})?intervals?"
    r"|confidence[ \t]{1,2}(?:levels?|bounds?|limits?|bands?|regions?))\b"
    # The CI of a "97% CI pass rate" is where the tests run.
    r"(?![ \t]{1,2}(?:pass|success|fail|green|build|job|run|check|pipeline|status))",
    re.I,
)
# In a formula the sign is written \%, and a thin space can come before it.
_TEX_PERCENT = re.compile(r"(?:\\[,;:! ])?\\(?=%)")
# A command of TeX that a number ends: \approx0.97, \mathbf 0.9. But log10 is a name.
_TEX_COMMAND = re.compile(r"\\(?!log$)[A-Za-z]+$")
# And those that can come before a sign. After others, a - is a subtraction: \mu-1.96\sigma.
_TEX_RELATION = re.compile(
    r"\\(?:approx|sim(?:eq)?|cong|[lg]eq?|[lg]t|ll|gg|neq?|equiv|propto|in|to|pm|q?quad|[Dd]elta"
    r"|(?:long)?(?:left|right|up|down)arrow)$",
    re.I,
)
# A ratio in a formula, or with only its sign in one: $3\times$, 3$\times$. Not a product.
_TEX_TIMES = re.compile(r"[ \t]?\$?[ \t]?\\times(?![ \t]*[A-Za-z+\-]|[ \t]*\$?[ \t]*[\d.\\{])")
# Greek letters stand for quantities, so a number after one is its value: \u03c30.02. But \u03c0 is
# a number itself, and \u03c00.5 is the name of a model.
_GREEK = re.compile("[\u0370-\u03bf\u03c1-\u03ff]")
# The base of a power: 10^-4, 2^{10}, and 12^{th}. In 97^* and 97^{a} the ^ starts a mark, and
# in 93^{+2} an error.
_POWER = re.compile(
    rf"\^[ \t]*[{{(]?[ \t]*(?:[\-{MINUS_SIGN}]?[ \t]*\d|(?:\\[a-z]+\{{)?(?:st|nd|rd|th)\b)"
)
_POWER_OF_TEN = re.compile(r"\^[ \t]*[{(]?[ \t]*\+?[ \t]*[A-Za-z\d]")  # 10^n, 10^{+3}
_SUFFIX = re.compile(rf"[A-Za-z{MICRO}{MU}{TIMES}]+")
_COMPARISON = "(?:>=|<=|==|~=|>|<|\N{GREATER-THAN OR EQUAL TO}|\N{LESS-THAN OR EQUAL TO})"
_WORD_BEFORE = re.compile(rf"([A-Za-z{SECTION}]+)\.?[ \t]{{0,2}}(?:{_COMPARISON}[ \t]{{0,2}})?$")
# Suffixes that give a model's or a memory's size: 8B, 405b, 300M, 80GB.
_SIZE_SUFFIXES = frozenset({"B", "b", "M", "GB", "G"})
# The word before a size in brackets: gpt-oss (20B), **ViT-S** (22M), A100 (80GB).
_BEFORE_SIZE = re.compile(r"([\w.\-]+)[*_)\]]*[ \t]{0,2}\($")
_NAME_BEFORE = re.compile(r"([A-Za-z][\w.\-]*)[ \t]{1,2}$")
# What a model has or needs is not its name: FLOPs (300M), MACs (12M).
_COSTS = re.compile(r"[KMGTB]?(?:FLOPs?|MACs?|OPs?)|M-?Adds?|Mult-?Adds?", re.I)
# Hardware, whose memory can follow its name: A100 (80GB), RTX 4090 24GB.
_HARDWARE_TEXT = """
a10 a10g a16 a30 a40 a100 a800 a2000 a4000 a5000 a6000 h20 h100 h200 h800 b100 b200 b300
v100 v100s p4 p40 p100 k80 t4 l4 l40 l40s m1 m2 m3 m4 m5 mi100 mi210 mi250 mi250x mi300
mi300a mi300x mi325x mi355x gh200 gb200 gaudi2 gaudi3
"""
_HARDWARE = (
    rf"(?:(?:{'|'.join(sorted(_HARDWARE_TEXT.split(), key=len, reverse=True))})(?:-[A-Za-z]\w*)*"
    r"|(?:RTX|GTX)[ \t]?\d{3,4}(?:[ \t]?(?:Ti|Super|Ada))?)"
)
_FORM = r"(?:[ \t\-](?:SXM\d?|PCIe|OAM|NVL\d*)\b)?"  # H100 SXM5 80GB, A100 80GB PCIe
_HARDWARE_BEFORE = re.compile(
    rf"(?<![A-Za-z0-9.])(?:\d{{1,3}}[x{TIMES}])?{_HARDWARE}s?{_FORM}[*_)\]]*[ \t]{{0,2}}\(?$", re.I
)
# A number of devices: 8x H100 GPUs, 8x H100s, and on 8x H100. Without such an ending and such a
# word before it, it can be a ratio, as in "it was 3x A100 on this benchmark".
_MAKER = r"(?:(?:NVIDIA|AMD)[ \t])?(?:Tesla[ \t])?"
_DEVICE = (
    rf"{_MAKER}(?:{_HARDWARE}s?{_FORM}(?:[ \t\-]\d+[ \t]?GB)?{_FORM}|GPUs|TPUs|CPUs)(?![\w\-])"
)
_DEVICE_NOUN = (
    r"(?:(?:Tensor[ \t]Core[ \t])?GPUs?|TPUs?|accelerators?|cards?|nodes?|servers?|machines?"
    r"|instances?|clusters?|per[ \t](?:node|server|machine|host|worker|job|run))\b"
)
_DEVICES = re.compile(
    rf"[ \t]{{1,2}}(?:(?P<sure>{_DEVICE}[ \t]*{_DEVICE_NOUN}|{_MAKER}{_HARDWARE}s\b)"
    rf"|{_DEVICE}[ \t]*"
    r"(?=$|[.,;:()\]|&*+]|(?:and|or|with|for|on|in|at|to|via|using|over|per)\b))",
    re.I,
)
_USED = re.compile(
    r"(?:[(\[:|]|(?<![\w\-])(?:on|with|using|use[sd]?|across|via|needs?|requires?|an?|single))"
    rf"[ \t*_]*(?:\d{{1,5}}[x{TIMES}][ \t]{{0,2}}{_DEVICE}[ \t]*(?:{_DEVICE_NOUN}[ \t]*)?"
    rf"(?:,|&|\+|and\b|or\b)[ \t]*){{0,7}}(?:\d{{1,4}}[\-{EN_DASH}])?$",
    re.I,
)
_ADJACENT = re.compile(r"[\s*_)\]}%$]*")
# What may come before a sign for it to be a sign, and not a range or a hyphen. So may a
# space, an opening bracket or quotation mark, and a mathematical sign such as an arrow.
_BEFORE_SIGN = frozenset("|:,;*_\"'/$&^") | frozenset(
    "\N{EM DASH}\N{HORIZONTAL ELLIPSIS}\N{BULLET}\N{FULLWIDTH COMMA}\N{FULLWIDTH COLON}"
    "\N{FULLWIDTH SEMICOLON}\N{IDEOGRAPHIC COMMA}"
    "\N{GREEK CAPITAL LETTER DELTA}\N{GREEK SMALL LETTER DELTA}" + FULL_STOP
)
_OPENING_OR_MATHEMATICAL = ("Ps", "Pi", "Sm")
# The signs of Chinese and Japanese text, which are as wide as its characters.
_FULL_WIDTH = {
    "\N{FULLWIDTH PERCENT SIGN}": "%",
    "\N{FULLWIDTH PLUS SIGN}": "+",
    "\N{FULLWIDTH HYPHEN-MINUS}": "-",
}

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
# After a model name, a number such as 3.1 is a version only when the name goes on:
# Llama 3.1 8B, Llama 3.1 (8B), Claude 3.5 Sonnet, Gemini 2.5 Pro, Llama 3.1-8B.
# "Llama 7.2 beat Qwen 6.9" reports scores. "Claude Sonnet 4.5" puts the variant first.
_VARIANT_TEXT = """
sonnet opus haiku pro flash mini nano turbo instruct chat base coder code vision vl omni
max plus lite ultra large medium small preview exp experimental thinking reasoning
distill math scout maverick it hf
"""
VARIANT_WORDS = frozenset(_VARIANT_TEXT.split())
_NAME_GOES_ON = re.compile(
    r"-|[ \t]{1,2}(?:\(?\d+(?:\.\d+)?[ \t]?[BbMm]\b|(?:"
    + "|".join(sorted(VARIANT_WORDS, key=len, reverse=True))
    + r")\b)",
    re.I,
)
# Label words that number whole things. After one of them a number with a
# fraction is a value: "class 0.93", "no 15.2 point drop".
_WHOLE_TEXT = """
no class top seed seeds epoch layer layers gpu item trial round iteration fold folds
run runs page pages line lines issue pr
"""
WHOLE_ONLY = frozenset(_WHOLE_TEXT.split())
# These can have a number such as 2.1. Any other fraction after one is a value: step 0.45,
# task 72.6.
SUBNUMBERED = frozenset(("step", "steps", "stage", "phase", "part", "task"))
SUBNUMBERED |= frozenset(("experiment", "experiments", "algorithm"))
# The other label words, but for those below, name software. No version of it is this high, and
# neither is the second part of one that starts with 0. None has more than two decimals, and a
# whole one is below the second of these.
_ABOVE_VERSIONS = 30
_ABOVE_WHOLE_VERSIONS = 100
# A number with one of these units is a time or a rate, so it is a value after a label word
# as well: JAX 31.7 s, step 45 ms, vLLM 1532 TPS. So is a size with a fraction.
_TIME_OR_RATE = re.compile(
    r"[ \t]?(?:(?:ms|us|ns|s|m?secs?|(?:milli|micro|nano)?seconds?|mins|minutes?|h|hrs?|hours?"
    rf"|days?|[{MICRO}{MU}]s|TPS|FPS|QPS|RPS|IOPS|tps|fps|qps|rps|[KMGTP]?(?:FLOPS|FLOP/s)"
    r"|[kMG]?Hz|[km]?Wh?|MWh?|[kMG]?J|[Ww]atts?|[Jj]oules?"
    r"|[A-Za-z]{1,20}(?:/|[ \t]per[ \t])(?:s|sec|second|min|minute|h|hour))\b"
    r"|min\b(?![ \t]+[A-Za-z]))"
)
_SIZE = re.compile(r"[ \t]?[KMGT]i?B\b")
_UNITS = (_TIME_OR_RATE, _SIZE, _POINTS)
# 37 \N{PLUS-MINUS SIGN} 4 is a mean over some runs, and labels no row.
_ERROR_AFTER = re.compile(
    rf"[*_$]{{0,3}}[ \t]{{0,2}}\(?\$?(?:\+/[\-{MINUS_SIGN}]|{PLUS_MINUS}|\\pm)"
)
# What a table has where a run gave no value: OOM/45.2, N/A/45.2.
_NO_VALUE = re.compile(r"(?<![\w/.\-])(?:OOM|N/?A|n/?a|NaN|nan)$")
# 1200 HTTP/1.1 requests per second
_PROTOCOL = re.compile(r"(?<![\w\-])https?$", re.I)
_PROTOCOL_VERSIONS = frozenset({"0.9", "1.0", "1.1", "2", "2.0", "3", "3.0"})
# What a result is of, between it and the slash before the next one: 92.1 EM/93.4 F1. A path
# such as release/2.5 can come after a number as well, but then other words lead to it, and one
# more comes after them. That is not so in 12.1k in/3.4k out. The tag of the result, which is
# blank by now, can be there too.
_NOT_ITS_NAME = (
    r"(?!(?:an?|and|as|at|by|for|from|in|into|is|of|on|onto|or|over|per|than|that|the|to|under"
    r"|using|via|vs|was|were|when|while|with|within|without)(?![\w\-]|$))"
)
# But in "12 issues: django/11099" and "12 issues (django/11099)" something else begins.
_ITS_NAME = rf"{_NOT_ITS_NAME}[^\W\d_][^\s/:,;|()\[\]{{}}<]*"
_OF_A_RESULT = re.compile(
    rf"[*_$]{{0,3}}[ \t]{{1,{_LOOK_AHEAD}}}{_ITS_NAME}(?:[ \t]{{1,2}}{_ITS_NAME}){{0,2}}", re.I
)
# After such an ending the size of a patch, an image, a model or a memory is part of the name:
# 12 ViT-B/16 models, 81.2 Ti/16, Swin-Large/384, Llama-7B/13B, A10G/24GB. Any other whole number
# is one more result, as in 91 P/87 R/89 F1.
_VARIANT_ENDS = re.compile(
    rf"(?:(?<![A-Za-z\d])(?:[A-Za-z]|Ti|\d\w*)|-(?:tiny|small|base|large|huge|giant)|{_HARDWARE})$",
    re.I,
)
_VARIANT_SIZE = re.compile(
    r"(?:14|16|28|32|112|128|160|192|196|224|240|256|288|320|336|378|384|392|448|480|512|518"
    r"|560|640|768|896|1024)(?!\w|,\d)|\d+(?:[BM]|[ \t]?[KMGT]i?B)\b"
)
# But not after these: Fig. 3 h, an RTX 4090 hour.
_NAMED_TEXT = """
table tables tab figure figures fig figs section sections sec equation equations eq eqs
appendix chapter listing version line lines page pages issue pr no top
apache license licence attribution rtx gtx gpu
"""
_ALWAYS_LABELS = frozenset(_NAMED_TEXT.split()) | {SECTION}
# A count of these is not a year: 2000 examples, 2048 tokens.
_COUNT_NOUN_TEXT = """
examples samples images tokens steps epochs iterations items questions problems tasks prompts
queries documents docs sentences words pairs rows files users episodes trajectories games
instances points parameters params labels frames clips utterances hours minutes seconds
trials seeds gpus nodes updates batches characters chars lines tests cases models classes
categories records entries messages turns calls requests sequences videos articles
repositories repos commits functions solutions attempts submissions responses completions
pixels px dollars usd euros eur
generations rollouts demonstrations demos shots layers heads dimensions dims features
neurons experts agents environments levels patients participants annotators workers
"""
COUNT_NOUNS = frozenset(_COUNT_NOUN_TEXT.split())
# A number followed by one of these, maybe after a unit, is a change or a ratio:
# 20% fewer, 1.5 points higher, a 12% improvement, 30 seconds faster.
_CHANGE_TEXT = """
fewer more less lower higher smaller larger bigger greater faster slower better worse
shorter longer cheaper sooner earlier later improvement improvements increase increases
decrease decreases reduction reductions gain gains drop drops rise boost lift uplift speedup
speed-up slowdown jump decline
"""
CHANGE_WORDS = frozenset(_CHANGE_TEXT.split())
# These need a unit or a percent sign before them: 30 seconds faster, 20% faster, but not
# "reaches 0.80 faster than the baseline".
_NEEDS_UNIT = frozenset({"faster", "slower", "sooner", "earlier", "later"})
# So is a number right after one of these: rose by 0.4, up 3%.
_CHANGE_BEFORE = frozenset({"by", "up", "down"})
# And one after "of" and one of these: an improvement of 3.1 points.
_NOUN_TEXT = """
improvement improvements increase increases decrease decreases reduction reductions gain
gains drop drops rise boost lift uplift speedup slowdown jump decline
"""
_CHANGE_NOUNS = frozenset(_NOUN_TEXT.split())
# After x2 these say that it is a ratio. Without one it is a name, as x86 and x2 are.
_RATIO_WORDS = frozenset(
    ("faster", "slower", "speedup", "speed-up", "slowdown", "smaller", "larger", "bigger")
) | frozenset(("cheaper", "fewer", "less", "more", "improvement", "reduction"))
# But after one of these words, "by" comes before a level or a setting: 0.81, followed by
# 0.74 for the baseline.
_BY_TEXT = """
followed preceded accompanied led topped headed trailed given divided multiplied scaled
weighted bounded capped limited clipped measured evidenced shown indicated confirmed
supported achieved obtained reached produced reported represented denoted described
explained computed set replaced
"""
_NOT_A_CHANGE_BY = frozenset(_BY_TEXT.split())
# Nor is a number of people after "by": judged by 12 annotators, by 25 expert raters.
_BY_PEOPLE = re.compile(
    r"[ \t]{1,2}(?:[A-Za-z\-]+[ \t]{1,2})?(?:annotators|raters|judges|graders|labell?ers"
    r"|reviewers|evaluators|experts|people|persons|participants|students|workers|users|humans"
    r"|authors|researchers|teams|groups)\b",
    re.I,
)
# And after one of these, "up" does not say that something rose: takes up 12 GB.
_UP_TEXT = """
take takes took taken taking use uses used using make makes made making end ends ended
ending fill fills filled filling eat eats ate eaten eating
"""
_NOT_A_CHANGE_UP = frozenset(_UP_TEXT.split())
_GRID_BEFORE = re.compile(r"(?<![\w.,])\d+[ \t]by[ \t]$")  # 32 by 32
_CHANGE_UNIT = (
    r"(?:percentage[ \t]+)?(?:points?|pts|pp|times|seconds?|secs?|s|ms|minutes?|mins?|hours?"
    r"|hrs?|h|days?|[kKMGT]i?B|tokens?|steps?|epochs?|samples?|examples?|items?|errors?)"
)
_CHANGE_AFTER = re.compile(
    rf"[ \t]{{1,2}}(?:(?P<unit>{_CHANGE_UNIT})[ \t]{{1,2}})?(?P<word>[A-Za-z]+(?:-up)?)"
)
# With a hyphen before the unit: a 12-point gain, a 25-fold speedup, a 45-second reduction. A
# 30-day drop has another size.
_JOINED_UNIT = re.compile(
    r"-(?:(?P<points>(?:percentage[ \t\-])?points?|pts?|pp)|fold|seconds?|secs?|s|ms|minutes?"
    r"|mins?|hours?|hrs?|h|tokens?|[KMGT]i?B)(?![\w\-])"
)
_WORDS_AFTER = re.compile(r"(?:[ \t]{1,2}[A-Za-z][\w\-]*){1,3}")
# These points are no difference: a 10-point Likert scale, 11-point interpolated precision.
_SCALE_TEXT = """
scale scales likert rubric rubrics system font fonts grid grids fft dft stencil interpolated
interpolation cloud clouds checklist plan dataset sample samples subset set window moving
series curve
"""
_SCALES = frozenset(_SCALE_TEXT.split())
# In "a 10-fold speed improvement" another word comes between.
_JOINED_NOUNS = frozenset(
    ("improvement", "increase", "decrease", "reduction", "gain", "drop", "boost", "speedup")
) | frozenset(("speed-up", "slowdown", "saving", "savings"))
_CROSS_VALIDATION = re.compile(r"cvs?|cross|(?:cross-?)?validat\w*|stratified")
# What can follow a whole measure: cut by 10-fold in all runs, by 10-fold compared to ours.
_GOES_ON_TEXT = """
in on at for from to with without over under across against and or but when while after than
compared relative versus vs using through
"""
_GOES_ON = frozenset(_GOES_ON_TEXT.split())
# The number before one of these verbs is a level: a loss of 2.31 drops sharply to 1.05.
_LEVEL_AFTER = re.compile(
    r"[ \t]{1,2}(?:drops|increases|decreases)[ \t]{1,2}(?:(?:[a-z]+ly|further)[ \t]{1,2})?"
    r"(?:to|by|from|as|when|until)\b",
    re.I,
)
_NEXT_WORD = re.compile(r"[ \t]{1,2}([A-Za-z]+)")
SCALES = {"k": 10**3, "K": 10**3, "M": 10**6, "B": 10**9}
_SCALE_WORDS = {"thousand": 10**3, "million": 10**6, "billion": 10**9, "trillion": 10**12}
_SCALE_WORD = re.compile(r"[ \t]{1,2}(" + "|".join(_SCALE_WORDS) + r")\b", re.I)

# Skip reasons. A "soft" one is checked after all when a tag directly follows the number.
SOFT_SKIPS = frozenset({"small-integer", "year"})
# With these the tag has to have a name. It says which value the number is, as in
# epoch 10 [run:3fa9c1d2a0b4#best_epoch]. Without one, "Table 2 [run:3fa9c1d2a0b4]" can cite
# the run for the whole table.
NAMED_SKIPS = frozenset({"heading-number", "label", "reference", "row-number"})


@dataclass
class Citation:
    """A ``[run:...]`` tag in the text.

    ``name`` is all that follows the #. ``key`` and ``rev`` are its two parts if what
    follows the last @ in it is a commit. Only the receipt can tell whether it is.
    """

    receipt: str
    key: str | None
    rev: str | None
    start: int
    end: int
    text: str
    name: str | None = None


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
    points: bool = False  # 4.1 points, which can be percentage points
    scale: int = 1
    scale_word: str = ""  # million, in 7.3 million
    signed: bool = False
    # Written as a change or a ratio: +3.1, 2x, 20% fewer, rose by 0.4, a drop of 2%.
    change: bool = False
    plus_only: bool = False  # only because of its plus sign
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
    # A block or comment that runs to the end of the file. Nothing after its
    # start was read, so check --strict fails on it.
    unclosed: list[str] = field(default_factory=list)
    # The tags that no number was found for, each with its line.
    idle: list[tuple[int, Citation]] = field(default_factory=list)
    # Is there a tag, a whole one or one that is cut off, or a comment that names a run?
    cites: bool = False


@dataclass
class _Fence:
    """A code block that is open."""

    marker: str
    line: int
    quotes: int  # how many quotes it is in
    column: int  # where the text of the list item starts that it is in, or 0
    left: int = 0  # the first line in it that is not indented like that text


@dataclass
class _State:
    off: bool = False
    ignore_next: bool = False
    default_run: str | None = None
    claim: str | None = None
    fence: _Fence | None = None
    raw_html: str | None = None
    raw_html_line: int = 0
    in_comment: bool = False
    comment_line: int = 0
    table: int | None = None  # how many quotes the open table is in
    percent_columns: frozenset[int] = frozenset()
    # Column -> the row number it should hold next, or None for a "#" column.
    index_columns: dict[int, int | None] = field(default_factory=dict)
    label_columns: dict[int, str] = field(default_factory=dict)  # each with its title
    paragraph: bool = False  # the line before is text of a paragraph
    item_text: int | None = None  # the column where the text of an open list item starts


def measurable(value: Decimal) -> bool:
    """Is ``value`` a finite number of a size that results have?"""
    return value.is_finite() and abs(value.adjusted()) <= MAX_EXPONENT


def _blank(buffer: list[str], start: int, end: int) -> None:
    for index in range(max(start, 0), min(end, len(buffer))):
        buffer[index] = " "


def _blank_all(buffer: list[str], pattern: re.Pattern[str]) -> None:
    for match in pattern.finditer("".join(buffer)):
        _blank(buffer, match.start(), match.end())


def _label(written: str) -> str:
    """The label of a link as Markdown compares it with others."""
    return " ".join(written.split()).casefold()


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


def _strip_comments(
    buffer: list[str], code: list[tuple[int, int]], state: _State, line: int, notes: list[str]
) -> bool:
    """Blank out HTML comments and act on directives. Returns True if the line says ignore.

    ``code`` is where the line has inline code. A comment that is quoted there is text.
    """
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
    ahead = iter([*code, (len(text), len(text))])
    start, end = next(ahead)
    while (opened := text.find("<!--", position)) >= 0:
        while end <= opened:
            start, end = next(ahead)
        if start <= opened:
            position = end
            continue
        close = text.find("-->", opened + 2)  # <!--> is a whole comment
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


def _code_in(text: str, position: int = 0) -> list[tuple[int, int]]:
    """Where inline code starts and ends in the text of one paragraph.

    It starts with some backticks and ends at the next group of as many, which can be on a
    later line. Without such a group the backticks are text. So is the start of a comment that
    does not end in this paragraph, and it is noted here as well. A tag that goes on in the
    next line is too, because the lines are read one by one from here on.
    """
    groups: dict[int, deque[int]] = {}
    for group in _BACKTICKS.finditer(text, position):
        groups.setdefault(len(group.group()), deque()).append(group.start())
    code: list[tuple[int, int]] = []
    last_close = text.rfind("-->")
    while (found := _BEFORE_CODE.search(text, position)) is not None:
        start, position = found.span()
        if found.group() == "<!--":
            if last_close < start + 2:
                code.append((start, position))
            else:
                position = text.find("-->", start + 2) + 3
        elif found.group()[0] == "`":
            ends = groups.get(position - start, deque())
            while ends and ends[0] <= start:
                ends.popleft()
            if ends:
                position += ends[0] - start
                code.append((start, position))
        elif "\n" in found.group():
            code.append((start, position))
    return code


def _split_cells(line: str) -> list[tuple[int, int]]:
    """Column spans of a pipe-table row, as (start, end) offsets.

    The marks of a quote or of a list item before the row are no cell.
    """
    lead = _ITEM.match(line) or _LEAD.match(line)
    start = lead.end() if lead else 0
    text = " " * start + line[start:].replace("\\|", "  ")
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


def _as_in_english(char: str) -> str:
    """``char`` as the rules for numbers need it: a full stop for a letter of some scripts.

    Chinese, Japanese and others have no capital letters, and most of them have no spaces
    between words. A number directly after such a letter is one after a word. Without this it
    would be a part of a name, as in F1.
    """
    category = unicodedata.category(char)
    if category in ("Lo", "Lm", "Mc") or (category == "Mn" and not _ACCENT.match(char)):
        return FULL_STOP
    return _FULL_WIDTH.get(char, char)


def _is_sign(text: str, index: int) -> bool:
    """Is the + or - at ``index`` a sign, and not a range, a hyphen or a part of +/-?"""
    before = _char(text, index - 1)
    if before == "/" and _char(text, index - 2) == "+":
        return False
    if before.isspace() or before in _BEFORE_SIGN:
        return True
    if before.isalpha():
        return _TEX_RELATION.search(text, max(0, index - _LOOK_BEHIND), index) is not None
    return before != "+" and unicodedata.category(before) in _OPENING_OR_MATHEMATICAL


def _joined(masked: str, index: int) -> bool:
    """Does a name go on at ``index``, as in F1 and fp16? A letter comes before it then.

    A command of TeX ends where a number starts, unless that is the second one of a product,
    as in 3\\times10^{-4} and 224\\times224.
    """
    before = _char(masked, index - 1)
    if not before.isalpha() or _GREEK.match(before):
        return False
    command = _TEX_COMMAND.search(masked, max(0, index - _LOOK_BEHIND), index)
    return command is None or (
        command.group() == r"\times" and _char(masked, command.start() - 1).isdigit()
    )


def _is_model_size(masked: str, start: int, suffix: str) -> bool:
    """Does a size in brackets follow a name: Qwen (4B), ViT-S (22M), Llama 3.1 (8B)?

    In "less memory (12.5GB)", "batch size 64 (300M)" and "more tokens (97M)" it does not.
    """
    if suffix[0] == "G":
        return _HARDWARE_BEFORE.search(masked, max(0, start - _LOOK_BEHIND), start) is not None
    found = _BEFORE_SIZE.search(masked, max(0, start - _LOOK_BEHIND), start)
    if found is not None and not any(char.isalpha() for char in found.group(1)):
        found = _NAME_BEFORE.search(masked, max(0, start - _LOOK_BEHIND), found.start(1))
    if found is None or found.group(1).lower() in COUNT_NOUNS or _COSTS.fullmatch(found.group(1)):
        return False
    word = found.group(1)
    if any(char.isdigit() for char in word):
        return True
    parts = re.split(r"[\-_.]", word.lower())
    if not (MODEL_WORDS | VARIANT_WORDS).isdisjoint(parts):
        return True
    if any(model in word.lower() for model in MODEL_WORDS if len(model) > 3):
        return True  # embeddinggemma
    return sum(char.isupper() for char in word) >= (2 if suffix == "M" else 1)


def _unit_of_number(text: str, end: int) -> bool:
    """Are the letters that end at ``end`` a unit right after a number, as in 2x or 100s?"""
    index = end
    while index > 0 and text[index - 1].isalpha():
        index -= 1
    return index < end and _char(text, index - 1).isdigit()


def _in_path(masked: str, start: int, end: int, fraction: str, found: list[Number]) -> bool:
    """Is a number after a letter and a slash part of a name, as in django/37057?

    It is not in 12ms/45ms, 92.1 EM/93.4 F1 and OOM/45.2. There it is the next of some results.
    """
    slash = start - 1
    protocol = _PROTOCOL.search(masked, max(0, slash - _LOOK_BEHIND), slash)
    if protocol is not None and masked[start:end] in _PROTOCOL_VERSIONS:
        return True
    if any(form.match(masked, end, end + _LOOK_AHEAD) for form in (_PERCENT, _TIME_OR_RATE)):
        return False
    if _NO_VALUE.search(masked, max(0, slash - _LOOK_BEHIND), slash):
        return False
    if not found:
        return True
    if found[-1].skip not in ("identifier", "label"):  # as in Llama-2 7B/13B and 71.0 GSM8K/99.9
        unit = masked[found[-1].end : slash]
        if not unit or unit.isalpha() or any(form.fullmatch(unit) for form in _UNITS):
            return False
    for result in reversed(found):
        if slash - result.end > _LOOK_AHEAD:
            break
        if result.skip in (None, "small-integer"):
            name = _OF_A_RESULT.fullmatch(masked, result.end, slash)
            if name is None:
                return True
            if fraction or _VARIANT_ENDS.search(name.group()) is None:
                return False
            return _VARIANT_SIZE.match(masked, start) is not None
    return True


def _counts_devices(masked: str, start: int, end: int) -> bool:
    """Is a whole number with an x a number of devices, and not a ratio?"""
    devices = _DEVICES.match(masked, end, end + _LOOK_AHEAD)
    if devices is None or devices.group("sure"):
        return devices is not None
    return _USED.search(masked, max(0, start - _LOOK_BEHIND), start) is not None


def _looks_like_version(value: Decimal, fraction: str) -> bool:
    """1 to 19 with at most one decimal place: the 3.5 in Claude 3.5, the 2 in Llama 2."""
    return len(fraction) <= 1 and 1 <= value < 20


def _word_before(masked: str, start: int) -> tuple[str, int]:
    """The word directly in front of position ``start``, lowercased, and where it starts."""
    low = max(0, start - _LOOK_BEHIND)
    word = _WORD_BEFORE.search(masked, low, start)
    if word is None:
        return "", start
    if word.start() == low and low > 0 and _char(masked, low - 1).isalpha():
        return "", start  # a word longer than the window; no label word is that long
    return word.group(1).lower(), word.start()


def _joined_change(masked: str, end: int) -> bool | None:
    """Does the unit joined to a number make it a change: a 12-point accuracy gain?

    None if that depends on the words before it, as in "cut by 10-fold".
    """
    unit = _JOINED_UNIT.match(masked, end, end + _LOOK_AHEAD)
    if unit is None:
        return False
    following = _WORDS_AFTER.match(masked, unit.end(), end + _LOOK_AHEAD)
    words = following.group().lower().split() if following else []
    if words and words[0] in CHANGE_WORDS:
        return True
    if unit.group("points"):
        return _SCALES.isdisjoint(words)
    if any(_CROSS_VALIDATION.fullmatch(word) for word in words):
        return False
    if words and words[0] not in _GOES_ON:
        return not _JOINED_NOUNS.isdisjoint(words)
    return None


def _reads_as_change(masked: str, start: int, end: int, percent: bool) -> bool:
    """Do the words around a number say that it is a change: 20% fewer, rose by 0.4?"""
    if _char(masked, end) == "-" and _char(masked, end + 1).isalpha():
        joined = _joined_change(masked, end)
        if joined is not None:
            return joined
    following = _CHANGE_AFTER.match(masked, end, end + _LOOK_AHEAD)
    if following is not None and following.group("word").lower() in CHANGE_WORDS:
        sized = percent or following.group("unit")
        if sized or following.group("word").lower() not in _NEEDS_UNIT:
            return _LEVEL_AFTER.match(masked, end, end + _LOOK_AHEAD) is None
    word, word_start = _word_before(masked, start)
    if word == "of":
        return _word_before(masked, word_start)[0] in _CHANGE_NOUNS
    if word not in _CHANGE_BEFORE:
        return False
    earlier = _word_before(masked, word_start)[0]
    if word != "by":
        return not (word == "up" and earlier in _NOT_A_CHANGE_UP)
    whole = masked[start:end].isdigit()
    if whole and _GRID_BEFORE.search(masked, max(0, start - 16), start):
        return False
    if whole and _BY_PEOPLE.match(masked, end, end + _LOOK_AHEAD):
        return False
    return earlier not in _NOT_A_CHANGE_BY


def _is_value_after(name: str, value: Decimal, fraction: str, rest: str) -> bool:
    """Is the number after this label word a value all the same: class 0.93, JAX 31.7 s?"""
    if fraction and name in WHOLE_ONLY:
        return True
    if fraction and name in SUBNUMBERED and not _looks_like_version(value, fraction):
        return True
    if name in _ALWAYS_LABELS:
        return False
    if fraction and (value >= _ABOVE_VERSIONS or len(fraction) > 2):
        return True
    if fraction and value < 1 and int(fraction) >= _ABOVE_VERSIONS:
        return True
    if value >= _ABOVE_WHOLE_VERSIONS and name not in WHOLE_ONLY | SUBNUMBERED:
        return True
    return _TIME_OR_RATE.match(rest) is not None or (
        bool(fraction) and _SIZE.match(rest) is not None
    )


def _labels_row(number: Number, masked: str, cell_start: int, title: str) -> bool:
    """Is this number, in a column that this label word heads, the label of its row?"""
    fraction = number.text.partition(".")[2]
    if number.skip not in (None, "small-integer", "year") or number.signed or number.percent:
        return False
    if number.change or (fraction and title not in _VERSION_HEADERS):
        return False
    if title == "section" and (
        number.scale != 1 or not _looks_like_version(number.value, fraction)
    ):
        return False  # 0.93, 64.5 and 9k are results for the sections of documents
    if _MARKS.sub("", masked[cell_start : number.start]).strip():
        return False  # it is not what the cell starts with
    rest = masked[number.end : number.end + _LOOK_AHEAD]
    return not any(form.match(rest) for form in (*_UNITS, _ERROR_AFTER))


def _is_ratio_after_x(masked: str, start: int, end: int, fraction: str) -> bool:
    """Is there an x right before this number that makes it a ratio: x3.5, x2 faster?"""
    if _char(masked, start - 1) not in ("x", "X", TIMES):
        return False
    before = _char(masked, start - 2)
    if before.isalnum() or before in "_-./":
        return False
    following = _CHANGE_AFTER.match(masked, end, end + _LOOK_AHEAD)
    return bool(fraction) or (
        following is not None and following.group("word").lower() in _RATIO_WORDS
    )


def _follows_name(masked: str, previous: Number, start: int, suffix: str) -> bool:
    """Is a size the rest of a name: Qwen2.5 7B, Llama 3.1 405b, H100 80GB? Not fp16 12GB."""
    if suffix[0] == "G":
        return _HARDWARE_BEFORE.search(masked, max(0, start - _LOOK_BEHIND), start) is not None
    return previous.skip == "identifier" or _word_before(masked, previous.start)[0] in MODEL_WORDS


def _share(found: list[Number], masked: str) -> None:
    """Give both numbers of a range what only one of them shows, and a number with an error too.

    The percent sign comes once in "92.3 ± 0.3%" and in "10-20%", and is meant for both. So
    are the words in "10-20% fewer" and "by 10-20%". But "by 0.4 to 0.93" ends in a level.
    """
    for first, second in reversed(list(pairwise(found))):
        between = _BETWEEN.fullmatch(masked, first.end, second.start)
        if between is None or first.skip not in (None, "small-integer"):
            continue
        if second.percent and not first.percent and first.scale == 1:
            if second.skip not in (None, "label"):
                continue
            first.percent, first.skip = True, second.skip  # 5-95% CI
        if second.change and not second.plus_only:
            first.change, first.plus_only = True, False
            if second.skip is None and _RATIO_SIGN.search(second.text):
                first.skip = None  # 2-3x faster
        elif first.change and not first.plus_only and between.group("dash"):
            second.change, second.plus_only = True, False


def _tokens(masked: str, original: str, line: int) -> list[Number]:
    found: list[Number] = []
    source = original.strip()
    heading = _HEADING_NUMBER.match(masked)
    in_range = {at for found in _IOU_RANGE.finditer(masked) for at in range(*found.span())}
    for match in _NUMBER.finditer(masked):
        sign = match.group("sign")
        start = match.start()
        end = match.end()
        skip: str | None = None
        signed = False

        if sign:
            before_sign = _char(masked, start - 1)
            if _is_sign(masked, start):
                signed = True
            else:
                # "ResNet-50" is a name. "0.91-0.93", "2x-3x" and "100s\N{EN DASH}300s" are
                # ranges. Neither is a sign.
                if before_sign.isalpha() and sign == "-" and not _unit_of_number(masked, start):
                    skip = "identifier"
                start += 1
        before = _char(masked, start - 1)
        two_before = _char(masked, start - 2)
        fraction = match.group("frac") or match.group("onlyfrac") or ""
        multiplier = not sign and _is_ratio_after_x(masked, start, end, fraction)
        if multiplier:
            start -= 1
        elif skip is None:
            if (
                _joined(masked, start)
                or (before == "_" and two_before.isalnum())
                or (
                    before == "/"
                    and two_before.isalpha()
                    and _in_path(masked, start, end, fraction, found)
                )
                or (
                    before == "@"
                    and _NAME_WITH_AT.search(masked, max(0, start - _LOOK_BEHIND), start)
                )
                or (
                    before in "{="
                    and not signed
                    and _IN_NAME.search(masked, max(0, start - _LOOK_BEHIND), start)
                )
                or (
                    before == "="
                    and not (fraction or _PERCENT.match(masked, end, end + _LOOK_AHEAD))
                    and _AT_COUNT.search(masked, max(0, start - _LOOK_BEHIND), start)
                )
                or start in in_range
            ):
                # F1, fp16, seed_3, AP_{50}, django/37057, recall@10, mAP@0.5:0.95, mAP@IoU=0.5,
                # Recall@K=10
                skip = "identifier"
            elif before == "#":
                skip = "reference"
            elif (before == "^" or (before in "{(" and two_before == "^")) and (
                sign != "+" or (found and found[-1].skip == "exponent")
            ):
                skip = "exponent"  # but not in 0.97^{+0.01}, where it is an error

        integer = _NOT_DIGITS.sub("", match.group("int") or "")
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
        scale_word = ""
        unit = False
        tail = masked[end : end + _LOOK_AHEAD]
        points = _POINTS.match(tail) is not None
        percent_match = _PERCENT.match(tail)
        times_match = _TEX_TIMES.match(tail)
        suffix_match = _SUFFIX.match(tail)
        scale_match = _SCALE_WORD.match(tail)
        if percent_match:
            percent = True
            end += percent_match.end()
        elif times_match:
            multiplier = True
            end += times_match.end()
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
        elif scale_match:
            scale_word = scale_match.group(1).lower()
            scale = _SCALE_WORDS[scale_word]
            end += scale_match.end()
        elif tail[:1] == "-" and tail[1:2].isalpha() and not fraction:
            if not _reads_as_change(masked, start, end, percent):
                skip = skip or "compound"  # 3-layer, 10-shot, 10-fold cross-validation
        elif not fraction and (
            _POWER.match(tail) or (integer == "10" and _POWER_OF_TEN.match(tail))
        ):
            skip = skip or "exponent"

        suffix = suffix_match.group() if suffix_match is not None else ""
        # 22.5 GB is what something needs, and 24 GB can be what a GPU has.
        sized = suffix in _SIZE_SUFFIXES and not (fraction and suffix[0] == "G")
        if skip is None and not signed and not percent and not multiplier:
            # The rest of a name: Qwen2.5-7B and Llama-2-13B after a hyphen, Llama 3.1 405b
            # and H100 80GB after a space, and a size alone in brackets, as in Qwen3 (4B).
            previous = found[-1] if found else None
            if previous is not None and previous.skip in ("identifier", "label"):
                gap = masked[previous.end : start]
                if gap == "-" or (
                    sized
                    and gap in (" ", "  ", "\t")
                    and _follows_name(masked, previous, start, suffix)
                ):
                    skip = "identifier"
            if (
                skip is None
                and sized
                and _char(masked, start - 1) == "("
                and _char(masked, match.end() + len(suffix)) == ")"
                and _is_model_size(masked, start, suffix)
            ):
                skip = "identifier"
        whole_ratio = multiplier and not (signed or fraction)
        if skip is None and whole_ratio and _counts_devices(masked, start, end):
            skip = "identifier"  # on 8x H100
        if skip is None and percent and _LEVEL_OF.match(masked, end, end + _LOOK_AHEAD):
            skip = "label"  # 95% CI
        if skip is None and heading is not None and start == heading.end(1) and not percent:
            skip = "heading-number"  # ## 3.1 Results
        if skip is None and not signed and not percent and not multiplier:
            name, name_start = _word_before(masked, start)
            if before == "(" and tail[:1] == ")":
                name = _word_before(masked, start - 1)[0]
                name = name if name in _EQUATIONS else ""  # Eq. (12)
            if name in LABEL_WORDS and not _is_value_after(name, value, fraction, tail):
                skip = "label"  # Table 2, Section 3.2, seed 42, but not class 0.93
            elif name in MODEL_WORDS and (
                sized
                or (
                    not match.group("exp")
                    and _looks_like_version(value, fraction)
                    and (
                        _NAME_GOES_ON.match(masked, end, end + _LOOK_AHEAD) is not None
                        or (
                            name in VARIANT_WORDS
                            and _word_before(masked, name_start)[0] in MODEL_WORDS
                        )
                    )
                )
            ):
                # Mistral 7B, Llama 3.1 8B, Claude Sonnet 4.5, but not Llama 7.2 or Sonnet 72.6
                skip = "label"

        worded = multiplier or _reads_as_change(masked, start, end, percent)
        plus = signed and sign == "+"

        bare = not (fraction or match.group("exp") or percent or signed or multiplier)
        if skip is None and bare and (scale == 1 or scale_word):
            whole = int(integer or "0")
            grouped = match.group("gap") is not None
            following = _NEXT_WORD.match(masked, end, end + _LOOK_AHEAD)
            counted = following is not None and following.group(1).lower() in COUNT_NOUNS
            if whole < 10:
                skip = "small-integer"
            elif (
                1900 <= whole <= 2100
                and not (grouped or unit or counted or scale_word)
                and before not in _CURRENCY  # $2000
                and _TIME_OR_RATE.match(tail) is None  # 1950 ms, 2000 tokens/s
                and _SIZE.match(tail) is None  # 2000 MB
            ):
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
                points=points,
                scale=scale,
                scale_word=scale_word,
                signed=signed,
                change=worded or plus,
                plus_only=plus and not worded,
                skip=skip,
                source=source,
            )
        )
    _share(found, masked)
    return found


def _split_name(name: str) -> tuple[str, str | None]:
    """What follows the # in a tag, as a name and a commit: ``accuracy@v1.0``."""
    key, _, rev = name.rpartition("@")
    if key.strip() and rev.strip() and len(rev.split()) == 1:
        return key.strip(), rev.strip()
    return name.strip(), None


def _mask_line(
    original: str, code: list[tuple[int, int]], item: bool, link: bool, labels: set[str]
) -> tuple[str, list[Citation], list[str]]:
    """Blank out everything on a line that is not prose, and collect its tags.

    ``code`` is where the line has inline code. ``item`` says whether a number with a full
    stop at the start is that of a list item, and ``link`` whether the line defines a link.
    ``labels`` are those of the links that the document defines.
    """
    buffer = list(original)
    for start, end in code:
        _blank(buffer, start, end)
    _blank_all(buffer, _TEX_PERCENT)
    text = "".join(buffer)
    if _FOOTNOTE_DEFINITION.match(text):
        _blank(buffer, 0, text.index("]:") + 2)
    elif link:
        _blank(buffer, 0, len(buffer))
    citations: list[Citation] = []
    for match in CITATION.finditer("".join(buffer)):
        name = match.group("name")
        if name is not None and not name.strip():
            continue  # nothing after the #, so it is reported as broken
        key, rev = _split_name(name) if name else (None, match.group("rev"))
        citations.append(
            Citation(
                receipt=match.group("id").lower(),
                key=key,
                rev=rev,
                start=match.start(),
                end=match.end(),
                text=match.group(),
                name=name.strip() if name else None,
            )
        )
        _blank(buffer, match.start(), match.end())
    broken: list[str] = []
    for match in _BROKEN_CITATION.finditer("".join(buffer)):
        broken.append(match.group())
        _blank(buffer, match.start(), match.end())
    for reference in _LINK_REFERENCE.finditer("".join(buffer)):
        if _label(reference.group("label")) in labels:
            _blank(buffer, reference.start(), reference.end())
    if not original.isascii():
        _blank_all(buffer, _DATE_THERE)
        buffer = [_as_in_english(char) for char in buffer]
    for pattern in (
        _LINK_TARGET,
        _FOOTNOTE_REFERENCE,
        _AUTOLINK,
        _HTML_SUBSCRIPT,
        _HTML_TAG,
        _HTML_SPACE,
        _URL,
        _EMAIL,
        _NUMERIC_REFERENCE,
    ):
        _blank_all(buffer, pattern)
    marker = _LIST_MARKER.match("".join(buffer)) if item else None
    if marker:
        _blank(buffer, marker.end(1), marker.end())
    for pattern in _NOT_PROSE:
        _blank_all(buffer, pattern)
    return "".join(buffer), citations, broken


def _bind(numbers: list[Number], citations: list[Citation], masked: str) -> list[Citation]:
    """Give each tag the numbers written before it, back to the previous tag.

    Both lists are in the order of the text, so one pass does it. Returns the tags that get
    no number.
    """
    position = 0
    idle = []
    for citation in sorted(citations, key=lambda item: item.start):
        used = False
        while position < len(numbers) and numbers[position].start < citation.start:
            number = numbers[position]
            position += 1
            soft = number.skip in SOFT_SKIPS or (citation.name and number.skip in NAMED_SKIPS)
            if soft and _ADJACENT.fullmatch(masked, number.end, citation.start):
                number.skip = None
            if number.skip is None:
                number.citation = citation
                used = True
        if not used:
            idle.append(citation)
    return idle


def _is_empty(line: str) -> bool:
    """Has a line no text? In a quote it can still have a > for each quote it is in."""
    return not line.replace(">", " ").strip()


def _after_lead(line: str, start: int = 0) -> int:
    """Where the text starts that comes after these spaces and quote marks."""
    lead = _LEAD.match(line, start)
    return lead.end() if lead else start


def _start_of_text(line: str) -> tuple[int, int, int]:
    """How many quotes a line is in, where its text starts, and how far that is indented."""
    start = _after_lead(line)
    quote = line.rfind(">", 0, start)
    margin = quote + 1 + (line[quote + 1 : quote + 2] == " ") if quote >= 0 else 0
    return line.count(">", 0, start), start, max(start - margin, 0)


def _indented_code(start: int, indent: int, state: _State) -> bool:
    """Is a line whose text starts there indented so far that it is code without a fence?"""
    return indent > 3 and (state.item_text is None or start > state.item_text + 3)


def _in_fence(line: str, fence: _Fence) -> bool:
    """Is this line still in the code block? If not, it is the line that closes the block."""
    _, start, indent = _start_of_text(line)
    marker = _FENCE.match(line, start)
    return not (
        marker is not None
        and marker.group()[0] == fence.marker[0]
        and len(marker.group()) >= len(fence.marker)
        and not line[marker.end() :].strip()
        and (indent <= 3 or start <= fence.column + 3)
    )


def _opens_fence(line: str, state: _State, number: int) -> _Fence | None:
    """The code block that starts on this line, if one does. It can be in a list or a quote."""
    _, start, indent = _start_of_text(line)
    item = marker = _ITEM.match(line)
    while marker is not None:  # - ```python, 2. - ``` and - > ```
        start = _after_lead(line, marker.end())
        marker = _ITEM.match(line, start)
    fence = _FENCE.match(line, start)
    if fence is None:
        return None
    if fence.group()[0] == "`" and "`" in line[fence.end() :]:
        return None  # ```json``` in a sentence is a code span, not the start of a block
    if item is not None:
        state.item_text = start
    elif _indented_code(start, indent, state):
        return None
    elif indent == 0:
        state.item_text = None  # the list has ended
    quotes = line.count(">", 0, start)
    return _Fence(fence.group(), number, quotes, min(start, state.item_text or 0))


def _not_like_its_item(fence: _Fence, end: int) -> str:
    """What to say about a code block in a list item that has a line outside the item.

    Markdown ends the block there. Often it is code that somebody forgot to indent. But the
    end of the block can be missing, and then what follows is text.
    """
    item = f"indented like the list item whose code block starts on line {fence.line}"
    if end == fence.left + 1:
        return f"line {fence.left} was read as code, but it is not {item}"
    return f"lines {fence.left} to {end - 1} were read as code, but the first of them is not {item}"


# A key of YAML at the start of a line, and what can start a line after one.
# One without quotation marks cannot start with a mark that has a meaning in YAML, such as the
# * of **Accuracy**: 0.99.
_YAML_KEY = re.compile(r"(?:[^\s:#'\"\-*&!|>%@`{}\[\],?][^\s:]*|\"[^\"]*\"|'[^']*')\s*:(?:\s|$)")
_YAML_REST = re.compile(r"[\s\]}]|-(?:\s|$)")


def _front_matter_end(lines: list[str]) -> int:
    """The index of the line that closes YAML front matter, or -1 when there is none.

    A report can start with a rule, and text between two rules is not front matter.
    """
    if not lines or lines[0].strip() != "---":
        return -1
    keys = False
    for index in range(1, len(lines)):
        text = lines[index]
        if text.strip() in ("---", "..."):
            return index
        if _YAML_KEY.match(text):
            keys = True
        elif text.strip() and text[0] != "#" and not (keys and _YAML_REST.match(text)):
            return -1
    return -1


def _starts_item(text: str, state: _State) -> bool:
    """Does a list item start on this line?

    In Markdown only one with the number 1 can start right after a line of a paragraph. So a
    "130." that a wrapped line starts with is a number, unless a list is open and this is
    its next item. Notes in ``state`` what that depends on for the line after this one.
    """
    item = _ITEM.match(text)
    lead = item.end("lead") if item else len(text) - len(text.lstrip(" \t>"))
    inside = state.item_text is not None and lead >= state.item_text
    in_text = state.paragraph and (inside or state.item_text is None)
    if item and in_text and item.group("number") not in (None, "1"):
        item = None
    if item:
        state.item_text = item.end()
        text = text[item.end() :]
    elif not state.paragraph and not inside:
        state.item_text = None
    state.paragraph = not _is_empty(text) and _BREAK.match(text) is None
    return item is not None


def _is_table_rule(line: str) -> bool:
    """Is this a row of dashes, as below the header of a table?"""
    if "-" not in line or "|" not in line:
        return False
    return _TABLE_RULE.fullmatch(line[_after_lead(line) :].rstrip()) is not None


def _paragraph_end(lines: list[str], index: int, state: _State) -> int:
    """The index after the last line of the paragraph that the line at ``index`` starts.

    A heading, or an item without text, has only its line. So does text that is indented as
    far as code is: no inline code goes on from one line of that to the next.
    """
    end = index + 1
    quotes, start, indent = _start_of_text(lines[index])
    if not state.paragraph and _indented_code(start, indent, state):
        return end
    ahead = replace(state)
    _starts_item(lines[index], ahead)
    while ahead.paragraph and end < len(lines):
        line = lines[end]
        depth, start, indent = _start_of_text(line)
        html = _HTML_BLOCK.match(line, start) is not None
        if (
            depth > quotes
            or _opens_fence(line, ahead, end) is not None
            or (html and not _indented_code(start, indent, ahead))
            or _starts_table(lines, end)
            or _starts_item(line, ahead)
            or not ahead.paragraph
        ):
            break
        end += 1
    return end


def _starts_table(lines: list[str], index: int) -> bool:
    """Is this line, which is not in a table yet, the header of one?

    In Markdown it is one if the next line is a row of dashes with as many cells.
    """
    if "|" not in lines[index] or index + 1 == len(lines):
        return False
    header, below = lines[index], lines[index + 1]
    return (
        _is_table_rule(below)
        and len(_split_cells(header)) == len(_split_cells(below))
        and _start_of_text(header)[0] == _start_of_text(below)[0]
    )


def _starts_comment(line: str, state: _State) -> bool:
    """Does a comment start here that goes on up to its -->, over empty lines as well?

    In Markdown that is one at the start of a line. Any other has to end in its paragraph.
    One in a list item or a quote ends with that at the latest, so it is taken as another.
    """
    quotes, start, indent = _start_of_text(line)
    inside = quotes > 0 or (state.item_text is not None and start >= state.item_text)
    return indent <= 3 and not inside and line.startswith("<!--", start)


def _inline_code(
    lines: list[str], index: int, state: _State, found: dict[int, list[tuple[int, int]]]
) -> int:
    """Find the inline code of the paragraph, or the row of a table, that starts at ``index``.

    Notes in ``found`` where each line has some. Returns the index of the line after it.
    """
    line = lines[index]
    begin, after = 0, index + 1
    if state.in_comment or _starts_comment(line, state):
        begin = line.find("-->") + 3
        if begin < 3:
            return after
    elif "|" in line and (state.table is not None or _starts_table(lines, index)):
        for start, end in _split_cells(line):  # Markdown reads each cell on its own
            for first, last in _code_in(line[start:end]):
                found.setdefault(index, []).append((start + first, start + last))
        return after
    else:
        after = _paragraph_end(lines, index, state)
    code = deque(_code_in("\n".join(lines[index:after]), begin))
    offset = 0
    for number in range(index, after):
        length = len(lines[number])
        while code and code[0][0] < offset + length:
            start, end = code[0]
            found.setdefault(number, []).append((max(start - offset, 0), min(end - offset, length)))
            if end > offset + length:
                break  # it goes on in the next line
            code.popleft()
        offset += length + 1
    return after


def parse_report(text: str) -> Report:
    """Every number in a Markdown document, in order, with its tag and skip reason."""
    report = Report()
    state = _State()
    lines = text.splitlines()
    front_matter_end = _front_matter_end(lines)
    labels = {_label(link["label"]) for text in lines if (link := _LINK_DEFINITION.match(text))}
    code: dict[int, list[tuple[int, int]]] = {}  # where the lines have inline code
    code_known = 0  # how many lines were looked at for it
    for index, original in enumerate(lines):
        line = index + 1
        if index <= front_matter_end:
            continue
        if state.fence is not None:
            quotes, start, _ = _start_of_text(original)
            closed = quotes == state.fence.quotes and not _in_fence(original, state.fence)
            if quotes >= state.fence.quotes and not closed:
                outside = len(original[:start].expandtabs(4)) < state.fence.column
                if outside and original[start:].strip():
                    state.fence.left = state.fence.left or line
                continue
            if state.fence.left:
                report.unclosed.append(_not_like_its_item(state.fence, line))
            state.fence = None
            if closed:
                continue  # and otherwise the quote that the block is in has ended
        if state.raw_html is not None:
            if _RAW_HTML_CLOSE.search(original):
                state.raw_html = None
            continue
        state.fence = None if state.in_comment else _opens_fence(original, state, line)
        if state.fence is not None:
            state.paragraph, state.table = False, None
            continue
        raw = None if state.in_comment else _RAW_HTML_OPEN.match(original)
        if raw is not None:
            state.paragraph, state.table = False, None
            if not _RAW_HTML_CLOSE.search(original, raw.end()):
                state.raw_html, state.raw_html_line = raw.group(1).lower(), line
            continue

        if index >= code_known:
            code_known = _inline_code(lines, index, state, code)
        code_here = code.pop(index, [])
        buffer = list(original)
        ignore_here = _strip_comments(buffer, code_here, state, line, report.notes)
        report.cites = report.cites or state.default_run is not None
        stripped = "".join(buffer)
        if _is_empty(stripped):
            if ignore_here:
                state.ignore_next = True  # a directive on a line of its own covers the next one
            if _is_empty(original):
                state.table = None
            state.paragraph = False
            continue
        ignored = state.off or ignore_here or state.ignore_next
        state.ignore_next = False

        in_paragraph = state.paragraph
        starts_item = _starts_item(stripped, state)
        link = not in_paragraph and _LINK_DEFINITION.match(stripped) is not None
        if link:
            state.paragraph = False
        masked, citations, broken = _mask_line(stripped, code_here, starts_item, link, labels)
        report.cites = report.cites or bool(citations or broken)
        for tag in broken:
            report.notes.append(f"line {line}: {tag!r} is not a valid receipt tag")

        quotes, _, _ = _start_of_text(original)
        if starts_item or not state.paragraph or state.table != quotes:
            state.table = None  # another block starts here, or the text of a quote ends
        header = state.table is None and _starts_table(lines, index)
        if header or state.table is not None:
            state.paragraph = False  # a line of a table
        cells = _split_cells(masked) if "|" in masked else []
        if cells and _is_table_rule(masked):
            continue
        if header:
            # A header row names the columns. It does not report results.
            state.table = quotes
            state.percent_columns = frozenset(
                column
                for column, (start, end) in enumerate(cells)
                if _PERCENT_HEADER.search(masked, start, end)
            )
            state.index_columns, state.label_columns = {}, {}
            for column, (start, end) in enumerate(cells):
                title = _MARKS.sub("", masked[start:end]).strip().lower()
                if title in _HASH_HEADERS:
                    state.index_columns[column] = None
                elif title in _COUNTING_HEADERS:
                    state.index_columns[column] = 1
                elif title in _VERSION_HEADERS | _LABEL_HEADERS or (
                    column == 0
                    and title in _FIRST_LABEL_HEADERS
                    and not (title == "id" and _OUT_OF_DISTRIBUTION.search(masked))
                ):
                    state.label_columns[column] = title
            if not ignored:
                report.idle.extend((line, citation) for citation in citations)
            continue

        numbers = _tokens(masked, stripped, line)
        if cells and state.table is not None:  # a row in the body of a table
            for number in numbers:
                column = _column_of(cells, number.start)
                if column is None:
                    continue
                if column in state.index_columns:
                    expected = state.index_columns[column]
                    if expected is None:
                        number.skip = "row-number"  # | 12 | in a column headed #
                        continue
                    if number.value == expected and number.quantum == 1 and not number.signed:
                        number.skip = "row-number"  # | 3 | in the third row, under No.
                        state.index_columns[column] = expected + 1
                        continue
                    del state.index_columns[column]  # | 59 | under No is an answer count
                if column in state.percent_columns:
                    number.percent = True
                cell_start, cell_end = cells[column]
                title = state.label_columns.get(column, "")
                if title and _labels_row(number, masked, cell_start, title):
                    number.skip = "label"  # | 42 | in a column headed Seed
                    continue
                if (
                    number.skip == "small-integer"
                    and cell_end - cell_start <= _LOOK_AHEAD
                    and _COUNT_CELL.fullmatch(_MARKS.sub("", masked[cell_start:cell_end]).strip())
                ):
                    number.skip = None  # a count in a results table: | 4/9 |
        idle = _bind(numbers, citations, masked)
        if not ignored:
            report.idle.extend((line, citation) for citation in idle)
        for number in numbers:
            number.ignored = ignored
            number.claim = state.claim
            if number.citation is None and number.skip is None:
                number.default_run = state.default_run
        report.numbers.extend(numbers)
    # Markdown lets both of these run to the end of the file. Say so, because
    # everything after them was left out.
    if state.fence is not None and state.fence.left:
        report.unclosed.append(_not_like_its_item(state.fence, len(lines) + 1))
    elif state.fence is not None:
        report.unclosed.append(
            f"line {state.fence.line}: the code block that starts here is never closed, "
            "so nothing after it was checked"
        )
    if state.raw_html is not None:
        report.unclosed.append(
            f"line {state.raw_html_line}: the <{state.raw_html}> block that starts here is never "
            "closed, so nothing after it was checked"
        )
    if state.in_comment:
        report.unclosed.append(
            f"line {state.comment_line}: the comment that starts here is never closed, "
            "so nothing after it was checked"
        )
    return report
