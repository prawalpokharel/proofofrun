"""Which numbers in a write-up are checked, which are skipped, and how tags bind to them."""

from __future__ import annotations

import time
from decimal import Decimal

import pytest

from proofofrun.numbers import Number, parse_report

TAG = "[run:abcdef123456]"


def parsed(text: str) -> list[tuple[str, str | None]]:
    """Every number found, with the reason it is skipped (None when it is checked)."""
    return [(number.text, number.skip) for number in parse_report(text).numbers]


def checked(text: str) -> list[str]:
    numbers = parse_report(text).numbers
    return [number.text for number in numbers if number.skip is None and not number.ignored]


def only(text: str) -> Number:
    (number,) = (n for n in parse_report(text).numbers if n.skip is None)
    return number


def test_decimals_are_checked() -> None:
    assert parsed("Accuracy is 0.912 and loss 0.23.") == [("0.912", None), ("0.23", None)]


def test_position_is_reported_as_line_and_column() -> None:
    number = only("intro\n\nAccuracy is 0.912 today.\n")
    assert (number.line, number.col) == (3, 13)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Counts below ten and bare years say too little to trace.
        ("We trained 3 models for 20 epochs in 2024.", ["20"]),
        # Labels and names.
        ("Table 2 shows F1 of 0.88 (see Section 3.1 and Figure 4).", ["0.88"]),
        ("ResNet-50 reaches top-5 accuracy 93.1%.", ["93.1%"]),
        ("With seed 42 and fold 3 on GPU 0 we get 0.5.", ["0.5"]),
        ("F1=0.88 for fp16 and seed_3.", ["0.88"]),
        # Issue numbers, ordinals, compounds, exponents, dimensions.
        ("See issue #123 and PR #45.", []),
        ("The 1st and 22nd runs used a 3-layer MLP.", []),
        ("A 10^-4 step on 2x2 patches at 10^{-3}.", []),
        # Dates, times, versions and commit ids.
        ("Released on 2026-12-04 at 14:30, version v2.1 (1.2.3).", []),
        ("On Dec 4, 2026 and 4 December 2026 and 12/04/2026.", []),
        ("On May 12, on Dec. 5th, 2026, in May 2026, from May 12-15 and 12 to 15 May.", ["12"]),
        ("At 14:30, 1:45 PM, 09:15-10:45 and 23:59:59.", []),
        ("At commit 3fa9c1d2a0b4 the score was 0.71.", ["0.71"]),
        # Code, links, addresses and reference markers.
        ("`0.99` is code, as is ``1.5``.", []),
        ("See [the paper](https://example.com/1234.5678) and https://example.com/v/42.", []),
        ("Mail me at agent42@example.com, see [12] and [3, 14] and note[^7].", []),
        # List markers and heading numbers.
        ("12. The twelfth item reports 0.5", ["0.5"]),
        ("## 3.2 Results at 0.75", ["0.75"]),
    ],
)
def test_what_is_checked(text: str, expected: list[str]) -> None:
    assert checked(text) == expected


def test_skip_reasons_are_named() -> None:
    text = "Table 2: F1 over 3 runs in 2024 for the 1st 3-layer model on #7 at 10^4"
    assert parsed(text) == [
        ("2", "label"),
        ("1", "identifier"),
        ("3", "small-integer"),
        ("2024", "year"),
        ("1", "ordinal"),
        ("3", "compound"),
        ("7", "reference"),
        ("10", "exponent"),
        ("4", "exponent"),
    ]


def test_model_names_and_sizes_are_names() -> None:
    assert checked("Llama 3.1 8B and GPT-4 and Qwen2.5 scored 71.3") == ["71.3"]
    assert checked("Claude 3.5 Sonnet, Claude Opus 4.5 and Gemini 2.5 Pro: 0.9") == ["0.9"]
    assert checked("Qwen2.5-7B-Instruct, Llama-2-13B and Llama 3.1 405b: 0.8") == ["0.8"]
    assert checked("Mistral 7B and Llama 2 13B scored 60.1 and 55.2") == ["60.1", "55.2"]
    # A size alone in brackets names a model too.
    assert checked("gpt-oss (20B) is 2x faster, Qwen3 (4B) 1.5x") == ["2x", "1.5x"]
    # Hardware: a model number, and a memory size right after it.
    assert checked("on an RTX 4090 and an H100 80GB, 12.5 it/s") == ["12.5"]


def test_a_model_name_does_not_hide_a_result() -> None:
    """After a model name, a version is skipped only where the name goes on."""
    assert checked("Sonnet 72.6 and Opus 0.85 on the same items") == ["72.6", "0.85"]
    assert checked("On MT-Bench, Llama 7.2 beat Qwen 6.9.") == ["7.2", "6.9"]
    # A size, a variant or a hyphen after the number makes it part of the name.
    assert checked("Llama 3.1 8B, Claude 3.7 Sonnet, Gemini 2.5 Pro and Llama 3.1-8B: 0.9") == [
        "0.9"
    ]
    assert checked("| Llama 3.1 (8B) Alpaca | 0.9 |") == ["0.9"]
    # So does a name with the variant first.
    assert checked("Opus reached 81.2% where Claude Sonnet 4.5 reached 77.2%") == [
        "81.2%",
        "77.2%",
    ]
    # A bare version is checked. Writing the whole name, or a code span, avoids that.
    assert checked("Opus reached 81.2% where Sonnet 4.5 reached 77.2%") == [
        "81.2%",
        "4.5",
        "77.2%",
    ]
    assert checked("We fine-tuned `Llama 3.1` on it.") == []


def test_model_names_with_a_word_before_the_size() -> None:
    """A known gap: a word between the name and its size leaves the size checked."""
    assert checked("Qwen 2.5 Coder 32B Instruct scored 71.3") == ["32B", "71.3"]
    assert checked("`Qwen 2.5 Coder 32B Instruct` scored 71.3") == ["71.3"]


def test_sizes_joined_to_a_word() -> None:
    assert parsed("a 1.5B-parameter model with a 100k-token context") == [
        ("1.5B", "compound"),
        ("100k", "compound"),
    ]


def test_licences_hardware_and_more_software_are_labels() -> None:
    text = "Apache 2.0, ROCm 6.0, Triton 3.1, MLPerf 2.0 and RTX 3090 gave 0.7."
    assert checked(text) == ["0.7"]
    # A comparison between the name and the number keeps the label.
    assert checked("Needs CUDA >= 12.3 and Python \N{GREATER-THAN OR EQUAL TO} 3.10.") == []


def test_software_versions_are_labels() -> None:
    text = "Run on Python 3.12 with PyTorch 2.3, CUDA 12.1 and Ubuntu 22.04: accuracy 0.93."
    assert checked(text) == ["0.93"]
    assert [reason for _, reason in parsed(text)] == ["label"] * 4 + [None]
    # The names are a fixed list. Anything else is read as a result.
    assert checked("Loaded with pandas 2.2 and GCC 13.") == ["2.2", "13"]
    # A multiple is a ratio, whatever word comes before it.
    assert checked("It is faster than Python 3.5x on this input.") == ["3.5x"]


def test_only_the_first_number_of_a_list_is_a_label() -> None:
    """A known gap: the rest of the list is checked. Put the list in backticks."""
    assert checked("Averaged over seeds 11, 12 and 13.") == ["12", "13"]
    assert checked("Tested on Python 3.10, 3.12 and 3.13.") == ["3.12", "3.13"]
    assert checked("Averaged over seeds `11, 12 and 13`.") == []


NAMED = "[run:abcdef123456#value]"


@pytest.mark.parametrize(
    ("text", "number", "reason"),
    [
        ("The best checkpoint was epoch 10", "10", "label"),
        ("Training stopped at step 9900", "9900", "label"),
        ("We report seed 8", "8", "label"),
        ("On the QA task 0.51", "0.51", None),
        ("in stage 1.5", "1.5", "label"),
        ("The best run is #7", "7", "reference"),
    ],
)
def test_a_tag_with_a_name_makes_a_label_a_value(
    text: str, number: str, reason: str | None
) -> None:
    """A wrong epoch or seed passed --strict although its tag said which value it is."""
    assert parsed(text + ".")[-1] == (number, reason)
    (last,) = (n for n in parse_report(f"{text} {NAMED}.").numbers if n.citation)
    assert (last.text, last.skip) == (number, None)
    # A tag without a name can cite the run for a whole table or section.
    assert parsed(f"{text} {TAG}.")[-1] == (number, reason)
    # The number has to be directly before the tag.
    assert parsed(f"{text} was good {NAMED}.")[-1] == (number, reason)


def test_a_row_number_with_a_named_tag() -> None:
    table = f"| # | acc |\n|---|---|\n| 7 {NAMED} | 0.5 |\n| 8 | 0.6 {NAMED} |\n"
    assert parsed(table) == [("7", None), ("0.5", None), ("8", "row-number"), ("0.6", None)]


@pytest.mark.parametrize(
    "text",
    [
        "`0.99`",  # code
        "[80, 85]",  # reference markers
        "14:30",  # a time
        "the 12-layer model",
        "on 2026-12-04",
        "12345e6",  # a commit id
        "0.99 [run:abcdef123456]",  # the number has a tag already
        "The baseline did better",
    ],
)
def test_a_tag_without_a_number(text: str) -> None:
    """Nothing said that these tags were not looked at."""
    report = parse_report(f"First 0.5 {TAG}.\n\n{text} {NAMED}.\n")
    assert [(line, tag.text) for line, tag in report.idle] == [(3, NAMED)]
    assert [n.text for n in report.numbers if n.citation and n.citation.name] == []


def test_which_tags_without_a_number_are_not_reported() -> None:
    assert parse_report(f"0.5 {NAMED}. x9.9 speedup {NAMED}. 91/85/93 {NAMED}.").idle == []
    # In code and comments a tag is an example.
    assert parse_report(f"`0.5 {NAMED}`\n\n```\n0.5 {NAMED}\n```\n<!-- {NAMED} -->\n").idle == []
    ignored = "<!-- proofofrun: ignore -->"
    assert parse_report(f"A tag like {NAMED} {ignored}\n").idle == []
    off, on = "<!-- proofofrun: off -->", "<!-- proofofrun: on -->"
    report = parse_report(f"{off}\n\n| Tag |\n|---|\n| {NAMED} |\n\n{on}\n\nA {NAMED}\n")
    assert [line for line, _ in report.idle] == [9]
    # The names of the columns are not results, so a tag up there has no number.
    header = f"| acc {NAMED} | f1 |\n|---|---|\n| 0.5 | 0.6 |\n"
    assert [line for line, _ in parse_report(header).idle] == [1]
    assert parse_report(f"{ignored}\n{header}").idle == []


def test_small_integers_and_years_are_skipped_unless_tagged() -> None:
    assert parsed("We used 5 seeds in 2023.") == [("5", "small-integer"), ("2023", "year")]
    assert checked(f"We used 5 {TAG} seeds.") == ["5"]
    assert checked(f"The corpus has 2023 {TAG} documents.") == ["2023"]
    # A tag further along the line does not pull them in.
    assert checked(f"We used 5 seeds and got 0.9 {TAG}.") == ["0.9"]


def test_percent_signs_and_words() -> None:
    for text in ("up 12%", "up 12 %", "up 12 percent", "up 12 per cent", "up 12 pct", "up 12pct"):
        number = only(text)
        assert number.percent and number.value == Decimal(12), text
    assert not only("12 perches").percent
    assert only("| Accuracy (pct) |\n|---|\n| 93.1 |\n").percent


@pytest.mark.parametrize(
    "written", ["$92.3\\%$", "92.3\\%", "$92.3\\,\\%$", "**92.3**%", "$92.3$%", "*92.3* %"]
)
def test_a_percent_sign_in_a_formula_or_after_bold(written: str) -> None:
    """The number was compared as 92.3, so a recorded 0.9231 did not back it."""
    number = only(f"Accuracy is {written} now.")
    assert number.percent and number.value == Decimal("92.3")


def test_percentage_points() -> None:
    """An accuracy that rose from 0.80 to 0.84 rose by 4 percentage points, not by 4%."""
    for unit in (" percentage points", " points", " pp", "pp", " pts", "-point gain"):
        assert only(f"It rose by 4.1{unit}.").points, unit
        assert not only(f"It rose by 4.1{unit}.").percent
    for text in ("4.1 pointers", "4.1 ppm", "4.1 tokens", "4.1% points"):
        assert only(f"It was {text}.").points is False, text


@pytest.mark.parametrize(
    "level",
    [
        "95% CI",
        "95 % CIs",
        "95%-CI",
        "95% bootstrap CI",
        "95% paired bootstrap confidence interval",
        "90% credible interval",
        "99% intervals",
        "95% confidence level",
        "95% confidence",
    ],
)
def test_the_level_of_an_interval_is_a_label(level: str) -> None:
    """Any report with a confidence interval failed, because no run records the 95%."""
    text = f"Accuracy 0.931 ({level} 0.890 to 0.947)"
    first, _, *bounds = parsed(text)
    assert [first, *bounds] == [("0.931", None), ("0.890", None), ("0.947", None)]
    skip = None if level.endswith("confidence") else "label"
    assert parsed(text)[1][1] == skip
    # Limits that are percentages are results.
    assert checked("The CI is 81.2% to 84.3%, a CI 81.2%-84.3%.") == ["81.2%", "84.3%"] * 2


def test_what_is_no_level_of_an_interval() -> None:
    """In a 97% CI pass rate, the CI is where the tests run."""
    text = "a 97% CI pass rate, 96% CI success, 95% Student-t CI, 95% Student's t CIs, a 94% HDI"
    assert checked(text) == ["97%", "96%"]


def test_a_single_digit_percentage_is_checked() -> None:
    assert checked("Error fell by 5%.") == ["5%"]


def test_signs() -> None:
    plus = only("a gain of +12% overall")
    assert plus.text == "+12%" and plus.signed and plus.value == Decimal(12)
    minus = only("the change was -0.05 overall")
    assert minus.text == "-0.05" and minus.signed and minus.value == Decimal("-0.05")
    typeset = only("the change was \N{MINUS SIGN}0.05 overall")
    assert typeset.signed and typeset.value == Decimal("-0.05")


@pytest.mark.parametrize(
    "before",
    [
        *("\N{RIGHTWARDS ARROW}", "\N{EM DASH}", "\N{HORIZONTAL ELLIPSIS}", "\N{BULLET}"),
        *("\N{NO-BREAK SPACE}", "\N{THIN SPACE}", "\N{IDEOGRAPHIC SPACE}"),
        *("\N{LEFT DOUBLE QUOTATION MARK}", "\N{LEFT SINGLE QUOTATION MARK}", '"', "'"),
        *("\N{FULLWIDTH LEFT PARENTHESIS}", "\N{FULLWIDTH COLON}", "(", "[", "=", ">", "|", "&"),
    ],
)
def test_what_a_sign_can_follow(before: str) -> None:
    """After an arrow, a no-break space or a quotation mark, -0.3 was read as 0.3."""
    for sign in ("-", "\N{MINUS SIGN}"):
        number = only(f"The change is{before}{sign}0.3 there.")
        assert number.value == Decimal("-0.3") and number.signed
        assert number.text == f"{sign}0.3" and number.col == 14 + len(before)


@pytest.mark.parametrize("between", ["+/-", " +/-", "+-", " \N{PLUS-MINUS SIGN}", "-", " to "])
def test_a_spread_has_no_sign(between: str) -> None:
    """0.81+/-0.03 was read as 0.81 and -0.03."""
    numbers = parse_report(f"Accuracy 0.81{between}0.03 there.").numbers
    assert [(n.value, n.signed) for n in numbers] == [
        (Decimal("0.81"), False),
        (Decimal("0.03"), False),
    ]


def test_a_range_is_two_unsigned_numbers() -> None:
    numbers = [n for n in parse_report("between 0.91-0.93 overall").numbers if n.skip is None]
    assert [(n.text, n.signed) for n in numbers] == [("0.91", False), ("0.93", False)]
    numbers = [n for n in parse_report("between 0.91\N{EN DASH}0.93").numbers if n.skip is None]
    assert [(n.text, n.value) for n in numbers] == [
        ("0.91", Decimal("0.91")),
        ("0.93", Decimal("0.93")),
    ]


def test_scientific_notation() -> None:
    number = only("learning rate 3e-4 was used")
    assert number.value == Decimal("0.0003") and number.quantum == Decimal("0.0001")
    number = only("it has 1.20E+3 rows")
    assert number.value == Decimal("1200") and number.quantum == Decimal("10")
    # A full stop that ends the sentence is not part of the number.
    number = only("The learning rate was 1.5e-3.")
    assert number.text == "1.5e-3" and number.value == Decimal("0.0015")
    assert parsed("Steps of 7e-9. Then 2E5, and 1e5.5 is not a number.")[:2] == [
        ("7e-9", None),
        ("2E5", None),
    ]


def test_a_number_too_large_to_be_a_result_is_skipped() -> None:
    assert parsed("value 3e+99999999 here") == [("3e+99999999", "out-of-range")]
    assert parsed("value 1e" + "9" * 5000 + " here")[0][1] == "out-of-range"
    assert parsed("digits " + "7" * 5000 + " here") == [("7" * 5000, "out-of-range")]
    assert parsed("small 2e-1000 and large 4e1000 are still numbers") == [
        ("2e-1000", None),
        ("4e1000", None),
    ]


def test_a_commit_id_is_not_a_number_and_a_number_is_not_a_commit_id() -> None:
    assert checked("At commit 12345e6 and 3fa9c1d the value was 1234567e-3.") == ["1234567e-3"]
    assert only("The value was 1234567e-3.").value == Decimal("1234.567")


def test_thousands_separators() -> None:
    number = only("it saw 1,234,567 tokens")
    assert number.text == "1,234,567" and number.value == Decimal(1234567)
    assert only("it cost $1,200, all told").value == Decimal(1200)
    # A comma that does not group three digits is a separator between two numbers.
    assert checked("scores 0.5,0.25 and 12,34") == ["0.5", "0.25", "12", "34"]
    assert checked("counts 12,345,67 here") == ["12", "345", "67"]


def test_scale_suffixes_and_multipliers() -> None:
    assert only("on 12k samples").scale == 1000
    assert only("on 12K samples").scale == 1000
    assert only("with 1.2M parameters").scale == 10**6
    assert only("costing 3B tokens").scale == 10**9
    speedup = only("a 3.5x speed-up")
    assert speedup.text == "3.5x" and speedup.scale == 1
    assert checked("a 2x speed-up") == ["2x"]


def test_units_do_not_hide_a_number() -> None:
    assert checked("took 12.5s and 340ms per step, 16GB of memory") == ["12.5", "340", "16"]


def test_precision_follows_the_digits_written() -> None:
    assert only("got 0.90").quantum == Decimal("0.01")
    assert only("got 0.9").quantum == Decimal("0.1")
    assert only("got 250").quantum == Decimal(1)


def test_one_tag_covers_the_numbers_before_it() -> None:
    report = parse_report(f"Accuracy 0.91 and loss 0.23 {TAG}, later 0.5.")
    tags = [(n.text, n.citation.receipt if n.citation else None) for n in report.numbers]
    assert tags == [("0.91", "abcdef123456"), ("0.23", "abcdef123456"), ("0.5", None)]


def test_each_tag_covers_back_to_the_previous_tag() -> None:
    report = parse_report("Baseline 0.81 [run:aaaaaa111111] and ours 0.87 [run:bbbbbb222222].")
    tags = [(n.text, n.citation.receipt) for n in report.numbers if n.citation]
    assert tags == [("0.81", "aaaaaa111111"), ("0.87", "bbbbbb222222")]


def test_tag_with_a_result_name_and_a_commit() -> None:
    number = only("Accuracy 0.91 [run:ABCDEF123456#test.accuracy@v1.0]")
    assert number.citation is not None
    assert number.citation.receipt == "abcdef123456"
    assert number.citation.key == "test.accuracy"
    assert number.citation.rev == "v1.0"
    number = only("Accuracy 0.91 [run:abcdef123456@a1b2c3d]")
    assert number.citation is not None
    assert (number.citation.key, number.citation.rev) == (None, "a1b2c3d")


@pytest.mark.parametrize(
    ("written", "name", "key", "rev"),
    [
        ("#test.accuracy", "test.accuracy", "test.accuracy", None),
        ("#macro avg.f1-score", "macro avg.f1-score", "macro avg.f1-score", None),
        ("# loss ", "loss", "loss", None),
        # Only the receipt can tell whether what follows an @ is a commit, so both
        # readings are kept.
        ("#recall@10", "recall@10", "recall", "10"),
        ("#recall@10@v1.0", "recall@10@v1.0", "recall@10", "v1.0"),
        ("#f1 @ k", "f1 @ k", "f1", "k"),
        ("#top@5 of 10", "top@5 of 10", "top@5 of 10", None),  # a commit has no spaces
        ("#acc@", "acc@", "acc@", None),
        ("#@home", "@home", "@home", None),
        ("", None, None, None),
        ("@main", None, None, "main"),
    ],
)
def test_names_with_spaces_and_at_signs(
    written: str, name: str | None, key: str | None, rev: str | None
) -> None:
    """`macro avg.f1-score` and `recall@10`, as sklearn and others name them, broke the tag."""
    citation = only(f"Score 0.91 [run:abcdef123456{written}]").citation
    assert citation is not None
    assert (citation.name, citation.key, citation.rev) == (name, key, rev)


def test_a_tag_whose_name_is_missing_is_reported() -> None:
    report = parse_report("Accuracy 0.9 [run:abcdef123456#] and 0.8 [run:abcdef123456#  ]")
    assert [n.citation for n in report.numbers] == [None, None]
    assert report.notes == [
        "line 1: '[run:abcdef123456#]' is not a valid receipt tag",
        "line 1: '[run:abcdef123456#  ]' is not a valid receipt tag",
    ]


def test_a_tag_that_is_never_closed_does_not_hide_what_follows() -> None:
    """The rest of the line went unread, with only a note to say so."""
    report = parse_report(
        "Accuracy 0.91 [run:abcdef123456#acc, loss 0.42 [run:bbbbbb222222], later 0.7"
    )
    assert [(n.text, n.citation.receipt if n.citation else None) for n in report.numbers] == [
        ("0.91", "bbbbbb222222"),
        ("0.42", "bbbbbb222222"),
        ("0.7", None),
    ]
    assert report.notes == ["line 1: '[run:abcdef123456#acc,' is not a valid receipt tag"]


@pytest.mark.parametrize(
    ("text", "changes"),
    [
        # A number is read as a change or a ratio because of the words around it.
        ("20% fewer errors", ["20%"]),
        ("1.5 points higher", ["1.5"]),
        ("a 12% improvement", ["12%"]),
        ("rose by 0.4", ["0.4"]),
        ("up 3% and down 0.4", ["3%", "0.4"]),
        ("3.2x on average", ["3.2x"]),
        ("a gain of 0.02, a reduction of 12%", ["0.02", "12%"]),
        ("accuracy fell 81.5% to 78.2%, a 3.3 point drop to 78.2%", ["3.3"]),
        ("cut by 12.5, then reduced by 30%", ["12.5", "30%"]),
        ("30 seconds faster, 20% slower and 200 ms earlier", ["30", "20%", "200"]),
        ("sped up 30%, and shorter by 12 tokens", ["30%", "12"]),
        # These are levels.
        ("accuracy of 0.81, a loss of 0.42", []),
        ("0.81, followed by 0.74 for the baseline", []),
        ("0.91 achieved by 12.5 and divided by 2.5", []),
        ("The loss of 2.31 drops to 1.05 there", []),
        ("0.52 increases when 0.61 decreases to 0.4", []),
        ("patches of 32 by 32 and 16 by 16 pixels", []),
        ("up to 0.93, down to 0.12", []),
        ("0.81 drops sharply to 0.62, and 0.51 increases further to 0.6", []),
        ("reaches 0.80 faster than the baseline, and 0.42 earlier", []),
        ("judged by 12 annotators, and later by 25 expert raters", []),
        ("takes up 12 GB, and makes up 31.5% of it", []),
    ],
)
def test_which_numbers_read_as_a_change(text: str, changes: list[str]) -> None:
    numbers = [number for number in parse_report(text).numbers if number.skip is None]
    assert [number.text for number in numbers if number.change] == changes
    assert not any(number.plus_only for number in numbers)


def test_a_plus_sign_alone_is_told_apart_from_words() -> None:
    alone, worded = parse_report("a correlation of +0.42, and +3.1 points higher").numbers
    assert (alone.change, alone.plus_only) == (True, True)
    assert (worded.change, worded.plus_only) == (True, False)


def test_the_digits_of_a_tag_are_not_numbers() -> None:
    assert parsed("Accuracy [run:123456789012] only") == []


def test_a_malformed_tag_is_reported() -> None:
    report = parse_report("Accuracy 0.9 [run:xyz] and 0.8 [run:abc]")
    assert [n.citation for n in report.numbers] == [None, None]
    assert report.notes == [
        "line 1: '[run:xyz]' is not a valid receipt tag",
        "line 1: '[run:abc]' is not a valid receipt tag",
    ]


TABLE = f"""\
| Model | Acc (%) | Params | Loss 2 |
|:------|--------:|:------:|--------|
| A     | 81.2    | 12k    | 0.50   |
| B-2   | 85.0    | 15k    | 0.41 {TAG} |
"""


def test_tables() -> None:
    report = parse_report(TABLE)
    rows = [(n.line, n.text, n.percent, bool(n.citation)) for n in report.numbers if not n.skip]
    assert rows == [
        # The header row and the rule under it are not results.
        (3, "81.2", True, False),
        (3, "12k", False, False),
        (3, "0.50", False, False),
        # One tag in the last cell covers the row.
        (4, "85.0", True, True),
        (4, "15k", False, True),
        (4, "0.41", False, True),
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # More dashes in the middle of a table. The row above them is no header.
        (
            "| Model | Accuracy (%) |\n|---|---|\n| Base | 81.25 |\n| Ours | 97.31 |\n"
            "|---|---|\n| Best | 99.5 |\n",
            [("81.25", True), ("97.31", True), ("99.5", True)],
        ),
        ("| a | b |\n|---|---|\n|---|---|\n| Ours | 0.97 |\n", [("0.97", False)]),
        # Not as many cells as in the row of dashes, so all of this is text.
        ("| Ours | 0.97 |\n| --- |\n", [("0.97", False)]),
        ("| Ours | 0.97 |\n|---|---|---|\n", [("0.97", False)]),
        ("Accuracy | 0.97\n--- |\n", [("0.97", False)]),
        ("> | Ours | 0.97 |\n\n|---|---|\n", [("0.97", False)]),
        ("> | Ours | 0.97 |\n|---|---|\n", [("0.97", False)]),
        # A second table, with a header of its own.
        (
            "| a (%) |\n|---|\n| 81.5 |\n\n| b 0.4 |\n|---|\n| 0.97 |\n",
            [("81.5", True), ("0.97", False)],
        ),
        (
            "| a (%) |\n|---|\n| 81.5 |\n# Next\n| b 0.4 |\n|---|\n| 0.97 |\n",
            [("81.5", True), ("0.97", False)],
        ),
        (
            "| a (%) |\n|---|\n| 81.5 |\n```\n0.1\n```\n| b 0.4 |\n|---|\n| 0.97 |\n",
            [("81.5", True), ("0.97", False)],
        ),
        (
            "> | a (%) |\n> |---|\n> | 81.5 |\n| b 0.4 |\n|---|\n| 0.97 |\n",
            [("81.5", True), ("0.97", False)],
        ),
        # Tables without a border, in a list item and in a quote. The header can have a pipe.
        ("Model | Accuracy (%)\n:--|--:\nOurs | 97.31\n", [("97.31", True)]),
        ("- | a | b (%) |\n  |---|---|\n  | Ours | 97.31 |\n", [("97.31", True)]),
        ("> | a | b (%) |\n> |---|---|\n> | Ours | 97.31 |\n", [("97.31", True)]),
        (r"| a \| b | c (%) |" "\n|---|---|\n| Ours | 97.31 |\n", [("97.31", True)]),
        # A line without pipes is a row as well, with one cell.
        (
            "| a | b (%) |\n|---|---|\nbelow 0.55\n| Ours | 97.31 |\n",
            [("0.55", False), ("97.31", True)],
        ),
        # An item of a list is not.
        (
            "| a | b (%) |\n|---|---|\n| Ours | 97.31 |\n- a | 0.55\n",
            [("97.31", True), ("0.55", False)],
        ),
    ],
)
def test_which_row_of_a_table_is_its_header(text: str, expected: list[tuple[str, bool]]) -> None:
    """A row of results above a second row of dashes was taken for a header, and not read."""
    numbers = parse_report(text).numbers
    assert [(number.text, number.percent) for number in numbers] == expected


def test_counts_in_table_cells_are_checked() -> None:
    text = """\
| Run | Solved | Failed | Pages | Note |
|-----|--------|--------|-------|------|
| a   | 4/9    | 0      | 4 (21%) | over 4 runs |
"""
    assert parsed(text) == [
        ("4", None),
        ("9", None),
        ("0", None),
        ("4", None),
        ("21%", None),
        # A cell that holds more than the count is read as prose.
        ("4", "small-integer"),
    ]
    # In prose the same count is still skipped.
    assert checked("It solved 4 of 9 tasks.") == []


def test_a_column_headed_hash_numbers_the_rows() -> None:
    text = """\
| # | Time | Change |
|---|------|--------|
| 7 | 3.4 minutes | a |
12 | 2.9 minutes | b |
"""
    assert parsed(text) == [
        ("7", "row-number"),
        ("3.4", None),
        ("12", "row-number"),
        ("2.9", None),
    ]


def test_a_column_that_a_label_word_heads() -> None:
    """A table with a row for each seed failed until each seed had a tag of its own."""
    table = "| {} | Accuracy |\n|---|---|\n| {} | 0.81 |\n| {} | 0.82 |\n"
    for title, first, second in (
        *(("Seed", "0", "1"), ("**seed**", "42", "43"), ("Fold", "1", "2"), ("Epoch", "10", "20")),
        *(("Step", "2000", "10k"), ("Layer", "**3**", "12"), ("Task", "72", "1,000")),
        *(("Version", "1.26", "12"), ("Section", "3.1", "4"), ("ID", "17", "18")),
    ):
        assert parsed(table.format(title, first, second)) == [
            *((first.strip("*"), "label"), ("0.81", None)),
            *((second, "label"), ("0.82", None)),
        ], title
    # A number with a fraction, a sign or a unit is a value. A plural heads a count.
    for title, first, second in (
        *(("Epoch", "0.5", "1.5"), ("Class", "0.93", "+12"), ("Step", "45 ms", "12%")),
        *(("Seeds", "3", "5"), ("Epochs", "10", "20"), ("Seed value", "42", "43")),
        *(("Task", "about 72", "72.6"), ("Python", "12.3", "14"), ("PyTorch", "2.10", "10.1")),
        *(("Run", "-12", "\N{MINUS SIGN}3"), ("ID", "0.92", "71%"), ("Version", "+1.26", "12 ms")),
        *(("Layer", "12x", "24x"), ("Section", "0.9741", "64.5"), ("Section", "87", "3.12")),
        ("Section", "9k", "2M"),
    ):
        found = [skip for _, skip in parsed(table.format(title, first, second))]
        assert found == [None] * 4, title
    # So is a mean over some runs.
    for error in ("\N{PLUS-MINUS SIGN} 14", "(\N{PLUS-MINUS SIGN}14)", "+/- 14", r"$\pm$ 14"):
        numbers = ["37", "14", "0.81", "0.82"]
        assert checked(table.format("Epoch", f"37 {error}", "12")) == numbers, error
    # Some of the words can head results as well, but not in the first column.
    table = "| Model | {} | Accuracy |\n|---|---|---|\n| A | 85 | 0.81 |\n"
    for title, skip in (
        *(("Seed", "label"), ("Fold", "label"), ("Epoch", "label"), ("Layer", "label")),
        *(("Step", None), ("Task", None), ("Class", None), ("Run", None), ("Round", None)),
        *(("ID", None), ("Version", "label")),
    ):
        assert parsed(table.format(title)) == [("85", skip), ("0.81", None)], title
    # ID can stand for in distribution, also in the first column.
    assert checked("| ID | OOD acc |\n|---|---|\n| 92 | 71 |\n") == ["92", "71"]
    # A tag that names the value says that it is meant.
    named = f"| Seed | Acc |\n|---|---|\n| 7 {NAMED} | 0.5 |\n| 8 | 0.6 {NAMED} |\n"
    assert parsed(named) == [("7", None), ("0.5", None), ("8", "label"), ("0.6", None)]
    # A bold # numbers the rows as well.
    assert parsed("| **#** | Acc |\n|---|---|\n| 12 | 0.5 |\n")[0] == ("12", "row-number")


def test_a_column_headed_no_numbers_the_rows_only_while_it_counts() -> None:
    """In a table of answers, "No" is an answer."""
    answers = """\
| Question | Yes | No |
|---|---|---|
| Was the answer correct? | 41 | 59 |
"""
    assert checked(answers) == ["41", "59"]
    numbered = """\
| No. | Model | Accuracy |
|---|---|---|
| 1 | a | 0.81 |
| 2 | b | 0.83 |
| 3 | c | 0.79 |
"""
    assert checked(numbered) == ["0.81", "0.83", "0.79"]
    # Once a cell breaks the count, the column holds values.
    broken = "| No | x |\n|---|---|\n| 1 | 0.5 |\n| 17 | 0.6 |\n| 18 | 0.7 |\n"
    assert checked(broken) == ["0.5", "17", "0.6", "18", "0.7"]


def test_a_value_right_after_a_label_word() -> None:
    """All of these were skipped as labels."""
    text = "On the QA task 0.81, on the NLI task 72.6; loss per step 0.45, stage 0.77."
    assert checked(text) == ["0.81", "72.6", "0.45", "0.77"]
    text = "JAX 31.7 s, PyTorch 45 s, vLLM 1532.4 tok/s, NumPy 12.5 images per second."
    assert checked(text) == ["31.7", "45", "1532.4", "12.5"]
    assert checked("Each step 45 ms, each epoch 12 min. PyTorch 12.3 GB.") == ["45", "12", "12.3"]
    # Labels have no unit, or stand after a word that is never followed by a time.
    text = "Task 2.1, Stage 3.2 and Phase 12 with PyTorch 2.4 on an RTX 4090 for epoch 10 min loss"
    assert checked(text) == []
    assert checked("See Fig. 12 h, Table 14 s and one RTX 4090 hour.") == []


def test_an_x_before_a_number() -> None:
    """x3.5 was taken for a name such as x86."""
    numbers = parse_report("A x3.5 speedup, x2 faster, a \N{MULTIPLICATION SIGN}1.8 gain.").numbers
    assert [(n.text, n.skip, n.change) for n in numbers] == [
        ("x3.5", None, True),
        ("x2", None, True),
        ("\N{MULTIPLICATION SIGN}1.8", None, True),
    ]
    assert checked("On x86 and x64, x12 increases with layer_x2.5 and 16x0.5 in 3.5x4.5.") == []


def test_label_words_that_count_take_whole_numbers() -> None:
    """A fraction after "no" or "class" is a value."""
    assert checked("There was no 15.2 point drop, and class 0.93 beat class 3.") == [
        "15.2",
        "0.93",
    ]
    assert checked("Section 3.2 and Table 2.1 hold it.") == []


def test_a_count_of_things_is_not_a_year() -> None:
    assert checked("We used 2000 examples and 2048 tokens of context.") == ["2000", "2048"]
    assert checked("In 2000, and again in 2024, it ran.") == []


def test_a_long_line_of_numbers_is_read_in_linear_time() -> None:
    """4,000 numbers on one line took 5.6 s, 20 times one per line."""
    line = " ".join(f"{index}.5" for index in range(20_000))
    started = time.process_time()
    report = parse_report(line + " [run:abcdef]")
    elapsed = time.process_time() - started
    assert len(report.numbers) == 20_000
    assert all(number.citation is not None for number in report.numbers)
    # Quadratic reading took minutes at this size. Linear takes about a second.
    assert elapsed < 30, elapsed


def test_a_long_line_of_unfinished_tags_is_read_in_linear_time() -> None:
    """A name can have any character but a bracket, so each was read to the end of the line."""
    line = "[run:abcdef#a " * 70_000
    started = time.process_time()
    report = parse_report(f"{line}accuracy 0.91 [run:abcdef123456#accuracy]")
    elapsed = time.process_time() - started
    (number,) = (n for n in report.numbers if n.skip is None)
    assert number.citation is not None and number.citation.name == "accuracy"
    # Quadratic reading takes minutes at this size, linear less than a second.
    assert elapsed < 30, elapsed


@pytest.mark.parametrize(
    "piece",
    [
        *("](", "0.", "a.", "1 ", "<a ", "[^", "1/2/3 ", "x1.5 ", "1 million ", "- > "),
        *("a <!-- ", "`` ` ", "`a\n", "a <!--\n", "- `\n", "| ` ", "\\`", "](a (b ", "<a b='"),
        *("May ", "May 1 ", "1-", "1:", "10:45 ", "a@", "a@b.", ".5:", "2026年1", "图", "|-"),
        *("\\a", "\\a1", "1^", "a (1B) ", "a-", "-point ", "1,"),
    ],
)
def test_a_long_line_of_anything_is_read_in_linear_time(piece: str) -> None:
    """40,000 times "0." took 41 s, 20,000 times "](" took 6 s, and 80,000 times "[^" 65 s."""
    line = piece * (160_000 // len(piece))
    started = time.process_time()
    report = parse_report(f"{line} and an accuracy of 0.91 [run:abcdef]")
    elapsed = time.process_time() - started
    assert [number.text for number in report.numbers if number.citation][-1:] == ["0.91"]
    # Quadratic reading takes minutes at this size, linear at most a few seconds.
    assert elapsed < 30, elapsed


@pytest.mark.parametrize("start", ["<a", "<a b", "<a b=", "](", "](a", "](a 'b'", "[a]: b"])
def test_a_long_gap_in_a_line_is_read_in_linear_time(start: str) -> None:
    """A long comment leaves one where it was."""
    started = time.process_time()
    report = parse_report(f"a\n{start}{' ' * 160_000}and an accuracy of 0.91 [run:abcdef]")
    elapsed = time.process_time() - started
    assert [number.text for number in report.numbers] == ["0.91"]
    # Quadratic reading takes minutes at this size, linear less than a second.
    assert elapsed < 30, elapsed


def test_a_long_line_of_comments_is_read_in_linear_time() -> None:
    """After each comment, the rest of the line was searched for a code span."""
    line = "<!-- a note --> " * 60_000
    started = time.process_time()
    report = parse_report(f"{line}`<!-- 1.5 -->` accuracy 0.91 <!-- 2.5 -->")
    elapsed = time.process_time() - started
    assert [number.text for number in report.numbers] == ["0.91"]
    # Quadratic reading takes minutes at this size, linear less than a second.
    assert elapsed < 30, elapsed


def test_a_long_cell_of_small_numbers_is_read_in_linear_time() -> None:
    """For each of them the whole cell was searched for the marks of bold text."""
    started = time.process_time()
    report = parse_report(f"| a | b |\n|---|---|\n| x | {'**1** ' * 40_000} |")
    elapsed = time.process_time() - started
    assert len(report.numbers) == 40_000
    # Quadratic reading takes minutes at this size, linear a second or two.
    assert elapsed < 30, elapsed


def test_months_with_numbers_that_are_no_days() -> None:
    """In May 97% of the runs passed: nothing said that this was taken for a date."""
    text = "In May 97% passed, in June 85 %, in July 99.5, by Dec 45 and in Mar. 1250."
    assert checked(text) == ["97%", "85 %", "99.5", "45", "1250"]
    assert checked("The 0.97 Dec checkpoint, 5.5 May and 31.5 March.") == ["0.97", "5.5", "31.5"]
    assert checked("In 12 Marching bands, 13 Mayors and 14 Decades") == ["12", "13", "14"]
    # These could be days if they ended earlier, and the 15% was read as a drop.
    text = "In May 12.5% failed, by Dec 31.7 s, on 5 May 11% did, in May 12% and in May 12-15%."
    assert checked(text) == ["12.5%", "31.7", "11%", "12%", "12", "15%"]
    assert [each.value for each in parse_report("In May 12-15% failed").numbers] == [12, 15]
    assert checked("From May 5-7 to May 12\N{EN DASH}14, 2026, on 5-7 May and Dec 4th, 2026") == []


def test_ratios_that_are_no_times() -> None:
    assert checked("An 80:20 split, 45:72 wins, 14:75 and 24:10") == [
        *("80", "20", "45", "72", "14", "75", "24", "10")
    ]
    assert checked("Up 10:45%, or 10:45.7 s. It is 12/04/26.5, and 2026-12-04 was a Friday") == [
        *("10", "45%", "10", "45.7", "12", "26.5")
    ]
    # The name comes first here, and then what it is.
    assert checked("Top-1:76.3%, Top-1:45%, Top-5:93 and Top-10:45.5") == [
        *("76.3%", "45%", "93", "45.5")
    ]
    # A known gap, stated in docs/reference.md.
    assert checked("a 10:45 split") == []


def test_names_with_a_number_after_an_at_sign() -> None:
    """A correct report with recall@10 in it failed."""
    assert parsed("Recall@10") == [("10", "identifier")]
    text = "nDCG@10 is 0.81, F1@50: 0.7, Recall(macro)@20 0.9, **P**@50 0.6 and _R_@15 0.5."
    assert checked(text) == ["0.81", "0.7", "0.9", "0.6", "0.5"]
    text = "mAP@0.5:0.95 is 0.44, AP@[.50:.05:.95] 0.41, mAP50:95 0.43, mAP@0.5 0.61"
    assert checked(text) == ["0.44", "0.41", "0.43", "0.61"]
    assert checked("| IoU=0.50:0.95 | area= all | = 0.401") == ["0.401"]
    # What comes before the sign is a result here, and what comes after the colon there.
    text = "0.81@0.55 and Recall@10:0.93 and Recall@10:45"
    assert checked(text) == ["0.81", "0.55", "0.93", "45"]
    assert checked("a.b2.5@example.com and 0.5:0.9") == ["0.5", "0.9"]


# Accuracy is 0.93, in Chinese, Japanese, Korean, Thai and Hindi. Most have no spaces between
# words, and none has capital letters.
ACCURACY = ["准确率是{}。", "正確率は{}です。", "정확도는{}입니다.", "ความแม่นยำ{}", "सटीकता{}है।"]
ACCURACY += ["ความแม่นยำอยู่ที่{}"]  # with a mark after the last letter, which is no letter


@pytest.mark.parametrize("sentence", ACCURACY, ids=["zh", "ja", "ko", "th", "hi", "th-mark"])
def test_a_number_right_after_a_letter_of_another_script(sentence: str) -> None:
    """These were taken for a part of a name, as the 1 in F1 is, and --strict passed."""
    assert checked(sentence.format("0.93")) == ["0.93"]
    assert only(sentence.format("93.1\N{FULLWIDTH PERCENT SIGN}")).percent
    for sign in ("-", "\N{MINUS SIGN}", "\N{FULLWIDTH HYPHEN-MINUS}"):
        assert only(sentence.format(f"{sign}0.3")).value == Decimal("-0.3")
    # What is not read in English is not read here either.
    names = ("F1", "fp16", "recall@10", "v2.1", "1.2.3", "2026-12-04", "3fa9c1d2a0b4", "[12]")
    for name in names:
        assert checked(sentence.format(name)) == [], name


def test_dates_and_addresses_in_chinese_japanese_and_korean() -> None:
    dates = "2026年12月4日 12月4日 2026年12月 2026年 12月 4日 2026년 12월 4일"
    assert checked(f"于{dates}完成") == []
    address = "https://example.com/v4.5"
    assert checked(f"见{address}准确率0.95和{address}\N{FULLWIDTH COMMA}0.96") == ["0.95", "0.96"]
    # A known gap, stated in docs/reference.md: the words for labels are the English ones.
    assert checked("图12") == ["12"]


def test_paths_and_paper_ids_are_not_numbers() -> None:
    text = "Fixed django/37057 and cal-com/22319; see arXiv:2406.17557 and doi 10.1093/abc/42."
    assert checked(text) == []
    # A slash between two numbers is still a ratio.
    assert checked("It solved 50/53 items.") == ["50", "53"]


def test_two_results_with_units_and_a_slash() -> None:
    """The second one was left out like the number in django/37057."""
    text = "p50/p99 is 12ms/45ms, 12 ms/48 ms, 18ms/92.3%, 3.1GB/4.5GB, 3.2 GB/4.6 GB and 1.9x/3.5x"
    assert checked(text) == [
        *("12", "45", "12", "48", "18", "92.3%", "3.1", "4.5", "3.2", "4.6", "1.9x", "3.5x")
    ]
    assert checked("12k/3.4k tokens, up 4.1pp/3.2pp, 4.2 points/3.3 points and 11ms/22ms/33ms") == [
        *("12k", "3.4k", "4.1", "3.2", "4.2", "3.3", "11", "22", "33")
    ]
    # The sizes of a model are read like the first of them.
    assert checked("Llama-2 7B/13B/70B, Qwen 0.5B/1.8B, an A10G/24GB and an RTX 4070Ti/4080") == []
    assert checked("models of 7B/13B with 300M/600M weights") == ["7B", "13B", "300M", "600M"]
    # One run gave no value.
    assert checked("| x | y |\n|---|---|\n| OOM/45.2 | N/A/0.93 |\n| n/a/12.5 | NaN/31 |") == [
        *("45.2", "0.93", "12.5", "31")
    ]
    names = (
        "In 2024 arXiv/2310.06825, Section 3 django/37057, 83.1 for ViT-B/16 and 12 of Swin-S/384"
    )
    assert checked(names) == ["83.1", "12"]


def test_two_results_with_names_and_a_slash() -> None:
    """The second one was left out like the number in django/37057, and nothing said so."""
    results = {
        "48.0% accuracy/99.9% F1 on the test set": ["48.0%", "99.9%"],
        "62.1 BLEU/84.3 chrF, and 32.4 dB/0.921": ["62.1", "84.3", "32.4", "0.921"],
        "45.2 AP/31 FPS and 120 passed/16 failed": ["45.2", "31", "120", "16"],
        "0.71 val/0.69 test/0.65 ood": ["0.71", "0.69", "0.65"],
        "0.71 val acc/0.69 test acc": ["0.71", "0.69"],
        "12.1k input/3.4k output tokens": ["12.1k", "3.4k"],
        "0.81 ROUGE-L/0.93 BERTScore": ["0.81", "0.93"],
        "71.2% top-1/90.3% top-5": ["71.2%", "90.3%"],
        "**0.71** val/0.69 test": ["0.71", "0.69"],
        "F1/93.4% and EM/92.1%": ["93.4%", "92.1%"],
        # The word before the slash is not one that leads to a path.
        "12.1k in/3.4k out": ["12.1k", "3.4k"],
        "92.1 in-domain/84.3 out-of-domain": ["92.1", "84.3"],
        "71.0 GSM8K/99.9 HumanEval and 71 ADE20K/45 COCO": ["71.0", "99.9", "71", "45"],
        "71 train acc/69 val acc and 12 true positives/45 false": ["71", "69", "12", "45"],
        "0.81 Cohen's kappa/0.79 Fleiss\u2019 kappa/0.77 alpha": ["0.81", "0.79", "0.77"],
        "0.81 mean Cohen's kappa/0.79 at most": ["0.81", "0.79"],
        "28 en-de/41 en-fr and 45.1 FPS on GPU/3.2 FPS on CPU": ["28", "41", "45.1", "3.2"],
        "0.71 SFT+DPO/0.62 SFT and 27.3 en->de/29.1 de->en": ["0.71", "0.62", "27.3", "29.1"],
        "0.81 \u03ba/0.79 \u03b1 and 71 pass% easy/69 hard": ["0.81", "0.79", "71", "69"],
        # The tag of the first result can come before its name.
        f"0.81 {NAMED} ROUGE-L/0.93 {NAMED} BERTScore": ["0.81", "0.93"],
        f"12 {TAG[:-1]}#{'test.' * 30}n] passed/30 failed": ["12", "30"],
        "12 errors/1000 requests": ["12", "1000"],  # as in 12 errors per 1000 requests
        # These names can be those of variants, but the numbers after them are no usual sizes.
        "91 P/87 R/89 F1 and 45 W/31 L/12 T": ["91", "87", "89", "45", "31", "12"],
        "91 A/84 B and 12 F/18 M": ["91", "84", "12", "18"],
        "71 ImageNet-1K/87 CIFAR and 71 ViT-Large/75 ViT-Huge": ["71", "87", "71", "75"],
        "1200 HTTP/1850 gRPC requests": ["1200", "1850"],
    }
    for text, numbers in results.items():
        assert checked(f"We got {text}.") == numbers, text
    # Other words lead to a path, and a name can end in a whole number.
    paths = {
        "It gains 0.3 on release/2.5": ["0.3"],
        "0.81 with python/3.12 and 0.82 under cuda/12.1": ["0.81", "0.82"],
        "12 ViT-B/16 models and 14 of flask/123": ["12", "14"],
        "72.1 S/16, 81.2 Ti/16 and 1200 HTTP/1.1 requests": ["72.1", "81.2", "1200"],
        "It gets 950 https/1.1 requests per second": ["950"],
        f"0.3 {NAMED} on release/2.5": ["0.3"],
        "0.81 Qwen 0.5B/1.8B, 81 Llama-2 7B/13B and 12 A10G/24GB nodes": ["0.81", "81", "12"],
        "81.2 ViT-Base/16, 81.3 Swin-Large/384 and 81.4 Llama-7B/13B": ["81.2", "81.3", "81.4"],
        "81 ViT-L/14, 82 Swin-B/224 and 12 A10G/24 GB": ["81", "82", "12"],
        "12 issues: django/11099, 13 issues (django/11099)": ["12", "13"],
        "14 issues, see django/11099": ["14"],
        "In 2024 release/2.5 was new": [],
        "Llama-2 7B, release/2.5": [],
        "0.81 accuracy once upstream fixed release/2.5": ["0.81"],
        f"0.81 {'very ' * 20}long/0.93": ["0.81"],
    }
    for text, numbers in paths.items():
        assert checked(text) == numbers, text


def test_ranges_after_a_unit() -> None:
    assert checked("a 1.5x-2.5x speed-up") == ["1.5x", "2.5x"]
    assert checked("wall time 100s\N{EN DASH}3100s per run") == ["100", "3100"]
    # A hyphen after a word is still part of a name.
    assert checked("ResNet-50 and top-5 and GPT-4") == []
    # The 2 has the sign of the 3, and was left out as a whole number below 10.
    for text in ("2-3x faster", "2 to 3x", "2\N{EN DASH}3\N{MULTIPLICATION SIGN}", r"2-3$\times$"):
        first, second = parse_report(f"It is {text} here.").numbers
        assert first.skip is None and first.change and second.change, text
    assert checked("trained on 2-3x H100 and 2-3 seeds") == []


def test_raw_html_blocks_are_not_read() -> None:
    text = """\
Accuracy 0.81.
<script>
const data = [75, 192, 0.5];
</script>
<style>
td { font-size: 12px; }
</style>
<pre>0.99</pre>
Loss 0.23.
"""
    assert checked(text) == ["0.81", "0.23"]
    assert parse_report(text).notes == []
    # Other HTML is read: an HTML table can hold results.
    assert checked("<table><tr><td>0.5</td></tr></table>") == ["0.5"]
    report = parse_report("Accuracy 0.81.\n<script>\nvar x = 12;\n")
    assert [number.text for number in report.numbers] == ["0.81"]
    assert report.unclosed == [
        "line 2: the <script> block that starts here is never closed, "
        "so nothing after it was checked"
    ]


def test_more_dates_and_heading_numbers() -> None:
    assert checked("Knowledge cutoff 2023-12, accuracy 0.9.") == ["0.9"]
    assert checked("### 2.1: Change behavior, 2x faster") == ["2x"]
    assert checked("### 09:26 - Phase 2 took 15 minutes") == ["15"]


def test_a_number_at_the_start_of_a_heading() -> None:
    """A result there was taken for the number of the section, and nothing said so."""
    assert parsed("## 3.1 Results of 0.51") == [("3.1", "heading-number"), ("0.51", None)]
    for text in ("## 88.4 BLEU", "# 7", "### 2. Method", "## 0.93: a new best"):
        ((_, reason),) = parsed(text)
        assert reason == "heading-number", text
    assert parsed(f"## 88.4 {NAMED}") == [("88.4", None)]
    assert parsed(f"## 3.1 {TAG}") == [("3.1", "heading-number")]
    assert checked("## 93.5 % accuracy\n\n## +12% more\n\n## 2.5x faster") == [
        "93.5 %",
        "+12%",
        "2.5x",
    ]


DELTA = "\N{GREEK CAPITAL LETTER DELTA}"


def test_numbers_in_formulas() -> None:
    r"""\approx0.97 was taken for a name, as F1 is, and so was a number after a Greek letter."""
    text = r"It is $\approx0.9731$, with $\pm0.0042$, or $\sim97\%$ and $p\leq0.0314$."
    assert checked(text) == ["0.9731", "0.0042", r"97\%", "0.0314"]
    text = rf"$\Delta-0.07$, $\approx-0.3$, {DELTA}-0.2 and {DELTA}12.5%"
    assert [(n.value, n.signed) for n in parse_report(text).numbers] == [
        *((Decimal("-0.07"), True), (Decimal("-0.3"), True)),
        *((Decimal("-0.2"), True), (Decimal("12.5"), False)),
    ]
    greek = "\N{GREEK SMALL LETTER SIGMA}0.02 with \N{GREEK SMALL LETTER BETA}1=0.9"
    assert checked(greek) == ["0.02", "0.9"]
    # These are names, products and subtractions.
    text = r"$\log10$, $3\times10^{-4}$, $224\times224$ and $\mu-1.96\sigma$"
    assert parsed(text) == [
        *(("10", "identifier"), ("3", "small-integer"), ("10", "identifier")),
        *(("-4", "exponent"), ("224", None), ("224", "identifier"), ("1.96", "identifier")),
    ]


def test_marks_after_a_result_are_no_powers() -> None:
    """0.9731^{**} was skipped as the base of a power."""
    text = r"$0.9731^{**}$, 0.9812^***^, 0.97^*, $97.3^\dagger$, 0.96^a and 95^{a}, 0.94^1^"
    assert checked(text) == ["0.9731", "0.9812", "0.97", "97.3", "0.96", "95", "0.94"]
    powers = r"10^-4, 10^{-3}, 10^{+3}, 2^10, 10^(-3), 10^n, 10^{n-1}, 12^{th}, 22^{\text{nd}}, m^2"
    assert checked(powers) == []
    assert checked("93^{+2}_{-1}") == ["93", "+2", "-1"]
    assert checked("0.97^{+0.01}_{-0.02}") == ["0.97", "+0.01", "-0.02"]


def test_sizes_in_brackets() -> None:
    """(12.5GB) and (97M) were taken for the size of a model whatever came before them."""
    names = [
        *("gpt-oss (20B)", "Qwen (4B)", "Llama 3.1 (8B)", "**Zephyr** (7B)", "T5 (11B)"),
        *("BERT-base (110M)", "roberta-large (355M)", "MobileNet (3.5M)", "A100 (80GB)"),
        "**embeddinggemma (300M)**",
    ]
    for name in names:
        assert checked(f"We use {name}.") == [], name
    results = ["Memory (12.5GB)", "tokens (97M)", "Tokens (12B)", "the model (350M)", "(16GB)"]
    # A number before the brackets made it a name, and so did any capital letters.
    results += [
        "fp16 (11.7GB)",
        "int8 (12GB)",
        "Stage-2 (12.5GB)",
        "A100 (22.5GB)",
        "epoch 3 12.5GB",
    ]
    results += ["at step 3 (300M)", "FLOPs (300M)", "GMACs (12M)", "Mistral 12.5GB", "fp16 12GB"]
    results += ["300M tokens in epoch 3", "in epoch 3 300M tokens"]
    for text in results:
        assert len(checked(f"We need {text}.")) == 1, text
    assert checked("With batch size 64 (22.5GB) and Layer 12 (300M)") == ["64", "22.5", "300M"]
    hardware = (
        "an RTX 4090 (24GB), a DGX-H100 (640GB), an A100-SXM4 80GB, two T4s (16GB), 8xA100 40GB"
    )
    assert checked(f"{hardware}, Llama 3.1 405b and Qwen2.5 7B") == []
    assert checked("a ResNet 50 (25M)") == ["50"]


def test_a_number_of_devices_is_no_ratio() -> None:
    text = (
        "on 8x H100, 16x A100 80GB, 2x RTX 4090 GPUs, 12x NVIDIA H100 nodes, 8x GPUs and 16xH100."
    )
    assert checked(text) == []
    assert checked("It has 2x H100 throughput, 2x GPU utilization and 12x faster H100 runs") == [
        *("2x", "2x", "12x")
    ]
    counts = [
        *("Trained on 3x A100 for a day.", "We used 8x A100.", "a single 8X A100 80GB on AWS"),
        *("Hardware: 8x H100, NVMe", "two nodes (8x H100 at full load)", "with **8x V100**"),
        *("| GPUs |\n|---|\n| 8x H100 |", "8x A100 GPUs in one box", "It needs 2x RTX 4090."),
        *("with 4x L4, 2x T4 and 1x V100", "using 2x A100 GPUs or 1x H200"),
        *("8x A100s to train one and 4x V100s to train the other", "2x T4s were enough"),
        *("4 nodes, 8x H100 per node", "on 8x A100 (80GB)", "with 8x H100 SXM5 80GB in one box"),
        *("8x NVIDIA A100 Tensor Core GPUs", "on 2x Tesla T4", "on 4x A100 80GB PCIe."),
        *("It has 8x MI300X accelerators.", "on 2x T4 (Kaggle)", "on 4x RTX 3090 (24GB)"),
    ]
    for text in counts:
        assert checked(text) == [], text
    # They were taken for numbers of devices, and nobody checked them.
    ratios = [
        *("It was 3x A100 on this benchmark.", "That is 2x A100 at half the price."),
        *(
            "We see 10x A100 for latency.",
            "The new chip is 3x A100.",
            "It costs 3x CPUs in serving",
        ),
        *("The new chip reaches\n3x A100 on this benchmark.", "It gives 2x V100 and more."),
        *("It is 3x A100 (80GB) in speed.", "That is 2x H100 SXM5."),
    ]
    for text in ratios:
        assert len(checked(text)) == 1, text


def test_changes_with_a_hyphen() -> None:
    """A 12-point improvement was a compound, as 3-layer is."""
    text = "a 12-point improvement, a 25-fold speedup, a 12-percentage-point gain, a 15-pp drop"
    numbers = [n for n in parse_report(text).numbers if n.skip is None]
    assert [(n.text, n.change, n.points) for n in numbers] == [
        *(("12", True, True), ("25", True, False), ("12", True, True), ("15", True, True))
    ]
    percent = only("a 15-percent gain")
    assert percent.percent and percent.change
    settings = "a 12-layer model, 10-fold cross-validation, a 30-day decline, a 100-step increase"
    assert checked(settings) == []


def test_a_change_with_words_after_its_unit() -> None:
    """In a 12-point accuracy improvement, the 12 was left out as a compound."""
    changes = [
        *(
            "a 12-point accuracy improvement",
            "a 12-pp F1 gain",
            "a 15-point gap",
            "a 15-point\nlead",
        ),
        *("a 10-fold speed improvement", "a 45-second reduction", "a 300-ms improvement"),
        *("a 10-fold cross-domain speedup", "cut by 10-fold (with cross-validation)"),
        *("a 12-GB saving", "a 45-second latency reduction", "a 1500-token reduction"),
        *(
            "cut by 12-fold",
            "cut by 12-fold in all runs",
            "a reduction of 12-fold",
            "3.2-point lead",
        ),
    ]
    for text in changes:
        assert only(text).change, text
    levels = [
        *("chosen by 10-fold cross-validation", "scored by 10-fold stratified CV", "up 10-fold CV"),
        *("encoded by 12-layer BERT", "a reduction of 12-layer models", "a 10-point Likert scale"),
        *("a 100-point rating scale", "11-point interpolated precision", "a 10-fold data split"),
        *("by 10-fold crossvalidation", "by 10-fold cross validation", "in 10-fold CVs"),
        *("a 24-hour run gains more", "a 10-fold CV improvement", "a 12-point-of-sale system"),
    ]
    for text in levels:
        assert checked(text) == [], text


def test_versions_and_values_after_the_name_of_software() -> None:
    # Without a unit from the list these were a year or a version, and nobody was told.
    units = [
        "TPS",
        "QPS",
        "fps",
        "milliseconds",
        "microseconds",
        "msec",
        "\u00b5s",
        "\u03bcs",
        "GFLOPS",
    ]
    for unit in [*units, "W", "Hz", "MB", "GiB", "dollars", "img/s", "steps per second"]:
        assert checked(f"It is 1950 {unit}.") == ["1950"], unit
    assert checked("It costs $2000 in 2024, and 1532 TPS on vLLM 0.12") == ["2000", "1532"]
    assert checked("vLLM 1532 TPS, PyTorch 12.5 FPS and each step 45 \u03bcs") == [
        "1532",
        "12.5",
        "45",
    ]
    versions = "Ubuntu 24.04, NumPy 1.26, CUDA 12.4, macOS 14.5, Algorithm 2.1 and PyTorch 2.5"
    assert checked(versions) == []
    assert checked("JAX 0.853, PyTorch 0.85, vLLM 2.315 and CUDA 0.30") == [
        *("0.853", "0.85", "2.315", "0.30")
    ]
    assert checked("JAX 0.4, vLLM 0.11, PyTorch 2.10, TensorFlow 2.15 and Ubuntu 24.04") == []
    results = "JAX 96.1, PyTorch 97.3, Linux 1532.4, our algorithm 97.3 and CUDA 12.4 s"
    assert checked(results) == ["96.1", "97.3", "1532.4", "97.3", "12.4"]
    # A whole number can be one too, but not after a word that counts things.
    assert checked("PyTorch 1532, JAX 100 and vLLM 1,711") == ["1532", "100", "1,711"]
    assert checked("PyTorch 2, Ubuntu 24, RTX 4090, seed 1234, step 2000 and task 137") == []
    assert checked("1950 ms, 2000 tok/s and 2024 tokens in 2024") == ["1950", "2000", "2024"]


def test_an_empty_line_in_a_quote() -> None:
    """The second table had the columns of the first, so its 0.99 was the number of a row."""
    first = "> | # | Model | Acc (%) |\n> |---|---|---|\n> | 1 | A | 92.3 |\n"
    second = "> | Acc | F1 | Loss |\n> |---|---|---|\n> | 0.99 | 0.97 | 0.12 |\n"
    for empty in (">\n", "> \n", ">>\n"):
        report = parse_report(first + empty + second)
        assert [(n.text, n.percent, n.skip) for n in report.numbers] == [
            *(("1", False, "row-number"), ("92.3", True, None), ("0.99", False, None)),
            *(("0.97", False, None), ("0.12", False, None)),
        ]
    # A paragraph ends there too: a list can start, and inline code cannot go on.
    assert checked("> Results:\n>\n> 12. Accuracy 0.923") == ["0.923"]
    assert checked("> a ` 0.5\n>\n> b ` 0.6") == ["0.5", "0.6"]
    assert checked("> a ` 0.5\n> b ` 0.6") == ["0.6"]
    # A directive on a line of its own covers the next line.
    assert checked("> <!-- proofofrun: ignore -->\n> 0.7\n> 0.8") == ["0.8"]


def test_a_count_with_marks_in_a_table() -> None:
    """The best count of a table is often in bold. It was left out as a small number."""
    cells = [
        "**9**",
        "*9*",
        "__9__",
        "$9$",
        r"$\mathbf{9}$",
        "<b>9</b>",
        "~~9~~",
        "**9** (90%)",
        "**9/10**",
    ]
    for cell in cells:
        numbers = checked(f"| Model | Solved |\n|---|---|\n| ours | {cell} |")
        assert numbers[0] == "9", cell
    assert checked("| Model | Solved |\n|---|---|\n| ours | **9** of them |") == []
    for text in (f"**9** {TAG}", f"$9$ {TAG}", rf"$\mathbf{{9}}$ {TAG}"):
        assert checked(text) == ["9"], text


def test_numbers_in_names_with_an_index() -> None:
    names = [
        *(r"AP$_{50}$", r"$\mathrm{AP}_{75}$", r"$F_{0.5}$", r"$\beta_{2.5}$", "AP<sub>50</sub>"),
        *(
            r"mAP$_{50:95}$",
            "mAP50:95",
            "mAP@[50:95]",
            "mAP@IoU=0.5",
            "\u03c00.5",
            "H<sub>12</sub>",
        ),
    ]
    for name in names:
        assert checked(f"The {name} is 0.43.") == ["0.43"], name
    # After a number it is an error.
    text = r"$0.93_{0.02}$, $93.2\%_{0.4}$, 0.91$_{0.03}$, $4.5B_{0.2}$ and 0.92<sub>0.04</sub>"
    assert checked(r"$\approx93_{0.4}$ and $\sim0.93_{0.02}$") == ["93", "0.4", "0.93", "0.02"]
    assert checked(text) == [
        *("0.93", "0.02", r"93.2\%", "0.4", "0.91", "0.03", "4.5B", "0.2", "0.92", "0.04")
    ]
    # The median, and what it is.
    assert checked("P50:95 ms and P99:450 ms") == ["95", "450"]
    # A change.
    changes = r"86.1$\uparrow_{2.3}$, $87.1\downarrow_{2.4}$, $88.1\Uparrow_{2.5}$, $89.1\pm_{0.6}$"
    assert checked(changes) == ["86.1", "2.3", "87.1", "2.4", "88.1", "2.5", "89.1", "0.6"]


def test_a_name_with_an_at_sign_and_a_result() -> None:
    """What is after the = was always taken for a threshold, as in mAP@IoU=0.5."""
    results = [
        *("Recall@K=0.62", "NDCG@k=0.62", "Hits@N=0.62", "MRR@all=0.62", "F1@best=0.62"),
        *("Acc@test=0.62", "WER@greedy=0.62", "latency@median=0.62", "**R@k**=0.62"),
        # One letter can be a threshold too, as in P@R=0.9, but MAP@R is the name of a metric.
        *("MAP@R=0.62", "NDCG@p=0.62", "Precision@R=0.62", "Acc@T=0.62"),
    ]
    for text in results:
        assert checked(f"We got {text} here.") == ["0.62"], text
    assert checked("Recall@K=62%, Acc@best=81, MAP@R=62 and K=10") == ["62%", "81", "62", "10"]
    thresholds = [
        *("mAP@IoU=0.5", "AP@iou=0.75", "AP@OKS=0.5", "TPR@FPR=0.01", "TAR@FAR=1e-4"),
        *("MR@FPPI=0.1", "F1@threshold=0.5", "F1@tau=0.5", "P@Recall=0.9", "FNMR@FMR=0.001"),
        *("P@Rec=0.9", "Sens@Spec=0.95", "Recall@K=10", "NDCG@k=5", "Hits@top=20", "Acc@epoch=30"),
    ]
    for text in thresholds:
        assert checked(f"The {text} is 0.62.") == ["0.62"], text


def test_equations_hours_and_addresses_with_umlauts() -> None:
    text = "Eq. (12), Eqs. (13) and Equation (2.1), at 10 am, 11pm, 10-11 am, 12 a.m. and 10 PM."
    assert checked(text) == []
    assert checked("In (12) and 13 (14), 11 amps and 10.5 am") == ["12", "13", "14", "11", "10.5"]
    assert checked("with more layers (12) and fewer errors per run (15)") == ["12", "15"]
    assert checked("See https://example.org/Gr\u00f6\u00dfe?x=42 now.") == []
    assert checked("\u89c1https://example.org/\u51c6\u786e\u738793.1") == ["93.1"]


def test_addresses_and_paper_ids_end_with_their_cell() -> None:
    """In a table without spaces, the numbers in the cells after an address were not read."""
    table = "|Run|Acc|\n|---|---|\n|{}|0.97|\n"
    for name in ("https://example.com/runs/1", "www.example.com/2.5", "10.1093/abc.2"):
        assert checked(table.format(name)) == ["0.97"]
    papers = "10.1145/3292500.3330701, 10.48550/arXiv.2106.09685, 10.1000/182"
    assert checked(papers) == []
    # A version was blanked in the first, and the last three were read as two results.
    papers = "10.18653/v1/N19-1423, 10.1109/5.726791, 10.1109/29.1644, doi:10.1162/9.8765"
    assert parsed(f"{papers}, 10.1234/9.87654") == []
    assert parsed(papers) == []
    assert checked("The loss is 10.1234/9.8765.") == ["10.1234", "9.8765"]
    assert checked("The losses are 10.1234/9.87 and 10.0012/12.5") == [
        *("10.1234", "9.87", "10.0012", "12.5")
    ]


def test_thousands_with_other_marks_than_a_comma() -> None:
    spaces = ("\N{NO-BREAK SPACE}", "\N{THIN SPACE}", "\N{NARROW NO-BREAK SPACE}")
    for mark in ("{,}", "\\,", *spaces):
        assert [n.value for n in parse_report(f"$12{mark}345{mark}678$").numbers] == [12_345_678]
        assert [n.value for n in parse_report(f"It is 2{mark}024.5").numbers] == [Decimal("2024.5")]
    assert checked("12 345 and 12{,}34 and 0{,}81") == ["12", "345", "12", "34", "81"]
    # A year has no such mark.
    assert checked("In 2024 a total of 2,024 were kept") == ["2,024"]


def test_one_percent_sign_for_two_numbers() -> None:
    """The 92.3 of 92.3 ± 0.3% was not compared as a percentage, and a true one was flagged."""
    plus_minus = "\N{PLUS-MINUS SIGN}"
    texts = [
        *(f"92.3 {plus_minus} 0.3%", "92.3+/-0.3%", r"$92.3 \pm 0.3\%$", r"92.3 $\pm$ 0.3%"),
        *("91.5-92.3%", "91.5\N{EN DASH}92.3%", "91.5 to 92.3%", "**5**-**7**%", "2-3 percent"),
    ]
    for text in texts:
        numbers = parse_report(text).numbers
        assert [(n.percent, n.skip) for n in numbers] == [(True, None)] * 2, text
    assert [n.percent for n in parse_report("at 0.81 and 92%, 64 - 92%, 0.81, 92%").numbers] == [
        *(False, True, False, True, False, True)
    ]
    assert checked("The 5-95% interval and Tables 2-3 with 40%") == ["40%"]
    assert checked("It rose from epoch 10 to 92%, and from Table 12 to 40%") == ["92%", "40%"]
    # The words around a range are meant for both of its numbers as well.
    for text in ("10-20% fewer", "by 10-20%", "a drop of 0.4-0.6 points", "10 to 20 ms faster"):
        assert [n.change for n in parse_report(text).numbers] == [True, True], text
    assert [n.change for n in parse_report("It rose by 0.4 to 0.93").numbers] == [True, False]


def test_what_stands_between_a_number_and_its_percent_sign() -> None:
    texts = [r"$\mathbf{92.3}\%$", "<b>92.3</b>%", "_92.3_%", "92.3&nbsp;%", "(92.3)%", "$92.3$ %"]
    for text in texts:
        assert only(text).percent, text


def test_ratios_in_formulas() -> None:
    """The 3 of $3\\times$ was a whole number below 10, and nobody was told."""
    text = r"$3\times$ faster, $3 \times$, 3$\times$, $2.5\times$ and $12\times$"
    numbers = parse_report(text).numbers
    assert [(n.value, n.change, n.skip) for n in numbers] == [
        (Decimal(value), True, None) for value in ("3", "3", "3", "2.5", "12")
    ]
    assert checked(r"$3\times10^{-4}$, $3 \times N$, 3$\times$224 and $3 \times \alpha$") == ["224"]


def test_a_long_list_of_numbers_with_commas() -> None:
    """1,111,111 and so on, 10,000 times, took 7 s when it did not end as a number does."""
    started = time.process_time()
    numbers = parse_report("1" + ",111" * 40_000 + "1").numbers
    assert len(numbers) == 40_001 and time.process_time() - started < 30


def test_three_results_with_slashes_are_not_a_date() -> None:
    """P/R/F1 of 81/85/83 was taken for a date, and nothing said so."""
    assert checked("P/R/F1 are 81/85/83 on the test set.") == ["81", "85", "83"]
    assert checked("Precision/recall/AUC = 0.71/0.65/0.68") == ["0.71", "0.65", "0.68"]
    assert checked("Hits at 45/67/78, and 1024/64/99.") == ["45", "67", "78", "1024", "64", "99"]
    assert checked("On 12/10/2026, 31/12/25, 1/5/26, 2026/12/10 and 2026-12-10.") == []


def test_a_wrapped_line_that_starts_with_a_number() -> None:
    """The perplexity was taken for the number of a list item, and nothing said so."""
    assert checked("It reaches a test perplexity of\n130. The baseline has 145.") == ["130", "145"]
    assert checked("> It reaches a perplexity of\n> 130. That is low.") == ["130"]
    assert checked("- It reaches a perplexity of\n  130. That is low.") == ["130"]
    # A list can start after an empty line, a heading or a rule, and with a 1 anywhere.
    assert checked("Steps:\n\n12. Train for 20 epochs\n13. Test\n") == ["20"]
    assert checked("## Steps\n12. Train\n13. Test\n") == []
    assert checked("Steps\n-----\n12. Train\n") == []
    assert checked("Steps:\n1. Train for\n   20 epochs\n12. Test\n    - More\n14. End\n") == ["20"]
    # The list has ended with the paragraph after it.
    assert checked("1. Train\n\nThe perplexity is\n130. That is low.") == ["130"]


def test_text_between_two_rules_is_not_front_matter() -> None:
    """A report that started with a rule lost its first section, and nothing said so."""
    assert checked("---\nWe found an accuracy of 0.97.\n---\nThe end.\n") == ["0.97"]
    assert checked("---\n\n- accuracy 0.97\n- loss 0.12\n\n---\n") == ["0.97", "0.12"]
    # A key cannot start with a mark that means something else in YAML.
    assert checked("---\n**Accuracy**: 0.97\n---\n") == ["0.97"]
    assert checked("---\n| a: 0.97 |\n---\n") == ["0.97"]
    front = '---\ntitle: A 0.5\ntags:\n- 0.6\n# 0.7\n"a b": 0.8\nmore: >\n  0.9\nlist: [\n]\n---\n'
    assert checked(front + "Accuracy 0.97\n") == ["0.97"]


def test_code_blocks_front_matter_and_comments_are_not_read() -> None:
    text = """\
---
title: Report 7
version: 0.3
---
Real 0.11 here.

```python
accuracy = 0.99
```

~~~
0.98
~~~

<!-- an aside about 0.97 -->
<!--
a longer aside about 0.96
-->
Also real: 0.12.
"""
    assert checked(text) == ["0.11", "0.12"]


@pytest.mark.parametrize(
    "text",
    [
        "- item\n\n    ```\n    0.51\n    ```\n- {after}",
        "1. item\n   - nested\n     ```python\n     x = 0.51\n     ```\n\n   {after}",
        "- ```python\n  x = 0.51\n  ```\n{after}",
        "10. ~~~\n    0.51\n    ~~~\n\n    {after}",
        "> ```\n> 0.51\n> ```\n> {after}",
        "> > ```\n> > 0.51\n> > ```\n> {after}",
        "> ```\n> 0.51\n\n{after}",  # the end of the quote is the end of the block
        "> - item\n>\n>   ```\n>   0.51\n>   ```\n>\n> {after}",
        "```\n> ```\n0.51\n```\n{after}",  # the second line is part of the block
        "```\n    ```\n0.51\n```\n{after}",
        "> ~~~\n> ```\n> 0.51\n> ~~~\n{after}",
        "- 2. ```\n     0.51\n     ```\n{after}",
        "- > ```\n  > 0.51\n  > ```\n{after}",
    ],
)
def test_code_blocks_in_lists_and_quotes(text: str) -> None:
    """The numbers in them were flagged."""
    report = parse_report(text.format(after="Accuracy 0.62"))
    assert [(n.text, n.skip) for n in report.numbers] == [("0.62", None)]
    assert report.unclosed == []


@pytest.mark.parametrize("fence", ["```", "~~~"])
@pytest.mark.parametrize(
    ("marker", "gap"), [("1.", "\n"), ("-", "\n\n"), ("10.", "\n"), ("* -", "\n")]
)
def test_text_between_two_items_that_start_with_code(marker: str, gap: str, fence: str) -> None:
    """The end of the first block was taken for a start, so an invented 0.99 passed --strict."""
    space = " " * (len(marker) + 1)
    code = f"{marker} {fence}bash\n{space}python train.py 0.51\n{space}{fence}{gap}"
    text = f"{code}{marker} Accuracy rises to 0.99 with it.{gap}{code}\nThe baseline has 0.81.\n"
    assert checked(text) == ["0.99", "0.81"]


@pytest.mark.parametrize("mark", ["`", "~"])
def test_a_code_block_that_shows_a_code_block(mark: str) -> None:
    """A shorter fence does not close a longer one, and one of the other kind never does."""
    shown = f"{mark * 3}\n0.51\n{mark * 3}\n{'~`'[mark == '~'] * 4}\n0.52"
    assert checked(f"{mark * 4}markdown\n{shown}\n{mark * 4}\n0.7") == ["0.7"]
    assert checked(f"{mark * 3}\n0.51\n{mark * 5}\n0.7") == ["0.7"]  # a longer one does


def test_a_code_block_that_goes_on_outside_its_list_item() -> None:
    """Markdown ends it there. Text after a block that nobody closed was skipped silently."""
    item = "is not indented like the list item whose code block starts on line"
    report = parse_report("- ```\n  0.51\n- Accuracy 0.99\n- ```\n  0.52\n  ```\n- 0.7\n")
    assert [n.text for n in report.numbers] == ["0.7"]
    assert report.unclosed == [f"lines 3 to 5 were read as code, but the first of them {item} 1"]
    # More often it is code that somebody forgot to indent.
    report = parse_report("1. Run it:\n   ```\nlr=0.51\n   ```\n2. Accuracy 0.99\n")
    assert [n.text for n in report.numbers] == ["0.99"]
    assert report.unclosed == [f"line 3 was read as code, but it {item} 2"]
    # To the end of the file, or of the quote.
    report = parse_report("- ```\n  0.51\n\nAccuracy 0.99\n")
    assert report.numbers == []
    assert report.unclosed == [f"line 4 was read as code, but it {item} 1"]
    report = parse_report("> - ```\n>   0.51\n> 0.99\n\nAccuracy 0.7\n")
    assert [n.text for n in report.numbers] == ["0.7"]
    assert report.unclosed == [f"line 3 was read as code, but it {item} 1"]
    # Tabs, and code that is indented but not in a list.
    for text in ("- a\n\t```\n\t0.5\n\t```\n", "-\t```\n\t0.5\n\t```\n", "  ```\n0.5\n  ```\n"):
        report = parse_report(text)
        assert report.unclosed == [] and report.numbers == [], text


def test_what_does_not_open_a_code_block() -> None:
    """Text that is indented by four spaces is code of another kind, which is read as text."""
    assert checked("text\n\n    ```\n    0.51\n    ```\n") == ["0.51"]
    assert checked("- item\n\ntext\n\n    ```\n    0.51\n") == ["0.51"]


def test_off_and_on_directives() -> None:
    text = """\
<!-- proofofrun: off -->
The method section mentions 0.5 and 64.
<!-- proofofrun: on -->
The result is 0.6.
"""
    report = parse_report(text)
    assert [(n.text, n.ignored) for n in report.numbers] == [
        ("0.5", True),
        ("64", True),
        ("0.6", False),
    ]


def test_ignore_directive_covers_its_line_or_the_next_one() -> None:
    text = """\
<!-- proofofrun: ignore -->

Ignored 0.7 here.
Checked 0.8 here.
Ignored 0.9 here. <!-- proofofrun: ignore -->
Checked 1.5 here.
"""
    assert checked(text) == ["0.8", "1.5"]


def test_run_and_commit_directives() -> None:
    text = """\
<!-- proofofrun: run=ABCDEF123456 commit=v1.0 -->
Accuracy 0.9 and 0.8 [run:bbbbbb222222].
<!-- proofofrun: run= commit= -->
Accuracy 0.7.
"""
    report = parse_report(text)
    seen = [(n.text, n.default_run, n.claim, bool(n.citation)) for n in report.numbers]
    assert seen == [
        ("0.9", None, "v1.0", True),
        ("0.8", None, "v1.0", True),
        ("0.7", None, None, False),
    ]
    first = parse_report("<!-- proofofrun: run=ABCDEF123456 -->\nAccuracy 0.9.\n").numbers[0]
    assert first.default_run == "abcdef123456" and first.citation is None


def test_a_comment_quoted_in_backticks_is_not_a_directive() -> None:
    text = """\
Write `<!-- proofofrun: off -->` to switch checking off. Accuracy 0.61.
Write `<!-- proofofrun: run=abcdef123456 commit=v1.0 -->` to name a run. Accuracy 0.62.
A comment opens with `<!--` in Markdown. Accuracy 0.63.
Accuracy 0.64 on the next line.
`code` and a real one: accuracy 0.65. <!-- proofofrun: ignore -->
"""
    report = parse_report(text)
    seen = [(n.text, n.ignored, n.default_run, n.claim) for n in report.numbers]
    assert seen == [
        ("0.61", False, None, None),
        ("0.62", False, None, None),
        ("0.63", False, None, None),
        ("0.64", False, None, None),
        ("0.65", True, None, None),
    ]
    assert report.notes == []
    # The quoted text is still part of the line that is shown for a number.
    assert report.numbers[0].source.startswith("Write `<!-- proofofrun: off -->` to")


def test_a_backtick_inside_a_comment_is_part_of_the_comment() -> None:
    text = """\
<!-- it's `odd --> Accuracy 0.71 and `0.99` in code.
Accuracy 0.72. <!-- `a` and `b` --> Accuracy 0.73.
<!-- proofofrun: ignore --> Accuracy 0.74 `<!--` unclosed in code.
Accuracy 0.75.
"""
    assert checked(text) == ["0.71", "0.72", "0.73", "0.75"]
    assert parse_report(text).notes == []


@pytest.mark.parametrize(
    "text",
    [
        "We ran `python train.py\n--sampler new` and accuracy rose to 0.99 with `adam`.",
        "We ran `python train.py --lr\n0.51` and got 0.99.",
        "> We ran `python train.py --lr\n> 0.51` and got 0.99.",
        "> We ran `python train.py --lr\n0.51` and got 0.99.",  # the quote goes on
        "- We ran `python train.py\n  --lr 0.51\n  --seed 0.52` and got 0.99.",
        "We ran `` echo `date`\n0.51 `` and got 0.99 ``` with it.",
        "We ran `python train.py --lr\n2. 0.51` and got 0.99.",  # not an item, as it is no 1
        "We ran `python train.py --lr\n    ``` 0.51` and got 0.99.",
    ],
)
def test_inline_code_that_goes_on_in_the_next_line(text: str) -> None:
    """Each line was read alone, so the text between two pieces of code was taken for code."""
    assert checked(text) == ["0.99"]
    assert parse_report(text).notes == []


@pytest.mark.parametrize(
    "between",
    [
        "\n\n",
        "\n- ",
        "\n1. ",
        "\n> ",
        "\n# ",
        "\n---\n",
        "\n***\n",
        "\n```\n0.51\n```\n",
        "\n<!-- 0.51 -->\n",
        "\n<div>\n",
        "\n| a | b |\n|---|---|\n| c | d |\n",
        "\n<!-- proofofrun: ignore -->\n0.51 is ignored\n",
    ],
)
def test_inline_code_ends_with_its_paragraph(between: str) -> None:
    """A backtick without a partner there is an ordinary character."""
    text = f"One odd ` here{between}and 0.99 ` there."
    assert checked(text) == ["0.99"]
    assert parse_report(text).notes == []


def test_backticks_that_do_not_start_code() -> None:
    assert checked(r"An escaped \` and 0.98 \` or 0.99.") == ["0.98", "0.99"]
    assert checked(r"In code it is a backslash: `0.51\` 0.98 `0.52\`.") == ["0.98"]
    assert checked("<a title='`'> 0.98 `0.51`") == ["0.98"]
    assert checked("<https://example.com/`> 0.98 `0.51`") == ["0.98"]
    # Each cell of a table is read on its own.
    assert checked("| a ` | b |\n|---|---|\n| ` 0.97 | ` 0.98 | `0.51` |\n") == ["0.97", "0.98"]


@pytest.mark.parametrize(
    "text",
    [
        "Accuracy 0.81. <!-- TODO: which split\n\nIt rises to 0.99.\n",
        "Accuracy 0.81.\n- <!-- TODO: which split\n- It rises to 0.99.\n",
        "Accuracy 0.81.\n\n- One\n\n  <!-- TODO: which split\n\nIt rises to 0.99.\n",
        "Accuracy 0.81.\n> <!-- TODO: which split\n\nIt rises to 0.99.\n",
        "Accuracy 0.81.\n    <!-- TODO: which split\n\nIt rises to 0.99.\n",
        "Accuracy 0.81.\n\n    <!-- TODO: which split\n\nIt rises to 0.99.\n",
        "| 0.81 | <!-- TODO |\n|---|---|\n| 0.81 | <!-- TODO |\n| 0.99 | b |\n",
    ],
)
def test_a_comment_that_does_not_end_in_its_paragraph(text: str) -> None:
    """Markdown shows it, and all after it. The invented 0.99 was skipped, and nothing said so."""
    report = parse_report(text + "\n<!-- a note about 0.51 -->\n")
    assert [number.text for number in report.numbers] == ["0.81", "0.99"]
    assert report.unclosed == [] and report.notes == []


def test_where_a_comment_ends() -> None:
    assert checked("Accuracy <!-- was 0.51\nor 0.52 --> 0.99") == ["0.99"]
    assert checked("- <!-- was 0.51\n  or 0.52 --> 0.98\n- 0.99") == ["0.98", "0.99"]
    # One at the start of a line goes on over empty lines, and over what looks like a list.
    assert checked("Text\n<!-- was 0.51\n\n- `0.52\n\n0.53 --> 0.98 `\n0.99") == ["0.98", "0.99"]
    assert checked("- One\n\n<!-- was 0.51\n\n0.52 -->\n0.99") == ["0.99"]
    assert checked("<!--> 0.98\n\n0.99 <!-- 0.51 -->") == ["0.98", "0.99"]  # a whole comment


def test_an_unknown_directive_is_reported() -> None:
    report = parse_report("<!-- proofofrun: of -->\nAccuracy 0.9\n")
    assert report.notes == ["line 1: unknown proofofrun directive 'of'"]
    assert checked("<!-- proofofrun: of -->\nAccuracy 0.9\n") == ["0.9"]


def test_front_matter_has_to_be_closed() -> None:
    # A first line of dashes with nothing closing it is a rule, not front matter.
    assert checked("---\n\nAccuracy is 0.99 and the gain is +45%.\n") == ["0.99", "+45%"]
    assert checked("---\ntitle: 0.5\n...\nAccuracy is 0.99.\n") == ["0.99"]
    assert checked("\n---\ntitle: 0.5\n---\nAccuracy is 0.99.\n") == ["0.5", "0.99"]


def test_three_backticks_inside_a_sentence_do_not_open_a_code_block() -> None:
    text = "```json``` shows the config, and accuracy is 0.99.\nThe loss is 0.25.\n"
    assert checked(text) == ["0.99", "0.25"]
    assert parse_report(text).notes == []
    # A fence may name a language, and a tilde fence may contain backticks.
    assert checked("```python title\nx = 0.5\n```\nAccuracy 0.75.\n") == ["0.75"]
    assert checked("~~~ `odd`\nx = 0.5\n~~~\nAccuracy 0.75.\n") == ["0.75"]


def test_a_code_block_or_comment_that_is_never_closed_is_reported() -> None:
    report = parse_report("Accuracy 0.5.\n\n```\nx = 0.99\n\nAccuracy 0.75.\n")
    assert [number.text for number in report.numbers] == ["0.5"]
    assert report.unclosed == [
        "line 3: the code block that starts here is never closed, so nothing after it was checked"
    ]
    report = parse_report("Accuracy 0.5.\n<!-- an aside\nAccuracy 0.75.\n")
    assert [number.text for number in report.numbers] == ["0.5"]
    assert report.unclosed == [
        "line 2: the comment that starts here is never closed, so nothing after it was checked"
    ]


def test_directives_work_on_whole_lines() -> None:
    # An off and an on in one line cancel out, and a directive covers its whole line.
    text = "Shown 0.11 <!-- proofofrun: off --> also 0.55 <!-- proofofrun: on --> and 0.66\n"
    assert checked(text) == ["0.11", "0.55", "0.66"]
    text = """\
Before 0.11 <!-- proofofrun: off -->
middle 0.22
last 0.33 <!-- proofofrun: on --> after 0.44
"""
    assert checked(text) == ["0.33", "0.44"]
    report = parse_report("Before 0.11 <!-- proofofrun: run=abcdef123456 --> after 0.22\n")
    assert [number.default_run for number in report.numbers] == ["abcdef123456"] * 2


def test_an_indented_code_block_is_read_as_text() -> None:
    assert checked("Text.\n\n    indented 0.44\n\nvalue 0.55\n") == ["0.44", "0.55"]


def test_a_link_definition_is_not_prose_but_a_line_that_looks_like_one_is() -> None:
    text = """\
[1]: https://example.com/2024/report-42 "Report 3.5"
[data]: <files/run 12.csv>
[Note]: accuracy was 0.81 on 160 samples
"""
    assert checked(text) == ["0.81", "160"]
    # In the middle of a paragraph it is text. The 0.99 was skipped, and nothing said so.
    assert checked("The baseline reaches 0.81, and\n[ours]: 0.99\n") == ["0.81", "0.99"]
    assert checked("# Links\n[a]: 0.51\n[b]: 0.52\n\n[c]: 0.53\n") == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The loss is <baseline 0.81 on all sets but >0.25 on one.", ["0.81", "0.25"]),
        ("The best model is [ours](accuracy 0.99).", ["0.99"]),
        ("The confusion matrix is [0.91 0.09][0.12 0.88].", ["0.91", "0.09", "0.12", "0.88"]),
        ("It is better [^see the appendix, 0.99] with dropout.", ["0.99"]),
        ("[^see the appendix, 0.98]: it is 0.99 there", ["0.98", "0.99"]),
        (r"Escaped: \<b a='0.98'> and [a\](0.99).", ["0.98", "0.99"]),
        ("See [the table][results 0.99].", ["0.99"]),
    ],
)
def test_text_that_only_resembles_a_link_or_a_tag(text: str, expected: list[str]) -> None:
    """Markdown shows it. Its numbers were skipped, and nothing said so."""
    assert checked(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "See [the paper](https://example.com/a_(b)_2.5) now.",
        "See [the paper](<files/run 2.5.csv> 'Table 3.5') now.",
        'See [![a](b2.5.png "3.5")](c(d(4.5)).md) now.',
        "See <img alt='a > 2.5' width=\"3.5\" hidden/> and <b\n id='4.5'>this</b > now.",
        "See [the table][Results  2.5] now.\n\n[results 2.5]: https://example.com (Table 3.5)",
        "See the note[^a2.5] now.\n\n[^a2.5]: Text.",
    ],
)
def test_links_and_tags_are_not_read(text: str) -> None:
    assert checked(text) == []


def test_bracketed_whole_numbers_are_read_as_reference_marks() -> None:
    # A known gap, stated in docs/reference.md: these are never checked.
    assert checked("Accuracy 82.3% (CI [80, 85]), sizes [16, 32, 64].") == ["82.3%"]
    assert checked("CI [0.80, 0.85] and (80, 85) are read.") == ["0.80", "0.85", "80", "85"]


def test_a_decimal_comma_is_not_understood() -> None:
    assert parsed("Genauigkeit 0,81 erreicht.") == [("0", "small-integer"), ("81", None)]


def test_which_comments_are_directives() -> None:
    # Lower case, and opened and closed on one line.
    assert checked("<!-- PROOFOFRUN: OFF -->\nAccuracy 0.5.\n") == ["0.5"]
    assert checked("<!--\nproofofrun: off\n-->\nAccuracy 0.5.\n") == ["0.5"]
    assert parse_report("<!--\nproofofrun: off\n-->\nAccuracy 0.5.\n").notes == []
    # An ignore covers its line wherever it stands on it.
    assert checked("first 0.11 <!-- proofofrun: ignore --> same 0.22\nnext 0.33\n") == ["0.33"]
    # tree= is another spelling of commit=.
    report = parse_report("<!-- proofofrun: tree=v1.0 -->\nAccuracy 0.5.\n")
    assert report.numbers[0].claim == "v1.0" and report.notes == []
    # Indented code is read as ordinary text, so a directive in it is obeyed.
    text = "Text.\n\n    <!-- proofofrun: off -->\n    indented 0.44\n\nvalue 0.55\n"
    assert checked(text) == []
