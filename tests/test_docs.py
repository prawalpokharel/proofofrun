"""Links in the documentation lead somewhere, and its lists are those of the code."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from proofofrun.cli import PROBLEM_LABELS
from proofofrun.numbers import LABEL_WORDS
from proofofrun.snippet import AGENT_SNIPPET

ROOT = Path(__file__).resolve().parents[1]
ON_GITHUB = "https://github.com/prawalpokharel/proofofrun/blob/main/"


def prose(path: Path) -> list[str]:
    """The lines of a Markdown file that are outside fenced code."""
    lines, fence = [], None
    for line in path.read_text(encoding="utf-8").splitlines():
        mark = re.match(r"\s*(`{3,}|~{3,})", line)
        if mark and fence is None:
            fence = mark.group(1)
        elif mark and line.strip() == fence:
            fence = None
        elif fence is None:
            lines.append(line)
    return lines


def headings(path: Path) -> set[str]:
    """The ids that GitHub gives the headings of a file."""
    titles = [line.lstrip("#").strip() for line in prose(path) if re.match(r"#{1,6} ", line)]
    return {re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-") for title in titles}


def links(path: Path) -> list[str]:
    """Where the links of a file lead: ``[text](target)`` and ``[name]: target``."""
    text = "\n".join(prose(path))
    return re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r"(?m)^\[[^\]]+\]: (\S+)$", text)


def lost(path: Path, targets: list[str]) -> list[str]:
    """The targets, relative to ``path``, that name no file or no heading."""
    missing = []
    for target in targets:
        name, _, heading = target.partition("#")
        file = path.parent / name if name else path
        if not file.exists() or (heading and heading not in headings(file)):
            missing.append(target)
    return missing


def test_the_readme_links_work_on_pypi_too() -> None:
    """PyPI shows the README as well, and a relative link leads nowhere there."""
    readme = ROOT / "README.md"
    found = links(readme)
    here = [link.removeprefix(ON_GITHUB) for link in found if link.startswith(ON_GITHUB)]
    assert len(here) >= 5
    assert lost(readme, here) == []
    in_page = [link for link in found if link.startswith("#")]
    assert in_page and lost(readme, in_page) == []
    others = [link for link in found if not link.startswith((ON_GITHUB, "#"))]
    assert [link for link in others if not link.startswith("https://")] == []


@pytest.mark.parametrize("name", ["reference.md", "eval.md"])
def test_the_links_between_the_docs_work(name: str) -> None:
    page = ROOT / "docs" / name
    found = [link for link in links(page) if not link.startswith("https://")]
    assert len(found) >= 5
    assert lost(page, found) == []


def test_every_named_link_of_the_readme_has_a_target() -> None:
    """``[LICENSE]`` is a link only if a line at the end says where it leads."""
    text = "\n".join(prose(ROOT / "README.md"))
    named = {" ".join(name.split()) for name in re.findall(r"(?m)^\[([^\]]+)\]: ", text)}
    body = re.sub(r"`[^`]*`", "", re.sub(r"(?m)^\[[^\]]+\]: .*$", "", text))
    used = {" ".join(name.split()) for name in re.findall(r"\[([^\]]+)\](?![(:\[])", body)}
    assert used == named


def test_the_reference_shows_the_instructions_that_snippet_prints() -> None:
    page = (ROOT / "docs" / "reference.md").read_text(encoding="utf-8")
    assert f"\n```markdown\n{AGENT_SNIPPET}```\n" in page


def test_the_verdicts_that_the_reference_lists() -> None:
    """The words in the output with --json were nowhere explained."""
    page = (ROOT / "docs" / "reference.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| `([A-Z ]+)` \| `([a-z-]+)` \| ", page, re.M)
    assert {status: label for label, status in rows} == PROBLEM_LABELS


def test_the_words_that_the_reference_lists() -> None:
    """A result after one of them is passed over, so a reader has to be able to look them up."""
    text = " ".join((ROOT / "docs" / "reference.md").read_text(encoding="utf-8").split())
    lists = re.findall(r"(?:label words, in upper or lower case,|of software) are: ([^.]*)\.", text)
    assert len(lists) == 2
    assert {word for part in lists for word in part.split(", ")} == LABEL_WORDS
