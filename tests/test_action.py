"""The GitHub Action: its script, run as a runner does it, in clones like those of a workflow."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import textwrap
import zipfile
from collections.abc import Mapping
from pathlib import Path

import pytest

import proofofrun
from conftest import PY, TRAIN, TRAIN_COMMAND, Sandbox

ROOT = Path(__file__).resolve().parents[1]


def step(inputs: Mapping[str, str]) -> tuple[str, dict[str, str]]:
    """What a runner makes of action.yml: the script of its step, and the step's variables."""
    head, _, body = (ROOT / "action.yml").read_text(encoding="utf-8").partition("      run: |\n")
    defaults = dict(re.findall(r'^  ([\w-]+):\n(?:    .*\n)+?    default: "(.*)"$', head, re.M))
    variables = re.findall(r"^        (\w+): \$\{\{ inputs\.([\w-]+) \}\}$", head, re.M)
    assert set(inputs) <= {name for _, name in variables}
    values = {**defaults, **inputs}
    return textwrap.dedent(body), {name: values.get(key, "") for name, key in variables}


class Hub:
    """A project with a remote, and what GitHub Actions does with it."""

    def __init__(self, project: Sandbox, folder: Path, temporary: Path) -> None:
        self.project = project
        self.action = ROOT
        self.temporary = temporary
        self.folder = folder
        self.url = f"file://{folder}/remote.git"
        project.git("init", "-q", "--bare", "-b", "main", str(folder / "remote.git"))
        project.git("remote", "add", "origin", self.url)

    def push(self, *refs: str) -> None:
        self.project.git("push", "-q", "origin", *(refs or ("HEAD:main",)))

    def checkout(self, ref: str = "refs/heads/main", sparse: tuple[str, ...] = ()) -> Path:
        """The clone that actions/checkout makes: one commit, and no other branch or tag."""
        clone = self.folder / f"clone-{len(list(self.folder.iterdir()))}"
        clone.mkdir()
        here = ref.replace("refs/heads/", "refs/remotes/origin/").replace("refs/pull/", "refs/x/")
        fetch = ["fetch", "-q", "--no-tags", "--prune", *(["--filter=blob:none"] if sparse else [])]
        # The second line, if there is one, has the commit of a tag that has a message.
        commit = self.project.git("ls-remote", self.url, ref, f"{ref}^{{}}").split()[-2]
        for command in (
            ["init", "-q"],
            ["remote", "add", "origin", self.url],
            [*fetch, "--depth=1", "origin", f"+{commit}:{here}"],
            *([["sparse-checkout", "set", *sparse]] if sparse else []),
            ["checkout", "-q", "--force", here],
        ):
            self.project.git(*command, cwd=clone)
        return clone

    def check(
        self,
        clone: Path,
        reports: str = "report.md",
        env: Mapping[str, str] | None = None,
        **inputs: str,
    ) -> tuple[int, str]:
        """Run the action in a clone. Returns the exit code of the step and its log."""
        given = {name.replace("_", "-"): value for name, value in inputs.items()}
        script, variables = step({"reports": reports, **given})
        file = self.temporary / "step.sh"
        file.write_text(script, encoding="utf-8")
        environment = {
            **os.environ,
            "PATH": f"{Path(PY).parent}{os.pathsep}{os.environ['PATH']}",
            "GITHUB_WORKSPACE": str(clone),
            "GITHUB_ACTION_PATH": str(self.action),
            "RUNNER_TEMP": str(self.temporary),
            "PIP_NO_INDEX": "1",
            "PIP_FIND_LINKS": str(self.temporary),
            "PIP_CONFIG_FILE": os.devnull,
            **variables,
            **(env or {}),
        }
        done = subprocess.run(
            ["sh", "-e", str(file)],
            cwd=clone,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        return done.returncode, done.stdout


@pytest.fixture(scope="module")
def runner_temp(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The temporary folder of a job, with a wheel of the code under test for pip."""
    folder = tmp_path_factory.mktemp("runner")
    version = proofofrun.__version__
    info = f"proofofrun-{version}.dist-info"
    with zipfile.ZipFile(folder / f"proofofrun-{version}-py3-none-any.whl", "w") as wheel:
        for path in sorted(Path(proofofrun.__file__).parent.glob("*.py")):
            wheel.write(path, f"proofofrun/{path.name}")
        named = f"Metadata-Version: 2.1\nName: proofofrun\nVersion: {version}\n"
        wheel.writestr(f"{info}/METADATA", named)
        wheel.writestr(f"{info}/WHEEL", "Wheel-Version: 1.0\nTag: py3-none-any\n")
        wheel.writestr(f"{info}/RECORD", "")
    return folder


@pytest.fixture
def hub(sandbox: Sandbox, tmp_path: Path, runner_temp: Path) -> Hub:
    """The project with the stand-in experiment, where write-ups are not code."""
    folder = tmp_path / "hub"
    folder.mkdir()
    sandbox.write(".proofofrun/ignore", "*.md\n")
    sandbox.commit("write-ups are not code")
    return Hub(sandbox, folder, runner_temp)


def cite(hub: Hub, *options: str, rev: str = "") -> str:
    """Run the experiment and commit a write-up with its accuracy. Returns the tag."""
    receipt = hub.project.run(*options, *TRAIN_COMMAND).receipt
    tag = hub.project.tag(receipt, f"#accuracy{rev}")
    hub.project.write("report.md", f"Accuracy is 0.81 {tag}.\n")
    return tag


def test_a_checkout_with_the_newest_commit_alone(hub: Hub) -> None:
    """Without the history, check knows neither the older version nor what changed since."""
    project = hub.project
    # None of these may take the place of a module of the action, of pip or of proofofrun.
    for name in ("shlex.py", "venv.py", "pip.py", "proofofrun/__init__.py"):
        project.write(name, "raise SystemExit('the code of the project was run')\n")
    project.commit("modules")
    # The code of this run is committed after it, so its receipt names the commit before.
    project.write("train.py", TRAIN + "# better\n")
    tag = cite(hub)
    project.git("commit", "-q", "-m", "better", "train.py")
    version = project.git("rev-parse", "--short=10", "HEAD").strip()
    project.write("old.md", f"Accuracy was 0.81 {tag.replace(']', f'@{version}]')}.\n")
    project.write("train.py", TRAIN + "# later\n")
    project.commit("report")
    hub.push("HEAD:main", "refs/proofofrun/*:refs/proofofrun/*")
    clone = hub.checkout()
    code, out, _ = project.cli("check", "--strict", "old.md", cwd=clone)
    assert (code, "UNKNOWN COMMIT  0.81" in out) == (1, True), out
    code, out, _ = project.cli("check", "--strict", "report.md", cwd=clone)
    assert "STALE" not in out, out

    code, log = hub.check(clone, "old.md", env={"PYTHONPATH": str(clone)})
    assert code == 0 and "1 traced, 0 with a problem.\nOK\n" in log and "note:" not in log, log
    assert project.git("status", "--porcelain", cwd=clone) == ""
    code, log = hub.check(clone)
    assert code == 1 and "report.md:1:13  STALE  0.81  the code changed after run" in log, log


@pytest.mark.parametrize("pushed", [True, False], ids=["pushed", "not pushed"])
def test_a_run_on_code_that_was_not_committed(hub: Hub, pushed: bool) -> None:
    """Only its snapshot shows that the number is not from the code in the commit."""
    hub.project.write("train.py", TRAIN + "# an idea that was dropped\n")
    cite(hub)
    hub.project.write("train.py", TRAIN)
    hub.project.commit("report")
    hub.push()
    if pushed:
        hub.push("refs/proofofrun/*:refs/proofofrun/*")
    code, log = hub.check(hub.checkout())
    if pushed:
        assert code == 1 and re.search(r"STALE  0\.81  the code changed .*: train\.py$", log, re.M)
    else:
        assert code == 1 and "NOT CHECKED  run " in log, log
        assert "gets it if the snapshot was pushed\n" in log, log


def test_only_the_snapshots_of_cited_runs_are_fetched(hub: Hub) -> None:
    """A project can have many. A run that changed the code has two."""
    project = hub.project
    project.write("train.py", TRAIN + "# not committed\n")
    cited = project.run("--", PY, "-c", "open('made.py', 'w').write('x = 1')").receipt
    project.write("train.py", TRAIN + "# not committed either\n")
    project.run("--", PY, "-c", "pass")
    # A comment can cite a run as well as a tag can.
    project.write("report.md", f"<!-- proofofrun: run={cited['id'][:12]} -->\nIt made a file.\n")
    project.commit("report")
    hub.push("HEAD:main", "refs/proofofrun/*:refs/proofofrun/*")
    clone = hub.checkout()
    hub.check(clone)
    refs = project.git("for-each-ref", "--format=%(refname:lstrip=3)", "refs/proofofrun", cwd=clone)
    trees = {cited["git"]["tree"], cited["git"]["tree_after"]}
    assert len(trees) == 2 and set(refs.split()) == trees


def test_a_run_whose_commit_was_squashed(hub: Hub) -> None:
    """The commits of a merged pull request are on no branch, and then a stale number passed."""
    project = hub.project
    hub.push()
    project.git("switch", "-q", "-c", "exp")
    project.write("train.py", TRAIN + "# better\n")
    project.commit("better")
    good = cite(hub)
    project.commit("report")
    hub.push("exp:refs/pull/1/head")
    # The commit of this run was amended before the push, so GitHub never had it.
    project.git("switch", "-q", "--detach")
    project.write("extra.py", "x = 1\n")
    project.commit("a commit that is dropped")
    lost = cite(hub)
    project.git("add", "-A")
    project.git("stash", "-q")
    project.git("switch", "-q", "main")
    project.git("merge", "-q", "--squash", "exp")
    project.git("stash", "pop", "-q")
    project.write("report.md", f"Accuracy is 0.81 {good} and 0.81 {lost}.\n")
    project.commit("better (#1)")
    hub.push()
    code, log = hub.check(hub.checkout())
    assert (code, log.count("NOT CHECKED")) == (1, 1), log
    assert "gets it if the remote has that commit\n" in log and "0 with a problem.\n" in log, log
    project.write("report.md", f"Accuracy is 0.81 {good}.\n")
    project.commit("a number less")
    hub.push()
    assert hub.check(hub.checkout())[0] == 0

    project.write("train.py", TRAIN + "# better, and changed later\n")
    project.commit("later")
    hub.push()
    whole = hub.folder / "whole"
    project.git("clone", "-q", hub.url, str(whole))
    code, out, _ = project.cli("check", "report.md", cwd=whole)
    assert code == 0 and "is not stored in this repository" in out, out
    code, log = hub.check(hub.checkout())
    assert (code, log.count("STALE  0.81"), log.count("is not stored in")) == (1, 1, 0), log


def test_a_pull_request_is_checked_as_it_would_be_merged(hub: Hub) -> None:
    """GitHub makes that commit, and no branch has it."""
    project = hub.project
    project.git("switch", "-q", "-c", "exp")
    cite(hub)
    project.commit("report")
    for name, expected in (("notes.md", 0), ("train.py", 1)):
        project.git("switch", "-q", "main")
        project.write(name, TRAIN + "# changed on the main branch\n")
        project.commit(name)
        hub.push()
        project.git("switch", "-q", "--detach")
        project.git("merge", "-q", "--no-ff", "-m", "merge", "exp")
        hub.push("+HEAD:refs/pull/1/merge")
        code, log = hub.check(hub.checkout("refs/pull/1/merge"))
        assert (code, "STALE" in log) == (expected, bool(expected)), log


def test_a_write_up_about_a_tag(hub: Hub) -> None:
    """actions/checkout can put a plain tag where the server has one with a message."""
    project = hub.project
    cite(hub, rev="@v1.0")
    project.commit("report")
    project.git("tag", "-a", "-m", "the first", "v1.0")
    project.write("train.py", TRAIN + "# later\n")
    project.commit("later")
    hub.push("main", "v1.0")
    for ref in ("refs/heads/main", "refs/tags/v1.0"):
        code, log = hub.check(hub.checkout(ref))
        assert (code, "note:" in log) == (0, False), log


def test_a_submodule_that_is_not_checked_out(hub: Hub) -> None:
    """actions/checkout leaves its folder empty. The commit still says which version it is."""
    project, library = hub.project, hub.folder / "library"
    project.git("init", "-q", "-b", "main", str(library))
    trusted = ("-c", "protocol.file.allow=always")
    for version in ("first", "second"):
        (library / "lib.py").write_text(f"VERSION = '{version}'\n")
        project.git("add", "-A", cwd=library)
        project.git("commit", "-q", "-m", version, cwd=library)
        if version == "first":
            project.git(*trusted, "submodule", "add", "-q", str(library), "lib")
            project.commit("a library")
            cite(hub)
        else:
            project.git(*trusted, "pull", "-q", "origin", "main", cwd=project.path / "lib")
        project.commit(version)
        hub.push()
        clone = hub.checkout()
        assert list((clone / "lib").iterdir()) == []
        code, log = hub.check(clone)
        if version == "first":
            assert code == 0 and "note:" not in log, log
        else:
            stale = r"STALE  0\.81  the code changed .*: lib$"
            assert code == 1 and re.search(stale, log, re.M), log


def test_a_sparse_checkout(hub: Hub) -> None:
    """actions/checkout then leaves out the content of the other files in git as well."""
    project = hub.project
    project.git("config", "uploadpack.allowFilter", "true", cwd=hub.folder / "remote.git")
    project.write("data/table.txt", "1\n")
    cite(hub)
    for table, expected in (("1\n", 0), ("2\n", 1)):
        project.write("data/table.txt", table)
        project.commit("report")
        hub.push("HEAD:main", "refs/proofofrun/*:refs/proofofrun/*")
        clone = hub.checkout(sparse=(".proofofrun",))
        assert not (clone / "data").exists()
        code, log = hub.check(clone)
        assert (code, "note: run" in log) == (expected, False), log
    assert re.search(r"STALE  0\.81  the code changed .*: data/table\.txt$", log, re.M), log


def test_which_files_the_lines_of_reports_name(hub: Hub) -> None:
    tag = cite(hub)
    for name in ("docs/a.md", "docs/deep/b c.md", "docs/deep/table.csv", "::warning::d.md"):
        hub.project.write(name, f"Accuracy is 0.81 {tag}.\n")
    hub.project.write("untagged.markdown", "Accuracy is 0.81.\n")
    hub.project.write(".proofofrun/ignore", "*.md\n*.csv\n*.markdown\ndocs/deep folder\n")
    hub.project.commit("reports")
    hub.project.write("docs/deep folder/code.py", "x = 1\n")
    hub.project.commit("a folder with a space")
    hub.push()
    clone = hub.checkout()
    (clone / "docs" / "new.md").write_text("Accuracy is 0.5.\n")  # git does not track it

    def seen(log: str) -> list[str]:
        return re.findall(r"^(.*):1:13  ok  0\.81", log, re.M)

    code, log = hub.check(clone, "docs/**/*.md\n\n  report.md  \n", options="-v")
    assert (code, seen(log)) == (0, ["docs/a.md", "docs/deep/b c.md", "report.md"]), log
    code, log = hub.check(clone, "*.md", options="-v", working_directory="docs")
    assert (code, seen(log)) == (0, ["a.md"]), log
    code, log = hub.check(clone, "*.md", options="--verbose --ignore 'docs/deep folder'")
    assert (code, seen(log)) == (0, ["::warning::d.md", "report.md"]), log
    # The name of a file must not be a command for the runner.
    pause = re.search(r"^::stop-commands::(\w{32})$(.*)^::\1::$", log, re.M | re.S)
    assert pause is not None and "\n::warning::d.md:1:13  ok" in pause.group(2), log
    code, log = hub.check(clone, "untagged.markdown")
    assert code == 1 and "untagged.markdown:1:13  NO TAG  0.81" in log, log  # as with --strict


@pytest.mark.parametrize(
    ("inputs", "message"),
    [
        ({"reports": " \n"}, "Name the write-ups to check in `reports`."),
        ({"reports": "report.md\nreprot.md"}, "A line in `reports` matches no file that git"),
        ({"reports": "report.md train.py"}, "A line in `reports` matches no file that git"),
        ({"options": "--ignore 'docs"}, "`options` cannot be split into words: No closing"),
        ({"version": "0.0.1"}, "proofofrun 0.0.1 could not be installed."),
        ({"working_directory": "nowhere"}, "[Errno 2] No such file or directory: 'nowhere'"),
    ],
)
def test_a_setting_that_cannot_work(hub: Hub, inputs: dict[str, str], message: str) -> None:
    """A check of nothing must not pass."""
    cite(hub)
    hub.project.commit("report")
    hub.push()
    code, log = hub.check(hub.checkout(), **inputs)
    assert code == 2 and f"\n::error title=proofofrun::{message}" in f"\n{log}", log
    assert "OK" not in log


def test_which_version_the_action_runs(hub: Hub, tmp_path: Path) -> None:
    """Its own, so that the ref in the workflow says which one, or else a version from PyPI."""
    cite(hub)
    hub.project.commit("report")
    hub.push()
    clone = hub.checkout()
    code, log = hub.check(clone, version=proofofrun.__version__)
    assert code == 0 and f"::group::Install proofofrun {proofofrun.__version__}\n" in log, log
    code, log = hub.check(clone)
    assert code == 0 and "Install" not in log and "\nOK\n" in log, log

    hub.action = tmp_path / "action"
    package = hub.action / "src" / "proofofrun"
    package.mkdir(parents=True)
    shutil.copy(ROOT / "action.py", hub.action)
    (package / "__init__.py").touch()
    (package / "cli.py").write_text("import sys\ndef main():\n    print(sys.argv)\n    return 7\n")
    code, log = hub.check(clone, options="--ignore docs")
    expected = "['-c', 'check', '--strict', '--ignore', 'docs', '--', 'report.md']\n"
    assert code == 7 and expected in log, log
    # It leaves nothing there, which can be a folder of the checkout.
    assert sorted(path.name for path in package.iterdir()) == ["__init__.py", "cli.py"]


def test_a_clone_that_git_cannot_use(hub: Hub) -> None:
    cite(hub)
    hub.project.commit("report")
    hub.push()
    clone, empty = hub.checkout(), hub.folder / "empty"
    shutil.copytree(clone, empty, ignore=shutil.ignore_patterns(".git"))
    code, log = hub.check(empty)
    assert code == 2 and "::git finds no repository here. Put actions/checkout" in log, log
    hub.project.git("remote", "set-url", "origin", f"{hub.url}.gone", cwd=clone)
    code, log = hub.check(clone)
    assert code == 2 and "::git could not get the history from origin. For a private" in log, log


def test_a_clone_that_belongs_to_another_user(hub: Hub) -> None:
    """It does in a container, and then check passed a stale number: git refused to read it."""
    cite(hub)
    hub.project.commit("report")
    hub.project.write("train.py", TRAIN + "# later\n")
    hub.project.commit("later")
    hub.push()
    clone = hub.checkout()
    # git has this variable for its own tests. The remote here is on the same disk, and git
    # has to go without the variable there.
    stranger = "GIT_TEST_ASSUME_DIFFERENT_OWNER"
    server = f"env -u {stranger} git-upload-pack"
    hub.project.git("config", "remote.origin.uploadpack", server, cwd=clone)
    refused = subprocess.run(
        ["git", "status"], cwd=clone, env={**os.environ, stranger: "1"}, capture_output=True
    )
    assert b"dubious ownership" in refused.stderr
    code, log = hub.check(clone, env={stranger: "1"})
    assert code == 1 and "STALE  0.81" in log, log
