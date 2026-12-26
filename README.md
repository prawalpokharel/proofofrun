# proofofrun

**The agent says +12%. Did anything actually run?**

proofofrun writes a receipt for every experiment run and checks that the numbers in a
write-up trace back to one. It is meant for experiments run by coding agents, where a
reported result can come from the wrong code, a stale environment, a leftover results
file, or no run at all.

- `proofofrun run -- <command>` runs the command and records what it ran against: the git
  commit, a hash of the working tree as it actually was (uncommitted edits and untracked
  files included), the Python environment, the machine, the files you declare as its
  inputs and outputs, its log and its result numbers.
- `proofofrun check report.md` picks the numbers that can be results out of a Markdown
  write-up and requires each one to match a number that a run recorded. It flags numbers
  that no run recorded, runs made from a different code tree than the write-up says, and
  runs that are older than the code.
- `proofofrun verify` re-hashes the files a receipt recorded, reads its results files
  again, and confirms that its code tree is still in the repository.

```bash
python -m pip install proofofrun
```

proofofrun needs Python 3.10 or newer and has no dependencies. It is an early version, and
the [changelog] says what is new in it. It uses git to record the code. Outside a git
repository it still records runs, but not the code they ran on. It catches mistakes and
stale state. It does not stop someone who controls the machine from forging a receipt, and
it cannot tell a made-up number from a real one when a run happens to have recorded that
value. See [What it catches, and what it does not](#what-it-catches-and-what-it-does-not).

## Try it

The demo is in the repository:

```bash
git clone https://github.com/prawalpokharel/proofofrun
cd proofofrun
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
sh examples/demo.sh
```

The demo needs git. It builds a toy experiment in a temporary git repository and walks
through four cases. Below are excerpts from one real run. Receipt ids hash the start and
end times, so yours will differ, and so will the commit id.

### A number that no run produced

The experiment is one file, `train.py`, which gets 130 of 160 test items right and writes
`accuracy` and `n_test` to `results.json`. The demo first says that write-ups are not
experiment code in this project, then records a run and checks a write-up that cites it
for the baseline and claims an improvement that nothing measured.

```text
$ mkdir .proofofrun && echo '*.md' > .proofofrun/ignore
$ proofofrun run --metrics results.json -- python3 train.py
accuracy 0.8125
proofofrun: receipt 8ff5b89c669d  exit 0  0.1s  tree 33a1fa885d clean  2 results
proofofrun: cite it as [run:8ff5b89c669d]
$ cat report.md
# Results

Baseline accuracy is 0.81 [run:8ff5b89c669d#accuracy] on 160 test items [run:8ff5b89c669d#n_test].
With the new sampler accuracy rises to 0.93, a +12% improvement.
$ proofofrun check report.md
report.md:4:40  NO RECEIPT  0.93  no run recorded a value that rounds to 0.93 (nearest: accuracy = 0.8125 in results.json, run 8ff5b89c669d)
report.md:4:48  NO RECEIPT  +12%  no run recorded a value that rounds to +12%
4 numbers checked against 1 receipt: 2 traced, 2 with a problem.
FAILED
(exit status 1)
```

`0.81` and `160` pass, because the run recorded accuracy 0.8125 and n_test 160. With the
invented sentence removed, `check` prints `OK`. The `(exit status 1)` lines are printed by
the demo script.

### Code that changed after the run

```text
$ echo '# tweak' >> train.py
$ proofofrun check report.md
report.md:3:22  STALE  0.81  the code changed after run 8ff5b89c669d: train.py
report.md:3:58  STALE  160  the code changed after run 8ff5b89c669d: train.py
note: a STALE number was measured on code that has changed since. Run it again, or say which version it is about with [run:<id>@<commit>]. List a file in .proofofrun/ignore only if it cannot affect a result: a pattern there hides real code changes as well
2 numbers checked against 1 receipt: 0 traced, 2 with a problem.
FAILED
(exit status 1)
```

### A "baseline" measured with a patch still applied

A patch from an earlier experiment is still in the working tree. The commit is the
baseline commit, so a tracker that records only the commit would call this a baseline run.

```text
$ sed -i.bak 's/< 13/< 14/' train.py   # the patch from the last experiment, never reverted
$ proofofrun run --metrics results.json -- python3 train.py
accuracy 0.875
proofofrun: receipt 8200ed65b490  exit 0  0.1s  tree 89b2a139ba dirty  2 results
proofofrun: cite it as [run:8200ed65b490]
$ cat baseline.md
Baseline at commit `e9e6c0f`: accuracy 0.875 [run:8200ed65b490#accuracy@e9e6c0f].
$ proofofrun check baseline.md
baseline.md:1:40  WRONG CODE  0.875  run 8200ed65b490 was made from tree 89b2a139ba, which differs from e9e6c0f in train.py
1 number checked against 2 receipts: 0 traced, 1 with a problem.
FAILED
(exit status 1)
```

The patched tree is kept in git, so `git show 89b2a139ba:train.py` still shows the line
that produced 0.875 after the patch is gone. In the demo's last case `results.json` is
edited by hand, and `proofofrun verify` then fails both receipts.

## Using it

1. Run each experiment through proofofrun and have it write its results to a JSON file:
   `proofofrun run --metrics results.json -- <command>`. Declare data files, and files
   that an earlier run wrote and this one reads, with `--input`. Declare other files the
   run writes with `--output`. Runs that go on at the same time need a results file each.
   If the runs of a sweep write a script or a config, give each one a name of its own.
2. After each number in the write-up and its unit, on the same line, put the tag that
   `run` printed, with the name of the value after `#`:
   `accuracy 0.912 [run:3fa9c1d2a0b4#accuracy]`. The name is the value's key in the
   results file, or a command-line option, as in `[run:3fa9c1d2a0b4#lr]`. With its name, a
   number can match only a value of that name.
3. Run `proofofrun check --strict report.md` and `proofofrun verify`. `--strict` also
   fails a number without a tag, one whose tag does not say which of several values it
   means, and a tag that names a value but has no number that `check` reads. It also fails
   if the code of a run cannot be compared with the code as it is now. That is always so
   outside a git repository, where `check` without `--strict` passes the number with a
   note. `verify` looks at every receipt, and an old one of a run that you have repeated
   can fail. To leave those out, name the receipts that the write-up cites, as in
   `proofofrun verify 3fa9c1d2a0b4`.

A difference or a mean needs a run of its own, of a script that computes it. Write that
script before the runs that it reads from: a new file counts as a change of the code, and
`check` then calls the earlier numbers stale. If those runs are done already, list the
script in `.proofofrun/ignore` and declare it with `--input`, so that `verify` fails if it
changes.

`proofofrun snippet` prints the most important of these rules as instructions for a coding
agent. [docs/reference.md] covers every option, what a receipt contains, which numbers are
checked, tags, verdicts, and how to share receipts.

## On GitHub and before each commit

This workflow runs `check --strict` on GitHub, on every push and pull request. It fails if
the check does:

```yaml
# .github/workflows/write-ups.yml
on: [push, pull_request]
jobs:
  write-ups:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: prawalpokharel/proofofrun@main
        with:
          reports: report.md
```

`actions/checkout` gets the newest commit alone, so the action first gets the rest that
`check` needs, such as the history and the snapshots that you have pushed. If a run was
made on uncommitted code and its snapshot was not pushed, the check fails.

With [pre-commit](https://pre-commit.com), a hook checks the Markdown files of each commit
that have a `[run:...]` tag. Put this in `.pre-commit-config.yaml`, and run
`pre-commit autoupdate`, which replaces `main` with the newest version, and
`pre-commit install`:

```yaml
repos:
  - repo: https://github.com/prawalpokharel/proofofrun
    rev: main
    hooks:
      - id: proofofrun-check
```

In a real run, the hook stopped this commit:

```text
$ cat report.md
Accuracy is 0.93 [run:280d8cc877fc#accuracy] on 160 test items [run:280d8cc877fc#n_test].
$ git commit -m report
proofofrun check.........................................................Failed
- hook id: proofofrun-check
- exit code: 1

report.md:1:13  MISMATCH  0.93  run 280d8cc877fc has accuracy = 0.8125 in results.json, which does not round to 0.93
2 numbers checked against 1 receipt: 1 traced, 1 with a problem.
FAILED
```

The hook has nothing to check in a commit that changes only the code. The action then
finds the numbers that have become stale. [GitHub and pre-commit] has the details.

## What it catches, and what it does not

It catches mistakes and stale state:

- a number that no run recorded, such as one typed from memory, unless some run recorded a
  value that rounds to it;
- a number from a results file that an earlier run left behind, or that two runs wrote at
  the same time if both have the same numbers from it;
- a run of the wrong tree, such as a patch still applied or uncommitted edits, when the
  write-up says which commit the number is about;
- code that changed after the run, or while it was running, if git can compare the trees.
  If it cannot, `check` says so, and `check --strict` fails;
- a results file or a log edited after the run, and an input edited after the run started;
- a failed run reported as if it had succeeded;
- a receipt edited by hand, or written by hand with numbers that its results file does not
  have.

It is not tamper-proof, and it does not judge the experiment:

- **Anyone who controls the machine can forge a receipt.** Receipts are plain files and
  nothing is signed. The id is a checksum that anyone can compute. A forger can also run a
  command that writes whatever numbers they like to the results file.
- **Matching is by value, so some made-up numbers pass.** It is enough that a run the
  number is compared with recorded a value that rounds to it. The more numbers a results
  file has, the likelier that is, for example when a run copies its settings into the
  file. In [a test] with 3,840 invented claims and four made-up results files, 2% of the
  claims matched by chance, although each had a run's tag and the check was `--strict`.
  Another 21% passed because they had only numbers that `check` passes over, as the next
  point says. With the value's name in the tag, only that value counts.
- **Some numbers are passed over.** In running text, a whole number below 10, zero
  included, is checked only with a sign, a percent sign, an `x` or a suffix such as `k`,
  or when its tag follows it directly. So "3 regressions were found" passes whether or not
  it is true. A bare year from 1900 to 2100, a number in code, one in the header row of a
  table, a plain one at the start of a heading, one after a word such as `epoch` or `seed`
  and one that labels its row in a table column headed by such a word are passed over as
  well. [Which numbers are checked] has the full list.
- **A pattern in `.proofofrun/ignore` hides real code changes as well.** If it covers a
  file that can affect a result, a number from changed code passes. `run` and `check` name
  the files it hides only if git tracks them and they differ from the commit.
- A receipt shows that a command ran against a tree and that these numbers were in its
  results file. It does not show that the code is correct, that the evaluation is sound,
  or that the numbers mean what the sentence says.
- **A command that changes the code and then measures counts for both versions.** If it
  patches `train.py`, declared with `--output`, and then trains, its number passes for the
  code before the patch and for the code with it. Apply the patch in a run of its own.
- **A git repository inside the project is recorded by its commit only.** `run` and
  `check` name the uncommitted changes in it, but the numbers still pass.
- **A later run can cover up an edit.** If somebody edits a file of results by hand and
  another run then adds to it, `verify` only says that the later run rewrote it. Give each
  run a file of its own, or run `verify` before each run that adds to a file.
- Only what was declared is hashed. An input that was not declared with `--input`, and is
  outside the repository or ignored by git, is invisible. In a directory declared with
  `--output`, a config file that git does not track does not count as code. If git tracks
  it and it changes during the run, proofofrun cannot tell an edit from an output. `run`
  names the files of both kinds, but the numbers pass. [The reference] has the details.
  Environment variables are not recorded. Of the software, only Python packages are
  recorded, plus the driver version that `nvidia-smi` reports for each GPU.
- Words are not checked. "Accuracy doubled" passes untouched.
- The rules that pick numbers out of prose misread some text. On 10 documents they were
  not tuned on, 14.9% of the numbers they checked were not quantities at all, such as time
  zone offsets and template tags. [docs/eval.md] has the measurement.

## Before you share receipts

Commit `.proofofrun/` with the write-up. A run also needs its snapshot if anything in the
working tree was uncommitted when it started, such as the results file of the run before.
Snapshots are stored under `refs/proofofrun/` and have to be pushed on their own. **A
snapshot contains the files of the working tree that git does not ignore, untracked files
included.** Of a file named like a secret, such as `.env` or `*.pem`, it has only a hash,
which is enough to confirm a guess at a short file. `run` names the untracked files it
stored, or 20 of them and a git command that lists them all. It warns about stored files
over 10 MiB that git does not have yet. A key in a file with any other name is stored, and
it goes wherever the snapshots are pushed. A run's log keeps everything the command
printed, also with `--private`. [Sharing receipts] shows how to look inside a snapshot and
how to delete one.

## What was tested, and what was not

- **Platforms.** [GitHub runs the test suite] on every push to `main`: on x86-64 Linux
  (Ubuntu 26.04, git 2.56) with Python 3.10 to 3.15, on arm64 Linux and on macOS 26 (Apple
  silicon) with Python 3.12, and as root in containers with Debian 12 and 13 (git 2.39 and
  2.47). On macOS it also passes with Python 3.10 and 3.13, and with git 2.39 and 2.43. A
  few tests are skipped on Linux, because they need a disk that takes two spellings of a
  name for the same file. Some more are skipped as root, because they need a file or a
  folder that root has no access to. Two tests ask git for German messages. git gave them
  on macOS and printed English in a Debian container. Nothing was run on Windows.
- **The action and the hook.** GitHub runs both on every push to `main`, on Ubuntu, with
  two write-ups of a small example, one that has to pass and one that has to fail. The
  remote of the example is on the same disk. The action also runs in the two containers.
  The test suite runs its script in clones made with the git commands of
  `actions/checkout`. No snapshot was ever pushed to GitHub, and no private repository was
  tried. On a Mac, the hook ran with pre-commit 4.7.0 in real commits.
- **Containers.** Docker detection ran in a real container, as shown under [In a
  container]. Podman, Kubernetes, Apptainer and Modal were tested only against fixture
  files and environment variables that imitate what each shows from the inside.
- **GPUs.** GPU listing was tested against a stand-in for `nvidia-smi`, on a machine that
  has no NVIDIA GPU.
- **SLURM.** Jobs ran on SLURM 24.11.5, on a cluster of one node in a container, on x86-64
  and on arm64, with each of its three ways to track the processes of a job. A SIGUSR1
  sent before the time limit reached the command once. At the time limit every run that
  `srun` or `exec` had started left its receipt, also when the command died of the
  SIGTERM. On a plain line of the batch script SLURM can kill `run` before it has written
  one. No larger cluster was used. The jobs are in [tests/slurm], and GitHub runs them on
  every push to `main` as well.
- **Coding agents.** In six short trials, three Claude models followed an earlier and
  shorter version of the instructions that `proofofrun snippet` prints. All six reports
  pass `check --strict`, two of them after the agent corrected what it had flagged. No
  trial was made without the instructions, so they do not show how much proofofrun helps.
  [The trials] are described in the reference.
- **Large repositories.** On a repository of 5,001 small files, five of them edited and
  not committed, `run` added 1.9 to 5.4 seconds to a command of about 0.05 seconds, and
  `verify` took 1.3 to 4.3 seconds per receipt, over twelve tries on a busy laptop (load
  average between 33 and 49). With 600 MiB of random bytes in an output directory that git
  does not ignore, `check` took 19 and 24 seconds and up to 673 MiB of the temporary
  folder, and `verify` took 20 and 24 seconds, in two tries there. Nothing larger was
  timed.
- **Real write-ups.** Which numbers `check` picks out of real documents was measured on 35
  public documents, as [docs/eval.md] describes. Matching numbers against receipts was
  tested only in the test suite, in the demo and on the invented claims.
- **Other formats and languages.** Only Markdown write-ups and JSON results files are
  read. Decimal commas, as in `0,81`, are not understood. The words that the rules know,
  such as `Table` and `seed`, are English. Numbers in text in Chinese, Japanese, Korean,
  Thai and Hindi were read right in short made-up sentences. No real write-up in another
  language was tried.

## Related tools

These were looked at on 2026-12-04, before this was written. They may have changed since.

- [numaudit](https://github.com/tsurutanmen/numaudit) checks that each number in a
  document appears in data files, with rounding. It is the nearest thing to `check`. It
  has no notion of a run or of the code a number came from.
- [novafabric](https://pypi.org/project/novafabric/) has `nova capture <command>`, which
  records agent runs. It is the nearest thing to `run`. Its documentation did not mention
  hashing the working tree or checking numbers in a write-up.
- [trace-ml](https://github.com/ShauryaMallampati/trace-ml) checks structured claims
  against run records. It does not read prose or capture runs.
- DVC, DataLad, MLflow, Weights & Biases and Sacred track experiments in far more depth
  than this does. They were not re-examined for this version.

## Development

```bash
python3 -m venv ~/.venvs/proofofrun
~/.venvs/proofofrun/bin/python -m pip install -e '.[dev]'
~/.venvs/proofofrun/bin/python -m pytest
~/.venvs/proofofrun/bin/ruff check .
```

The tests build temporary git repositories and run real commands in them. They need git
and a POSIX shell. [docs/eval.md] says how to rerun the measurement of the number rules.

## License

MIT. See [LICENSE].

[changelog]: https://github.com/prawalpokharel/proofofrun/blob/main/CHANGELOG.md
[docs/reference.md]: https://github.com/prawalpokharel/proofofrun/blob/main/docs/reference.md
[a test]: https://github.com/prawalpokharel/proofofrun/blob/main/docs/eval.md#invented-claims
[Which numbers are checked]: https://github.com/prawalpokharel/proofofrun/blob/main/docs/reference.md#which-numbers-are-checked
[The reference]: https://github.com/prawalpokharel/proofofrun/blob/main/docs/reference.md#how-the-code-tree-is-hashed
[docs/eval.md]: https://github.com/prawalpokharel/proofofrun/blob/main/docs/eval.md
[Sharing receipts]: https://github.com/prawalpokharel/proofofrun/blob/main/docs/reference.md#sharing-receipts
[GitHub and pre-commit]: https://github.com/prawalpokharel/proofofrun/blob/main/docs/reference.md#on-github-and-before-each-commit
[In a container]: https://github.com/prawalpokharel/proofofrun/blob/main/docs/reference.md#in-a-container
[The trials]: https://github.com/prawalpokharel/proofofrun/blob/main/docs/reference.md#using-it-with-a-coding-agent
[GitHub runs the test suite]: https://github.com/prawalpokharel/proofofrun/actions/workflows/tests.yml
[tests/slurm]: https://github.com/prawalpokharel/proofofrun/blob/main/tests/slurm/run.sh
[LICENSE]: https://github.com/prawalpokharel/proofofrun/blob/main/LICENSE
