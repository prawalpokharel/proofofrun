# Changelog

## Changes in 0.1.1

**`check --strict` fails if it cannot compare the code of a run with the code as it is
now.** 0.1.0 passed such a number with a note, unless git had failed or the clone was
shallow. So a check that passed can fail now: outside a git repository, for a run on
uncommitted code whose snapshot is not here, for example because of `--no-snapshot`, and
for a run on a commit that is not here. `check` prints `NOT CHECKED` with the reason, and
the `git fetch` that may help. It fails as well if git cannot hash a file as it is now.
Without `--strict` these are still notes.

**There is a GitHub Action, and a hook for [pre-commit](https://pre-commit.com).** Both
run `check --strict`, as [the
reference](docs/reference.md#on-github-and-before-each-commit) shows. `check` has a new
option for the hook, `--skip-untagged`.

**The warnings and notes of `run` match what is stored:**

- Every file that git could not hash is named in a warning, with the reasons that git
  gives, and in the receipt. In 0.1.0 a note could say that the snapshot includes such a
  file, if git refuses its name, as in a folder `git~1`, or if the name has a control
  character. About a folder that git cannot open `run` said nothing.
- `run` warns about an error that git prints although it goes on, such as that of a clean
  filter that fails, and about a `.gitignore` that git cannot read.
- Of an output that the run did not write, `run` says that it counts as code only if the
  code tree has it. 0.1.0 said so of one that git ignores as well, although `check` does
  not see a later change to that one.
- `run` says so if the code tree is empty, for example because every file is ignored.
- A size in a warning is rounded up to one decimal, so that one over a limit no longer
  looks like the limit.

In a sparse checkout, a file named like a secret that is on disk outside of the checkout
no longer leaves the runs without a code tree.

`check` no longer names a write-up that it is checking as code that an ignore pattern
hides.

## 0.1.0

The first version.
