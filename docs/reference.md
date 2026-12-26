# proofofrun reference

This page covers every command and option of proofofrun 0.1.1, what a receipt contains,
and the rules `check` uses. The [README](../README.md) is the short introduction, the
[changelog](../CHANGELOG.md) says what is new, and [eval.md](eval.md) how well the number
rules read real write-ups.

- [Recording a run](#recording-a-run)
- [Checking a write-up](#checking-a-write-up)
- [Verifying receipts](#verifying-receipts)
- [Using it with a coding agent](#using-it-with-a-coding-agent)
- [Sharing receipts](#sharing-receipts)
- [On GitHub and before each commit](#on-github-and-before-each-commit)

## Recording a run

```text
proofofrun run [options] -- COMMAND [ARG ...]
```

The command's output is copied through as it is produced. `run` exits with the command's
exit status, or with 128 plus the signal number if a signal killed it. The command writes
to pipes, so a program that looks for a terminal may print differently. stdout and stderr
are two pipes. A line on one of them and a line on the other that come at about the same
time can change places, also in the log. The receipt line goes to stderr. A command that
cannot be started leaves no receipt. `run` then exits as a shell does, with 127 if the
command was not found and with 126 if it was found but could not be started. A script
without a `#!` line is started with `/bin/sh`, as a shell does.

- **What the command gets.** It has the environment variables, the working directory and
  the open files of `run`. `run` adds the variable `PROOFOFRUN_NESTING`. If no locale is
  set, Python adds `LC_CTYPE=C.UTF-8` when it starts `run`. `PYTHONCOERCECLOCALE=0` turns
  that off.
- **Background processes.** If a process the command left behind still holds the output
  open, `run` stops reading one second after the command exits, and warns that it did.
  Most programs end when they print to an output that nobody reads any more. Send the
  output of such a process to a file to let it go on.
- **A slow reader.** If whatever reads the output of `run` is slow or paused, `run` waits
  for it, so neither the log nor the reader loses anything. If the reader goes away, the
  command keeps running and the log stays complete.
- **Signals.** While the command runs, `run` passes SIGINT, SIGTERM, SIGHUP, SIGUSR1 and
  SIGUSR2 on to it, unless the command has the signal already. It has one that went to the
  whole process group, as a Ctrl-C typed in a terminal does, and one that was sent to each
  process of the run in turn. A command that is in a process group of its own, as under
  GNU `timeout`, does not get what goes to the group, so `run` passes that on. To tell
  these cases apart, `run` keeps two `cat` processes beside the command, one in its own
  group and one outside it, which such signals end. If something else ends them, `run`
  starts new ones about five seconds later. A signal that comes to `run` before that can
  be lost. A signal that is sent to each process in turn has to reach them within a
  quarter of a second of `run`. If two different signals come within that time, one to the
  whole group and one to `run` alone, the second can be lost. `pkill -f train.py` finds
  `run` as well as the command, because both command lines have that name, so the command
  gets the signal twice. `pkill -f "proofofrun run"` finds only `run`. Where there is no
  `cat`, a SIGINT counts as typed if stdin is a terminal. A signal that was ignored when
  `run` started stays ignored, so a run under `nohup` goes on when the terminal closes.
  Python makes two exceptions for the programs it starts, SIGPIPE and SIGXFSZ: these have
  their usual effect on the command. No other signal is passed on. SIGKILL and SIGQUIT,
  which Ctrl-\ types, end `run` at once. Then there is no receipt, and a file `.tmp-*.txt`
  in `.proofofrun/printed/`, which git ignores, and a folder `proofofrun-*` in the
  temporary folder can stay behind.
- **Stopping `run` itself.** SIGINT, SIGTERM or SIGHUP before the command starts stops
  `run`. It removes its temporary files, writes no receipt and exits with 128 plus the
  signal number. After the command has ended, `run` prints a note and writes the receipt
  first, because the command can have died of the same signal a moment earlier. Another
  one that comes two seconds later or more stops it without a receipt. If the receipt was
  already written, `run` names it.
- **SLURM.** SLURM can send a signal shortly before a job's time limit, so that the
  program can save its work (`--signal`). By default it goes to the job steps that `srun`
  started, and with `B:` only to the batch script, which can pass it on with `trap`.
  SIGUSR1 and SIGUSR2 do not stop `run`. One that comes before the command has started, or
  after it has ended, is not passed on. `run` says so in a note, unless the command died
  of the same signal. Passed on as the command starts, it would end most commands before
  they could handle it. In the first moment, while Python itself is still starting, these
  signals end `run` as they end any program. `check` and `verify` stop on these two
  signals as they do on SIGTERM.

  At the time limit SLURM sends SIGTERM, and SIGKILL after `KillWait`, which is 30 seconds
  by default. `run` uses that time to write the receipt, also if the command died of the
  SIGTERM. If it takes longer, for example to hash large outputs, there is no receipt.
  Start `run` with `srun` for this, or with `exec` if it is the last line of the batch
  script. On a plain line of the script the SIGTERM ends the shell, and SLURM can then
  kill the rest of the job at once. There is no receipt then, and the command cannot save
  its work either, with or without proofofrun.

  This was tested with SLURM 24.11.5, on a cluster of one node in a Debian 13 container,
  with each of `proctrack/cgroup`, `proctrack/linuxproc` and `proctrack/pgid`.
  `tests/slurm` has the jobs. SIGUSR1 came from `scancel` and from `--signal`, to the
  steps and to the batch script, and the command got it once each time. At the time limit
  every run that `srun` or `exec` had started left its receipt. One on a plain line did so
  only with `proctrack/linuxproc`. No larger cluster was used.
- **A full disk.** If `run` cannot write to its folder before the command starts, it does
  not start the command, and exits with 2. If the log or the receipt cannot be written
  later, the command still runs to its end and its output is passed on. `run` then says
  that there is no receipt. It exits with the command's status, or with 2 if that was 0.

| Option | What it does |
| --- | --- |
| `-m`, `--metrics FILE` | A JSON file the command writes its result numbers to. Repeatable. |
| `-i`, `--input PATH` | A file or directory the command reads. Its SHA-256 before the command starts is recorded. Repeatable. |
| `-o`, `--output PATH` | A file or directory the command writes. Its SHA-256 is recorded. Repeatable. |
| `-n`, `--name NAME` | A label for people. |
| `--python EXE` | The interpreter whose packages to record. |
| `--image ID` | A container image id to record. `PROOFOFRUN_IMAGE` is read as well. |
| `--no-snapshot` | Record the code tree's hash without storing its content in git. For a run on uncommitted code, `check` then cannot say whether the code has changed since. |
| `--snapshot-limit-mb N` | Do not store a tree when its uncommitted files exceed N MB. The limit holds for the tree before the command and for the tree after it. The default is 100. |
| `--private` | Store hashes of the host name and the container id, and leave out the working directory. Of the interpreter, of a container image that is a file, and of paths in warnings, store only the file name. The log still has everything the command printed. |

A receipt is one JSON file under `.proofofrun/receipts/`, named after its id. It contains:

- **The command**: argv, working directory, start and end time in UTC, run time, exit
  status, and the signal if one killed it. On macOS the run time leaves out the time that
  the computer slept. `recorded_at` is the time at which `run` had looked at the inputs
  and the code again after the command. A random mark, `nesting`, shows which run was
  started by another one.
- **The code**: commit, branch, the tree hash before and after the command (the second is
  null if git failed then), whether the tree was dirty, and which paths were changed,
  untracked, or modified during the run. Those lists stop at 50 paths and give a count of
  the rest. The receipt also has the patterns that left files out, up to 50 tracked files
  that an ignore pattern hid while they differed from the commit, up to 50 files with
  uncommitted changes in git repositories inside this one, and, under `left_out`, up to
  1,000 files that git could not hash before the command. It names the files that stay
  code in a declared output directory. For each source file that the run wrote as output
  it gives the git hash of the file after the run, and of the one that was there before.
  It does the same for a file that git tracks in a declared directory, if it is no larger
  than 1 MiB and changed during the run, and for up to 1,000 other files that changed
  during the run. So `check` can tell in a clone as well which run made them.
- **The environment**: the Python version and a hash of the installed packages. The
  package list is stored once in `.proofofrun/envs/`. The interpreter is the one named
  with `--python`. Without that it is the command's own, when the command is a Python
  interpreter. Otherwise it is the first `python3` on `PATH`, or failing that `python`,
  which is a guess. The receipt says how the interpreter was found.
- **The machine**: host name, OS, kernel release, architecture, CPU model and count,
  memory, and the GPUs `nvidia-smi` lists, each with its memory and driver version.
- **The container**, when it can be seen from inside: the runtime, the container id, and
  the image id where the runtime exposes it.
- **Inputs and outputs**: the SHA-256 and size of each declared file. A directory is
  hashed as the sorted list of its files and their hashes, without compiled Python files,
  `.DS_Store`, `.git` and `.proofofrun`. A symbolic link inside it is recorded by its
  target and is not followed. A path that cannot be read, or a directory with such a file
  or folder in it, is recorded as unreadable, without a hash. The project root and
  `.proofofrun` cannot be declared. `run` leaves them out and prints a warning.
- **The files in a declared directory**, each with the start of its hash. Those of an
  input directory are under `listing`. Of an output directory the receipt has the files
  that the run created, changed or deleted, under `wrote`, and those that it left alone,
  under `others`. Of a deleted file it has only the name. `wrote` is null if it would have
  more than 10,000 files. `listing` and `others` are null if they would have more than
  1,000, and in every private receipt.
- **Changes to an input during the run.** An input is hashed before the command starts,
  and `read_at` is the time just before that. The hash of an input directory does not
  cover what the same run declares in it with `--output` or `--metrics`, and the receipt
  names those paths. `run` warns if anything else in an input has other content when the
  command ends. The receipt lists those files under `changed_during_run`, or under
  `added_during_run` if they were not there before. Files that the run wrote in its
  declared outputs do not count. If only those changed, the receipt has
  `written_by_run: true` for that input.
- **Results**: the numbers in the declared JSON files, kept as written (`0.9120` stays
  `0.9120`). Nested names are joined with dots and list items are numbered, as in
  `loss.final` and `curve.0`. Three things are left out, each with a warning from `run`:
  NaN, infinities and numbers with an exponent beyond 1000 in either direction. Everything
  after the first 10,000 numbers of a file. The earlier of two numbers that have the same
  key in one object, or that end up with the same dotted name.
- **Whether the run wrote each file**: a results file or output that the command left
  untouched is recorded with `written_by_run: false`, and the numbers in such a results
  file never count. Untouched means the same size, timestamps and inode. A command that
  only touches a leftover results file therefore makes its old numbers count.
  `created_by_run: true` says that nothing was there before the run, and
  `deleted_by_run: true` that the run deleted what was there.
- **The log**: stdout and stderr, saved under `.proofofrun/printed/` and named by hash.

The id is the SHA-256 of the receipt's JSON with the `id` field removed, keys sorted and
no whitespace. Editing a receipt changes that hash, and every command then rejects the
file. The id is a checksum, not a signature: anyone can compute it. This prints the id of
a receipt without using proofofrun:

```bash
python3 -c "import hashlib, json, sys; r = json.load(open(sys.argv[1], encoding='utf-8')); r.pop('id'); print(hashlib.sha256(json.dumps(r, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8', 'surrogatepass')).hexdigest())" .proofofrun/receipts/<id>.json
```

A symbolic link on the way to a declared path is followed when the run starts, and the
receipt is about the file that it leads to then. If your command points `runs/latest` at a
new folder, `--metrics runs/latest/metrics.json` means the file of the run before. `run`
warns about that. Let the command copy its results to a path that stays the same. If the
declared path is itself a link, such as `--input ckpt/latest`, the receipt has its name
and what was behind it then.

`proofofrun show <id>` prints one receipt in readable form, or its JSON with `--json`.
`proofofrun list` prints one line per receipt. `proofofrun -C DIR <command>` acts as if it
had been started in `DIR`.

### How the code tree is hashed

The tree hash is a git tree id. proofofrun copies the index to a temporary file, runs
`git add -A` against that copy and then `git write-tree`. Your index and your working tree
are not touched, and your git hooks for the index do not run. The new ref of a snapshot
starts a `reference-transaction` hook if you have one. The hash covers tracked files as
they are on disk and untracked files. That includes files that git is told to skip with
`--skip-worktree` or `--assume-unchanged`. `run` warns when such a file differs from the
commit. A file that a sparse checkout keeps off the disk counts as it is in the commit,
and any other skipped file that is gone counts as deleted. The hash leaves out:

- what git ignores, because of a `.gitignore` or of your own settings, unless it tracks
  it;
- empty folders, pipes, sockets, and anything in a folder named `.git`, which git does not
  store;
- `.proofofrun/` itself;
- the files declared with `--metrics` and `--output` that the run wrote, and what it wrote
  in a declared directory;
- `__pycache__` directories, `*.pyc`, `*.pyo` and `.DS_Store`;
- paths matched by `.proofofrun/ignore`, described below.

A declared path that the run did not write counts like any other file of the project,
because a later change to it would otherwise go unnoticed. `run` warns about it, and says
whether the tree has it. The tree does not if git or `.proofofrun/ignore` ignores it.

If nothing is left, because every file is ignored or declared as output, the tree is
empty. `run` warns then, because its receipt does not show what code ran.

**A file that git cannot hash is not covered.** git goes on after a file that it cannot
read, a folder that it cannot open, a git repository without a commit, and a name that it
refuses, such as `git~1`. The tree has such a file as git saw it last, or does not have it
at all, and an edit to it does not change the hash. `run` names these files in a warning,
or 20 of them, with the reasons that git gives. It also warns about any other error that
git prints, such as that of a clean filter that fails, because git then takes the file as
it is on disk. If git cannot hash a file or prints such an error while `check` or `verify`
compares the code, they print a note, and `check --strict` fails. Let git read the file,
or put it in `.gitignore` or in `.proofofrun/ignore` if it cannot affect a result.

If git cannot read a `.gitignore`, for example because it is a symbolic link, it goes on
without those rules, so the tree has the files that they name. `run` warns about that, and
`check` and `verify` print a note.

**Code in a declared output directory is still code.** With `--output exp`, or with
`--output .` inside `exp`, these files in `exp` stay in the tree:

- source files that were there before the run;
- files that the run declared with `--input`;
- git repositories that were there before the run, each as its commit;
- other files that git tracks, if their content did not change during the run. For a file
  over 1 MiB the time stamps decide.

A file or repository of the first three kinds that changes during the run counts as code
that changed. proofofrun cannot see whether the command changed it or somebody else did.
If the command writes it, declare it by its own name as well, as in
`--output exp --output exp/table.py`. A source file that earlier recorded runs made from
nothing, and that is still as one of them left it, does not need this. It counts as output
again, and `run` prints a note that names it.

A file of the fourth kind that changes during the run counts as its output. The command
can have written it, or somebody can have edited it meanwhile, and proofofrun cannot see
which. So `run` names every such file, and `check` prints a note where a change to one is
not counted. To settle it, declare the file by its own name, with `--input` if a command
reads it or with `--output` if this one writes it.

Everything else in the directory is left out of the tree, including a config file that git
does not track. `run` names those that no recorded run wrote. Declare the ones that the
command reads with `--input`.

A source file is one called `Makefile`, `Dockerfile` or `Snakefile`, or one that ends in
`.py`, `.pyx`, `.ipynb`, `.sh`, `.bash`, `.zsh`, `.r`, `.R`, `.Rmd`, `.jl`, `.m`, `.lua`,
`.c`, `.cc`, `.cpp`, `.cxx`, `.h`, `.hpp`, `.cu`, `.cuh`, `.rs`, `.go`, `.java`, `.scala`,
`.js`, `.ts`, `.pl`, `.rb`, `.sql`, `.f90`, `.stan`, `.smk` or `.mk`.

**A git repository inside this one is recorded by its commit only**, whether it is a
submodule or a plain clone, also if your settings tell git to ignore its changes. The
snapshot has none of its files. proofofrun runs `git status` in it, with the filters in
its own settings turned off and fetching forbidden, because both start programs. In a
submodule, git also runs its own `git status` with all settings, as it does when you run
it here. `run` warns about uncommitted changes there, and `check` prints a note about
those that a cited run was made with and about those that are there now. The numbers still
pass. A repository that git cannot add, for example because it has no commit yet, is not
recorded at all, and `run` and `check` say so.

**Files named like secrets are hashed, and their content is not stored.** The names are
`.env`, `.env.*`, `.envrc`, `.npmrc`, `.pypirc`, `.netrc`, `.pgpass`, `.git-credentials`,
`credentials`, `credentials.json`, `secrets.json`, `secrets.toml`, `secrets.yaml`,
`secrets.yml`, `*.pem`, `*.key`, `*.p12`, `*.pfx`, `id_rsa`, `id_dsa`, `id_ecdsa` and
`id_ed25519`, in any directory. In the tree, a short text file at
`.proofofrun/hashed/.env` stands for `.env` and gives its git blob id. An edit to such a
file therefore makes a receipt stale like any other edit, and restoring a snapshot does
not overwrite the real file. `run` names the ones that are new or edited. Someone who can
guess the whole content of a file can confirm the guess from its hash, also from one in a
receipt. A `.env` that `.gitignore` covers is not in the tree at all. Declare it with
`--input .env` to record its SHA-256.

The snapshot is stored in the repository's object store and kept alive by a ref,
`refs/proofofrun/trees/<tree>`, so it survives `git gc`. `run` prints a note that names
the untracked files the stored snapshot includes. If there are more than 20, it names 20
and prints a git command that lists them all. It warns when the snapshot includes files
over 10 MiB that git does not have yet, because each version of such a file that a run
sees stays in `.git` until its ref is deleted and git prunes it. Put large files in
`.gitignore`, and declare those the run reads with `--input`, which still records their
hash. With `--no-snapshot`, or when uncommitted files exceed the limit, only the hash is
recorded and nothing is written to the repository. The same happens, with a warning, if
git cannot write to the repository, for example because a part of `.git` belongs to
another user. [When the code cannot be compared](#when-the-code-cannot-be-compared) says
what that costs.

**With Git LFS, a snapshot has only the pointers** to the files that LFS manages. LFS
keeps their content in `.git/lfs`, and `git lfs prune` can delete a version that only a
snapshot points to. Pushing a snapshot sends the content along. `check`, `verify` and
`run --no-snapshot` leave no copies in `.git/lfs`.

The tree is hashed again when the command ends, before the outputs are. If git fails then,
`run` warns, and `check` prints a note that an edit made during the run would not show. If
the two hashes differ, the receipt lists the paths that differ, and `check` flags every
number from that run as `CHANGED DURING RUN`. This is what happens when an agent keeps
editing while a long job runs. It also happens when the command writes a file that was not
declared. Then declare the file with `--output` or `--metrics`, run the command again and
cite the new run. The first one stays flagged unless `.proofofrun/ignore` has the file,
because somebody can have made it while the command ran. A file that another recorded run
made meanwhile does not count, so several runs can go at the same time, and one can start
while `run` is still looking at the files of another. Give each of them a results file of
its own. For a file that was there before, the next section says when a change by another
run counts.

**Two runs that write one results file at the same time** can get each other's numbers,
because `run` reads the file after its command has ended. If both receipts have the same
content for that file, `check` flags each number from it as `TWO WRITERS`. If the content
differs, `check` does not flag it. In both cases the run that ends last prints a warning,
which its receipt has too, unless both end at the same moment. A run that another run
started counts as a part of it, so the two can share a file. `run` sets
`PROOFOFRUN_NESTING` for its command to know them. Two runs of the same command on the
same code are not flagged either, because that is how MPI starts a program.

### Telling it what is not experiment code

Any other file that changes after a run makes its receipts stale, including a README, a
notes file or a new plotting script. proofofrun cannot know which files a run used.
`check` leaves out the report files named on its own command line. Type a name as git
writes it: on a disk that ignores case, `check readme.md` still takes an edited
`README.md` for changed code. The same goes for a file that a run has yet to make. With
`--metrics Results.json` and a command that writes `results.json`, the new file counts as
changed code. Other write-ups are not left out by default, because in agent projects a
Markdown file is often a prompt.

What a run declared with `--output` or `--metrics`, and wrote, is an output and not code.
How far that goes, for this run and for the others, depends on the file:

- **A source file that runs made from nothing** is an output as they left it. If another
  run replaces it, or if it is deleted, all receipts stay good. Once somebody edits it, it
  is code like any other, also if a run rewrites it after that. So a run with
  `--output gen.py` does not hide an edit to `gen.py`, whether it was made before that run
  or after it. If a run makes the whole file, delete an edited version before that run,
  and what it makes is an output again, unless that is exactly the edited version. If
  somebody deleted a file and a recorded run restores it, `check` takes it for one that
  the run made. So restore files without `proofofrun run`.
- **A source file that somebody wrote** stays code, also if a run rewrites it, and each
  new version is a change for the other runs. Say a run applies a patch with
  `--output train.py`. The numbers from before it are stale then. Those that were measured
  with the patch are stale once it is out, also if another run took it out, and `check`
  says `WRONG CODE` if they are said to be about the commit without it.
- **If a run rewrites such a file and measures as well**, its number is good for the file
  as that run left it, and also as it was before, because that is the version in its tree.
  So give a patch a run of its own, before the one that measures. If each run of a sweep
  rewrites the same script, only the number of the last one stays good. Let each write a
  script of its own. If they run one after the other, it is enough to start without the
  script, so that runs make all of it. If they go on at the same time, some of them can
  still be flagged then.
- **A notebook** (`.ipynb`) changes each time a run executes it in place. So the numbers
  of a run that executed it stay good if a later run executes it once more, and so do
  those of a run that had it as an earlier run left it, unless somebody saves it in
  between. A run that had it as somebody wrote it, and that did not execute it, has to be
  repeated. So of two notebooks that are executed in place, one after the other, the first
  has to be executed once more. If you take a notebook back with `git checkout`, do that
  without `proofofrun run`, and repeat the runs that had it as a run left it. `check` does
  not look into a notebook, so it does not notice if a run changes the code in one.
- **Any other file** is an output for the runs that wrote it, and for every run after the
  first of these. For an earlier run it is still code if that run's tree has it, with two
  exceptions. One is a file in a directory that the earlier run declared and wrote to as
  well. The other is a file that the later run declared with `--metrics` and read numbers
  from, which happens when results files are committed. `check` prints a note about the
  second kind.
- **In a declared directory** only the files that the run wrote there are its output. A
  config that somebody puts beside them is code for every run that did not declare the
  directory. If the run wrote more than 10,000 files, its receipt does not list them, and
  every file in the directory that is not code counts as written by it.
- **A file that git tracks there** and that changed during a run is as that run left it,
  or somebody has edited it since. An edit counts for every run, except for those during
  which the file changed. This needs the hashes in the receipts, so it does not hold for a
  file over 1 MiB, or for one that some run declared as its output by name.

A path that was only declared, and never written, is code for every run. What a run
declared with `--input`, and not as its output too, counts for it in every case, except
for a file that another recorded run added to a declared directory later. So if a run
reads the output of another run, declare it. Without that, `check` does not see a later
change to it. An input that git ignores is not in the tree, so only `verify` sees a change
to that one.

List the paths that cannot affect a result in `.proofofrun/ignore`, one pattern per line:

```text
# .proofofrun/ignore
*.md
docs/
notebooks/
```

Patterns are shell globs matched against the path from the top of the repository. `*` also
matches `/`, and a directory name covers everything inside it. Ignored paths are left out
of the tree hash and the snapshot from then on, and the receipt records the patterns that
were in force. If a pattern has a `?`, a `[` or a letter outside ASCII, git still writes a
copy of the files it covers to `.git`, outside the snapshot, until `git gc` removes it.
For receipts made before a pattern was added, `check` disregards changes to the paths it
covers, and prints a note for each such run that names those paths.

**A pattern hides real code changes as well.** With `train.py` in the list, a number from
a patched `train.py` passes. Three things point at that. `run` warns about every file that
git tracks, that differs from the commit and that a pattern covers, and the receipt lists
those files. `check` prints a note about a cited run that was made with such edits. It
also prints one when a pattern hides such an edit now. An untracked file that a pattern
covers is hidden without a word.

### In a container

Inside a Docker container the receipt records the runtime and the container id. A Docker
container cannot see its own image id, so pass it in with `--image`, or set
`PROOFOFRUN_IMAGE` when the container starts.
`docker image inspect --format '{{.Id}}' IMAGE` prints the id. These lines of
`proofofrun show` are from a container that was started with `-e PROOFOFRUN_IMAGE=` and
that id:

```text
  host       ec239e7c3679, Linux 6.5.11-linuxkit aarch64, CPU model unknown, 8 CPUs, 7.7 GB, no GPU seen
  container  docker, id ec239e7c3679, image sha256:ef562ce83a752ff73c60f28968b377032a1b675230a28793ebeee45a301c3bfb
```

git refuses to read a repository that belongs to another user. One way to get there is a
container that runs as root on a checkout owned by an ordinary user. `run` then still
writes a receipt, but without the code state, and it passes git's remedy along. Until the
remedy is applied, `check` passes numbers with a note that code changes are unchecked,
`check --strict` fails, and `verify` fails for receipts that have a code tree. This is
from a container running as root, in a repository that another user owns:

```text
$ proofofrun run -- python a.py
1
proofofrun: warning: the code state is not recorded: detected dubious ownership in repository at '/tmp/work'. git does not trust a repository owned by another user; to allow it, run: git config --global --add safe.directory /tmp/work
proofofrun: receipt 1f6ab984ffcc  exit 0  0.1s  no code tree  0 results
proofofrun: cite it as [run:1f6ab984ffcc]
$ git config --global --add safe.directory /tmp/work
$ proofofrun run -- python a.py
1
proofofrun: receipt 17c18747b7d4  exit 0  0.1s  tree ffe6262bce clean  0 results
proofofrun: cite it as [run:17c18747b7d4]
```

## Checking a write-up

```text
proofofrun check [--strict] [--ignore GLOB] [-v] [--json] REPORT [REPORT ...]
```

### Which numbers are checked

A report is a Markdown file in UTF-8, with or without a byte order mark. `check` refuses a
file in any other encoding. Every number in its text and tables is checked, except the
following.

| Left out | Examples |
| --- | --- |
| Code | fenced blocks, also in lists and quotes, `inline code`, HTML script, style, pre and textarea blocks |
| Text that is not prose | YAML front matter, HTML comments and tags, link targets, link definitions, URLs, e-mail addresses, footnote marks, reference marks such as `[12]` and `[3, 14]`, arXiv ids, DOIs |
| Dates, times, versions, commit ids | 2026-12-04, 12/04/2026, 4 Dec 2026, May 12, 2023-12, 2026年12月4日, 14:30, 10 am, v2.1, 1.2.3, 3fa9c1d2a0b4 |
| Structure | list markers, table header rows, heading numbers with two dots such as 3.2.1 |
| Any other number at the start of a heading, unless it has a sign, a percent sign, an `x`, or a k, M or B suffix | ## 3.2 Results, ## 4. Method |
| A number after a label word, or after the name of a software package, a GPU or a licence, and one in a table column that a label word heads | Table 2, Section 3.1, seed 42, epoch 10, GPU 0, Python 3.12, CUDA >= 12.1, RTX 4090, Apache 2.0, a column headed `Seed` |
| The level of an interval | 95% CI, 95% bootstrap CI, 90% credible interval, 95% confidence level |
| After the name of a model family, its size, and a version inside a longer name | Llama 3.1 8B, Llama 3.1 (8B), Claude 3.5 Sonnet, Gemini 2.5 Pro, Mistral 7B, Claude Sonnet 4.5 |
| A number inside a name or a path, after a name and an `@`, or in the index of a name | F1, ResNet-50, top-5, fp16, 2x2, 2h15m, Qwen2.5-7B, Llama 3.1 405B, django/37057, recall@10, mAP@0.5:0.95, AP$_{50}$ |
| A size alone in brackets after the name of a model, the memory of a GPU, and a number of devices | ViT-S (22M), A100 (80GB), H100 80GB, on 8x H100 |
| Row numbers | a table column headed `#`, and a column headed `No` or `No.` for as long as it counts 1, 2, 3 |
| Ordinals, powers, issue numbers, and compounds that do not name a change | 1st, 10^-4, #123, 3-layer, 7B-Instruct, 10-fold cross-validation |
| A number too large to be a result | an exponent beyond 1000, more than 400 digits |
| A whole number below 10, unless it has a sign, a percent sign, an `x`, or a k, M or B suffix, or it is all that a table cell holds, alone or as a count such as 4/9 or 4 (21%), in bold or not | 3 seeds, 5 ms, 7 billion parameters |
| A bare whole number from 1900 to 2100, unless a unit or a word for a count of things follows it, or a currency sign comes before it | in 2024 |

A header row is the line above a row of dashes that has as many cells, as in Markdown.

Two kinds of compounds name a change, and are checked as one:

- A number of points or pp, as in `a 12-point accuracy gain`, unless one of the three
  words after it says that these are other points, as in `a 10-point Likert scale` and
  `11-point interpolated precision`.
- One with fold, tokens, a size, or a unit of time up to hours, if a word such as
  reduction, improvement or speedup is among the three words after it, as in
  `a 45-second reduction` and `a 10-fold speed improvement`. So is `cut by 10-fold`, but
  not a `10-fold` before cross-validation or CV.

The label words, in upper or lower case, are: algorithm, apache, appendix, attribution,
chapter, class, epoch, eq, eqs, equation, equations, experiment, experiments, fig, figs,
figure, figures, fold, folds, gpu, gtx, issue, item, iteration, layer, layers, licence,
license, line, lines, listing, no, page, pages, part, phase, pr, round, rtx, run, runs,
sec, section, sections, seed, seeds, stage, step, steps, tab, table, tables, task, top,
trial, version, §. The names of software are: cuda, cudnn, debian, git, jax, linux, macos,
mlperf, nccl, numpy, onnxruntime, opset, python, pytorch, rocm, tensorflow, tensorrt,
torch, transformers, triton, ubuntu, vllm, windows. A number after one of these is checked
all the same if it reads as a value:

- Some label words count whole things, such as no, class, top, seed, epoch and GPU. After
  one of them a number with a fraction is a value, as in `class 0.93` or
  `no 15.2 point drop`.
- After step, stage, phase, part, task, experiment and algorithm, one with a fraction is a
  label only if it can be the number of a part, as in `Task 2.1`. So `QA task 0.81` and
  `loss per step 0.45` are values.
- After the name of software, a whole number of 100 or more is a value, and so is one of
  30 or more with a fraction, as in `PyTorch 1532` and `PyTorch 97.3`. So is one with
  three decimals, as in `JAX 1.853`, and one below 1 whose two decimals are 30 or more, as
  in `JAX 0.85`.
- After most of the others, one with a unit of time, a rate or a unit of power is a value,
  as in `JAX 31.7 s`, `each step 45 ms`, `vLLM 1532 TPS` or `vLLM 1532.4 tok/s`, and so is
  a size with a fraction, as in `PyTorch 12.3 GB`. This does not hold after words such as
  table, figure, section, version and RTX.

In a table, a number is a label if all that the header of its column says is version or
section. So is a whole number below seed, fold, epoch or layer. In the first column this
also holds for step, stage, phase, round, iteration, trial, run, experiment, task and
class, and for ID unless another column is about OOD. In another column these can head
results, such as the tasks that an agent solved. The number has to be at the start of its
cell. Below section it has to be from 1 to 19 with at most one decimal place. One with a
sign, a percent sign, an error such as `± 4`, a unit of time, power or data size, or a
rate is checked. So are the numbers below a plural such as `Epochs` and below the name of
software.

A model's version is left out when more of the name follows it, as in `Claude 3.5 Sonnet`,
or when it follows a family name and a variant, as in `Claude Sonnet 4.5`. It is checked
when it ends a one-word name, as in `Llama 3.1` alone, `Sonnet 4.5` or
`Llama 7.2 beat Qwen 6.9`. A year-like number is checked when a count follows it, as in
`2000 examples`. An `x` before a number makes it a ratio if it has a fraction or if a word
such as `faster` follows, as in `x3.5` and `x2 faster`. Otherwise it is a name, as in
`x86`. An `x` between a number and the name of a GPU counts devices if a word such as
`on`, `with` or `using`, an opening bracket, a colon or the edge of a table cell comes
before the number, as in `trained on 8x H100` and `(4x A100)`, or if a word such as
`GPUs`, `nodes` or `per node` follows the name, as in `2x RTX 4090 GPUs`. Otherwise it is
a ratio, as in `2x H100 throughput`. After an `@` the number is left out if it belongs to
the name of a metric, as in `recall@10`, `Recall@K=10` and `mAP@IoU=0.5`, and checked if a
value is meant, as in `Recall@K=0.62` and `MAP@R=0.62`.

In a list with slashes all numbers are treated like the first one, so each is checked in
`34 ms/1.2 GB` and `7B/13B/70B`, and none in `Llama-2 7B/13B/70B`. The tag of a result and
up to three words that say what it is can come before the slash, as in `92.1 EM/93.4 F1`
and `12 true positives/45 false positives`. After more words, or if one such as `on` or
`with` comes before another, it is a path, as in `a gain of 0.3 on release/2.5`. After a
single letter, a size such as `Large` or `7B`, or a GPU whose name ends in a letter, such
as `A10G`, a usual size of a patch or an image is part of the name too, as in
`72.1 ViT-B/16` and `81.3 Swin-Large/384`, and so is a whole number with a unit such as B
or GB, as in `81.4 Llama-7B/13B`. In `91 P/87 R/89 F1` all three are checked. The version
after `HTTP/` is part of a name. Otherwise a percentage, a time or a rate after a slash is
always checked, and so is the 1000 of `12 errors/1000 requests`, as it is after `per`.

A number with a dot at the start of a line is a list marker where Markdown starts a list
item. So the `130.` that a wrapped line starts with is checked.

The last two rows of the table are checked when a tag directly follows the number. If the
tag has a name, so are a number at the start of a heading or after a label word, the level
of an interval, a row number and an issue number, as in `epoch 10 [run:<id>#best_epoch]`.
A tag without a name after `Table 2` can cite the run for the whole table.

What the first four rows of the table remove is neither counted nor listed. The summary
line counts the numbers that the other rows leave out, by reason, and `-v` lists them
along with every checked number. A hyphen or a dash between two numbers makes a range, so
`0.91-0.93`, `2-3x` and `100s–300s` each give two numbers.

Thousands can be separated by commas, by thin or no-break spaces, and in formulas also by
`{,}`, as in `12,345` and `$12{,}345$`.

These rules are simple, and they misread some text. All of the following are known gaps:

- A bracketed list or range of whole numbers, such as `[80, 85]`, is taken for reference
  marks and is not checked. Neither is a ratio that can be a time, such as `10:45`, or
  three numbers that could be a date, such as `10/12/15`, or the 12 in
  `In May 12 runs failed`. `80:20` and `81/85/83` cannot be one and are checked.
- Seven or more lower-case hexadecimal digits with at least one letter and one digit are
  taken for a commit id, so `12345e6` is not checked. A commit id made of digits only,
  such as `0282574`, is checked.
- Two results with a slash are taken for a DOI if the first has the form of one and the
  second has more than four decimal places, as in `10.1234/9.87654`.
- After a slash the second result is taken for a part of a path, and is not checked, if a
  word before the slash does not begin with a letter, or has a slash, a colon or a bracket
  in it, as in `0.71 0-shot/0.82 5-shot`, `71.3 4-bit/72.8 8-bit` and
  `0.71 w/ CoT/0.62 w/o CoT`. With a space on each side of the slash, or a closing bracket
  right before it, both are checked.
- A word and its number are not read together if a line ends between them. So a `42` is
  checked if the line before it ends with `seed`, and a `95%` if the next one starts with
  `CI`.
- A power of ten written out is not read as one number. `1.6·10²³` yields `1.6` and `10`,
  and `1.6×10^23` yields nothing. `1.6e23` is read correctly.
- A result at the start of a heading, as in `## 88.4 BLEU`, is taken for the number of a
  section. `-v` lists it.
- A minus sign with a space after it, as in `− 0.3`, is not read as a sign.
- An indented code block, a template tag such as `{% if x > 0 %}` and a time zone offset
  such as `+0800` are read as ordinary text, so their numbers are checked. Backticks right
  below a line of HTML, such as `<div>`, mark code here, and Markdown shows them as they
  are.
- The rules know English words only. In a text in another language the numbers are read,
  also right after a letter where the script has no spaces, as in `准确率0.93`. But the `12`
  in `Tabelle 12` and in `图12` is checked, and a change that is told in words is not seen.
- The label words, the units, the names of software, GPUs and model families, and the
  words that continue a model's name are fixed lists. So `pandas 2.2` yields `2.2`, and so
  does `Llama 3.2 Conversational`. A word between a model's name and its size, as in
  `Qwen 2.5 Coder 32B`, leaves the size checked. So does a size used as a name, as in
  `the 7B model`.
- In a list after a label word, only the first number is taken as a label.
  `seeds 11, 12 and 13` yields `12` and `13`.

Put names and lists that should not be checked in backticks, and write a result another
way if it falls in the first three gaps, such as `80 to 85` or `1.6e23`. Write `2h15m` as
a number with one unit. If the tag after such a result has a name, `check` says that it
reads no number for the tag.

Front matter counts only when a later line of `---` or `...` closes it and the lines
between look like YAML. Text between two rules is read. A fenced block, a script, style,
pre or textarea block, or a comment at the start of a line runs to the end of the file if
nothing closes it, as in Markdown. `check` prints a note with the line where it starts.
With `--strict` it prints `NOT CHECKED` and fails instead, because the numbers after that
line were not read. It does the same if a code block in a list item has a line that is not
indented like the item. Markdown ends the block there, and `check` reads on to the closing
marks as code.

Inline code can go on in the next line, but not past the end of its paragraph. A backtick
without a partner in the paragraph is an ordinary character. A comment that starts in the
middle of a line, in a list item or in a quote has to end in its paragraph as well.
Otherwise it is read as text. So is what only resembles a link or a tag, as in
`[ours](accuracy 0.99)` or `a loss <baseline 0.81 but >0.25`.

### When a number is backed by a run

- A result backs a number when the two differ by at most half a unit in the last digit
  written, and by at most 5% of the number. `0.81` is backed by any result from 0.805 to
  0.815. The 5% limit matters only for a number with one significant digit: `0.9` is
  backed by 0.855 to 0.945, and `1x` by 0.95 to 1.05. A number that rounds to a result but
  is further from it than that is flagged `TOO ROUGH`.
- A zero is backed only by a result of exactly zero. This matters for zeros such as `0%`,
  `0.0` or a `0` alone in a table cell. A bare `0` in running text is not checked.
- A percentage is compared both as written and as a fraction, so `81%` is backed by 81.25
  and by 0.8125. A number is a percentage when a percent sign, the word percent or pct
  follows it, or when its table column has one of these in the header. No other unit in a
  header is read. So a `7.2` under `Params (M)` is compared as 7.2, and it is flagged if
  the results file has 7,200,000. The sign can come after the end of bold text or stand in
  a formula, as in `**92.3**%` and `$92.3\%$`. In a range with a dash or `to`, and before
  an error, one sign is meant for both numbers, as in `10-20%` and `92.3 ± 0.3%`. Unless
  its tag names the value, a percentage is never backed by a whole number, which is more
  likely a count or a setting. So `20%` does not match `epochs = 20`, and `0%` does not
  match `errors = 0`. `check` then shows the tag that would name the value. Points are
  compared both ways too, so `4.1 percentage points`, `4.1 points` and `4.1 pp` are backed
  by 4.1 and by 0.041.
- A number written as a change or a ratio is backed only by a value whose key says that it
  is one, such as `acc_delta`, `gain`, `ratio`, `speedup` or `percent_lower`, unless its
  tag names the value. These are written as a change or a ratio:
  - a number with a plus sign or an `x`, as in `+3.1` and `2x`. A plus sign alone also
    fits a key that names a signed quantity, such as `pearson` or `slope`;
  - a number after `by`, `up` or `down`, as in `rose by 0.4`, but not `32 by 32`,
    `followed by 0.74`, `judged by 12 annotators` or `takes up 12 GB`;
  - a number after a word such as `gain` or `drop` and `of`, as in `a gain of 3.1`;
  - a number before a word such as `fewer`, `higher` or `improvement`, with or without a
    unit between them, as in `20% fewer` and `1.5 points higher`, but not the first number
    in `2.31 drops to 1.05`. Before `faster`, `slower`, `sooner`, `earlier` and `later` it
    needs a unit or a percent sign, so `reaches 0.80 faster` is a level;
  - both numbers of a range with a dash if one of them is a change, as in `by 10-20%`.
- `k`, `K`, `M` and `B` scale the number and its precision. `12k` is backed by 11,500 to
  12,500, and never by a result of 12. The words thousand, million, billion and trillion
  do the same, but the results file can also have the number as it is written. So
  `7.3 million` is backed by 7,300,000 and by 7.3.
- A written sign has to agree with the result. A number written without a sign is also
  backed by a negative result.
- A value on the run's command line, such as `--lr 0.05`, `--epochs=20` or `seed=3`, backs
  a number only through a tag that names it, as in `[run:<id>#lr]`. It has to be equal to
  the number, and it never backs a number written with a sign or a percent sign. When a
  number fails and a setting of some run equals it, `check` names the tag that would use
  it.
- The run time is recorded but never backs a number.
- Results of a failed run, and results in a file the run did not write, never count.

### Tags

Put the tag that `run` printed after the number, on the same line, with the name of the
value after `#`: `accuracy 0.81 [run:3fa9c1d2a0b4#accuracy]`. Six or more digits of the id
are enough. If the number has a unit, the tag goes after that, because `check` does not
see a `%` or a `points` behind the tag.

- The name is the value's key in the results file, with nested keys joined by dots, as in
  `[run:3fa9c1d2a0b4#test.accuracy]`. `[run:3fa9c1d2a0b4#lr]` names the command-line value
  `--lr`. A tag without a name takes any result of the run, so it can match another value
  by chance.
- If two results files of a run have a value of the same name, put the file before it, as
  in `[run:3fa9c1d2a0b4#test.json:accuracy]`. `run` prints a note when one name stands for
  different numbers in two files.
- If a result and an option have the same name, the name means the result. A run with
  `--epochs 200` that stops early can record `epochs` as 37, and then `#epochs` is the 37
  and `#argv:epochs` the 200.
- A name can have spaces and an `@` in it, as in `#macro avg.f1` and `#recall@10`, and up
  to 500 characters. Write a square bracket in a key as a round one: `#acc(val)` names the
  value `acc[val]`. The items of a list are numbered from 0, as in `#losses.0`.
- A tag covers every checked number before it on the same line, back to the previous tag.
  In a table, one tag in the last cell covers the row. One name does not fit several
  different values, so give each number its own tag.
- `check` says so if it reads no number for a tag, because the number before it is left
  out, is in code or has a tag already. If the tag has a name, `--strict` prints
  `NOT CHECKED` and fails. A tag without a name can cite a run for a whole sentence, so
  that is only a note.
- With `--strict`, a number gets `NO NAME` if its tag does not say which value is meant.
  There are three such cases. The tag has no name, and the number matches several values
  of the run. The tag has no name, and the number matches a value that looks like a
  setting. Or the name in the tag stands for values that differ, because two results files
  have it. A value looks like a setting if it is under a key such as `config`, `args` or
  `hparams`, if it has a usual name for a setting, such as `seed`, `batch_size` or `lr`,
  or if an option on the run's command line has the same name.
- `[run:3fa9c1d2a0b4#accuracy@v1.0]` says the number is about that commit, tag, branch or
  tree. The receipt is then compared with that version, and not with the code as it is
  now. The name can be left out here too. What follows the last `@` counts as a commit
  only if the run has no value with the whole name.
- A tag that is cut off, or whose id has fewer than six digits, is not read as a tag.
  `check` prints a note with its line.
- A number with no tag is compared with every receipt. If a receipt without a problem
  backs it, the number passes and `-v` shows which tag to add. If the only receipts that
  back it are flagged, it gets their verdict. With `--strict`, a missing tag is a failure.

HTML comments switch checking for a part of the document. They work on whole lines. Each
has to open and close on one line, in lower case as shown.

| Comment | Effect |
| --- | --- |
| `<!-- proofofrun: off -->` and `<!-- proofofrun: on -->` | Numbers on the line with `off` and on the lines after it are not checked. Checking starts again on the line with `on`. An `off` and an `on` on the same line cancel out. |
| `<!-- proofofrun: ignore -->` | On a line with text it covers that line. On a line of its own it covers the next line of text. |
| `<!-- proofofrun: run=<id> -->` | Numbers on that line and after it that have no tag are checked against this receipt. Six or more digits of the id are enough. `run=` ends it. |
| `<!-- proofofrun: commit=<rev> -->` | Numbers on that line and after it are about this commit. `commit=` ends it. `tree=<rev>` does the same. |

A comment written inside backticks or in a fenced code block is text and has no effect. In
an indented code block it is obeyed, because indented code is read as ordinary text.

### What the verdicts mean

| Verdict | With `--json` | Meaning |
| --- | --- | --- |
| `NO RECEIPT` | `no-receipt` | No run recorded a value that rounds to this number. |
| `MISMATCH` | `mismatch` | The cited receipt has no such value, or no result with the cited name. |
| `TOO ROUGH` | `imprecise` | The number has one significant digit and is more than 5% from the value it rounds to, or it is a zero and the value is not. |
| `UNKNOWN RECEIPT` | `unknown-receipt` | The tag or comment names no valid receipt in this project, or its digits match more than one or are fewer than six. |
| `NO TAG` | `uncited` | With `--strict`: a run backs the number, but it has no tag. |
| `NO NAME` | `unnamed` | With `--strict`: the cited run backs the number, but the tag does not say which value is meant, because the number matches a setting or several values, or because the name stands for values that differ. |
| `LEFTOVER RESULT` | `stale-output` | The value is in a results file that the run did not write. |
| `TWO WRITERS` | `two-writers` | Two runs were writing the value's results file at the same time, and both receipts have the same content for it, so one of them can have the numbers of the other. |
| `FAILED RUN` | `failed-run` | The run exited with a non-zero status. |
| `STALE` | `stale` | The code tree has changed since the run. |
| `WRONG CODE` | `wrong-tree` | The run was not made from the commit the write-up names. |
| `CHANGED DURING RUN` | `changed-during-run` | Files in the code tree changed while the command was running. |
| `UNKNOWN COMMIT` | `unknown-rev` | The commit named in a tag or comment does not exist here. |
| `BAD RECEIPT` | under `problems` | A file in `.proofofrun/receipts/` is not a usable receipt: it no longer hashes to its id, it is not JSON, it is named after another id, its schema is unknown, a field is missing or has a value that proofofrun would not write there, or it gives numbers for a results file that was missing or is a directory. |

`check` exits with 0 when every checked number is traced, 1 when anything is flagged or,
with `--strict`, printed as `NOT CHECKED`, and 2 when a report file is missing, cannot be
read or is not text in UTF-8. It exits with 141 when whatever reads its output goes away
first, as in `proofofrun check -v report.md | head -2`, so use its exit status without
such a pipe. `--ignore GLOB` adds a pattern to those in `.proofofrun/ignore`, for that
invocation only.

`--skip-untagged` leaves out the reports that have no `[run:...]` tag and no comment with
a `run=<id>`, and prints a note with their names. It is meant for a hook that gets every
Markdown file of a commit. A tag in code is an example and does not count. One that is cut
off does. A report that is left out is treated as if it was not named, so a change to it
counts as a change of the code unless `.proofofrun/ignore` has it.

`--json` prints one JSON object. `ok` says whether `check` passes, and `receipts` how many
receipts it has read. `findings` has an entry for each number, with its place, its text
and its `status`. That is the word in the second column above, or `ok`, or `skipped` if a
rule leaves the number out, or `ignored` if a comment does. `problems` has the bad
receipts, `unchecked` what is printed as `NOT CHECKED`, and `notes` the notes.

Every command prints a control character from a report or a receipt as an escape such as
`\x1b`, or `\u001b` in JSON, so that it cannot change what the terminal shows. A character
that the terminal's encoding does not have is printed as an escape too.

### When the code cannot be compared

`STALE` and `WRONG CODE` come from comparing two code trees. In these cases that is not
possible:

- the project is not a git repository;
- git refuses to read the repository, as under [In a container](#in-a-container);
- the receipt has no code tree, because the run was recorded in one of those two states or
  git failed while the tree was being hashed;
- the code tree is empty, because every file was ignored or declared as output;
- the run was made on uncommitted code and its snapshot is not in this repository. It was
  recorded with `--no-snapshot`, it was over the snapshot limit, or this is a clone that
  has not fetched it;
- the run was made on a commit that is not in this repository. That happens in a shallow
  clone, as CI services make it. It also happens after a squash merge, which leaves the
  commits of a pull request on no branch, so that a new clone does not get them;
- git fails while `check` compares, for example because the disk is full or because a part
  of a stored tree is gone.

`check` then prints a note and passes the number on its value alone. **With `--strict` it
prints `NOT CHECKED` and fails**, because the code can have changed since the run without
anybody noticing. So leave out `--strict` where there is no git repository, and read the
notes before trusting an `OK`.

A number whose tag or comment names a commit is treated more strictly. In the first three
cases, and if git fails, it is flagged as `WRONG CODE`, because the run cannot be tied to
that commit. In the others it is flagged unless the receipt's tree is the tree of that
commit.

If a `git fetch` may get what is missing, `check` prints the command. In this new clone,
`train.py` was changed after a squash merge:

```text
$ proofofrun check --strict better.md
NOT CHECKED  run df324111c4ac was made from tree c5b04e69fb, which is not stored in this repository, so code changes since the run are unchecked; git fetch origin 57cb7a03881d75668d6eee6212ebebedad104057 gets it if the remote has that commit
1 number checked against 1 receipt: 1 traced, 0 with a problem.
FAILED
$ git fetch -q origin 57cb7a03881d75668d6eee6212ebebedad104057
$ proofofrun check --strict better.md
better.md:1:13  STALE  0.875  the code changed after run df324111c4ac: train.py
note: a STALE number was measured on code that has changed since. Run it again, or say which version it is about with [run:<id>@<commit>]. List a file in .proofofrun/ignore only if it cannot affect a result: a pattern there hides real code changes as well
1 number checked against 1 receipt: 0 traced, 1 with a problem.
FAILED
```

On GitHub, [the action](#the-github-action) gets what a shallow clone does not have. Other
workflows can give `actions/checkout` the setting `fetch-depth: 0`. In a clone that is
there already, `git fetch --unshallow` gets the older commits.

**What a run could not record is a note, also with `--strict`.** `check` has compared the
code then, and the note says what the comparison does not cover: a file that git could not
hash before the run, an edit that a pattern in `.proofofrun/ignore` hid, uncommitted
changes in a git repository inside this one, or what happened during a run after which git
failed to hash the tree. Nothing but another run could close such a gap, and in some
projects every run has one.

`check` and `verify` hash the working tree in the temporary folder. That takes as much
space as the files in it that git does not have, so put large data in `.gitignore`. If the
temporary folder is inside the project, they use a folder in `.git`.

`run` keeps a few files in the temporary folder while the command runs, and some systems
delete old files there. `run` makes them again. With `--no-snapshot` it then cannot
compare the code after the command with the code before it. It warns, and `check` prints a
note.

A number derived from other numbers, such as a difference or a mean, is not in any results
file, so it is flagged. Compute it in a script, run that script through `proofofrun run`,
and cite that run. Declare the files the script reads with `--input`. `verify` then fails
if one of them changes afterwards. A script written after the runs that it reads from is a
change of the code for them. To keep their numbers without running them again, list the
script in `.proofofrun/ignore`, and declare it with `--input` as well. `check` does not
see a later change to it then, and `verify` does.

## Verifying receipts

`proofofrun verify [RECEIPT ...]` checks the receipts you name, or all of them. For each
one it confirms that the receipt still hashes to its id, that the log, inputs, outputs and
results files still have the recorded hashes, and that the code tree can be found: stored
in the repository, rebuilt from the recorded commit, or equal to the working tree. When a
results file still has its recorded hash, `verify` also reads its numbers again and fails
if the receipt lists other numbers, as a receipt written by hand might. Of a results file
that the run could not read, the receipt has no numbers, so only the hash is compared.

A results file or output that a later recorded run rewrote or deleted is reported as a
note, because the earlier receipt still contains its own numbers. In an output directory
this goes file by file, and the note names the files and the runs that wrote them. A
change that no receipt accounts for is a failure. A run is later if it ended later.

**A later run can cover up an edit.** Once it has written to a file, `verify` no longer
shows what somebody had changed in that file before the run. It does not compare what the
later run found there with what the earlier one had left, not even if the later run
declared the file as input too. This matters for a file that several runs add to, such as
a table of results in which somebody corrects an old row. Give each run a file of its own,
or run `verify` before each run that adds to such a file.

A changed input is a failure, also if a later recorded run changed it or pointed a link
elsewhere. So an old receipt fails once a later run has given a file it read other
content, even if no write-up cites it any more. To check only the receipts that a write-up
cites, name them. For an evaluation, declare the folder of the checkpoint itself, because
the next training run will point a link such as `ckpt/latest` elsewhere. An input that had
other content when the command ended is a failure even if it was put back later, because
the command can have read that content. If it was put back before the command ended,
nothing shows that it was changed. Two kinds of change to an input are only a note:

- Other recorded runs added files to an input directory after this run had read it. The
  files may be gone again. For a file that was there when `run` looked at the directory
  again after the command, a run counts only if it had started by then.
- The run itself wrote to its input or deleted it, and had declared it as output as well.
  In an input directory this covers only the files that the run wrote. An input can also
  be an output only because it is in an output directory. One that is a link there counts
  as written if the run points it elsewhere. `run` then prints a note about the change,
  because somebody can have edited the file while the command ran.

If a receipt does not list all files of a directory, `verify` has only the hash of the
directory for the others. It leaves out the files that later runs made, and the rest has
to have that hash. If it does not, an input is a failure. That can be a false alarm if
another run was already writing to the directory, or if files there were deleted and a
later run made them again, because `verify` cannot tell which of its files came later. An
output is a failure as well, unless a run that ended later can have changed or deleted
some of these files. Then the hash shows nothing any more, and a note says that a change
to another file would not show.

`check` and `verify` write nothing to the repository. In a partial clone, which
`git clone --filter` makes, git itself fetches contents that it lacks when they ask for
them, and keeps some of them.

`verify` also starts the Python interpreter that the receipt names and reports a changed
environment as a note. It does that only when the receipt has this machine's host name,
the interpreter is still there, and its file is named like a Python interpreter. For a
receipt with another host name it prints a note that the environment was not compared. For
a receipt recorded here with `--private` there is no path to start, and it says nothing. A
receipt that claims this machine's host name and names a file called `python3` is started,
so do not run `verify` on receipts from a source you do not trust at all. `check`, `list`
and `show` only read receipts.

`check` compares numbers with receipts and receipts with the code. `verify` compares
receipts with the files on disk. Run both.

## Using it with a coding agent

`proofofrun snippet` prints these instructions for an `AGENTS.md`, a `CLAUDE.md` or a
system prompt:

```markdown
## Reporting experiment results

Every number you report must come from a run that left a receipt.

- Run each experiment through proofofrun and have it write its final results to a JSON file:
  `proofofrun run --metrics results.json -- <command>`.
  Declare data files, and files that an earlier run wrote and this one reads, with `--input`.
  Declare other files the run writes with `--output`. Runs that go on at the same time need a
  results file each. If the runs of a sweep write a script or a config, give each one a name
  of its own.
- Never type a result by hand, and never edit a results file or a receipt.
- After each number in a write-up, on the same line, put the tag the run printed and, after
  `#`, the name of the value: `accuracy 0.912 [run:3fa9c1d2a0b4#accuracy]`. The name is the
  value's key in the results file, with nested keys joined by dots (`#test.f1`), or the name
  of a command-line option (`learning rate 3e-4 [run:3fa9c1d2a0b4#lr]`).
- Give every number its own tag, in a table too.
- A number worked out from other numbers (a difference, a ratio, a mean) needs a receipt too.
  Compute it in a script that writes it to a results file, run that script through
  proofofrun, and cite it by name.
- If the code changes after a run, run it again before you report. Old receipts go stale. A
  new script is a change too, so write the one for derived numbers before you start the runs.
- If a number describes an older commit, say so in the tag:
  `[run:3fa9c1d2a0b4#accuracy@<commit>]`.
- Before you say the work is done, run `proofofrun check --strict <write-up.md>` and
  `proofofrun verify`. Fix what they flag or say plainly what is still flagged, and include
  their output. The old receipts of runs that you have repeated can fail. To leave them out,
  name the receipts that the write-up cites: `proofofrun verify <id> <id>`.
- When you commit the write-up, commit `.proofofrun/` with it, so that others can check the
  numbers. Receipts name this computer and local paths, unless each run was made with
  `--private`.
```

These instructions were tried in six short trials with three Claude models: Opus 5.6,
Sonnet 5.6 and Haiku 5.5. The agent was told to follow the project's `AGENTS.md` and to
write a report of about half a page on a small experiment. That file had an earlier
version of this text. It did not have the words "on the same line", the sentence about a
new script, or what is said here about files of an earlier run, runs at the same time,
sweeps and repeated runs. Five trials asked whether to standardise the features for two
classifiers, and one asked how much faster a rewritten function is. Every agent recorded
its runs and tagged its numbers. The six reports pass `check --strict`, with 133 numbers
in all. Both reports by Haiku failed it at first, and the agent corrected them. One of the
first four agents left `.proofofrun/` out of its commit. The last point above was added
after that, and the two agents that had it committed their receipts.

So agents can follow the instructions. The trials do not show how much that helps. None
was made without the instructions, with another family of models, or on a long task.

## Sharing receipts

Commit `.proofofrun/` with the write-up. If git ignores a part of a receipt, `run` prints
a note with the pattern that does it, unless the pattern names `.proofofrun`.

Receipts of runs made on a clean checkout can then be checked with `check` in any clone,
because the tree is rebuilt from the commit. `verify` also needs the results files and the
declared inputs and outputs to be there. A run needs its snapshot if anything in the
working tree was uncommitted when it started. That includes the results file of the run
before, even if you commit it later. A plain clone does not fetch snapshots:

```bash
git push origin 'refs/proofofrun/*:refs/proofofrun/*'
git fetch origin 'refs/proofofrun/*:refs/proofofrun/*'
```

Without the snapshot, `verify` and `check --strict` fail and say so, and `check` alone
passes the number with a note that code changes since the run are unchecked. If more than
1,000 files changed during a run, `check` needs its snapshot too. Without it the number is
`CHANGED DURING RUN`, even if other recorded runs wrote all of those files. A file named
like a secret that git does not track, such as `.env`, is missing from every clone.
`check` does not count that as a change to the code, and prints a note about it.

**Pushing the snapshots publishes every file in them.** `git push --mirror` pushes them
too. A snapshot has every file that the tree hash covers, untracked files included. Only
the files that [How the code tree is hashed](#how-the-code-tree-is-hashed) names are left
out or have their content replaced by a hash, so a key in a file with another name, such
as `config.yaml`, is stored. Read the notes that `run` prints, and look at a snapshot
before you push it. This run, in a scratch repository, had an untracked `.env` and an
untracked `notes.txt`:

```text
$ proofofrun run --metrics results.json -- python3 train.py
proofofrun: warning: the code snapshot does not store files whose names look like secrets. It has only a hash of each: .env
proofofrun: note: the stored code snapshot includes 1 untracked file: notes.txt
proofofrun: receipt bc011e751689  exit 0  0.1s  tree 97e54830b7 dirty  1 result
proofofrun: cite it as [run:bc011e751689]
$ git for-each-ref --format='%(refname)' refs/proofofrun/
refs/proofofrun/trees/97e54830b78e3c0ccdadd668f91eb60b59349a99
$ git ls-tree -r --name-only refs/proofofrun/trees/97e54830b78e3c0ccdadd668f91eb60b59349a99
.gitignore
.proofofrun/hashed/.env
notes.txt
train.py
```

To take a snapshot back, delete its ref here and on the remote, then let git drop the
objects. `git gc --prune=now` drops every object that nothing in the repository refers to
any more, so also a stash that was dropped a moment ago. In the same repository, after the
refs had been pushed:

```text
$ git update-ref -d refs/proofofrun/trees/97e54830b78e3c0ccdadd668f91eb60b59349a99
$ git push origin --delete refs/proofofrun/trees/97e54830b78e3c0ccdadd668f91eb60b59349a99
$ git ls-remote origin 'refs/proofofrun/*'
$ git gc -q --prune=now
$ git cat-file -t f3d43775e65ac68c0589a8961c9e665ee8436944   # notes.txt as the snapshot stored it
fatal: git cat-file: could not get object info
$ git -C ../remote.git cat-file -t f3d43775e65ac68c0589a8961c9e665ee8436944   # the same object on the remote
blob
```

The remote here is a plain git repository on the same disk. Deleting its ref did not
remove the object, which stays until that repository is garbage-collected. A copy that
someone has already fetched cannot be taken back. After the ref is gone, a run made on
uncommitted code is treated as one whose snapshot is missing, unless the working tree
still matches it.

Receipts contain the host name, the container id, the working directory and the
interpreter's path unless you record them with `--private`. A private receipt still
contains the command line as typed, the branch name, the names of changed files in the
project, the working directory relative to the project, the file name of the interpreter
and of a container image that is a file, and the full path of any declared file that is
outside the project. The hash that replaces the host name is short and has no salt, so
someone who can guess the name can confirm it. The log is stored as the command printed
it, with `--private` as well.

## On GitHub and before each commit

### The GitHub Action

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
          reports: |
            report.md
            results/**/*.md
```

The action runs `check --strict` on the write-ups. The step fails if `check` does, and
what `check` prints is at the end of its log. It installs nothing, because it uses the
proofofrun that is in the same commit as the action.

| Input | Default | Meaning |
| --- | --- | --- |
| `reports` | none, it is required | The write-ups, one path or pattern per line. In a pattern, `*` stops at a slash and `**` does not. |
| `options` | none | More options for `check`, for example `--ignore docs`. |
| `version` | none | A version of proofofrun to install from PyPI and to use in place of that one, for example `0.1.0`. |
| `working-directory` | `.` | The folder that the paths start from, if it is not the workspace. |

It looks for write-ups among the files that git tracks. A line that matches none of them
is an error, because a misspelled name would otherwise pass as a check of nothing. Every
number that `check` reads in these files needs a tag, so do not name a README that cites
no run.

`actions/checkout` gets the newest commit alone. The action first gets from `origin` what
`check` compares it with:

- the history and the tags, if the clone is shallow;
- the snapshots of the runs that the write-ups cite. You have to push them, as [Sharing
  receipts](#sharing-receipts) shows;
- the commits of those runs that are on no branch, as after a squash merge.

If `origin` does not have the snapshot of a run on uncommitted code, or the commit of
another run, the step fails, because `check` cannot compare the code.

Here somebody changed `train.py` after the run and pushed that, and nothing else. In a
clone made with the git commands of `actions/checkout`, the action ended with:

```text
report.md:1:13  STALE  0.81  the code changed after run 280d8cc877fc: train.py
report.md:1:49  STALE  160  the code changed after run 280d8cc877fc: train.py
note: a STALE number was measured on code that has changed since. Run it again, or say which version it is about with [run:<id>@<commit>]. List a file in .proofofrun/ignore only if it cannot affect a result: a pattern there hides real code changes as well
2 numbers checked against 1 receipt: 0 traced, 2 with a problem.
FAILED
```

What to know before you use it:

- Give it a job of its own, and put it right after `actions/checkout`. A file that another
  step makes counts as a change of the code if git does not ignore it.
- For a pull request, GitHub checks out the merge with its base. If the code on the base
  has changed since the run, the number is stale there.
- It needs neither submodules nor the content of Git LFS files, so `actions/checkout` can
  leave them out, as it does by default. A submodule or an LFS file that has changed since
  the run makes the number stale all the same.
- If you give `actions/checkout` the setting `sparse-checkout`, name `.proofofrun` there.
- It does not look for snapshots in a fork. In a pull request from one, only the numbers
  of runs on committed code can pass.
- In a private repository, `actions/checkout` has to leave its credentials in place. It
  does, unless `persist-credentials` is `false`.
- It needs Python 3.10 or newer as `python3`, and in a container git 2.38 or newer. It
  stops on Windows, where proofofrun was never tried.
- `main` is the newest version of the action and of proofofrun. To stay with one version
  of both, put the hash of a commit in its place.

[What was tested](../README.md#what-was-tested-and-what-was-not) says how the action was
tried so far.

### The hook for pre-commit

```yaml
# .pre-commit-config.yaml
repos:
  - repo: https://github.com/prawalpokharel/proofofrun
    rev: main
    hooks:
      - id: proofofrun-check
```

`pre-commit autoupdate` replaces `main` with the newest tag, or with the hash of the
newest commit if there is no tag, because [pre-commit](https://pre-commit.com) does not
follow a branch. `pre-commit install` then sets the hook up. It runs
`check --strict --skip-untagged` on the Markdown files of each commit. pre-commit installs
proofofrun from this repository, at the commit that `rev` names, and not from PyPI.

- A commit that changes only the code has no write-up to check. The action finds the
  numbers that it makes stale.
- The hook finds receipts on the disk, whether or not they are in the commit. Commit
  `.proofofrun/` as well.
- pre-commit puts edits that are not part of the commit aside while a hook runs. So a
  number from code with such an edit is `STALE`. A file that git does not track yet stays
  where it is, and the hook passes a number from it although the commit does not have the
  file. The action finds that if the snapshot of the run is pushed.
