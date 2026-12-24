"""Submit SLURM jobs that run a command through proofofrun, and check what SLURM's signals did.

    python3 jobs.py [FOLDER]

Run it as an ordinary user where ``sbatch`` works and ``proofofrun`` is on the path. It makes
FOLDER, with a git repository in it, waits about four minutes for the jobs, prints a line for
each and exits with 1 if one of them went wrong. ``run.sh`` starts a cluster to run it on.

The command counts the signals it gets, saves its work for two seconds and ends. A few jobs
run it without proofofrun, to show what SLURM sends by itself.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

COUNT = '''"""Counts the signals it gets until two seconds after the first, and writes the count."""
import json, signal, sys, time

got = {"USR1": 0, "TERM": 0}

def note(signum, frame):
    got[signal.Signals(signum).name[3:]] += 1

signal.signal(signal.SIGUSR1, note)
signal.signal(signal.SIGTERM, note)
open(sys.argv[1] + ".ready", "w").close()
give_up = time.monotonic() + 600
while not any(got.values()) and time.monotonic() < give_up:
    time.sleep(0.05)
time.sleep(2)
with open(sys.argv[1], "w") as out:
    json.dump(got, out)
'''

ALONE = "python3 count.py out/{name}.json"
RUN = "proofofrun run --name {name} --metrics out/{name}.json -- " + ALONE
# Dies of the signal at once, so it can have ended before run gets its own.
DIES = "proofofrun run --name {name} -- sh -c 'touch out/{name}.json.ready; exec sleep 600'"

# Passes a signal that only the batch script gets on to what it started. The first wait ends
# when the signal comes, so the script has to wait again.
PASS_ON = """{command} &
child=$!
trap 'kill -USR1 "$child"' USR1
wait "$child"
wait "$child"
"""

# SLURM may send the signal of --signal up to a minute early. On a busy computer it can take
# more than a minute to start a job step. So the first signal comes after two minutes or more.
BEFORE_THE_LIMIT = "--time=4 --signal="
AT_THE_LIMIT = "--time=3"


@dataclass
class Job:
    name: str
    script: str
    options: str = "--time=8"
    scancel: str | None = None  # send SIGUSR1 this way as soon as the command is ready
    dies: bool = False
    judged: bool = True
    id: str = ""

    @property
    def recorded(self) -> bool:
        return "proofofrun" in self.script


JOBS = [
    # scancel signals the job steps, or with --batch only the batch script.
    Job("scancel-alone", "srun " + ALONE, scancel=""),
    Job("scancel-step", "srun " + RUN, scancel=""),
    Job("scancel-batch", PASS_ON.replace("{command}", RUN), scancel="--batch"),
    Job("scancel-full", "trap : USR1\n" + RUN + "\n", scancel="--full"),
    # SLURM sends SIGUSR1 before the time limit: to the steps, or with B: to the batch script.
    Job("signal-alone", "srun " + ALONE, BEFORE_THE_LIMIT + "USR1@60"),
    Job("signal-step", "srun " + RUN, BEFORE_THE_LIMIT + "USR1@60"),
    Job("signal-batch", PASS_ON.replace("{command}", RUN), BEFORE_THE_LIMIT + "B:USR1@60"),
    Job("signal-exec", "exec " + RUN, BEFORE_THE_LIMIT + "B:USR1@60"),
    # At the limit it sends SIGTERM, and SIGKILL 30 seconds later.
    Job("limit-alone", "srun " + ALONE, AT_THE_LIMIT),
    Job("limit-step", "srun " + RUN, AT_THE_LIMIT),
    Job("limit-exec", "exec " + RUN, AT_THE_LIMIT),
    Job("limit-step-dies", "srun " + DIES, AT_THE_LIMIT, dies=True),
    Job("limit-exec-dies", "exec " + DIES, AT_THE_LIMIT, dies=True),
    # On a plain line of the script the SIGTERM ends the shell, and then SLURM can kill the
    # rest of the job at once. These two show what is left, and are not judged.
    Job("limit-line-alone", ALONE, AT_THE_LIMIT, judged=False),
    Job("limit-line", RUN, AT_THE_LIMIT, judged=False),
]


def sh(*argv: str, check: bool = True) -> str:
    done = subprocess.run(argv, capture_output=True, text=True, check=False)
    if check and done.returncode:
        sys.exit(f"{' '.join(argv)} failed: {done.stdout}{done.stderr}")
    return done.stdout.strip()


def submit(job: Job) -> None:
    script = Path("jobs", f"{job.name}.sbatch")
    body = job.script.replace("{name}", job.name)
    script.write_text(
        f"#!/bin/bash\n#SBATCH --job-name={job.name} --output=out/{job.name}.log\n{body}\n"
    )
    job.id = sh("sbatch", "--parsable", *job.options.split(), str(script))


def has_ended(job: Job) -> bool:
    """Has it? If SLURM is too busy to answer, the caller has to ask again."""
    text = sh("scontrol", "show", "job", "-o", job.id, check=False)
    state = next((part[9:] for part in text.split() if part.startswith("JobState=")), "")
    return state not in ("", "PENDING", "RUNNING", "COMPLETING")


def follow(jobs: list[Job], seconds: float) -> None:
    """Send the signals that scancel is to send, and wait until every job has ended."""
    give_up = time.monotonic() + seconds
    to_signal = [job for job in jobs if job.scancel is not None]
    running = list(jobs)
    while running and time.monotonic() < give_up:
        for job in list(to_signal):
            if Path("out", f"{job.name}.json.ready").exists():
                to_signal.remove(job)
                assert job.scancel is not None
                sh("scancel", "--signal=USR1", *job.scancel.split(), job.id)
        running = [job for job in running if not has_ended(job)]
        time.sleep(0.5)
    if running:
        sys.exit(f"still running: {', '.join(job.name for job in running)}")


def receipts() -> dict[str, dict[str, object]]:
    paths = Path(".proofofrun", "receipts").glob("*.json")
    return {receipt["name"]: receipt for receipt in map(json.loads, map(Path.read_text, paths))}


def judge(job: Job, receipt: dict[str, object] | None) -> tuple[bool, str]:
    """Did the job go right, and what happened in it?"""
    results = Path("out", f"{job.name}.json")
    if not Path(f"{results}.ready").exists():
        return False, "the command had not started when the signal came"
    got = json.loads(results.read_text()) if results.exists() else {}
    counts = ", ".join(f"{count} SIG{name}" for name, count in got.items() if count) or "no count"
    if job.dies:
        right, wants = not got, (143, "SIGTERM")
    elif job.name.startswith("limit"):
        # SLURM 24.11 sends it twice to the processes of a step.
        right, wants = got.get("TERM", 0) in (1, 2) and not got["USR1"], (0, None)
    else:
        right, wants = got == {"USR1": 1, "TERM": 0}, (0, None)
    if not job.recorded:
        return right, f"{counts}, without proofofrun"
    if receipt is None:
        return False, f"{counts}, NO RECEIPT"
    has = (receipt["exit_code"], receipt["signal"])
    ended = f"exit {has[0]}" + (f" by {has[1]}" if has[1] else "")
    return right and has == wants, f"{counts}, receipt says {ended}"


def main() -> int:
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "slurm-jobs").resolve()
    folder.mkdir()
    sys.stdout.reconfigure(line_buffering=True)  # type: ignore[union-attr]
    os.chdir(folder)
    Path("out").mkdir()
    Path("jobs").mkdir()
    Path("count.py").write_text(COUNT)
    Path(".gitignore").write_text("out/\njobs/\n")
    sh("git", "init", "-q")
    sh("git", "add", "-A")
    who = ["-c", "user.name=tester", "-c", "user.email=tester@example.invalid"]
    sh("git", *who, "commit", "-q", "-m", "Start")
    for job in JOBS:
        submit(job)
    follow(JOBS, 600)
    time.sleep(1)
    kept = receipts()
    wrong = 0
    for job in JOBS:
        right, what = judge(job, kept.get(job.name))
        if not job.judged:
            print(f"      {job.name:16} {what}")
            continue
        wrong += not right
        print(f"{'ok   ' if right else 'WRONG'} {job.name:16} {what}")
        if not right:
            print(Path("out", f"{job.name}.log").read_text())
    verified = subprocess.run(["proofofrun", "verify"], check=False).returncode == 0
    return 0 if verified and not wrong else 1


if __name__ == "__main__":
    sys.exit(main())
