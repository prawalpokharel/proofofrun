#!/bin/sh
# A small project with a remote, and the clone that actions/checkout would make of it.
#
#   sh tests/action/example.sh DIR    # DIR must not exist yet
#
# DIR/clone has the newest commit alone. In it, report.md is right. The number in dropped.md
# is from code that was never committed, and only the snapshot of that run shows it.
#
# Needs git, python3 and proofofrun on PATH.
set -eu

mkdir "$1"
cd "$1"
dir=$PWD
export GIT_AUTHOR_NAME=example GIT_AUTHOR_EMAIL=example@example.invalid
export GIT_COMMITTER_NAME=example GIT_COMMITTER_EMAIL=example@example.invalid

# Record a run, and write its accuracy into a write-up.
measure() {
    proofofrun run --metrics results.json -- python3 train.py
    run=$(proofofrun list | tail -1 | cut -c1-12)
    echo "Accuracy is $1 [run:$run#accuracy]." > "$2"
}

git init -q --bare -b main remote.git
git init -q -b main project
cd project
git remote add origin "file://$dir/remote.git"
cat > train.py <<'PY'
import json

hits = sum(1 for i in range(160) if (i * 7 + 3) % 16 < 12)
with open("results.json", "w") as handle:
    json.dump({"accuracy": hits / 160, "n_test": 160}, handle)
PY
mkdir .proofofrun
echo '*.md' > .proofofrun/ignore
git add -A
git commit -q -m "experiment"
git push -q origin main

# A pull request with a run, which is then merged as one new commit.
git switch -q -c better
sed 's/< 12/< 13/' train.py > new.py
mv new.py train.py
git commit -q -a -m "better"
measure 0.81 report.md
sed 's/< 13/< 14/' train.py > new.py
mv new.py train.py
measure 0.875 dropped.md
git checkout -q -- train.py
git add -A
git commit -q -m "reports"
git push -q origin better:refs/pull/1/head 'refs/proofofrun/*:refs/proofofrun/*'
git switch -q main
git merge -q --squash better
git commit -q -m "better (#1)"
git push -q origin main

git clone -q --depth 1 "file://$dir/remote.git" "$dir/clone"
echo "example: $dir/clone"
