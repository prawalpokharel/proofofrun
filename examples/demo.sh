#!/bin/sh
# A toy experiment, a write-up with an invented number, and proofofrun catching it.
#
#   sh examples/demo.sh            # works in a new temporary directory
#   sh examples/demo.sh some/dir   # or in a directory you name (it must be empty)
#
# Needs git, python3 and proofofrun on PATH.
set -eu

dir="${1:-$(mktemp -d)}"
mkdir -p "$dir"
cd "$dir"
if [ -n "$(ls -A)" ]; then
    echo "demo: $dir is not empty" >&2
    exit 2
fi

step() { printf '\n== %s\n' "$*"; }
show() { printf '$ %s\n' "$*"; }
# Run a command that is expected to fail, and show its exit status.
failing() {
    show "$*"
    status=0
    "$@" || status=$?
    echo "(exit status $status)"
}

step "1. An experiment in a git repository"
git init -q -b main
cat > train.py <<'EOF'
import json

# A stand-in for a real evaluation: 130 of 160 test items come out right.
hits = sum(1 for i in range(160) if (i * 7 + 3) % 16 < 13)
with open("results.json", "w") as handle:
    json.dump({"accuracy": hits / 160, "n_test": 160}, handle)
print("accuracy", hits / 160)
EOF
git add train.py
git -c user.name=demo -c user.email=demo@example.invalid commit -q -m "experiment"
commit=$(git rev-parse --short HEAD)
show "cat train.py"
cat train.py
# Any file that changes after a run makes its receipt stale. Write-ups are not
# experiment code in this project, so say so once.
show "mkdir .proofofrun && echo '*.md' > .proofofrun/ignore"
mkdir .proofofrun && echo '*.md' > .proofofrun/ignore

step "2. Run it through proofofrun"
show "proofofrun run --metrics results.json -- python3 train.py"
proofofrun run --metrics results.json -- python3 train.py
run="$(proofofrun list | tail -1 | cut -c1-12)"

step "3. A write-up with one real result and two numbers that nothing produced"
cat > report.md <<EOF
# Results

Baseline accuracy is 0.81 [run:$run#accuracy] on 160 test items [run:$run#n_test].
With the new sampler accuracy rises to 0.93, a +12% improvement.
EOF
show "cat report.md"
cat report.md
failing proofofrun check report.md

step "4. Take the invented sentence out and the write-up passes"
cat > report.md <<EOF
# Results

Baseline accuracy is 0.81 [run:$run#accuracy] on 160 test items [run:$run#n_test].
EOF
show "proofofrun check report.md"
proofofrun check report.md

step "5. Change the code after the run and the receipt is stale"
show "echo '# tweak' >> train.py"
echo '# tweak' >> train.py
failing proofofrun check report.md
git checkout -q -- train.py

step "6. A 'baseline' measured with a patch still applied"
show "sed -i.bak 's/< 13/< 14/' train.py   # the patch from the last experiment, never reverted"
sed -i.bak 's/< 13/< 14/' train.py
rm -f train.py.bak
show "proofofrun run --metrics results.json -- python3 train.py"
proofofrun run --metrics results.json -- python3 train.py
patched="$(proofofrun list | tail -1 | cut -c1-12)"
cat > baseline.md <<EOF
Baseline at commit \`$commit\`: accuracy 0.875 [run:$patched#accuracy@$commit].
EOF
show "cat baseline.md"
cat baseline.md
failing proofofrun check baseline.md
show "proofofrun list"
proofofrun list
git checkout -q -- train.py

step "7. Edit the results file by hand and the receipts no longer verify"
show "sed -i.bak 's/0.875/0.975/' results.json"
sed -i.bak 's/0.875/0.975/' results.json
rm -f results.json.bak
failing proofofrun verify

printf '\nThe demo project is in %s\n' "$dir"
