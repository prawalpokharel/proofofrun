"""Instructions to paste into AGENTS.md, CLAUDE.md or a system prompt."""

AGENT_SNIPPET = """\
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
"""
