# How well the rules work

`check` picks the numbers to check with fixed rules, listed under [Which numbers are
checked](reference.md#which-numbers-are-checked). This page reports how five versions of
those rules did on 35 public Markdown documents, and how to rerun the measurement.
[Invented claims](#invented-claims) reports how many made-up numbers pass.

## Method

The documents are of four kinds: experiment logs and reports from four agent research
projects, benchmark posts and SWE-bench submission READMEs, READMEs of training and
evaluation code, and model cards. [eval/corpus.tsv](../eval/corpus.tsv) lists each one
with a URL that names a commit and the SHA-256 it was labelled at. The documents
themselves are not included.

Each number that some version of the rules checks was labelled a result, a setting (such
as a benchmark size or a context length), or not a quantity (a name, an id, a version, a
date or code). The numbers that no version checks were labelled as results or not.
[eval/labels.tsv](../eval/labels.tsv) has the 2,788 labels. No second labeller checked
them.

The work went in this order:

1. The documents were split in two before any were labelled.
2. The rules were tuned on the first 13 documents and frozen (version 2).
3. Only then were the second 12 labelled and scored.
4. Five more rules came from what the second 12 showed (version 3): row numbers, paths
   such as `django/37057`, arXiv ids and DOIs, ranges such as `2x-3x`, and a time at the
   start of a heading, which a tuned rule had broken.
5. Version 3 was scored on 10 more documents, chosen by a rule written before they were
   listed and fetched after the last change.
6. A code review then asked for more changes (version 4). They came from the review, not
   from these documents: a model's version followed by no more of its name is checked
   (`Llama 7.2 beat Qwen 6.9`), a column headed `No` has row numbers only while it counts
   1, 2, 3, a label word that counts whole things takes only a whole number
   (`class 0.93`), a year followed by a count is checked (`2000 examples`), and long lines
   are read in linear time. One more fix did come from the first 13 documents: version 4
   at first checked `3.1` in `Llama 3.1 (8B)`, so a size in brackets now continues a
   model's name.
7. A second review, and two more reads of the code after it, changed which recorded values
   back a number and how tags are read, and not which numbers are checked. Version 4 was
   scored again after the last of these changes and gave the same rows.
8. Two reviews of a release candidate found more that version 4 misread (version 5). It
   took three results with slashes for a date (`81/85/83`), the `130.` that a wrapped line
   starts with for a list marker, text between two rules for front matter, `x3.5` for a
   name, and a value after a label word for a label (`QA task 0.81`, `JAX 31.7 s`). It did
   not see the percent sign in `92.3\%` and `**92.3**%`, or the word in `7.3 million`. It
   checked the level of an interval, as in `95% CI`, and the numbers in a code block that
   is in a list or a quote. A label is now checked too if its tag names a value, as in
   `epoch 10 [run:<id>#best_epoch]`. A comparison with a Markdown parser on made-up
   documents then showed text that was skipped as code, a comment, a link or a tag and is
   none, as in `[ours](accuracy 0.99)`. None of that came from these documents. But a
   first draft of version 5 read a timestamp in one of the fresh 10, and small numbers
   such as `4 trillion` in others, in another way than version 4. Both were put back. So
   the rows of version 5 show that the changes do no harm here, and they are not an
   independent test of it.
9. Two reviews of the next candidate found made-up examples that version 5 still misread,
   and it was changed again. It took the line above a row of dashes for the header of a
   table when it was none, a number after the name of a month for a day (`In March 0.93`),
   and a result next to a TeX command, a Greek letter or a bracket for a part of a name.
   It passed over numbers right after a Chinese or Japanese letter, and it checked the
   `10` in `recall@10`. A URL or a DOI ran on into the next cell of a table without
   spaces. The rows of version 5 stayed as they were. A first draft of these changes
   checked the size in `embeddinggemma (300M)` in one of these documents, and that was put
   back.
10. A review of the third candidate found more made-up examples, such as
    `a 12-point accuracy gain`, a bold count in a table, `2000 QPS` and the `92.3` in
    `92.3 ± 0.3%`. This time four numbers in these documents changed. Version 5 now checks
    the `1` in `1-2%` and a `$2000` in a prompt, and leaves out the `8x` in
    `8x NVIDIA H100s` and in `8X A100`. A first draft checked the memory size in
    `8XA100 40GB`, and that was put back.
11. A review of the fourth candidate found made-up results that version 5 passed over,
    such as the `0.62` in `Recall@K=0.62` and the `88` in `12ms/88ms`. Now all numbers in
    a list with slashes are read like the first one. So version 5 also checks three sizes
    of models in the second 12 documents, in `0.5B/7B vs 1B/13B vs 7B/70B`, which are no
    results.
12. A review of the fifth candidate wrote 956 sentences and tables and marked the numbers
    that `check` should read. Version 5 passed over the second result in `92.1 EM/93.4 F1`
    and the `2` in `2-26x`, and it checked the seeds below a header `Seed` and the `8x` in
    `trained on 8x A100 (80GB)`. After the changes two more results in these documents are
    checked, the lower ends of `3-5x` and `2-3X`.

13. A review of the sixth candidate found that two of these changes went too far. Results
    in a column headed `ID`, `Step` or `Task` were passed over, and so was the `0.62` in
    `MAP@R=0.62`. It also found results after a slash that were still left out, such as
    the `69` in `71 train acc/69 val acc`. The changes made for it change nothing in these
    documents. Neither do those that followed a second look at them: they check more of
    what stands below `Section`, or after a slash and a single letter, as in
    `91 P/87 R/89 F1`.

The times of these steps are in notes kept during the work. The repository has no commit
history that would show them.

None of these documents had receipts, so every checked number would be flagged. "Not a
quantity" is the share of those flags that no receipt could ever clear.

## Results

| Documents | Rules | Checked | Not a quantity | Results not checked |
| --- | --- | --- | --- | --- |
| First 13 | 1, before any labels | 634 | 64 (10.1%) | 35 of 513 |
| First 13 | 2, tuned on these | 603 | 2 (0.3%) | 10 of 513 |
| First 13 | 3 | 603 | 2 (0.3%) | 10 of 513 |
| First 13 | 4 | 604 | 3 (0.5%) | 10 of 513 |
| First 13 | 5, current | 607 | 4 (0.7%) | 8 of 513 |
| Second 12 | 1 | 827 | 233 (28.2%) | 43 of 539 |
| Second 12 | 2, frozen before labelling | 809 | 202 (25.0%) | 32 of 539 |
| Second 12 | 3, five rules from these | 673 | 63 (9.4%) | 29 of 539 |
| Second 12 | 4 | 673 | 63 (9.4%) | 29 of 539 |
| Second 12 | 5, current | 675 | 66 (9.8%) | 28 of 539 |
| 10 fresh | 1 | 323 | 88 (27.2%) | 0 of 174 |
| 10 fresh | 2 | 276 | 41 (14.9%) | 0 of 174 |
| 10 fresh | 3 | 276 | 41 (14.9%) | 0 of 174 |
| 10 fresh | 4 | 276 | 41 (14.9%) | 0 of 174 |
| 10 fresh | 5, current | 276 | 41 (14.9%) | 0 of 174 |

The fair figures come from documents a version was not tuned on: 25.0% for version 2 on
the second 12, and 14.9% for versions 2, 3 and 4 on the 10 fresh documents. Version 4
checks the same numbers as version 3 on the second 12 and the fresh 10. On the first 13 it
also checks the `3.2` in the notebook name `Llama 3.2 Conversational`. Version 5 checks
the same numbers as version 4 in all 35 documents, but for the four in step 10, the three
in step 11 and the two in step 12.

On the fresh documents the other checked numbers were results (63%) and settings (22%). A
receipt clears a setting only when the run recorded it. Of the 41 flags there that no
receipt could clear, 14 came from time zone offsets, a timestamp and a commit id in a
dated list of events, 9 from progress and likelihood percentages in a status report, 7
from template tags in a blog post, 5 from model versions and sizes used as names, and 6
from rough or hypothetical numbers, a port number and a GPU model. Of the 36 results that
version 5 leaves unchecked in the first 25 documents, 34 are whole numbers below 10, such
as "4 of the tasks", which the rules skip on purpose, and 2 are joined to a word, as in
`41-LOC`.

35 documents are a small sample, and the documents were not written with this tool in
mind.

## Where each version is

| Version | File | SHA-256 starts with |
| --- | --- | --- |
| 1 | [eval/rules/v1-first.py](../eval/rules/v1-first.py) | d72ecf89 |
| 2 | [eval/rules/v2-frozen.py](../eval/rules/v2-frozen.py) | 849244d9 |
| 3 | [eval/rules/v3-post-hoc.py](../eval/rules/v3-post-hoc.py) | 5c4572a5 |
| 4 | [eval/rules/v4-reviewed.py](../eval/rules/v4-reviewed.py) | cc76f1fd |
| 5 | [src/proofofrun/numbers.py](../src/proofofrun/numbers.py) | this release |

The four earlier files are copies of `numbers.py` as it was at each step, kept byte for
byte. They need only the standard library.

## Rerunning it

```bash
python eval/evaluate.py DOCS_DIR
python eval/evaluate.py DOCS_DIR eval/rules/v2-frozen.py
```

The first command downloads the 35 documents into `DOCS_DIR`, once, and scores the rules
of the installed proofofrun. The second scores an earlier version instead. A document that
no longer has the SHA-256 it was labelled at is left out, and the script says so. "missed"
counts the results that are not checked. This was the output for version 5 on 2026-12-23:

```text
set      docs checked     R     S     N N share  missed
tune       13     607   505    98     4    0.7%  8 of 513
heldout    12     675   511    98    66    9.8%  28 of 539
fresh      10     276   174    61    41   14.9%  0 of 174
```

On the same day the four files under `eval/rules/` gave the rows for versions 1 to 4 in
the table above.

## Invented claims

[eval/invented_claims.py](../eval/invented_claims.py) measures the opposite error, an
invented number that passes. It records a run for each of four made-up results files. One
has 6 metrics. One looks like the `all_results.json` of a training library and has 13
numbers. Two have 5 metrics and the 9 settings of the run, nested in one file and flat in
the other. Then it fills 24 sentence templates with random numbers, as in "F1 was 0.62 on
the held-out split.", puts the run's tag after each sentence and runs `check --strict`.

These are the counts for seeds 1 to 20, which give 960 claims per results file:

```text
$ python eval/invented_claims.py WORK_DIR $(seq 20)
results file               claims      matched  not checked      flagged
metrics only                  960           25          200          735
trainer all_results           960           13          200          747
config nested                 960           20          200          740
config flat                   960           20          200          740
all                          3840           78          800         2962
```

- **Matched** means that a recorded value backs the number by chance. That happened to 78
  of 3,840 claims (2.0%). In 70 of them the number had two digits, such as an invented AUC
  of 0.79 in a run that recorded an F1 of 0.7931.
- **Not checked** means that `check` passes over every number in the claim. It did that
  for 5 of the 24 templates, which have only whole numbers below 10, a bare year or a
  version number. All 800 of those claims passed.
- With `--named`, a claim about a metric that the results file has names that metric in
  its tag. Then 83 claims matched. In 69 of them the invented number was right by luck,
  such as a batch size of 32 for a run that used 32. The other 14 were about something the
  file does not have, so their tags had no name.

The rules for changes, percentages and settings were added after a look at the claims of
another seed, the script's default. Seeds 1 to 20 were first used after that. The rule for
changes was corrected twice more later, because it misread some sentences and names. Those
corrections did not come from these claims, and the counts stayed the same. The templates
and the results files were made up for this test, so the shares say how the rules behave
and not how often a real report is wrong.
