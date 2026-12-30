# The Query Ran. Is the Answer True?

A small empirical study of **silent errors in text-to-SQL**. A language model turns a question into SQL, the query runs, and the answer is wrong. Can plain database checks catch this, and do they beat asking the model how sure it is?

## Main result

![Error rate among the answers given, against the share answered](figures/error_curves.png)

Qwen2.5-Coder 3B on 500 questions: 37.8% correct, 35.0% crashed, **27.2% silently wrong** (95% interval 23.2% to 31.0%). Of the queries that ran, 41.8% were wrong.

How well does each method put the wrong answers last? Five databases that were not used to design anything, 114 queries that ran:

| Method | AUROC (95% interval) | Wrong if the most trusted half is answered |
|---|---|---|
| Model confidence | 0.75 (0.66 to 0.85) | 21% |
| Agreement of 5 more samples | 0.71 (0.60 to 0.81) | 27% |
| Eight database checks | 0.66 (0.58 to 0.74) | 30% |
| **All three combined** | **0.80 (0.71 to 0.88)** | **18%** |
| Answer everything | 0.50 | 41% |

- **The database checks did not beat model confidence.** They scored lower, and the gap is within chance (p = 0.15).
- **Combining came first, with a caveat.** It beats agreement (p = 0.015) and the checks (p = 0.006). Its lead over confidence is within chance (p = 0.29).
- **Two checks did most of the useful work.** "Filter value does not exist" and "empty result" caught 8 and 7 of the 47 wrong answers and never fired on the 67 correct ones.
- **False alarms rose on new databases.** At least one check fired on 7% of correct queries where the checks were designed, and on 18% elsewhere.
- **Wrong numbers are often very wrong.** Of 41 wrong numeric answers, 22 were more than 10 times off, or were zero or had the wrong sign.
- **A smaller model gives the same order.** With the 1.5B model, combining also beats confidence alone (0.89 against 0.80, p = 0.008).

![How far off the wrong numbers are](figures/error_sizes.png)

30 "wrong" answers were read one by one. 18 were clear model errors. In 8 the model's answer was acceptable, and in 4 both the reference and the answer were wrong. The error rates above are therefore somewhat too high.

The full write-up is in [REPORT.md](REPORT.md).

## What was already known

Confidence for text-to-SQL is an active topic, and [SQLens](https://arxiv.org/abs/2506.04494) already combines signals from the database and the model on this benchmark family. This project does not claim a new method. It adds false-alarm rates for eight simple checks, a test on databases kept out of the design, the size of the numeric errors, and a reading of 30 cases one by one.

## Design

| Part | Content |
|---|---|
| Data | BIRD Mini-Dev, SQLite, 500 questions over 11 databases, version of July 2025 |
| Models | Qwen2.5-Coder 3B, and 1.5B as a second model, run locally |
| Judge | Same set of rows as the reference: correct, crashed or silently wrong |
| A: confidence | Log-probability of the whole query |
| B: agreement | How many of 5 sampled queries return the same result |
| C: checks | How many of 8 database checks fire |
| D: combined | Logistic regression over A, B and C |
| Split | 6 databases to design and fit, 5 to test, fixed before any output existed |

The checks: a join that repeats rows, a join without a condition, a filter value that does not exist, a number or name from the question that is missing in the query, a sum over text, missing values, an empty result, and a ranking without order or with a cut tie. They never see the reference.

**A newer question set exists.** In October 2026 the authors replaced the questions with much harder ones. The rule, set before any output: use them as the main set only if the 3B model gets at least 20% right on the design databases. It got 5.8%, so the 2025 version stayed. The 2026 results are in the report.

## Structure

```
src/sql_truth/
  cli.py                  commands
  core/                   settings, environment record
  modules/
    dataset/              download, loader, split by database
    generation/           prompts, writes the queries
    llm/                  Hugging Face model, fixed-size cache
    execution/            read-only runner with timeout, judge
    checks/               the eight database checks
    methods/              one trust score per method
    evaluation/           AUROC, error curves, bootstrap, paired test
    reporting/            tables and charts
data/split.json           the fixed split
results/                  all tables, inspection.csv, env.txt
figures/
tests/
```

## Run it

Python 3.12, about 15 GB of disk and an Apple Silicon Mac or a GPU with 9 GB of free memory.

```bash
pip install -r requirements.txt
./run_all.sh        # download, split, both models, judging, report (4 to 5 hours on an Apple M2 Pro)
```

An interrupted run continues where it stopped. Single steps: `PYTHONPATH=src python -m sql_truth --help`. Tests: `pip install pytest && pytest`

Exact versions are in [results/env.txt](results/env.txt).

## Limits

- Two small models from one family, one benchmark and 5 test databases. Larger models make fewer errors, and possibly different ones.
- 114 test queries, so differences of a few points mean little.
- Some references are wrong, see above.
- The 30 cases were read by an AI assistant (Claude), which ran extra SQL on the doubtful ones. No independent database expert checked them. All verdicts are in `results/inspection.csv`.

## Data and licence

[BIRD Mini-Dev](https://github.com/bird-bench/mini_dev) by the BIRD team (Li et al., [arXiv:2305.03111](https://arxiv.org/abs/2305.03111)), CC BY-SA 4.0. The questions and databases are not included here; the download command fetches them from the authors.
