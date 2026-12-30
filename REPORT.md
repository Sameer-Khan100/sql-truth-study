# The Query Ran. Is the Answer True?

Sameer Khan

## 1. Question

A model turns a question into SQL. If the query crashes, everybody sees it. If it runs and returns a wrong number, that number ends up in a report. I ask:

- **RQ1:** What share of the generated queries is silently wrong, and how far off are the numbers?
- **RQ2:** Do database checks catch silent errors better than model confidence or agreement?
- **RQ3:** Does combining them help on databases that were not used for design?
- **RQ4:** Do the answers hold for a second model?

This is an empirical study and not a new method.

## 2. Setup

**Data.** BIRD Mini-Dev, SQLite version: 500 questions over 11 databases, each with a reference query. The hint that BIRD gives with a question is part of the prompt.

**Which version.** In October 2026 the authors replaced the questions: 460 of the 500 are now rated challenging, against 102 before. I set a rule before any model output existed: the new set is the main set only if the 3B model gets at least 20% right on the design databases. It got 5.8%, so the July 2025 version is the main set and the 2026 version is reported separately.

**Models.** Qwen2.5-Coder-3B-Instruct, and the 1.5B version for RQ4. One greedy query per question, plus 5 samples at temperature 0.7.

**Judge.** Queries run read-only with a 30-second limit. As in BIRD, an answer is correct if it has the same set of rows as the reference. Numbers are compared to 10 significant digits. The strict BIRD comparison gives the same verdict in all 2,000 cases.

**Split.** By database, fixed before any output existed. The checks were designed and everything was fitted on 6 databases (288 questions). The methods are compared on the other 5 (212 questions).

**Methods.** Each gives a trust score to a query that ran.

- *A, confidence:* log-probability of the whole query. Three forms were compared on the design databases, and this one was best (AUROC 0.76, against 0.68 and 0.67).
- *B, agreement:* how many of the 5 samples return the same result.
- *C, checks:* how many of the eight checks fire. They see the question, the query, its result and the database, never the reference.
- *D, combined:* logistic regression over A, B and the eight checks, fitted on the design databases.

**Measures.** AUROC is the chance that a random correct answer is trusted more than a random wrong one (0.5 is guessing). The error curve shows how many answers are wrong if only the most trusted share is given. Intervals are 95% bootstrap intervals over questions. Methods are compared on the same questions with a paired permutation test. P-values are not corrected for the seven comparisons per model.

## 3. Results

### RQ1: How many are silently wrong, and by how much?

3B model, all 500 questions:

| Outcome | Questions | Share (95% interval) |
|---|---|---|
| Correct | 189 | 37.8% (33.6 to 42.0) |
| Crashed | 175 | 35.0% (31.0 to 39.2) |
| **Silently wrong** | **136** | **27.2% (23.2 to 31.0)** |

Of the 325 queries that ran, 41.8% were wrong. The main reason for a crash is a column that does not exist in the table (139 of 175).

The 136 silent errors are 23 empty answers, 41 single numbers that differ from the right number, and 72 other wrong texts, rows or lists. The 41 numbers:

| Within 10% | Up to 2 times | Up to 10 times | More than 10 times | Zero or other sign |
|---|---|---|---|---|
| 8 | 6 | 5 | 10 | 12 |

So 22 of 41 are far off, and a person who knows the business might notice. The 8 within 10% look plausible and are the hardest to notice.

![Size of the errors](figures/error_sizes.png)

### RQ2: Do the checks beat confidence or agreement?

**No.** Test databases, 3B model, 114 queries that ran, 47 of them wrong:

| Method | AUROC (95% interval) | Wrong at 25% answered | at 50% | at 75% |
|---|---|---|---|---|
| Confidence | 0.75 (0.66 to 0.85) | 18% | 21% | 31% |
| Agreement | 0.71 (0.60 to 0.81) | 25% | 27% | 31% |
| Checks | 0.66 (0.58 to 0.74) | 30% | 30% | 33% |
| **Combined** | **0.80 (0.71 to 0.88)** | **14%** | **18%** | **29%** |

The checks are below confidence by 0.09 (interval -0.21 to 0.03, p = 0.15) and below agreement by 0.04 (p = 0.55). Both differences are within chance.

The curve shows why. On about 70% of the answers no check fires, so the checks cannot rank them, and 30% of those answers are wrong. The checks are a filter for some errors and not a measure of trust.

![Error curves](figures/error_curves.png)

How often each check fires on the test databases:

| Check | On 47 wrong | On 67 correct |
|---|---|---|
| Filter value does not exist | 8 | 0 |
| Empty result | 7 | 0 |
| Number or name missing in the query | 6 | 7 |
| Ranking without order, or cut tie | 5 | 2 |
| Join repeats rows | 2 | 3 |
| Missing values | 1 | 1 |
| Join without condition | 0 | 0 |
| Sum over text | 0 | 0 |
| **Any check** | **23 (49%)** | **12 (18%)** |

"Filter value does not exist" and "empty result" helped most. "Number or name missing" gave the most false alarms.

### RQ3: Does combining help on new databases?

**Probably, but the proof is incomplete.** For the 3B model, the combination beats agreement (+0.10, p = 0.015) and the checks (+0.14, p = 0.006). Its lead over confidence is within chance (+0.05, interval -0.04 to 0.13, p = 0.29).

Do the checks add anything to confidence and agreement? The combination with checks scores 0.80 and the one without them 0.74. The difference is not significant (+0.06, p = 0.10).

AUROC per test database, 3B model:

| Database | Ran | Wrong | Confidence | Agreement | Checks | Combined |
|---|---|---|---|---|---|---|
| california_schools | 11 | 7 | 0.57 | 0.57 | 0.57 | 0.57 |
| codebase_community | 34 | 14 | 0.70 | 0.69 | 0.66 | 0.80 |
| european_football_2 | 32 | 9 | 0.89 | 0.68 | 0.76 | 0.99 |
| financial | 15 | 7 | 0.54 | 0.59 | 0.69 | 0.63 |
| thrombosis_prediction | 22 | 10 | 0.77 | 0.75 | 0.48 | 0.73 |

The combination beats confidence on 3 of 5, ties on one and loses on one. These groups are small, so single values are rough.

### RQ4: Does it hold for a second model?

The checks were not changed. The combination was fitted again on the same 6 databases. The 1.5B model gets 22.0% right, crashes on 55.0% and is silently wrong on 23.0%.

| AUROC on the test databases | 3B (114 ran) | 1.5B (89 ran) |
|---|---|---|
| Confidence | 0.75 | 0.80 (0.70 to 0.89) |
| Agreement | 0.71 | 0.77 (0.67 to 0.86) |
| Checks | 0.66 | 0.72 (0.63 to 0.81) |
| **Combined** | **0.80** | **0.89 (0.82 to 0.96)** |

- **The order is the same:** combined, confidence, agreement, checks.
- **Combining is clearer here.** It beats confidence (+0.09, p = 0.008) and scores higher on all 5 test databases. Half answered means 20% wrong, against 30% for confidence.
- **The checks alone are again not better than confidence** (-0.08, p = 0.24), and what they add to confidence and agreement is again not significant (+0.05, p = 0.08).
- **Three checks fire clearly more on the smaller model's wrong answers** (all databases): filter value does not exist (25% against 15%), empty result (24% against 17%) and number or name missing (17% against 10%).

![Error curves of the 1.5B model](figures/error_curves_other_runs.png)

Two models from one family that answer the same questions are a hint and not proof.

### The harder 2026 questions

| Model | Correct | Crashed | Silently wrong | Wrong among those that ran |
|---|---|---|---|---|
| 3B | 4.4% | 44.4% | 51.2% | 92% |
| 1.5B | 1.8% | 57.2% | 41.0% | 96% |

On the test databases only 7 and 2 answers are correct. That is too few to compare methods, so I draw no conclusion about them. The numbers are in `results/`. What the set does show: on hard questions these small models are not usable, and no trust score can repair that, because almost nothing is left to trust.

## 4. What I learned

**A check that looks clean at home gets noisier elsewhere.** On the design databases, at least one check fired on 7% of the correct queries (8 of 122). On the test databases it was 18% (12 of 67). Part of the reason is that the false alarms seen on the design databases had been fixed there. Without the split I would have reported 7%.

**Reading the output changed the checks.** The first version raised many false alarms on the design databases. It treated the name of the database as a missing name, did not find the year in `201301`, and called a column summed when it was only compared inside `SUM(CASE ...)`. I fixed these on the design databases, froze the checks, and only then looked at the test databases.

**"Wrong" is not always wrong.** 30 random silent errors of the 3B model were read one by one (`results/inspection.csv`):

| Verdict | Cases |
|---|---|
| Real model error | 18 |
| Harmless difference, such as one extra column | 5 |
| Reference and answer both wrong | 4 |
| Reference wrong, answer right | 3 |

In 8 of 30 the model's answer was acceptable. Jin et al. (2026) report annotation errors in 52.8% of an earlier Mini-Dev version, so this is a known problem. It also limits this study: a method that trusts a right answer is punished when the reference is wrong.

**The hint can cause the error.** Two of the 30 wrong queries copied text from the hint as if it were stored in the database, for example a time pattern `M:SS%`. In one 1.5B case the hint itself lists codes that the column does not hold. The "filter value does not exist" check catches this type of error.

**Joins that double a total were rarely caught here.** This is the classic textbook error and the first check on the list. It fired on 2 of 47 wrong answers and on 3 of 67 correct ones. On the 2026 questions, which ask for more complex sums, it fired on 12% of the 3B model's wrong answers.

## 5. Limitations

- Two small models from one family. Larger models make fewer errors, and possibly different ones.
- One benchmark and 5 test databases, with 11 to 34 queries each. The intervals treat questions as independent, although questions about one database are related. The true uncertainty is larger.
- The methods are compared only on queries that ran. Crashes are visible to the user and are counted separately.
- Wrong references blur every score. Only 30 cases were read, all from the 3B model. An AI assistant (Claude) read them and ran extra SQL on the doubtful ones. No independent database expert checked the verdicts.
- Confidence comes from the model's own token probabilities. A second model as a judge was not tried, although Richardson (2026) found that to work best.
- The checks run extra queries on the database. On very large tables they would need limits.

## 6. Next questions

- Do the checks add more for a larger model, whose errors may be subtler than a value that does not exist?
- Can the two clean checks be used to repair the query, by telling the model that a value does not exist?
- How do the methods rank once all references of the test databases are corrected by hand?

## References

- Li et al. (2023). *Can LLM Already Serve as A Database Interface? A BIg Bench for Large-Scale Database Grounded Text-to-SQLs.* arXiv:2305.03111. The benchmark.
- Somov and Tutubalina (2025). *Confidence Estimation for Error Detection in Text-to-SQL Systems.* arXiv:2501.09527.
- Gong et al. (2025). *SQLens: An End-to-End Framework for Error Detection and Correction in Text-to-SQL.* arXiv:2506.04494. Combines database and model signals. This study adds false-alarm rates for simple checks on databases kept out of the design.
- Richardson (2026). *What Predicts Correctness in Text-to-SQL? A Selective-Prediction Study.* arXiv:2607.06799. Reports AUROC of about 0.61 to 0.68 for self-consistency and log-probability, and 0.72 to 0.82 for LLM judges. Models and questions differ, so the scores here are not directly comparable.
- Jin et al. (2026). *Pervasive Annotation Errors Break Text-to-SQL Benchmarks and Leaderboards.* arXiv:2601.08778.

Every result comes from the files in `results/`, mainly `outcomes.csv`, `methods.csv`, `comparisons.csv`, `checks.csv`, `methods_by_database.csv`, `error_sizes.csv` and `inspection.csv`.
