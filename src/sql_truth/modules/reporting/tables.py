"""Every table in results/. Each function takes the scored answers of one run."""

import numpy as np
import pandas as pd

from sql_truth.modules.evaluation.metrics import auroc, error_at, error_curve
from sql_truth.modules.evaluation.uncertainty import (
    compare,
    share_interval,
    statistic_interval,
)
from sql_truth.modules.execution.judge import CORRECT, CRASHED, SILENT
from sql_truth.modules.methods.service import (
    AGREEMENT,
    CHECK_NAMES,
    CHECKLIST,
    COMBINED,
    CONFIDENCE,
    CONFIDENCE_FORMS,
    MAIN_METHODS,
)

EXTRA_METHODS = ("Checks, weighted", "Confidence + agreement")
COMPARISONS = (
    (CHECKLIST, CONFIDENCE),
    (CHECKLIST, AGREEMENT),
    (AGREEMENT, CONFIDENCE),
    (COMBINED, CONFIDENCE),
    (COMBINED, AGREEMENT),
    (COMBINED, CHECKLIST),
    (COMBINED, "Confidence + agreement"),
)
BINS = ("within 10%", "up to 2 times", "up to 10 times", "more than 10 times", "zero or other sign")


def _sides(table: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {"design": table[~table["is_test"]], "test": table[table["is_test"]], "all": table}


def outcome_table(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for side, part in _sides(table).items():
        for outcome in (CORRECT, CRASHED, SILENT):
            hits = (part["outcome"] == outcome).to_numpy()
            low, high = share_interval(hits)
            rows.append((side, outcome, hits.sum(), len(part), hits.mean(), low, high))
        ran = part[part["ran"]]
        low, high = share_interval(ran["wrong"].to_numpy())
        share = ran["wrong"].mean()
        rows.append((side, "wrong if it ran", ran["wrong"].sum(), len(ran), share, low, high))
    columns = ["databases", "outcome", "count", "questions", "share", "low", "high"]
    return pd.DataFrame(rows, columns=columns)


def outcomes_by(table: pd.DataFrame, column: str) -> pd.DataFrame:
    counts = pd.crosstab(table[column], table["outcome"])
    counts = counts.reindex(columns=[CORRECT, CRASHED, SILENT], fill_value=0)
    counts.insert(0, "questions", counts.sum(axis=1))
    return counts.reset_index()


def crash_reasons(table: pd.DataFrame) -> pd.DataFrame:
    """The database's own error message, without the names in it."""
    reasons = table.loc[~table["ran"], "error"].str.replace("OperationalError: ", "")
    reasons = reasons.str.split(":").str[0].str.replace(r"^near .*", "syntax error", regex=True)
    reasons = reasons.str.replace(r"\(\)$|function \w+\(\)$", "", regex=True).str.strip()
    reasons = reasons.replace("ProgrammingError", "more than one statement")
    counts = reasons.value_counts()
    return pd.DataFrame({"reason": counts.index, "count": counts.to_numpy()})


def inspection_summary(cases: pd.DataFrame) -> pd.DataFrame:
    """Counts of the verdicts on 30 silent errors, read one by one."""
    counts = cases["verdict"].value_counts()
    return pd.DataFrame({"verdict": counts.index, "count": counts.to_numpy()})


def confidence_forms(table: pd.DataFrame) -> pd.DataFrame:
    """AUROC of three ways to summarise token probabilities, on the design databases only."""
    design = table[~table["is_test"] & table["ran"]]
    wrong = design["wrong"].to_numpy()
    rows = [(key, text, auroc(wrong, design[key].to_numpy())) for key, text in _forms()]
    return pd.DataFrame(rows, columns=["form", "meaning", "design_auroc"])


def _forms() -> list[tuple[str, str]]:
    return list(CONFIDENCE_FORMS.items())


def method_table(answers: pd.DataFrame) -> pd.DataFrame:
    """The answers are those on test databases whose query ran."""
    wrong = answers["wrong"].to_numpy()
    rows = []
    for method in (*MAIN_METHODS, *EXTRA_METHODS):
        trust = answers[method].to_numpy(dtype=float)
        row = {"method": method, "answers": len(wrong), "wrong": wrong.sum()}
        measures = {
            "auroc": auroc,
            "error_at_25": lambda w, t: error_at(w, t, 0.25),
            "error_at_50": lambda w, t: error_at(w, t, 0.50),
            "error_at_75": lambda w, t: error_at(w, t, 0.75),
            "area_under_curve": lambda w, t: error_curve(w, t).mean(),
        }
        for name, measure in measures.items():
            row[name] = float(measure(wrong, trust))
            row[f"{name}_low"], row[f"{name}_high"] = statistic_interval(wrong, trust, measure)
        row["error_if_all_answered"] = wrong.mean()
        rows.append(row)
    return pd.DataFrame(rows)


def methods_by_database(answers: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for db_id, part in answers.groupby("db_id"):
        wrong = part["wrong"].to_numpy()
        scores = {m: float(auroc(wrong, part[m].to_numpy(dtype=float))) for m in MAIN_METHODS}
        rows.append({"database": db_id, "answers": len(part), "wrong": wrong.sum(), **scores})
    return pd.DataFrame(rows)


def comparison_table(answers: pd.DataFrame) -> pd.DataFrame:
    wrong = answers["wrong"].to_numpy()
    rows = []
    for first, second in COMPARISONS:
        a, b = (answers[m].to_numpy(dtype=float) for m in (first, second))
        rows.append({"first": first, "second": second, **compare(wrong, a, b)})
    return pd.DataFrame(rows)


def curve_table(answers: pd.DataFrame) -> pd.DataFrame:
    wrong = answers["wrong"].to_numpy()
    shares = np.arange(1, len(wrong) + 1) / len(wrong)
    curves = {m: error_curve(wrong, answers[m].to_numpy(dtype=float)) for m in MAIN_METHODS}
    return pd.DataFrame({"share_answered": shares, **curves})


def check_table(table: pd.DataFrame) -> pd.DataFrame:
    """How often each check fires on wrong and on correct answers."""
    rows = []
    for side, part in _sides(table[table["ran"]]).items():
        wrong = part["wrong"]
        for name in (*CHECK_NAMES, "any check"):
            fired = part[CHECK_NAMES].any(axis=1) if name == "any check" else part[name]
            rows.append(
                {
                    "databases": side,
                    "check": name,
                    "fired_wrong": (fired & wrong).sum(),
                    "wrong": wrong.sum(),
                    "rate_wrong": fired[wrong].mean(),
                    "fired_correct": (fired & ~wrong).sum(),
                    "correct": (~wrong).sum(),
                    "rate_correct": fired[~wrong].mean(),
                    "wrong_if_fired": wrong[fired].mean(),
                }
            )
    return pd.DataFrame(rows)


def size_of_error(answer: float, reference: float) -> str:
    if answer == 0 or reference == 0 or (answer > 0) != (reference > 0):
        return BINS[4]
    factor = max(answer / reference, reference / answer)
    if abs(answer - reference) <= 0.1 * abs(reference):
        return BINS[0]
    return BINS[1] if factor <= 2 else BINS[2] if factor <= 10 else BINS[3]


def error_sizes(table: pd.DataFrame) -> pd.DataFrame:
    """For wrong answers where both results are a single number: how far off is it?"""
    both = table["answer_number"].notna() & table["reference_number"].notna()
    wrong = table[table["wrong"] & both]
    sizes = [
        size_of_error(a, r)
        for a, r in zip(wrong["answer_number"], wrong["reference_number"], strict=True)
    ]
    counts = pd.Series(sizes, dtype=object).value_counts().reindex(BINS, fill_value=0)
    return pd.DataFrame({"size": BINS, "count": counts.to_numpy(), "share": counts / len(wrong)})


def error_shapes(table: pd.DataFrame) -> pd.DataFrame:
    """What the silent errors look like, since only some of them are single numbers."""
    wrong = table[table["wrong"]]
    empty = wrong["empty_result"]
    numbers = wrong["answer_number"].notna() & wrong["reference_number"].notna()
    shapes = {
        "empty or NULL answer": empty.sum(),
        "one number instead of another": (numbers & ~empty).sum(),
        "other wrong text, row or list": (~numbers & ~empty).sum(),
        "all silent errors": len(wrong),
    }
    return pd.DataFrame({"kind": shapes.keys(), "count": shapes.values()})
