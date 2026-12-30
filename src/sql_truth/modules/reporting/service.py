"""Write all tables and figures for the runs that exist."""

import pandas as pd

from sql_truth.core.config import (
    MAIN_MODEL,
    MAIN_RELEASE,
    MIN_CORRECT_IN_CHART,
    MODELS,
    QUESTION_FILES,
    RESULTS_DIR,
)
from sql_truth.core.environment import write_environment
from sql_truth.modules.execution.judge import CORRECT
from sql_truth.modules.execution.service import outcomes_path
from sql_truth.modules.methods.service import add_scores, load_answers
from sql_truth.modules.reporting import tables
from sql_truth.modules.reporting.plots import plot_error_curves, plot_error_sizes


def _choose_confidence() -> pd.DataFrame:
    """The form of model confidence is picked once, on the design databases of the main run."""
    return tables.confidence_forms(load_answers(MAIN_MODEL, MAIN_RELEASE))


def write_report_files() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    forms = _choose_confidence()
    forms["chosen"] = forms["design_auroc"] == forms["design_auroc"].max()
    forms.round(4).to_csv(RESULTS_DIR / "confidence_forms.csv", index=False)
    confidence = forms.loc[forms["chosen"], "form"].iloc[0]

    collected: dict[str, list[pd.DataFrame]] = {}
    curves = {}
    for model in MODELS:
        for release in QUESTION_FILES:
            if not outcomes_path(model, release).exists():
                continue
            table, weights = add_scores(load_answers(model, release), confidence)
            answers = table[table["is_test"] & table["ran"]]
            run = {
                "outcomes": tables.outcome_table(table),
                "outcomes_by_database": tables.outcomes_by(table, "db_id"),
                "outcomes_by_difficulty": tables.outcomes_by(table, "difficulty"),
                "crash_reasons": tables.crash_reasons(table),
                "methods": tables.method_table(answers),
                "methods_by_database": tables.methods_by_database(answers),
                "comparisons": tables.comparison_table(answers),
                "checks": tables.check_table(table),
                "combined_weights": weights,
                "error_sizes": tables.error_sizes(table),
                "error_shapes": tables.error_shapes(table),
                "curves": tables.curve_table(answers),
            }
            enough = (answers["outcome"] == CORRECT).sum() >= MIN_CORRECT_IN_CHART
            if enough or (model, release) == (MAIN_MODEL, MAIN_RELEASE):
                curves[model, release] = run["curves"]
            for name, frame in run.items():
                frame.insert(0, "model", model)
                frame.insert(1, "release", release)
                collected.setdefault(name, []).append(frame)
            if (model, release) == (MAIN_MODEL, MAIN_RELEASE):
                plot_error_sizes(run["error_sizes"])
    for name, frames in collected.items():
        pd.concat(frames).round(4).to_csv(RESULTS_DIR / f"{name}.csv", index=False)

    inspected = pd.read_csv(RESULTS_DIR / "inspection.csv")  # written by hand
    tables.inspection_summary(inspected).to_csv(RESULTS_DIR / "inspection_summary.csv", index=False)
    write_environment()

    main = curves.pop((MAIN_MODEL, MAIN_RELEASE))
    plot_error_curves({"3B model, five test databases": main}, "error_curves.png")
    if curves:
        names = {
            f"{model.upper()} model, {release} questions": c
            for (model, release), c in curves.items()
        }
        plot_error_curves(names, "error_curves_other_runs.png")
