"""Turn the raw outputs into one trust score per method. Higher means more trust."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sql_truth.core.config import SAMPLES, SEED
from sql_truth.core.jsonl import read_jsonl
from sql_truth.modules.checks.rules import CHECKS
from sql_truth.modules.dataset.repository import load_split
from sql_truth.modules.execution.judge import CRASHED, SILENT
from sql_truth.modules.execution.service import outcomes_path
from sql_truth.modules.generation.service import generations_path

CONFIDENCE, AGREEMENT, CHECKLIST, COMBINED = (
    "Model confidence",
    "Agreement",
    "Database checks",
    "Combined",
)
MAIN_METHODS = (CONFIDENCE, AGREEMENT, CHECKLIST, COMBINED)
CONFIDENCE_FORMS = {  # which one is used is decided on the design databases
    "confidence_mean": "mean token log-probability",
    "confidence_min": "lowest token log-probability",
    "confidence_sum": "log-probability of the whole query",
}
CHECK_NAMES = list(CHECKS)


def load_answers(model: str, release: str) -> pd.DataFrame:
    """One row per question whose reference query worked."""
    outcomes = pd.DataFrame(read_jsonl(outcomes_path(model, release)))
    written = pd.DataFrame(read_jsonl(generations_path(model, release)))
    table = outcomes.merge(written.drop(columns="db_id"), on="question_id", validate="1:1")
    table = table[table["reference_error"].isna()].reset_index(drop=True)
    flags = pd.DataFrame(list(table.pop("flags")))[CHECK_NAMES]
    table["checks_undecided"] = flags.isna().sum(axis=1)
    table[CHECK_NAMES] = flags.eq(True)
    logprobs = [np.array(values or [-99.0]) for values in table["token_logprobs"]]
    table["confidence_mean"] = [values.mean() for values in logprobs]
    table["confidence_min"] = [values.min() for values in logprobs]
    table["confidence_sum"] = [values.sum() for values in logprobs]
    table["is_test"] = table["db_id"].isin(load_split()["test"])
    table["ran"] = table["outcome"] != CRASHED
    table["wrong"] = table["outcome"] == SILENT
    return table


def _fit_and_score(design: pd.DataFrame, table: pd.DataFrame, columns: list[str]) -> tuple:
    model = make_pipeline(StandardScaler(), LogisticRegression(alpha=1.0, random_state=SEED))
    model.fit(design[columns].astype(float), ~design["wrong"])
    return model.predict_proba(table[columns].astype(float))[:, 1], model[-1].coef_[0]


def add_scores(table: pd.DataFrame, confidence: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add one column per method. Everything that is fitted sees only the design databases."""
    table = table.copy()
    design = table[~table["is_test"] & table["ran"]]
    table[CONFIDENCE] = table[confidence]
    table[AGREEMENT] = table["agreeing_samples"] / SAMPLES
    table[CHECKLIST] = -table[CHECK_NAMES].sum(axis=1)
    everything = [confidence, "agreeing_samples", *CHECK_NAMES]
    table[COMBINED], weights = _fit_and_score(design, table, everything)
    table["Checks, weighted"], _ = _fit_and_score(design, table, CHECK_NAMES)
    table["Confidence + agreement"], _ = _fit_and_score(design, table, everything[:2])
    return table, pd.DataFrame({"input": everything, "weight": weights})
