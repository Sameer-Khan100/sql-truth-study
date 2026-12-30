"""Compare a result with the reference: correct, crashed or silently wrong.

This is BIRD's execution accuracy: both results must hold the same set of rows, with the columns
in the same order. Row order and repeated rows do not count. The only change is that numbers are
compared to 10 significant digits, because adding floats in another order changes the last ones.
"""

import hashlib
import math

from sql_truth.modules.execution.runner import Result, Row

CORRECT, CRASHED, SILENT = "correct", "crashed", "silently wrong"


def _normal(value: object) -> object:
    if isinstance(value, float):
        if not math.isfinite(value):
            return str(value)
        value = float(f"{value:.10g}")
        return int(value) if value.is_integer() else value
    return value


def normal_rows(rows: list[Row]) -> set[Row]:
    return {tuple(_normal(value) for value in row) for row in rows}


def fingerprint(rows: list[Row]) -> str:
    """Equal for two results exactly when the judge would call them the same."""
    ordered = sorted(map(repr, normal_rows(rows)))
    return hashlib.sha256("\n".join(ordered).encode()).hexdigest()[:16]


def judge(result: Result, reference: Result) -> str:
    if not result.ran:
        return CRASHED
    return CORRECT if normal_rows(result.rows) == normal_rows(reference.rows) else SILENT


def single_number(rows: list[Row]) -> float | None:
    """The value of a result that is exactly one number."""
    if len(rows) != 1 or len(rows[0]) != 1:
        return None
    value = rows[0][0]
    is_number = isinstance(value, int | float) and math.isfinite(value)
    return float(value) if is_number else None
