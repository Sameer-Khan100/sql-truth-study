"""Bootstrap intervals over questions and a paired permutation test between two methods."""

from collections.abc import Callable

import numpy as np
from scipy.stats import rankdata

from sql_truth.core.config import BOOTSTRAP_ROUNDS, PERMUTATION_ROUNDS, SEED
from sql_truth.modules.evaluation.metrics import auroc


def interval(values: np.ndarray) -> tuple[float, float]:
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return float(low), float(high)


def resample(n: int, rounds: int = BOOTSTRAP_ROUNDS) -> np.ndarray:
    """Question numbers for each round. The same for every method, so comparisons are paired."""
    return np.random.default_rng(SEED).integers(0, n, size=(rounds, n))


def share_interval(hits: np.ndarray) -> tuple[float, float]:
    return interval(hits[resample(len(hits))].mean(axis=1))


def statistic_interval(
    wrong: np.ndarray, trust: np.ndarray, statistic: Callable, rounds: int = 2_000
) -> tuple[float, float]:
    """For statistics that take one question set at a time."""
    picks = resample(len(wrong), rounds)
    return interval(np.array([statistic(wrong[p], trust[p]) for p in picks]))


def compare(wrong: np.ndarray, first: np.ndarray, second: np.ndarray) -> dict[str, float]:
    """AUROC of the first method minus the second, on the same questions."""
    difference = auroc(wrong, first) - auroc(wrong, second)
    picks = resample(len(wrong))
    low, high = interval(auroc(wrong[picks], first[picks]) - auroc(wrong[picks], second[picks]))
    # If the methods were equal, swapping their ranks for any question would change nothing.
    a, b = rankdata(first), rankdata(second)
    swap = np.random.default_rng(SEED).random((PERMUTATION_ROUNDS, len(wrong))) < 0.5
    labels = np.broadcast_to(wrong, swap.shape)
    chance = auroc(labels, np.where(swap, b, a)) - auroc(labels, np.where(swap, a, b))
    extreme = np.sum(np.abs(chance) >= abs(difference) - 1e-12)
    return {
        "difference": float(difference),
        "low": low,
        "high": high,
        "p_value": float((extreme + 1) / (PERMUTATION_ROUNDS + 1)),
    }
