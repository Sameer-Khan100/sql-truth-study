"""How well a trust score puts wrong answers last. Higher scores mean more trust."""

import numpy as np
from scipy.stats import rankdata


def auroc(wrong: np.ndarray, trust: np.ndarray) -> np.ndarray | float:
    """Chance that a random wrong answer is trusted less than a random correct one.

    Works on one question set, or on many at once with one set per row.
    """
    ranks = rankdata(trust, axis=-1)
    n_wrong = wrong.sum(axis=-1)
    n_right = wrong.shape[-1] - n_wrong
    below = (ranks * ~wrong).sum(axis=-1) - n_right * (n_right + 1) / 2
    with np.errstate(invalid="ignore", divide="ignore"):
        return below / (n_wrong * n_right)


def expected_errors(wrong: np.ndarray, trust: np.ndarray) -> np.ndarray:
    """Expected number of wrong answers among the k most trusted ones, for k = 1 to n.

    Equal scores are taken in random order, so a tied group adds errors in a straight line.
    """
    order = np.argsort(-trust, kind="stable")
    wrong, trust = wrong[order].astype(float), trust[order]
    _, group = np.unique(-trust, return_inverse=True)
    share = np.bincount(group, weights=wrong) / np.bincount(group)
    return np.cumsum(share[group])


def error_curve(wrong: np.ndarray, trust: np.ndarray) -> np.ndarray:
    """Error rate among the k most trusted answers."""
    return expected_errors(wrong, trust) / np.arange(1, len(wrong) + 1)


def error_at(wrong: np.ndarray, trust: np.ndarray, share: float) -> float:
    """Error rate when only this share of the answers is given."""
    return float(error_curve(wrong, trust)[max(1, round(share * len(wrong))) - 1])
