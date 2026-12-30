from collections import Counter

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from sql_truth.modules.dataset.split import choose_test_databases
from sql_truth.modules.evaluation.metrics import auroc, error_at, error_curve
from sql_truth.modules.evaluation.uncertainty import compare
from sql_truth.modules.reporting.tables import size_of_error


def test_auroc_matches_scikit_learn_with_ties() -> None:
    rng = np.random.default_rng(0)
    wrong = rng.random((3, 60)) < 0.6
    trust = rng.integers(0, 5, size=(3, 60)).astype(float)
    expected = [roc_auc_score(~w, t) for w, t in zip(wrong, trust, strict=True)]
    assert auroc(wrong, trust) == pytest.approx(expected)


def test_error_curve_refuses_the_least_trusted_first() -> None:
    wrong = np.array([True, False, False, True])
    trust = np.array([0.1, 0.9, 0.8, 0.2])
    assert error_curve(wrong, trust) == pytest.approx([0, 0, 1 / 3, 1 / 2])
    assert error_at(wrong, trust, 0.5) == 0


def test_error_curve_is_flat_when_all_scores_are_equal() -> None:
    wrong = np.array([True, False, False, True])
    assert error_curve(wrong, np.zeros(4)) == pytest.approx([0.5] * 4)


def test_comparison_separates_a_good_from_a_useless_method() -> None:
    rng = np.random.default_rng(1)
    wrong = rng.random(150) < 0.5
    good, useless = rng.normal(0, 0.3, 150) - wrong, rng.normal(size=150)
    assert compare(wrong, good, useless)["p_value"] < 0.01
    assert compare(wrong, good, good)["p_value"] == 1


def test_split_is_repeatable_and_large_enough() -> None:
    counts = [Counter({f"db{i}": 30 + 5 * i for i in range(11)})] * 2
    chosen = choose_test_databases(counts)
    assert chosen == choose_test_databases(counts)
    assert len(chosen) == 5 and sum(counts[0][name] for name in chosen) >= 200


@pytest.mark.parametrize(
    ("answer", "reference", "expected"),
    [
        (105, 100, "within 10%"),
        (100, 51, "up to 2 times"),
        (10, 45, "up to 10 times"),
        (1, 100, "more than 10 times"),
        (0, 7, "zero or other sign"),
        (-5, 5, "zero or other sign"),
    ],
)
def test_size_of_error(answer: float, reference: float, expected: str) -> None:
    assert size_of_error(answer, reference) == expected
