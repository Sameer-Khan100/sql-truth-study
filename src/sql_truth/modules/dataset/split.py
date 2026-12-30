"""Choose the design and test databases once, before any model output exists."""

import json
import random
from collections import Counter

from sql_truth.core.config import (
    MIN_TEST_QUESTIONS,
    QUESTION_FILES,
    SEED,
    SPLIT_FILE,
    TEST_DATABASES,
)
from sql_truth.modules.dataset.repository import load_questions


def choose_test_databases(counts: list[Counter]) -> list[str]:
    """Shuffle until the test side has enough questions in every release, and no more than half."""
    names = sorted(counts[0])
    rng = random.Random(SEED)
    while True:
        chosen = sorted(rng.sample(names, TEST_DATABASES))
        sizes = [(sum(c[name] for name in chosen), sum(c.values())) for c in counts]
        if all(MIN_TEST_QUESTIONS <= size <= total / 2 for size, total in sizes):
            return chosen


def build_split() -> dict[str, list[str]]:
    if SPLIT_FILE.exists():
        return json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    counts = [Counter(q.db_id for q in load_questions(release)) for release in QUESTION_FILES]
    test = choose_test_databases(counts)
    split = {"design": sorted(set(counts[0]) - set(test)), "test": test}
    SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_FILE.write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
    return split
