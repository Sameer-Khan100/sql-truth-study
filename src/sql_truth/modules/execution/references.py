"""Results of the reference queries, computed once per release and kept on disk."""

import pickle
from concurrent.futures import ProcessPoolExecutor

from sql_truth.core.config import REFERENCE_TIMEOUT_S, RUNS_DIR, WORKERS
from sql_truth.modules.dataset.repository import Question, database_path, load_questions
from sql_truth.modules.execution.runner import Result, open_read_only, run_query


def _run_reference(question: Question) -> tuple[int, Result]:
    connection = open_read_only(database_path(question.db_id))
    try:
        result = run_query(connection, question.reference_sql, REFERENCE_TIMEOUT_S)
        return question.question_id, result
    finally:
        connection.close()


def reference_results(release: str) -> dict[int, Result]:
    path = RUNS_DIR / f"references_{release}.pickle"
    if not path.exists():
        with ProcessPoolExecutor(WORKERS) as pool:
            results = dict(pool.map(_run_reference, load_questions(release)))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(results))
    return pickle.loads(path.read_bytes())
