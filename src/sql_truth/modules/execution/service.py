"""Run every written query, judge it against the reference and apply the checks."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from sql_truth.core.config import RUNS_DIR, WORKERS
from sql_truth.core.jsonl import read_jsonl, write_jsonl
from sql_truth.modules.checks.context import CheckContext, Schema
from sql_truth.modules.checks.rules import CHECKS, run_checks
from sql_truth.modules.dataset.repository import Question, database_path, load_questions
from sql_truth.modules.execution.judge import fingerprint, judge, single_number
from sql_truth.modules.execution.references import reference_results
from sql_truth.modules.execution.runner import Result, open_read_only, run_query
from sql_truth.modules.generation.service import generations_path

PREVIEW_ROWS = 5


def outcomes_path(model: str, release: str) -> Path:
    return RUNS_DIR / f"{model}_{release}" / "outcomes.jsonl"


def _preview(rows: list[tuple]) -> list[str]:
    return [repr(row)[:300] for row in rows[:PREVIEW_ROWS]]


def judge_question(job: tuple[Question, dict, Result]) -> dict:
    question, written, reference = job
    connection = open_read_only(database_path(question.db_id))
    try:
        greedy = run_query(connection, written["greedy_sql"])
        prints: dict[str, str | None] = {}
        for sql in set(written["sampled_sql"]):
            sample = run_query(connection, sql)
            prints[sql] = fingerprint(sample.rows) if sample.ran else None
        own_print = fingerprint(greedy.rows) if greedy.ran else None
        agreeing = sum(
            own_print is not None and prints[sql] == own_print for sql in written["sampled_sql"]
        )
        flags = dict.fromkeys(CHECKS)
        if greedy.ran:
            schema = Schema(connection, question.db_id)
            # The checks get the question, the query and its result, and nothing of the reference.
            flags = run_checks(
                CheckContext(question.text, written["greedy_sql"], greedy.rows, schema)
            )
    finally:
        connection.close()
    return {
        "question_id": question.question_id,
        "db_id": question.db_id,
        "difficulty": question.difficulty,
        "reference_error": reference.error,
        "outcome": judge(greedy, reference),
        "error": greedy.error,
        "strict_equal": greedy.ran and set(greedy.rows) == set(reference.rows),
        "agreeing_samples": agreeing,
        "flags": flags,
        "answer_number": single_number(greedy.rows),
        "reference_number": single_number(reference.rows),
        "answer_rows": len(greedy.rows),
        "reference_rows": len(reference.rows),
        "answer_preview": _preview(greedy.rows),
        "reference_preview": _preview(reference.rows),
    }


def judge_all(model: str, release: str) -> list[dict]:
    written = {row["question_id"]: row for row in read_jsonl(generations_path(model, release))}
    references = reference_results(release)
    jobs = [
        (q, written[q.question_id], references[q.question_id])
        for q in load_questions(release)
        if q.question_id in written
    ]
    with ProcessPoolExecutor(WORKERS) as pool:
        outcomes = list(pool.map(judge_question, jobs))
    write_jsonl(outcomes_path(model, release), outcomes)
    return outcomes
