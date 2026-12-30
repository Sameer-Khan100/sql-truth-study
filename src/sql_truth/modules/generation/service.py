"""Write the queries for one model and one release. Finished questions are skipped."""

import time
from pathlib import Path

from tqdm import tqdm

from sql_truth.core.config import MODELS, RUNS_DIR
from sql_truth.core.jsonl import append_jsonl, read_jsonl
from sql_truth.modules.dataset.repository import load_questions, load_schemas
from sql_truth.modules.generation.prompts import (
    ANSWER_START,
    SYSTEM,
    question_part,
    schema_part,
)


def generations_path(model: str, release: str) -> Path:
    return RUNS_DIR / f"{model}_{release}" / "generations.jsonl"


def generate(model: str, release: str, limit: int | None = None) -> float:
    """Return the seconds per question."""
    from sql_truth.modules.llm.huggingface import SqlWriter

    path = generations_path(model, release)
    finished = {row["question_id"] for row in read_jsonl(path)}
    questions = sorted(load_questions(release), key=lambda q: (q.db_id, q.question_id))
    if limit:  # spread a timing run over all databases
        questions = questions[:: len(questions) // limit][:limit]
    todo = [q for q in questions if q.question_id not in finished]
    if not todo:
        return 0.0
    schemas = load_schemas()
    writer = SqlWriter(MODELS[model])
    start = time.time()
    for question in tqdm(todo, desc=f"{model} {release}", mininterval=30):
        result = writer.write(
            SYSTEM, schema_part(schemas[question.db_id]), question_part(question), ANSWER_START
        )
        row = {"question_id": question.question_id, "db_id": question.db_id, **vars(result)}
        append_jsonl(path, row)
    return (time.time() - start) / len(todo)
