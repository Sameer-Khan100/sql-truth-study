"""Load questions, schema texts and the split."""

import json
from dataclasses import dataclass
from pathlib import Path

from sql_truth.core.config import DATABASES_DIR, QUESTION_FILES, RAW_DIR, SCHEMA_FILE, SPLIT_FILE


@dataclass(frozen=True)
class Question:
    question_id: int
    db_id: str
    text: str
    evidence: str
    reference_sql: str
    difficulty: str


def _questions_path(name: str) -> Path:
    return RAW_DIR / "questions" / Path(name).name


def load_questions(release: str) -> list[Question]:
    content = _questions_path(QUESTION_FILES[release]).read_text(encoding="utf-8")
    is_lines = QUESTION_FILES[release].endswith(".jsonl")
    rows = [json.loads(line) for line in content.splitlines()] if is_lines else json.loads(content)
    return [
        Question(
            row["question_id"],
            row["db_id"],
            row["question"].strip(),
            (row["evidence"] or "").strip(),
            row["SQL"],
            row["difficulty"],
        )
        for row in rows
    ]


def load_schemas() -> dict[str, str]:
    return json.loads(_questions_path(SCHEMA_FILE).read_text(encoding="utf-8"))


def database_path(db_id: str) -> Path:
    return DATABASES_DIR / f"{db_id}.sqlite"


def load_split() -> dict[str, list[str]]:
    return json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
