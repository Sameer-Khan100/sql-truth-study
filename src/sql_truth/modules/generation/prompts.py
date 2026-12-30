"""The prompt: schema first, so that all questions about one database share the same beginning."""

from sql_truth.modules.dataset.repository import Question

SYSTEM = "You are a data analyst who writes SQLite queries."

_SCHEMA_PART = "Database schema:\n\n{schema}\n\n"
_QUESTION_PART = """Question:
{question}

Write one SQLite query that answers the question. Return only the columns that are asked for. \
Reply with the query in a ```sql code block and nothing else."""

ANSWER_START = "```sql\n"


def schema_part(schema: str) -> str:
    return _SCHEMA_PART.format(schema=schema.strip())


def question_part(question: Question) -> str:
    text = f"{question.evidence}\n{question.text}" if question.evidence else question.text
    return _QUESTION_PART.format(question=text)
