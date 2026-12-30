"""Run one query on a read-only database, with a time limit and a row limit."""

import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

from sql_truth.core.config import MAX_ROWS, QUERY_TIMEOUT_S

Row = tuple


@dataclass(frozen=True)
class Result:
    rows: list[Row] = field(default_factory=list)
    error: str | None = None

    @property
    def ran(self) -> bool:
        return self.error is None


def open_read_only(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    connection.execute("PRAGMA query_only = ON")
    connection.text_factory = lambda raw: raw.decode("utf-8", errors="replace")
    return connection


def run_query(connection: sqlite3.Connection, sql: str, timeout: float = QUERY_TIMEOUT_S) -> Result:
    if not sql.strip():
        return Result(error="empty query")
    deadline = time.monotonic() + timeout
    connection.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
    try:
        cursor = connection.execute(sql)
        if cursor.description is None:
            return Result(error="not a SELECT")
        rows = cursor.fetchmany(MAX_ROWS + 1)
    except (sqlite3.Error, sqlite3.Warning, ValueError, OverflowError) as error:
        is_timeout = "interrupted" in str(error)
        return Result(error="timeout" if is_timeout else f"{type(error).__name__}: {error}")
    finally:
        connection.set_progress_handler(None, 0)
    if len(rows) > MAX_ROWS:
        return Result(error="too many rows")
    return Result(rows)
