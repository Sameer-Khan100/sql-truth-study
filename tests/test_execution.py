import sqlite3

import pytest

from sql_truth.modules.execution.judge import CORRECT, CRASHED, SILENT, fingerprint, judge
from sql_truth.modules.execution.runner import Result, open_read_only, run_query


@pytest.fixture
def connection(tmp_path):
    path = tmp_path / "shop.sqlite"
    writer = sqlite3.connect(path)
    writer.executescript("CREATE TABLE t (a INTEGER); INSERT INTO t VALUES (1), (2);")
    writer.close()
    reader = open_read_only(path)
    yield reader
    reader.close()


def test_database_cannot_be_changed(connection) -> None:
    for sql in ("DELETE FROM t", "DROP TABLE t", "INSERT INTO t VALUES (3)"):
        assert not run_query(connection, sql).ran
    assert run_query(connection, "SELECT COUNT(*) FROM t").rows == [(2,)]


def test_endless_query_is_stopped(connection) -> None:
    sql = "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) SELECT COUNT(*) FROM n"
    assert run_query(connection, sql, timeout=0.2).error == "timeout"


def test_judge_ignores_row_order_repeats_and_rounding_noise() -> None:
    reference = Result([(1, 0.3), (2, None)])
    assert judge(Result([(2, None), (1.0, 0.1 + 0.2), (1, 0.3)]), reference) == CORRECT
    assert judge(Result([(0.3, 1), (None, 2)]), reference) == SILENT
    assert judge(Result(error="no such column"), reference) == CRASHED


def test_fingerprint_agrees_with_judge() -> None:
    assert fingerprint([(1, "a"), (2, "b")]) == fingerprint([(2.0, "b"), (1, "a"), (1, "a")])
    assert fingerprint([(1,)]) != fingerprint([("1",)])
