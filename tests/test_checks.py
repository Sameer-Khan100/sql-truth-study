"""One small hand-made database, and for each check a case that fires and one that does not."""

import sqlite3

import pytest

from sql_truth.modules.checks.context import CheckContext, Schema
from sql_truth.modules.checks.rules import CHECKS, question_mentions


@pytest.fixture(scope="module")
def schema() -> Schema:
    connection = sqlite3.connect(":memory:")
    connection.executescript("""
        CREATE TABLE customer (id INTEGER PRIMARY KEY, name TEXT, city TEXT, credit REAL);
        CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, amount REAL, price TEXT);
        INSERT INTO customer VALUES (1, 'Ann', 'Rome', 100), (2, 'Bob', 'Oslo', 50),
                                    (3, 'Cem', 'Oslo', NULL);
        INSERT INTO orders VALUES (1, 1, 10, '9,50'), (2, 1, 20, '7,00'), (3, 2, 20, '1,00');
    """)
    return Schema(connection, "corner_shop")


JOIN = "FROM customer c JOIN orders o ON o.customer_id = c.id"
CASES = [
    ("join_multiplies_rows", True, "", f"SELECT SUM(c.credit) {JOIN}"),
    ("join_multiplies_rows", True, "", f"SELECT COUNT(c.id) {JOIN}"),
    ("join_multiplies_rows", False, "", f"SELECT SUM(o.amount) {JOIN}"),
    ("join_multiplies_rows", False, "", f"SELECT COUNT(*) {JOIN}"),
    ("join_multiplies_rows", False, "", f"SELECT COUNT(DISTINCT c.id) {JOIN}"),
    ("join_multiplies_rows", False, "", f"SELECT SUM(c.credit) {JOIN} WHERE c.name = 'Bob'"),
    (
        "join_multiplies_rows",
        False,
        "",
        f"SELECT SUM(CASE WHEN c.city = 'Rome' THEN 1 ELSE 0 END) * 100 / COUNT(o.id) {JOIN}",
    ),
    ("join_without_condition", True, "", "SELECT * FROM customer, orders"),
    ("join_without_condition", True, "", "SELECT * FROM customer c JOIN orders o ON o.id = 1"),
    ("join_without_condition", False, "", f"SELECT * {JOIN}"),
    (
        "join_without_condition",
        False,
        "",
        "SELECT * FROM customer c, orders o WHERE o.customer_id = c.id",
    ),
    (
        "join_without_condition",
        False,
        "",
        "SELECT * FROM customer, (SELECT MAX(amount) AS top FROM orders)",
    ),
    ("filter_value_missing", True, "", "SELECT id FROM customer WHERE city = 'oslo'"),
    ("filter_value_missing", True, "", "SELECT id FROM customer WHERE name LIKE '%zoe%'"),
    ("filter_value_missing", True, "", "SELECT id FROM customer WHERE city IN ('Rome', 'Bonn')"),
    ("filter_value_missing", False, "", "SELECT id FROM customer WHERE city = 'Oslo'"),
    ("mention_missing", True, "How many customers live in Oslo?", "SELECT COUNT(*) FROM customer"),
    ("mention_missing", True, "Which orders are above 15?", "SELECT id FROM orders"),
    (
        "mention_missing",
        False,
        "Which orders of Ann are above 1,500?",
        f"SELECT o.id {JOIN} WHERE c.name = 'Ann' AND o.amount > 1500",
    ),
    (
        "mention_missing",
        False,
        "What is Ann Smith's credit?",
        "SELECT credit FROM customer WHERE name = 'Ann' AND city = 'Smith'",
    ),
    (
        "mention_missing",
        False,
        "How many clients of the Corner Shop bought TR_4_8 in September 2013?",
        "SELECT COUNT(*) FROM orders WHERE price = 'TR_4_8' AND amount = 201309",
    ),
    ("sum_over_text", True, "", "SELECT SUM(price) FROM orders"),
    ("sum_over_text", True, "", "SELECT AVG(price * 2) FROM orders"),
    ("sum_over_text", False, "", "SELECT SUM(amount) FROM orders"),
    ("sum_over_text", False, "", "SELECT SUM(CASE WHEN price = '7,00' THEN 1 END) FROM orders"),
    ("missing_values", True, "", "SELECT AVG(credit) FROM customer"),
    ("missing_values", False, "", "SELECT AVG(credit) FROM customer WHERE city = 'Rome'"),
    ("missing_values", False, "", "SELECT AVG(amount) FROM orders"),
    ("empty_result", True, "", "SELECT id FROM customer WHERE id > 9"),
    ("empty_result", True, "", "SELECT MAX(id) FROM customer WHERE id > 9"),
    ("empty_result", False, "", "SELECT COUNT(*) FROM customer WHERE id > 9"),
    ("ranking_problem", True, "Which order has the highest amount?", "SELECT id FROM orders"),
    (
        "ranking_problem",
        True,
        "Which order has the highest amount?",
        "SELECT id FROM orders ORDER BY amount DESC LIMIT 1",
    ),
    (
        "ranking_problem",
        False,
        "Which order has the lowest amount?",
        "SELECT id FROM orders ORDER BY amount LIMIT 1",
    ),
    (
        "ranking_problem",
        True,
        "Which two customers spent the most?",
        "SELECT customer_id, MAX(amount) AS top FROM orders GROUP BY 1 ORDER BY top DESC LIMIT 1",
    ),
    ("ranking_problem", False, "Which orders cost at least 10?", "SELECT id FROM orders"),
]


@pytest.mark.parametrize(("name", "expected", "question", "sql"), CASES)
def test_check(schema: Schema, name: str, expected: bool, question: str, sql: str) -> None:
    rows = schema.connection.execute(sql).fetchall()
    assert CHECKS[name](CheckContext(question, sql, rows, schema)) is expected


def test_every_check_has_a_case_for_both_answers() -> None:
    assert {(name, expected) for name, expected, *_ in CASES} == {
        (name, expected) for name in CHECKS for expected in (True, False)
    }


def test_mentions_skip_the_first_word_of_a_sentence() -> None:
    numbers, names = question_mentions("Which clients of Bob Lee spent 1,200.50 in 2012? List all.")
    assert numbers == ["1200.50", "2012"]
    assert names == ["Bob Lee"]
