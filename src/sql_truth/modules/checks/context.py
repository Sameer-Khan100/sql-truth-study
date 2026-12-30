"""What a check may look at: the question, the query, its result and the database.

There is deliberately no field for the reference query or its result.
"""

import sqlite3
from dataclasses import dataclass, field
from functools import cached_property

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.scope import Scope, traverse_scope

from sql_truth.core.config import CHECK_TIMEOUT_S
from sql_truth.modules.execution.runner import Row, run_query


def quoted(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


@dataclass
class Schema:
    """Table and column names in lower case, each with its real spelling."""

    connection: sqlite3.Connection
    name: str = ""
    tables: dict[str, str] = field(default_factory=dict)
    columns: dict[str, dict[str, str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        names = self.connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        for (name,) in names.fetchall():
            self.tables[name.lower()] = name
            info = self.connection.execute(f"PRAGMA table_info({quoted(name)})").fetchall()
            self.columns[name.lower()] = {row[1].lower(): row[1] for row in info}


@dataclass
class CheckContext:
    question: str
    sql: str
    rows: list[Row]
    schema: Schema

    @cached_property
    def tree(self) -> exp.Expression:
        return sqlglot.parse_one(self.sql, read="sqlite")

    @cached_property
    def scopes(self) -> list[Scope]:
        return traverse_scope(self.tree)

    def query(self, sql: str) -> list[Row]:
        """Run a helper query. Raises if it fails, so the check counts as not decided."""
        result = run_query(self.schema.connection, sql, CHECK_TIMEOUT_S)
        if not result.ran:
            raise RuntimeError(result.error)
        return result.rows

    def base_tables(self, scope: Scope) -> dict[str, str]:
        """Alias to real table name, for the sources of one SELECT that are stored tables."""
        found = {}
        for alias, source in scope.sources.items():
            if isinstance(source, exp.Table) and source.name.lower() in self.schema.tables:
                found[alias] = self.schema.tables[source.name.lower()]
        return found

    def owner(self, column: exp.Column, scope: Scope) -> tuple[str, str, str] | None:
        """Alias, table and real column name behind a column, if it is a stored column."""
        tables = self.base_tables(scope)
        name = column.name.lower()
        if column.table:
            aliases = [a for a in tables if a.lower() == column.table.lower()]
        else:
            aliases = [a for a in tables if name in self.schema.columns[tables[a].lower()]]
        for alias in aliases:
            real = self.schema.columns[tables[alias].lower()].get(name)
            if real:
                return alias, tables[alias], real
        return None
