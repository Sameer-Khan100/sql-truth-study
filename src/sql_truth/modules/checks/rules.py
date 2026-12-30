"""Eight checks that a database engineer would do by hand. Each returns True for "suspicious".

Checks 1, 6 and 8 rerun a changed version of the query to look at the rows behind the answer.
"""

import re
from collections.abc import Callable

from sqlglot import exp
from sqlglot.optimizer.scope import Scope

from sql_truth.modules.checks.context import CheckContext, quoted

_SUMMING = (exp.Sum, exp.Count, exp.Avg)


def _selects(context: CheckContext) -> list[Scope]:
    return [s for s in context.scopes if isinstance(s.expression, exp.Select)]


def _own(scope: Scope, *kinds: type[exp.Expression]) -> list[exp.Expression]:
    """Nodes of this SELECT only, without those inside its subqueries."""
    return [node for node in scope.walk() if isinstance(node, kinds)]


def _same_rows(scope: Scope, *projections: str) -> str:
    """A query over the same joined and filtered rows, with another SELECT list."""
    select = scope.expression.copy()
    for part in ("group", "having", "order", "limit", "offset", "distinct", "windows"):
        select.set(part, None)
    select.set("expressions", [exp.maybe_parse(p, dialect="sqlite") for p in projections])
    return select.sql(dialect="sqlite")


def _stands_alone(scope: Scope) -> bool:
    """A subquery that uses columns of the outer query cannot be rerun on its own."""
    return not scope.is_correlated_subquery and not any(
        isinstance(source, Scope) and source.is_cte for source in scope.sources.values()
    )


def join_multiplies_rows(context: CheckContext) -> bool:
    """1. A joined table repeats the rows that are being summed or counted."""
    for scope in _selects(context):
        tables = context.base_tables(scope)
        if len(scope.sources) < 2 or not _stands_alone(scope):
            continue
        summed: list[set[str]] = []
        for call in _own(scope, *_SUMMING):
            if isinstance(call.this, exp.Distinct):
                continue
            # Columns that are only compared, as in SUM(CASE WHEN city = 'Oslo' ...), are not summed.
            owners = [
                context.owner(column, scope)
                for column in call.find_all(exp.Column)
                if column.find_ancestor(exp.Predicate, exp.AggFunc) is call
            ]
            if None in owners:
                continue
            # COUNT(*) belongs to no table, so it is only suspicious if every table is repeated.
            summed.append({o[0] for o in owners} or set(tables))
        if not summed or not tables:
            continue
        needed = sorted(set().union(*summed))
        counts = [f"COUNT({quoted(a)}.rowid) - COUNT(DISTINCT {quoted(a)}.rowid)" for a in needed]
        extra = dict(zip(needed, context.query(_same_rows(scope, *counts))[0], strict=True))
        if any(all(extra[alias] > 0 for alias in aliases) for aliases in summed):
            return True
    return False


def _is_single_row(source: exp.Expression | Scope) -> bool:
    if not isinstance(source, Scope) or not isinstance(source.expression, exp.Select):
        return False
    select = source.expression
    limit = select.args.get("limit")
    if limit is not None and limit.expression.name == "1":
        return True
    aggregates = any(e.find(exp.AggFunc) for e in select.expressions)
    return aggregates and not select.args.get("group")


def join_without_condition(context: CheckContext) -> bool:
    """2. Two tables are combined although no condition connects them."""
    for scope in _selects(context):
        names = [a for a, source in scope.sources.items() if not _is_single_row(source)]
        joined = {j.alias_or_name for j in scope.expression.args.get("joins") or []}
        base = scope.expression.args.get("from_") or scope.expression.args.get("from")
        if base is not None:
            joined.add(base.this.alias_or_name)
        names = [n for n in names if n in joined]  # leaves out tables of an outer query
        if len(names) < 2:
            continue
        group = {name: name for name in names}

        def root(name: str, group: dict[str, str] = group) -> str:
            while group[name] != name:
                name = group[name]
            return name

        for join in scope.expression.args.get("joins") or []:
            by_name = join.args.get("using") or join.method == "NATURAL"
            if by_name and join.alias_or_name in group:
                group[root(join.alias_or_name)] = root(names[0])
        conditions = [
            j.args["on"] for j in scope.expression.args.get("joins") or [] if j.args.get("on")
        ]
        if scope.expression.args.get("where"):
            conditions.append(scope.expression.args["where"].this)
        for condition in conditions:
            for part in condition.flatten() if isinstance(condition, exp.And) else [condition]:
                used = set()
                for column in part.find_all(exp.Column):
                    owner = context.owner(column, scope)
                    used.add(owner[0] if owner else column.table)
                linked = [name for name in used if name in group]
                for name in linked[1:]:
                    group[root(name)] = root(linked[0])
        if len({root(name) for name in names}) > 1:
            return True
    return False


def filter_value_missing(context: CheckContext) -> bool:
    """3. The query filters on a value that the column never holds."""
    for scope in _selects(context):
        for test in _own(scope, exp.EQ, exp.NEQ, exp.In, exp.Like):
            columns = [test.this, test.args.get("expression")]
            column = next((c for c in columns if isinstance(c, exp.Column)), None)
            if column is None:
                continue
            if isinstance(test, exp.In):
                values = test.expressions
            else:
                values = [c for c in columns if c is not column]
            owner = context.owner(column, scope)
            if owner is None:
                continue
            _, table, name = owner
            operator = "LIKE" if isinstance(test, exp.Like) else "="
            for value in values:
                if not isinstance(value, exp.Literal):
                    continue
                literal = value.sql(dialect="sqlite")
                where = f"{quoted(name)} {operator} {literal}"
                if not context.query(f"SELECT 1 FROM {quoted(table)} WHERE {where} LIMIT 1"):
                    return True
    return False


_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?![\w])")
_QUOTED = re.compile(
    r"[\"\u201c]([^\"\u201d]{2,60})[\"\u201d]"
    r"|(?<!\w)['\u2018]([^'\u2019]{2,60})['\u2019](?!\w)"
)
_NAME = re.compile(r"[A-Z][\w\-]*(?:\s+[A-Z][\w\-]*)*")
_NOT_NAMES = {"i", "i'm", "i'd", "please", "id", "ids", "sql", "null", "yes", "no"}


def question_mentions(question: str) -> tuple[list[str], list[str]]:
    """Numbers, and quoted texts or capitalised names that do not start a sentence."""
    numbers = [n.replace(",", "").rstrip(".") for n in _NUMBER.findall(question)]
    names = [a or b for a, b in _QUOTED.findall(question)]
    for match in _NAME.finditer(question):
        before = question[: match.start()].rstrip()
        words = match.group().split()
        if not before or before[-1] in ".?!:":
            words = words[1:]  # the first word of a sentence is always capitalised
        words = [w for w in words if w.lower() not in _NOT_NAMES]
        if words:
            names.append(" ".join(words))
    return numbers, names


_MONTHS = [
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
]


def _word_is_in(word: str, sql: str, digits: list[str]) -> bool:
    if word in sql:
        return True
    if word in _MONTHS:  # September can be written as 09
        return any(f"{_MONTHS.index(word) + 1:02d}" in number for number in digits)
    return False


def mention_missing(context: CheckContext) -> bool:
    """4. A number or name from the question appears nowhere in the query."""
    numbers, names = question_mentions(context.question)
    sql = context.sql.lower()
    digits = re.findall(r"\d+(?:\.\d+)?", sql)
    values = {float(number) for number in digits}
    for number in numbers:
        in_a_date = len(number) == 4 and any(number in longer for longer in digits)
        if float(number) not in values and not in_a_date:
            return True
    # Word by word, because a full name is often stored as first name and last name. The name of
    # the database itself says nothing about the query.
    compact = re.sub(r"[\W_]+", "", sql)
    words = {w for name in names for w in _words(name.replace("'s", ""))}
    words -= set(_words(context.schema.name))
    return not all(_word_is_in(word, compact, digits) for word in words)


def _words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.lower())


def sum_over_text(context: CheckContext) -> bool:
    """5. SUM or AVG directly over a column that holds text."""
    for scope in _selects(context):
        for call in _own(scope, exp.Sum, exp.Avg):
            for column in call.find_all(exp.Column):
                if (
                    column.find_ancestor(exp.Cast, exp.Case, exp.If, exp.Predicate, exp.AggFunc)
                    != call
                ):
                    continue
                owner = context.owner(column, scope)
                if owner is None:
                    continue
                _, table, name = owner
                where = f"typeof({quoted(name)}) = 'text'"
                if context.query(f"SELECT 1 FROM {quoted(table)} WHERE {where} LIMIT 1"):
                    return True
    return False


def missing_values(context: CheckContext) -> bool:
    """6. AVG or COUNT of a column skips rows, because the column is empty there."""
    for scope in _selects(context):
        if not _stands_alone(scope):
            continue
        columns = {}
        for call in _own(scope, exp.Avg, exp.Count):
            inner = call.this
            if isinstance(inner, exp.Distinct) and len(inner.expressions) == 1:
                inner = inner.expressions[0]
            if isinstance(inner, exp.Cast):
                inner = inner.this
            if isinstance(inner, exp.Column) and context.owner(inner, scope):
                columns[inner.sql(dialect="sqlite")] = None
        if columns:
            missing = [f"COUNT(*) - COUNT({c})" for c in columns]
            if any(n > 0 for n in context.query(_same_rows(scope, *missing))[0]):
                return True
    return False


def empty_result(context: CheckContext) -> bool:
    """7. No rows at all, or a single row with nothing in it."""
    rows = context.rows
    return not rows or (len(rows) == 1 and all(value is None for value in rows[0]))


_SUPERLATIVE = re.compile(
    r"\b(top|most|least|highest|lowest|largest|smallest|biggest|greatest|fewest|best|worst|oldest|"
    r"youngest|tallest|shortest|longest|fastest|slowest|heaviest|earliest|latest|maximum|minimum)\b"
)


def is_superlative(question: str) -> bool:
    text = re.sub(r"\bat (most|least)\b", " ", question.lower())
    return bool(_SUPERLATIVE.search(text))


def _cuts_a_tie(context: CheckContext) -> bool:
    select = context.tree
    if not isinstance(select, exp.Select) or select.args.get("distinct"):
        return False
    order, limit = select.args.get("order"), select.args.get("limit")
    if order is None or limit is None or not limit.expression.name.isdigit():
        return False
    offset = select.args.get("offset")
    skipped = int(offset.expression.name) if offset else 0
    last = skipped + int(limit.expression.name)
    aliases = {e.alias.lower(): e.this for e in select.expressions if isinstance(e, exp.Alias)}
    keys = []
    for ordered in order.expressions:
        key = ordered.this
        if isinstance(key, exp.Column) and not key.table and key.name.lower() in aliases:
            key = aliases[key.name.lower()]
        elif isinstance(key, exp.Literal) and key.name.isdigit():
            key = select.expressions[int(key.name) - 1].unalias()
        keys.append(key.copy())
    wider = select.copy()
    # The original columns stay, because ORDER BY may refer to them by name.
    wider.set("expressions", [*wider.expressions, *keys])
    wider.set("offset", None)
    wider = wider.limit(last + 1)
    rows = [row[-len(keys) :] for row in context.query(wider.sql(dialect="sqlite"))]
    return len(rows) > last > 0 and rows[last - 1] == rows[last]


def ranking_problem(context: CheckContext) -> bool:
    """8. A "highest" question without any ranking in the query, or a LIMIT that cuts a tie."""
    if not is_superlative(context.question):
        return False
    # A column such as fastestLapTime already holds the "fastest" value.
    named = any(
        word in context.sql.lower() for word in _SUPERLATIVE.findall(context.question.lower())
    )
    ranks = context.tree.find(exp.Order, exp.Max, exp.Min)
    return (ranks is None and not named) or _cuts_a_tie(context)


CHECKS: dict[str, Callable[[CheckContext], bool]] = {
    "join_multiplies_rows": join_multiplies_rows,
    "join_without_condition": join_without_condition,
    "filter_value_missing": filter_value_missing,
    "mention_missing": mention_missing,
    "sum_over_text": sum_over_text,
    "missing_values": missing_values,
    "empty_result": empty_result,
    "ranking_problem": ranking_problem,
}


def run_checks(context: CheckContext) -> dict[str, bool | None]:
    """None means that a check could not be decided. It then counts as not fired."""
    flags: dict[str, bool | None] = {}
    for name, check in CHECKS.items():
        try:
            flags[name] = check(context)
        except Exception:  # odd generated SQL must never stop the study
            flags[name] = None
    return flags
