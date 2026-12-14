"""The checks that run at ingestion, on each table of a match, before the adapter returns it (ADR-142).

No table leaves ingestion unchecked. Each table of a match passes four checks, in this order: its schema (names,
types, nullability, field metadata, and no null in a column declared not null), its domains, its key, and the form of
each id. A failure is damage in the files or a defect in the adapter, so it stops the match with
:class:`IngestCheckError`, which names the table and the check. The S1 measure: the four checks take 2.4 to 3.1
percent of the ingestion time of a full DFL match.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import pyarrow as pa

from silly_kicks.ingest.ids import table_id_violations
from silly_kicks.ingest.schema import (
    DomainError,
    DuplicateKeyError,
    SchemaMismatchError,
    TableSchema,
    assert_domain,
    assert_key,
    assert_schema,
)

__all__ = ["CHECKS", "IngestCheckError", "check_tables"]

CHECKS: tuple[str, ...] = ("schema", "domain", "key", "id_form")
"""The checks, in the order that :func:`check_tables` runs them on each table."""


class IngestCheckError(ValueError):
    """A table that ingestion built fails a check: damage in the files or a defect in the adapter.

    Attributes:
        table: The table's name.
        check: The check that failed, one of :data:`CHECKS`.
        detail: What the check found.

    Examples:
        >>> error = IngestCheckError("teams", "key", "1 key values occur more than once")
        >>> (error.table, error.check)
        ('teams', 'key')
        >>> str(error)
        'teams: the key check fails: 1 key values occur more than once'
    """

    def __init__(self, table: str, check: str, detail: str) -> None:
        super().__init__(f"{table}: the {check} check fails: {detail}")
        self.table = table
        self.check = check
        self.detail = detail


def _id_form_detail(violations: Mapping[str, list[str]]) -> str:
    column, values = next(iter(violations.items()))
    return f"column {column} holds {len(values)} values outside its id form, such as {values[:5]}"


def check_tables(
    tables: Mapping[str, pa.Table],
    declared: Mapping[str, TableSchema],
    provider: str,
    domains: Mapping[str, Mapping[str, Iterable[str | int]]] | None = None,
) -> None:
    """Run the four checks on each table of a match.

    Args:
        tables: The match's tables, by name.
        declared: The declared schema of each table, by name.
        provider: The provider, for the form of its ids (``"dfl"``).
        domains: The provider's domains of columns whose domain is the provider's, by table and column
            (``{"events": {"type": EVENT_TYPES}}``).

    Raises:
        IngestCheckError: for the first table and check that fails, or a table with no declared schema.

    Examples:
        >>> import pyarrow as pa
        >>> from silly_kicks.ingest.schema import TEAMS
        >>> row = {"game_id": "DFL-MAT-J03WMX", "team_id": "DFL-CLU-000008", "name": "n", "ground": "home"}
        >>> check_tables({"teams": pa.Table.from_pylist([row], schema=TEAMS.schema)}, {"teams": TEAMS}, "dfl")
        >>> try:
        ...     check_tables({"teams": pa.Table.from_pylist([row, row], schema=TEAMS.schema)}, {"teams": TEAMS}, "dfl")
        ... except IngestCheckError as error:
        ...     print(error.table, error.check)
        teams key
    """
    for name, table in tables.items():
        schema = declared.get(name)
        if schema is None:
            raise IngestCheckError(name, "schema", "the table has no declared schema")
        try:
            assert_schema(table, schema)
        except SchemaMismatchError as error:
            raise IngestCheckError(name, "schema", str(error)) from error
        try:
            assert_domain(table, schema, (domains or {}).get(name))
        except DomainError as error:
            raise IngestCheckError(name, "domain", str(error)) from error
        try:
            assert_key(table, schema)
        except DuplicateKeyError as error:
            raise IngestCheckError(name, "key", str(error)) from error
        violations = table_id_violations(table, schema, provider)
        if violations:
            raise IngestCheckError(name, "id_form", _id_form_detail(violations))
