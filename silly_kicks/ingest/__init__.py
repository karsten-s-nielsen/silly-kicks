"""One typed format at ingestion (ADR-142).

Each provider's event and tracking files are read once, here, into typed Arrow tables with one declared schema
per table (:mod:`silly_kicks.ingest.schema`). Each id has one text form (:mod:`silly_kicks.ingest.ids`). A record
with no row goes whole to ``left_out``, and :class:`IngestReport` counts it (:mod:`silly_kicks.ingest.report`).

pyarrow is a core dependency. The extra ``silly-kicks[polars]`` installs polars for a reader who works in it: a table
of the format goes to polars with ``polars.from_arrow(table)``. The library imports no polars; :func:`to_pandas` gives
the pandas form.
"""

from silly_kicks.ingest.checks import CHECKS, IngestCheckError, check_tables
from silly_kicks.ingest.errors import ProviderFileError
from silly_kicks.ingest.ids import IdNotIntegerError, integer_id_text, integer_id_texts, table_id_violations
from silly_kicks.ingest.report import IngestReport, LeftOutRows, MatchTables, to_pandas
from silly_kicks.ingest.schema import (
    DomainError,
    DuplicateKeyError,
    IdForm,
    Kind,
    SchemaMismatchError,
    TableSchema,
    assert_domain,
    assert_key,
    assert_schema,
    declared_schemas,
)

__all__ = [
    "CHECKS",
    "DomainError",
    "DuplicateKeyError",
    "IdForm",
    "IdNotIntegerError",
    "IngestCheckError",
    "IngestReport",
    "Kind",
    "LeftOutRows",
    "MatchTables",
    "ProviderFileError",
    "SchemaMismatchError",
    "TableSchema",
    "assert_domain",
    "assert_key",
    "assert_schema",
    "check_tables",
    "declared_schemas",
    "integer_id_text",
    "integer_id_texts",
    "table_id_violations",
    "to_pandas",
]
