"""T5: the Parquet round trip of each common table, read with pyarrow and with the pandas view (ADR-142)."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from silly_kicks.ingest import assert_schema, to_pandas
from silly_kicks.ingest.schema import Kind, TableSchema, common_tables, field_domain, field_kind

_SAMPLE: dict[Kind, object] = {
    Kind.ID: "12",
    Kind.CODE: "code",
    Kind.TEXT: "Mådé",  # made text, not ASCII
    Kind.FLAG: True,
    Kind.COUNT: 2**53 + 1,
    Kind.FRAME: 4_294_967_296,
    Kind.PERIOD: 5,
    Kind.REAL: 29.97,
    Kind.TIME: dt.timedelta(seconds=2, microseconds=7),
    Kind.INSTANT: dt.datetime(2022, 8, 5, 18, 30, 0, 1, tzinfo=dt.timezone.utc),
    Kind.DATE_TIME_NO_ZONE: dt.datetime(2020, 7, 29, 5, 0, 0, 1),
    Kind.DATE: dt.date(2022, 8, 5),
}


def _sample_table(declared: TableSchema) -> pa.Table:
    """Two rows: each column filled from its kind (a domain value where it has one); then nulls where allowed."""
    full: dict[str, object] = {}
    sparse: dict[str, object] = {}
    for field in declared.schema:
        kind = field_kind(field)
        assert kind is not None
        domain = field_domain(field)
        value = sorted(domain, key=str)[0] if domain else _SAMPLE[kind]
        full[field.name] = value
        sparse[field.name] = None if field.nullable else value
    for column in declared.key:
        if field_kind(declared.schema.field(column)) in (Kind.ID, Kind.TEXT):
            sparse[column] = f"{full[column]}-2"
        elif field_domain(declared.schema.field(column)) is None:
            sparse[column] = int(full[column]) + 1  # type: ignore[call-overload]
    return pa.Table.from_pylist([full, sparse], schema=declared.schema)


@pytest.mark.parametrize("declared", common_tables(), ids=lambda t: t.name)
def test_a_table_comes_back_from_parquet_equal(declared, tmp_path):
    table = _sample_table(declared)
    assert_schema(table, declared)
    path = tmp_path / f"{declared.name}.parquet"
    pq.write_table(table, path)
    back = pq.read_table(path)
    assert_schema(back, declared)
    assert back.equals(table, check_metadata=True)


@pytest.mark.parametrize("declared", common_tables(), ids=lambda t: t.name)
def test_the_pandas_view_keeps_each_type_and_value(declared, tmp_path):
    table = _sample_table(declared)
    path = tmp_path / f"{declared.name}.parquet"
    pq.write_table(table, path)
    frame = to_pandas(pq.read_table(path))
    assert all(isinstance(dtype, pd.ArrowDtype) for dtype in frame.dtypes)
    assert pa.Table.from_pandas(frame, schema=declared.schema, preserve_index=False).equals(table)


def test_a_date_and_time_with_no_zone_comes_back_from_parquet_and_the_pandas_view_with_no_zone(tmp_path):
    table = pa.table({"stamp": pa.array([_SAMPLE[Kind.DATE_TIME_NO_ZONE], None], pa.timestamp("us"))})
    path = tmp_path / "stamp.parquet"
    pq.write_table(table, path)
    back = pq.read_table(path)
    assert back.equals(table, check_metadata=True)
    assert back.schema.field("stamp").type == pa.timestamp("us")  # Parquet isAdjustedToUTC=false
    frame = to_pandas(back)
    assert frame["stamp"].dtype == pd.ArrowDtype(pa.timestamp("us"))
    assert frame["stamp"].iloc[0] == pd.Timestamp("2020-07-29T05:00:00.000001")
    assert frame["stamp"].iloc[0].tzinfo is None


def test_the_pandas_view_keeps_a_large_integer_and_a_null():
    table = pa.table({"n": pa.array([2**53 + 1, None], pa.int64())})
    frame = to_pandas(table)
    assert frame["n"].dtype == pd.ArrowDtype(pa.int64())
    assert frame["n"].iloc[0] == 2**53 + 1
    assert frame["n"].isna().tolist() == [False, True]
