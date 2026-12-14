"""The declared table schemas and their checks (ADR-142): T1 schema, T2 domain, T9 key."""

from __future__ import annotations

import datetime as dt

import pyarrow as pa
import pytest

from silly_kicks.ingest import schema as s


def _one_events_row(**overrides: object) -> pa.Table:
    row: dict[str, object] = {
        "game_id": "DFL-MAT-J03WOH",
        "event_id": "18226500000855",
        "copy_index": 0,
        "sequence": 0,
        "period_id": 1,
        "timestamp": dt.timedelta(seconds=1.5),
        "team_id": "DFL-CLU-000001",
        "player_id": "DFL-OBJ-0002DR",
        "type": "Pass",
        "x": 1.0,
        "y": -2.0,
        "end_x": None,
        "end_y": None,
        "frame_id": 10_000,
    }
    row.update(overrides)
    return pa.Table.from_pylist([row], schema=s.EVENTS.schema)


def test_each_kind_has_one_arrow_type_and_one_width():
    assert s.KIND_TYPES[s.Kind.COUNT] == pa.int64()
    assert s.KIND_TYPES[s.Kind.FRAME] == pa.int64()
    assert s.KIND_TYPES[s.Kind.PERIOD] == pa.int64()
    assert s.KIND_TYPES[s.Kind.REAL] == pa.float64()
    assert s.KIND_TYPES[s.Kind.TIME] == pa.duration("us")
    assert s.KIND_TYPES[s.Kind.INSTANT] == pa.timestamp("us", tz="UTC")
    assert s.KIND_TYPES[s.Kind.DATE_TIME_NO_ZONE] == pa.timestamp("us")  # a date and time with no zone
    assert set(s.KIND_TYPES) == set(s.Kind)


def test_the_common_tables_hold_no_32_bit_and_no_unsigned_type():
    narrow = {pa.int8(), pa.int16(), pa.int32(), pa.uint8(), pa.uint16(), pa.uint32(), pa.uint64(), pa.float32()}
    for table in s.common_tables():
        assert not [f.name for f in table.schema if f.type in narrow], table.name


@pytest.mark.parametrize(
    ("table", "n_columns", "key"),
    [
        (s.TRACKING, 17, ("game_id", "period_id", "frame_id", "player_id")),
        (s.TRACKING_ABSENT, 5, ("game_id", "period_id", "frame_id", "player_id")),
        (s.TRACKING_REPEATS, 18, ("game_id", "period_id", "frame_id", "player_id", "copy_index")),
        (s.TRACKING_UNIDENTIFIED, 18, ("game_id", "period_id", "frame_id", "copy_index", "team_id", "label_in_frame")),
        (s.OFFICIALS_TRACKING, 8, ("game_id", "period_id", "frame_id", "person_id")),
        (s.PERSONS, 8, ("game_id", "person_kind", "person_id")),
        (s.METADATA, 18, ("game_id",)),
        (s.TEAMS, 4, ("game_id", "team_id")),
        (s.PLAYERS, 16, ("game_id", "player_id")),
        (s.PERIODS, 11, ("game_id", "period_id")),
        (s.EVENTS, 14, ("game_id", "event_id", "copy_index")),
        (s.LEFT_OUT, 5, ("game_id", "source", "record_index")),
    ],
)
def test_each_common_table_has_its_declared_columns_and_key(table, n_columns, key):
    assert len(table.schema) == n_columns
    assert table.key == key


def test_assert_schema_passes_the_declared_table():
    s.assert_schema(_one_events_row(), s.EVENTS)


def test_assert_schema_refuses_a_32_bit_column():
    table = _one_events_row()
    narrowed = table.set_column(
        table.schema.get_field_index("frame_id"),
        pa.field("frame_id", pa.int32()),
        table.column("frame_id").cast(pa.int32()),
    )
    with pytest.raises(s.SchemaMismatchError, match="frame_id"):
        s.assert_schema(narrowed, s.EVENTS)


def test_assert_schema_refuses_a_field_with_no_kind():
    table = _one_events_row()
    bare = table.cast(pa.schema([f.remove_metadata() for f in table.schema]))
    with pytest.raises(s.SchemaMismatchError, match="game_id"):
        s.assert_schema(bare, s.EVENTS)


def test_assert_schema_refuses_a_column_order_that_is_not_declared():
    table = _one_events_row()
    with pytest.raises(s.SchemaMismatchError, match="columns"):
        s.assert_schema(table.select(list(reversed(table.schema.names))), s.EVENTS)


def test_assert_schema_refuses_a_null_in_a_not_null_column():
    table = pa.Table.from_pylist(
        [{"game_id": "g", "source": "f", "reason": "no_time", "record_index": None, "record": "{}"}],
        schema=s.LEFT_OUT.schema,
    )
    with pytest.raises(s.SchemaMismatchError, match="record_index"):
        s.assert_schema(table, s.LEFT_OUT)


def test_assert_domain_passes_values_in_the_domain_and_nulls():
    s.assert_domain(_one_events_row(period_id=5), s.EVENTS, {"type": {"Pass"}})


def test_assert_domain_refuses_a_period_outside_the_domain():
    with pytest.raises(s.DomainError, match="period_id"):
        s.assert_domain(_one_events_row(period_id=0), s.EVENTS)


def test_assert_domain_refuses_a_provider_code_outside_the_provider_domain():
    with pytest.raises(s.DomainError, match="type"):
        s.assert_domain(_one_events_row(type="Unknown"), s.EVENTS, {"type": {"Pass"}})


def test_assert_domain_refuses_a_domain_for_an_undeclared_column():
    with pytest.raises(ValueError, match="no column"):
        s.assert_domain(_one_events_row(), s.EVENTS, {"kind": {"Pass"}})


def test_assert_domain_never_replaces_a_declared_domain():
    row = {"game_id": "g", "team_id": "t", "name": "n", "ground": "neutral"}
    table = pa.Table.from_pylist([row], schema=s.TEAMS.schema)
    with pytest.raises(ValueError, match="declared domain"):
        s.assert_domain(table, s.TEAMS, {"ground": {"home", "away", "neutral"}})
    with pytest.raises(s.DomainError, match="ground"):
        s.assert_domain(table, s.TEAMS)


def test_declared_schemas_loads_each_provider_package_on_disk():
    from pathlib import Path

    root = Path(s.__file__).parent
    on_disk = {f"silly_kicks.ingest.{p.parent.name}" for p in root.glob("*/__init__.py")}
    assert on_disk and set(s._provider_packages()) == on_disk
    s.declared_schemas()
    import sys

    assert on_disk <= set(sys.modules)


def test_assert_key_passes_a_unique_key_and_refuses_a_repeated_one():
    one = _one_events_row()
    s.assert_key(pa.concat_tables([one, _one_events_row(copy_index=1)]), s.EVENTS)
    with pytest.raises(s.DuplicateKeyError, match="1 key values"):
        s.assert_key(pa.concat_tables([one, one]), s.EVENTS)


def test_column_refuses_an_id_form_on_a_column_that_is_not_an_id():
    with pytest.raises(ValueError, match="id form"):
        s.column("x", s.Kind.REAL, nullable=True, id_form=s.IdForm.INTEGER)
    with pytest.raises(ValueError, match="id form"):
        s.column("player_id", s.Kind.ID, nullable=True)


def test_a_table_schema_refuses_a_nullable_or_undeclared_key():
    with pytest.raises(ValueError, match="nullable"):
        s.TableSchema("t", pa.schema([s.column("n", s.Kind.COUNT, nullable=True)]), ("n",))
    with pytest.raises(ValueError, match="not declared"):
        s.TableSchema("t", pa.schema([s.column("n", s.Kind.COUNT, nullable=False)]), ("m",))


def test_a_provider_table_is_declared_once():
    table = s.TableSchema("events", pa.schema([s.column("n", s.Kind.COUNT, nullable=False)]), ("n",))
    with pytest.raises(ValueError, match="declared twice"):
        s.register_provider_table(table)
