"""T7: the type that Spark SQL reads for each column of each declared table, from Parquet (ADR-142).

Spark is no dependency of this library. The test runs where ``pyspark`` and a Java runtime are present, and skips
elsewhere. The CI job ``spark-types`` installs Java 17 and the pinned ``pyspark`` and sets ``SK_REQUIRE_SPARK=1``,
which turns a missing ``pyspark`` or Java into a failure, never a skip (pinned by
``tests/test_ci_spark_types_wired.py``). Each declared table goes through Parquet: the DFL slice's tables with their
rows, and an empty table for a declared table that the slice does not fill.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from silly_kicks.ingest import declared_schemas
from silly_kicks.ingest.dfl import read_dfl_match
from silly_kicks.ingest.gradientsports import read_gradientsports_match
from silly_kicks.ingest.skillcorner import read_skillcorner_match
from silly_kicks.ingest.statsbomb import read_statsbomb_match

_REQUIRED = os.environ.get("SK_REQUIRE_SPARK") == "1"  # the spark-types CI job: a skip there is a failure
if _REQUIRED:
    import pyspark  # type: ignore[import-not-found]  # noqa: F401  # an ImportError fails the job

    if shutil.which("java") is None and not os.environ.get("JAVA_HOME"):
        raise RuntimeError("SK_REQUIRE_SPARK=1 and no Java runtime: the spark-types job must not skip T7")
else:
    pytest.importorskip("pyspark")
    if shutil.which("java") is None and not os.environ.get("JAVA_HOME"):
        pytest.skip("Spark needs a Java runtime", allow_module_level=True)

from pyspark.sql import SparkSession  # type: ignore[import-not-found]  # noqa: E402  # after the skip guards
from pyspark.sql import types as T  # type: ignore[import-not-found]  # noqa: E402

SLICE = Path(__file__).resolve().parents[1] / "datasets" / "sportec" / "idsse_slice"
GS = Path(__file__).resolve().parents[1] / "datasets" / "gradientsports" / "delivered" / "gradientsports_99998"
SC = Path(__file__).resolve().parents[1] / "datasets" / "skillcorner" / "open_1886347"
SB = Path(__file__).resolve().parents[1] / "datasets" / "statsbomb"

#: The Spark SQL type that each Arrow type of the format reads as (the S1 measure).
SPARK_TYPE = {
    pa.string(): T.StringType(),
    pa.int64(): T.LongType(),
    pa.float64(): T.DoubleType(),
    pa.bool_(): T.BooleanType(),
    pa.date32(): T.DateType(),
    pa.timestamp("us", tz="UTC"): T.TimestampType(),
    pa.timestamp("us"): T.TimestampNTZType(),
    pa.duration("us"): T.LongType(),
}


def _spark_type(arrow_type: pa.DataType) -> T.DataType:
    if pa.types.is_list(arrow_type):
        return T.ArrayType(_spark_type(arrow_type.value_type), containsNull=True)
    return SPARK_TYPE[arrow_type]


@pytest.fixture(scope="module")
def spark():
    session = (
        SparkSession.builder.master("local[1]")
        .appName("silly-kicks-t7")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    yield session
    session.stop()


def _statsbomb_tables(folder: Path) -> dict[str, pa.Table]:
    """The StatsBomb 360 slice, a made match object and a made lineups file (each value made but the team ids)."""
    events = json.loads((SB / "three-sixty" / "events.json").read_text(encoding="utf-8"))
    home, away = sorted({e["team"]["id"] for e in events})
    person = {"id": 1, "name": "Made Coach", "nickname": None, "dob": "1970-01-02", "country": {"id": 1, "name": "M"}}
    match = {
        "match_id": 3893795,
        "home_team": {"home_team_id": home, "home_team_name": "Home Made", "managers": [person]},
        "away_team": {"away_team_id": away, "away_team_name": "Away Made", "managers": []},
    }
    player = {
        "player_id": 2,
        "player_name": "Made Player",
        "jersey_number": 1,
        "birth_date": "2000-01-01",
        "player_height": 170.0,
        "cards": [{"time": "10:00", "card_type": "Yellow Card", "reason": "Foul Committed", "period": 1}],
        "positions": [{"position_id": 1, "position": "Goalkeeper", "from": "00:00", "from_period": 1}],
        "stats": {"goals": 1},
    }
    lineups = [
        {
            "team_id": home,
            "team_name": "Home Made",
            "lineup": [player],
            "formations": [{"period": 1, "timestamp": "00:00:00.000", "reason": "Starting XI", "formation": 433}],
            "events": [{"period": 1, "timestamp": "00:10:00.000", "type": "Made", "outcome": None, "player_id": 2}],
        }
    ]
    (folder / "match.json").write_text(json.dumps(match), encoding="utf-8")
    (folder / "lineups.json").write_text(json.dumps(lineups), encoding="utf-8")
    sb = read_statsbomb_match(
        folder / "match.json",
        SB / "three-sixty" / "events.json",
        lineups_path=folder / "lineups.json",
        three_sixty_path=SB / "three-sixty" / "frames.json",
    )
    return dict(sb.tables)


@pytest.fixture(scope="module")
def tables(tmp_path_factory) -> dict[str, pa.Table]:
    match = read_dfl_match(SLICE / "info.xml", SLICE / "events.xml", SLICE / "positions.xml")
    out = dict(match.tables)
    gs = read_gradientsports_match(f"{GS}_metadata.json", f"{GS}_roster.json", f"{GS}_tracking.jsonl.bz2")
    for name, table in gs.tables.items():
        out.setdefault(name, table)  # the GS provider tables, with rows
    sc = read_skillcorner_match(SC / "1886347_match.json", SC / "1886347_tracking_extrapolated_cut.jsonl")
    for name, table in sc.tables.items():
        out.setdefault(name, table)  # the SkillCorner provider tables, with rows
    for name, table in _statsbomb_tables(tmp_path_factory.mktemp("sb")).items():
        out.setdefault(name, table)  # the StatsBomb provider tables, with rows
    for declared in declared_schemas():
        out.setdefault(declared.name, declared.schema.empty_table())
    return out


@pytest.mark.parametrize("name", sorted(t.name for t in declared_schemas()))
def test_t7_spark_reads_each_column_as_the_type_of_its_kind(spark, tables, name, tmp_path):
    path = tmp_path / f"{name}.parquet"
    pq.write_table(tables[name], path)
    read = spark.read.parquet(str(path))
    expected = [(f.name, _spark_type(f.type)) for f in tables[name].schema]
    assert [(f.name, f.dataType) for f in read.schema.fields] == expected
    assert read.count() == tables[name].num_rows


def test_t7_spark_reads_the_values_of_an_int64_above_2_to_the_53_and_a_microsecond_time(spark, tmp_path):
    table = pa.table(
        {
            "frame_id": pa.array([2**53 + 1], pa.int64()),
            "timestamp": pa.array([1_234_567], pa.duration("us")),
            "instant": pa.array([1_685_194_212_230_000], pa.timestamp("us", tz="UTC")),
            "no_zone": pa.array([1_596_000_000_000_001], pa.timestamp("us")),
        }
    )
    path = tmp_path / "values.parquet"
    pq.write_table(table, path)
    # Read the instant in Spark SQL: collect() turns a timestamp into a naive datetime in the driver's local zone.
    (row,) = (
        spark.read.parquet(str(path))
        .selectExpr(
            "frame_id",
            "timestamp",
            "unix_micros(instant) AS instant_us",
            "CAST(instant AS STRING) AS text",
            "CAST(no_zone AS STRING) AS no_zone_text",
        )
        .collect()
    )
    assert row["frame_id"] == 2**53 + 1
    assert row["timestamp"] == 1_234_567  # microseconds since the period zero
    assert row["instant_us"] == 1_685_194_212_230_000
    assert row["text"] == "2023-05-27 13:30:12.23"  # the session zone is UTC
    assert row["no_zone_text"] == "2020-07-29 05:20:00.000001"  # timestamp_ntz: the value as written


def test_t7_spark_reads_the_no_zone_value_as_written_in_a_session_zone_that_is_not_utc(spark, tmp_path):
    """In a UTC session a zoned column and a no-zone column give the same text, so that read cannot tell them apart.
    In another session zone the instant's text moves to that zone and the no-zone value stays as written."""
    table = pa.table(
        {
            "instant": pa.array([1_685_194_212_230_000], pa.timestamp("us", tz="UTC")),
            "no_zone": pa.array([1_596_000_000_000_001], pa.timestamp("us")),
        }
    )
    path = tmp_path / "zones.parquet"
    pq.write_table(table, path)
    spark.conf.set("spark.sql.session.timeZone", "Europe/Copenhagen")
    try:
        (row,) = (
            spark.read.parquet(str(path))
            .selectExpr("CAST(instant AS STRING) AS text", "CAST(no_zone AS STRING) AS no_zone_text")
            .collect()
        )
    finally:
        spark.conf.set("spark.sql.session.timeZone", "UTC")
    assert row["text"] == "2023-05-27 15:30:12.23"  # the instant in the session zone (CEST, UTC+2)
    assert row["no_zone_text"] == "2020-07-29 05:20:00.000001"  # the value as written, in any session zone
