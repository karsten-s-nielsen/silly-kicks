"""The four checks at ingestion: each gives a table that breaks it and shows the error (ADR-142)."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pytest

import silly_kicks.ingest.dfl._map as dfl_map
from silly_kicks.ingest import CHECKS, IngestCheckError, check_tables
from silly_kicks.ingest.dfl import read_dfl_match
from silly_kicks.ingest.schema import TEAMS

SLICE = Path(__file__).resolve().parents[1] / "datasets" / "sportec" / "idsse_slice"
ROW: dict[str, object] = {
    "game_id": "DFL-MAT-J03WMX",
    "team_id": "DFL-CLU-000008",
    "name": "1. FC Köln",
    "ground": "home",
}


def _teams(*rows: dict[str, object]) -> pa.Table:
    return pa.Table.from_pylist(list(rows), schema=TEAMS.schema)


BROKEN = {
    "schema": _teams({**ROW, "game_id": None}),  # a null in a column declared not null
    "domain": _teams({**ROW, "ground": "neutral"}),
    "key": _teams(ROW, ROW),
    "id_form": _teams({**ROW, "team_id": ""}),  # the empty text is no id
}


def test_the_checks_are_the_four_of_the_spec_in_their_order():
    assert CHECKS == ("schema", "domain", "key", "id_form")
    assert set(BROKEN) == set(CHECKS)


def test_a_table_that_breaks_no_check_passes():
    check_tables({"teams": _teams(ROW)}, {"teams": TEAMS}, "dfl")


@pytest.mark.parametrize("check", CHECKS)
def test_a_table_that_breaks_a_check_stops_the_match_with_an_error_naming_the_table_and_the_check(check):
    with pytest.raises(IngestCheckError) as caught:
        check_tables({"teams": BROKEN[check]}, {"teams": TEAMS}, "dfl")
    assert (caught.value.table, caught.value.check) == ("teams", check)
    assert str(caught.value).startswith(f"teams: the {check} check fails: ")


def test_a_table_with_no_declared_schema_fails_the_schema_check():
    with pytest.raises(IngestCheckError) as caught:
        check_tables({"unknown": _teams(ROW)}, {"teams": TEAMS}, "dfl")
    assert (caught.value.table, caught.value.check) == ("unknown", "schema")


def test_the_dfl_entry_point_runs_the_checks_before_it_returns(monkeypatch):
    """An adapter step that builds a broken table: the match stops, and no table is returned."""
    monkeypatch.setattr(dfl_map, "_teams_table", lambda info, roster: BROKEN["key"])
    with pytest.raises(IngestCheckError) as caught:
        read_dfl_match(SLICE / "info.xml", SLICE / "events.xml", SLICE / "positions.xml")
    assert (caught.value.table, caught.value.check) == ("teams", "key")
