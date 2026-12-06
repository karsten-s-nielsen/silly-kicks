"""`idsse_penalty_rows_check` (spec r15 section 4.16): the idsse penalties of the staged matches -> their
``shot_penalty`` rows, and the goal rows by the shared goal rule (a goal or an own goal) per match.

The actions are the events-only build (the ``events_corpus`` dataset); the raw events XML names the penalty shooters
(``Penalty > ShotAtGoal``)."""

from __future__ import annotations

import json

import pandas as pd

from silly_kicks.spadl import config as spadlconfig
from tests.research._atr_fixtures import atr, run, write_raw

M = atr("idsse_penalty_rows_check")
_T, _R = spadlconfig.actiontype_id, spadlconfig.result_id

_XML = (
    b"<PutDataRequest><Event EventId='1'><Penalty><ShotAtGoal Player='DFL-OBJ-P1'/></Penalty></Event>"
    b"<Event EventId='2'><Play Player='DFL-OBJ-P2'/></Event></PutDataRequest>"
)


def _actions():
    return pd.DataFrame(
        {
            "game_id": 1,
            "action_id": [0, 1, 2, 3],
            "period_id": 1,
            "time_seconds": [10.0, 20.0, 30.0, 40.0],
            "type_id": [_T["shot_penalty"], _T["shot"], _T["pass"], _T["shot"]],
            "result_id": [_R["success"], _R["success"], _R["owngoal"], _R["fail"]],
            "player_id": ["DFL-OBJ-P1", "DFL-OBJ-P3", "DFL-OBJ-P4", "DFL-OBJ-P5"],
            "team_id": "DFL-CLU-1",
            "time_source": pd.array(["event"] * 4, dtype="string"),
        }
    )


def test_the_raw_shooters_and_the_match_lines():
    assert M.raw_shooters(_XML) == ["DFL-OBJ-P1"]
    lines, n_goal = M.match_lines("DFL-MAT-X", _actions(), ["DFL-OBJ-P1"])
    assert n_goal == 3  # a penalty goal, a goal and an own goal, by the shared goal rule
    assert lines[0].startswith("DFL-MAT-X shot_penalty success DFL-OBJ-P1 DFL-CLU-1 10.0 event raw_shooters")
    assert lines[-1] == "DFL-MAT-X goal rows (the shared goal rule): 3"
    none, _ = M.match_lines("DFL-MAT-Y", _actions().iloc[1:], [])
    assert none[0] == "DFL-MAT-Y no shot_penalty; raw Penalty>ShotAtGoal shooters: []"


def test_the_pipeline_reads_the_events_corpus_and_the_raw_xml(tmp_path):
    data = tmp_path / "data"
    (data / "events" / "shards" / "g").mkdir(parents=True)
    _actions().to_parquet(data / "events" / "shards" / "g" / "idsse__DFL-MAT-X.parquet", index=False)
    write_raw(data / "raw", {("idsse", "DFL-MAT-X"): {"_events.xml": _XML, "_metadata.xml": b"<x/>"}})
    out = run("idsse_penalty_rows_check", tmp_path, data, ["--dataset", "events", "--probe-dataset", "raw"])
    values = json.loads((out / "idsse_penalty_rows_check.json").read_text(encoding="utf-8"))
    assert values == {"goal_rows_by_match": {"DFL-MAT-X": 3}, "total_goal_rows": 3, "penalty_rows": 1}
    text = (out / "idsse_penalty_rows_check.out").read_text(encoding="utf-8")
    assert text.rstrip().endswith("TOTAL goal rows (the shared goal rule, idsse stage, events-only): 3")
