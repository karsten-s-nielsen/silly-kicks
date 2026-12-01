"""`derived_key_check` (spec r15 section 4.18): the key of a derived SkillCorner row.

(1) On a stage: the SkillCorner derived rows are unique on ``(game_id, original_event_id, type_id)`` (0 duplicates).
(2) On the raw events: a gap ``(a, b)`` between two possessions holds at most one derived restart or penalty row per
kind (0 gaps with two); the "before" markers on a period's first possession (no ``a``) are counted; a period-end
penalty marker keys on ``a`` and must not share ``a``'s id with a penalty row of the gap before ``a``."""

from __future__ import annotations

import json

import pandas as pd

from tests.research._atr_fixtures import atr, events, pp, run, write_raw, write_stage

M = atr("derived_key_check")


def _actions(dup: bool):
    ids = ["7", "8", "8" if dup else "9"]
    return pd.DataFrame(
        {
            "game_id": 1,
            "action_id": [0, 1, 2, 3],
            "original_event_id": [*ids, "1"],
            "type_id": [5, 5, 5, 0],
            "action_provenance": ["derived", "derived", "derived", "native"],
        }
    )


def test_stage_duplicates_on_the_derived_key():
    assert M.stage_counts(_actions(dup=False)) == (3, 0)
    assert M.stage_counts(_actions(dup=True)) == (3, 1)
    assert M.stage_counts(_actions(dup=True).drop(columns=["action_provenance"])) is None  # an old stage: skipped


def test_the_gap_counts_on_the_raw_events():
    clean = events(
        [
            pp(0, 10, before="corner_for"),  # a "before" marker on the period's first possession: no a
            pp(20, 30, after="free_kick_for"),
            pp(40, 50, before="free_kick_for"),  # paired with the "after" marker: one row
            pp(60, 70, after="penalty_for"),  # a period-end penalty: keyed on a
            pp(100, 110, period=2),
        ]
    )
    c = M.cache_counts(clean)
    assert (c["no_a_before"], c["dup_kind_in_gap"], c["pe_pen"], c["pe_collide"]) == (1, 0, 1, 0)
    bad = events([pp(0, 10), pp(20, 30, after="corner_for"), pp(40, 50, before="throw_in_for"), pp(60, 70)])
    two_kinds = M.cache_counts(bad)  # a corner and a throw-in in one gap: two kinds, not a duplicate
    assert two_kinds["dup_kind_in_gap"] == 0


def test_the_pipeline_reads_the_stage_and_the_raw_events(tmp_path):
    data = tmp_path / "data"
    frames = pd.DataFrame({"period_id": [1], "frame_id": [0], "time_seconds": [0.0]})
    write_stage(data / "stage", {"skillcorner__1": (frames, _actions(dup=True)), "idsse__X": (frames, _actions(True))})
    write_raw(data / "raw", {("skillcorner", "1"): {"_events.parquet": events([pp(0, 10, before="corner_for")])}})
    out = run("derived_key_check", tmp_path, data, ["--dataset", "stage", "--probe-dataset", "raw"])
    values = json.loads((out / "derived_key_check.json").read_text(encoding="utf-8"))
    assert (values["stage_derived_rows"], values["stage_duplicates"]) == (3, 1)  # the SkillCorner unit only
    assert (values["cache_matches"], values["no_a_before"]) == (1, 1)
    assert (out / "derived_key_check.out").read_text(encoding="utf-8").startswith("stage derived rows: 3 |")
