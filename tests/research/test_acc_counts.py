"""`acc_counts` (spec r15 section 8): the repaired stage against the f5fc2e2b stage, the census of the raw restart
markers, the corner table and the kick shares.

- Gradient Sports: each match's actions equal the old stage's in ``action_id`` order, every column but
  ``time_source`` (0 differing columns).
- SkillCorner: the native rows joined on ``(game_id, original_event_id)``: ``time_seconds`` equal (0 unequal).
- Census: one restart per raw marker by the count rule; each census restart is a staged derived row of its kind,
  and no derived restart row carries a player (0)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from silly_kicks.spadl import config as spadlconfig
from tests.research._atr_fixtures import atr, events, pp, run, write_raw, write_stage

M = atr("acc_counts")
_T = spadlconfig.actiontype_id


def _raw_events():
    ev = events(
        [
            pp(0, 50, after="corner_for"),
            pp(60, 100, before="corner_for"),  # paired corner: keyed on b (e1)
            pp(110, 150, after="penalty_for"),  # the period's last possession: a period-end penalty, keyed on a
            pp(200, 260, period=2),
        ]
    )
    return ev.assign(event_id=["e0", "e1", "e2", "e3"])


def _sc_actions(*, player_on_derived: bool = False, shift_native: float = 0.0):
    rows = [
        # action_id, t, type, provenance, original_event_id, time_source, player
        (0, 1.0, "pass", "native", "e0", "event", 7),
        (1, 6.0, "corner_crossed", "derived", "e1", "kick", 7 if player_on_derived else None),
        (2, 7.0, "pass", "native", "e1", "event", 8),
        (3, 15.0, "shot_penalty", "derived", "e2", "placeholder", None),
    ]
    a = pd.DataFrame(
        {
            "game_id": 1,
            "action_id": [r[0] for r in rows],
            "period_id": 1,
            "time_seconds": [r[1] + (shift_native if r[3] == "native" else 0.0) for r in rows],
            "type_id": [_T[r[2]] for r in rows],
            "action_provenance": [r[3] for r in rows],
            "original_event_id": [r[4] for r in rows],
            "time_source": pd.array([r[5] for r in rows], dtype="string"),
            "player_id": pd.array([r[6] for r in rows], dtype="Int64"),
            "team_id": 1,
            "start_x": [50.0, 105.0, 40.0, 94.0],
            "start_y": 34.0,
            "result_id": spadlconfig.result_id["success"],
        }
    )
    return a


def _frames(states):
    return pd.DataFrame(
        {"frame_id": np.arange(len(states)), "stoppage_state": states, "stoppage_source": "marker", "period_id": 1}
    )


def test_the_census_count_rule():
    cen, excluded, pairs = M.census(_raw_events())
    assert cen == {("e1", "corner"): ("paired", ""), ("e2", "penalty"): ("period_end", "")}
    assert dict(excluded) == {} and pairs[0][2] == "corner"


def test_a_skillcorner_match_against_the_old_stage():
    rec = M.match_record("skillcorner__1", _sc_actions(), _sc_actions(), _raw_events(), None, None)
    assert (rec["sc_native_rows"], rec["vs_old_sc_time_unequal"], rec["derived_restart_with_player"]) == (2, 0, 0)
    assert [r["found"] for r in rec["census"]] == [True, True]
    moved = M.match_record("skillcorner__1", _sc_actions(shift_native=0.5), _sc_actions(), _raw_events(), None, None)
    assert moved["vs_old_sc_time_unequal"] == 2  # the defect: a native time moved
    bad = M.match_record(
        "skillcorner__1", _sc_actions(player_on_derived=True), _sc_actions(), _raw_events(), None, None
    )
    assert bad["derived_restart_with_player"] == 1


def test_a_gradientsports_match_equal_but_for_time_source():
    a = _sc_actions().assign(action_provenance="native")
    old = a.assign(time_source=pd.array(["event"] * len(a), dtype="string"))
    assert M.match_record("gradientsports__2", a, old, None, None, None)["vs_old_diff_cols"] == []
    assert M.match_record("gradientsports__2", a.assign(start_x=0.0), old, None, None, None)["vs_old_diff_cols"] == [
        "start_x"
    ]


def test_the_pipeline_writes_the_record_and_the_census(tmp_path):
    data = tmp_path / "data"
    new_frames, old_frames = _frames(["live"] * 120), _frames(["unknown"] * 120)
    write_stage(data / "stage", {"skillcorner__1": (new_frames, _sc_actions())})
    write_stage(data / "old", {"skillcorner__1": (old_frames, _sc_actions())})
    write_raw(data / "raw", {("skillcorner", "1"): {"_events.parquet": _raw_events()}})
    out = run("acc_counts", tmp_path, data, ["--dataset", "stage", "--probe-dataset", "old", "--pool-dataset", "raw"])
    summ = json.loads((out / "acc_counts.json").read_text(encoding="utf-8"))
    assert summ["restart_census"]["census_restarts_and_penalties"] == 2 and summ["restart_census"]["found"] == 2
    assert summ["skillcorner_native_times_equal"]["vs_old_sc_time_unequal"] == 0
    assert summ["section_4_9_became_live"]["all_frames_unknown_to_live"] == 120
    assert len(pd.read_parquet(out / "acc_counts_census.parquet")) == 2
