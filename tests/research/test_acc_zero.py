"""`acc_zero` (spec r15 section 8): the zero counts of the key and the spans, on a repaired stage.

1. Key: duplicates of ``(game_id, original_event_id, action_provenance, restart_kind)`` among the SkillCorner rows
   with an id (0).
2. Spans: the kick mapping on the stage; ``live`` frames in an "after" kick's span and after a period-end kick (0),
   kicks outside their gap (0).

The phase count left with the order-only filter at the merge of main 4.150.0 (the owner dropped the filter)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from silly_kicks.spadl import config as spadlconfig
from tests.research._atr_fixtures import atr, events, pp, run, write_raw, write_stage

M = atr("acc_zero")
_T = spadlconfig.actiontype_id


def _actions(order_only_corner: bool = True):
    rows = [
        (0, 5.0, "pass", "event", "native"),
        (1, 10.0, "corner_crossed", "order_only" if order_only_corner else "event", "derived"),
        (2, 12.0, "pass", "event", "native"),
        (3, 30.0, "freekick_short", "event", "derived"),
    ]
    return pd.DataFrame(
        {
            "game_id": 1,
            "action_id": [r[0] for r in rows],
            "period_id": 1,
            "time_seconds": [r[1] for r in rows],
            "type_id": [_T[r[2]] for r in rows],
            "time_source": pd.array([r[3] for r in rows], dtype="string"),
            "action_provenance": [r[4] for r in rows],
            "original_event_id": ["e0", "e1", "e2", "e3"],
            "team_id": 1,
            "player_id": 7,
        }
    )


def _frames():
    t = np.round(np.arange(0.0, 40.0, 0.1), 2)
    return pd.DataFrame(
        {"period_id": 1, "frame_id": (t * 10).astype("int64"), "time_seconds": t, "is_ball": True,
         "stoppage_state": "live"}
    )  # fmt: skip


def test_key_duplicates():
    a = _actions()
    assert M.key_counts(a) == (4, 0)
    dup = pd.concat([a, a.iloc[[1]]], ignore_index=True)
    assert M.key_counts(dup) == (5, 1)


def test_span_counts_of_an_after_kick():
    staged = _frames()
    staged.loc[staged["frame_id"].between(100, 119), "stoppage_state"] = "dead"
    ev = events([pp(0, 50), pp(120, 200)])
    ev["event_id"] = ["p0", "p1"]
    kicks = {("p1", "corner"): (100, "after")}  # the kick at frame 100; the span ends at b's frame_start (120)
    assert M.span_counts(kicks, 0, ev, staged)[:3] == (1, 1, 0)
    staged.loc[staged["frame_id"] == 110, "stoppage_state"] = "live"  # the defect: a live frame in the span
    assert M.span_counts(kicks, 0, ev, staged)[2] == 1


def test_the_pipeline_reads_the_stage_the_events_corpus_and_the_raw_events(tmp_path):
    from tests.scripts._refuse_pining import refusing_env

    data = tmp_path / "data"
    write_stage(data / "stage", {"skillcorner__1": (_frames(), _actions())})
    (data / "events" / "shards" / "g").mkdir(parents=True)
    _actions().to_parquet(data / "events" / "shards" / "g" / "skillcorner__1.parquet", index=False)
    raw_events = events([pp(0, 50), pp(120, 200)]).assign(event_id=["p0", "p1"])  # raw events always carry an id
    write_raw(data / "raw", {("skillcorner", "1"): {"_events.parquet": raw_events}})
    out = run(
        "acc_zero", tmp_path, data, ["--dataset", "stage", "--probe-dataset", "events", "--pool-dataset", "raw"],
        env=refusing_env(tmp_path),
    )  # fmt: skip
    values = json.loads((out / "acc_zero.json").read_text(encoding="utf-8"))
    assert values["key_duplicates_total"] == 0
    assert values["spans_totals"] == {"after_live": 0, "pe_live": 0, "outside": 0}
    assert "KEY duplicates total (must 0): 0" in (out / "acc_zero.out").read_text(encoding="utf-8")
