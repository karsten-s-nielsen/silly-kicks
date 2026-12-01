"""`order_only_corner_check` (spec r15 section 4.4): the rest runs in the gaps of the "after"-only SkillCorner corners.

The gap of an order-only corner runs from ``frame_end`` of the marked possession to ``frame_start`` of the next one. In
it: every rest-and-release run (at least 0.5 s within 0.5 m, then a frame more than 2 m away within 1 s), with its
distance to the nearest corner flag (a flag run starts within 2 m of one)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tests.research._atr_fixtures import atr, events, pp, run, tracking, write_raw

M = atr("order_only_corner_check")


def _ball(flag_rest: bool = True):
    f = np.arange(100, 201)
    x = np.where(f < 120, -40.0 + (f - 100), 0.0)
    y = np.zeros(len(f))
    rest = (f >= 120) & (f < 130)
    x = np.where(rest, -52.2 if flag_rest else -20.0, x)
    y = np.where(rest, -33.7 if flag_rest else 0.0, y)
    away = (f >= 130) & (f < 150)
    x = np.where(away, (-52.2 if flag_rest else -20.0) + 3.0 * (f - 129), x)
    y = np.where(away, -33.7 if flag_rest else 0.0, y)
    x = np.where(f >= 160, 3.0 * (f - 159), x)  # the centre rest (150..159) is released from frame 160
    return tracking(f.tolist(), x.tolist(), y.tolist(), [True] * len(f))


def _events(paired: bool = False):
    return events([pp(0, 100, after="corner_for"), pp(200, 300, before="corner_for" if paired else None), pp(310, 320)])


def test_an_order_only_corner_with_a_flag_run_and_a_later_run():
    (r,) = M.match_rows(_events(), _ball(), "1").to_dict("records")
    assert (r["follower"], r["gap_s"], r["n_runs"], r["n_flag"]) == ("none", 10.0, 2, 1)
    assert r["later_run"] and r["first_flag_is_first_run"]


def test_a_gap_without_a_flag_run():
    (r,) = M.match_rows(_events(), _ball(flag_rest=False), "1").to_dict("records")
    assert (r["n_runs"], r["n_flag"], bool(r["later_run"])) == (2, 0, False)


def test_a_paired_corner_is_not_order_only():
    assert M.match_rows(_events(paired=True), _ball(), "1").empty


def test_the_pipeline_writes_the_table_and_the_crosstabs(tmp_path):
    data = tmp_path / "data"
    write_raw(data / "raw", {("skillcorner", "1"): {"_events.parquet": _events(), "_tracking.parquet": _ball()}})
    out = run("order_only_corner_check", tmp_path, data, ["--dataset", "raw"])
    table = pd.read_parquet(out / "order_only_corner_check.parquet")
    assert table[["match", "n_flag"]].to_dict("records") == [{"match": "1", "n_flag": 1}]
    text = (out / "order_only_corner_check.out").read_text(encoding="utf-8")
    assert text.startswith("order-only corners with tracking: 1") and "of 1" in text
