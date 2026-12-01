"""`spec_r2_checks` (spec r15 sections 4.4, 4.6 and 4.9): the measures of points 1, 3, 6 and 8 of the review.

1. The restart count rule with the "after" markers (raw SkillCorner events): paired, "after"-only and "before"-only.
3. The kick rule and the engines against the Gradient Sports provider corner time (the corner_kick_check table).
6. The order inversions after the idsse retime, and which order the tracking supports (the elastic_check table).
8. The size of the SkillCorner stoppage change: first-possession frames and corner flight frames per stage match."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from tests.research._atr_fixtures import atr, events, pp, run, write_raw

M = atr("spec_r2_checks")


def test_point1_counts_paired_after_only_and_before_only_markers():
    ev = events(
        [
            pp(0, 10, team=1, after="corner_for"),
            pp(20, 30, team=1, before="corner_for"),  # paired; both sides name team 1
            pp(40, 50, team=2, after="throw_in_against"),  # "after"-only: the next has no throw-in marker
            pp(60, 70, team=1),
            pp(80, 90, team=2, before="goal_kick_for"),  # "before"-only
        ]
    )
    t = M.point1_rows(ev).set_index("kind")
    assert (t.loc["corner", "paired"], t.loc["corner", "side_agree"], t.loc["corner", "side_n"]) == (1, 1, 1)
    assert t.loc["throw_in", "after_only"] == 1 and t.loc["goal_kick", "before_only"] == 1


def test_point3_reads_the_gradientsports_corner_rows():
    rows = pd.DataFrame(
        {
            "match": ["gradientsports__1.parquet"] * 2 + ["skillcorner__2.parquet"],
            "bracket_state": ["ok", "ok", "ok"],
            "t": [10.0, 20.0, 5.0],
            "t_rest": [9.8, np.nan, 5.0],
            "t_tf79": [9.0, 19.9, np.nan],
            "t_tf79r": [np.nan, np.nan, np.nan],
            "t_elastic": [10.1, 21.0, np.nan],
        }
    )
    lines, values = M.point3(rows)
    assert values["n_corners"] == 2 and values["t_rest"]["found"] == 0.5 and values["t_rest"]["within"] == 1.0
    assert lines[0].startswith("== 3. gradientsports corners 2:")


def test_point6_names_the_order_the_tracking_supports():
    actions = pd.DataFrame({"action_id": [0, 1], "period_id": [1, 1], "type_id": [0, 0], "time_seconds": [10.0, 11.0]})
    new_t = {0: 12.0, 1: 11.5}  # the retime inverts them
    yard = {}
    d = M.inversions(actions, new_t, yard, "idsse__X.parquet")
    (r,) = d.to_dict("records")
    assert (r["inversion_s"], r["evidence_a"], r["tracking_supports"]) == (0.5, "elastic", "time order")


def test_point8_first_possession_and_flight_frames():
    ev = events([pp(0, 9, before="corner_for"), pp(20, 29)])
    fr = pd.DataFrame({"frame_id": range(100), "is_ball": True, "stoppage_state": ["live"] * 60 + ["dead"] * 40})
    corner = pd.DataFrame({"bracket_state": ["ok"], "hi": [3.0], "t_rest": [2.5]})
    assert M.point8_row(ev, fr, corner, "1") == ("1", 100, 60, 10, 5.0)


def test_the_pipeline_runs_points_1_and_3(tmp_path):
    data = tmp_path / "data"
    write_raw(
        data / "raw", {("skillcorner", "1"): {"_events.parquet": events([pp(0, 10, after="corner_for"), pp(20, 30)])}}
    )
    root = tmp_path / "bucket"
    rel = "out/corner_kick_check.parquet"
    (root / "run-c" / rel).parent.mkdir(parents=True)
    pd.DataFrame(
        {"match": ["gradientsports__1.parquet"], "bracket_state": ["ok"], "t": [1.0], "t_rest": [1.1],
         "t_tf79": [np.nan], "t_tf79r": [np.nan], "t_elastic": [np.nan]}
    ).to_parquet(root / "run-c" / rel, index=False)  # fmt: skip
    sha = hashlib.sha256((root / "run-c" / rel).read_bytes()).hexdigest()
    declared = [{"bucket": "k/b", "run_key": "run-c", "path": rel, "sha256": sha, "root": str(root)}]
    out = run(
        "spec_r2_checks", tmp_path, data, ["--dataset", "stage", "--probe-dataset", "raw", "--points", "1,3"],
        env={"SILLY_KICKS_CAMPAIGN_INPUTS": json.dumps(declared)},
    )  # fmt: skip
    values = json.loads((out / "spec_r2_checks.json").read_text(encoding="utf-8"))
    assert values["point1"]["n_matches"] == 1 and values["point1"]["kinds"]["corner"]["after_only"] == 1
    assert values["point3"]["n_corners"] == 1 and "point6" not in values
