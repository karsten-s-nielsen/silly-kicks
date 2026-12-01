"""TF-46 chance quality: per-corner shots/goals/xG + per-feature aggregate."""

from __future__ import annotations

import numpy as np
import pandas as pd

from silly_kicks.corners import (
    CORNER_CHANCE_COLUMNS,
    aggregate_chance_quality_by_feature,
    compute_corner_chance_quality,
)

_SHOT = 11
_PASS = 0
_SUCCESS = 1
_FAIL = 0


def _corners():
    return pd.DataFrame(
        {
            "game_id": ["g1", "g1"],
            "corner_id": [0, 1],
            "period_id": [1, 1],
            "t_kick": [100.0, 200.0],
            "t_outcome": [106.0, 206.0],
        }
    )


def _actions():
    return pd.DataFrame(
        {
            "game_id": ["g1"] * 4,
            "period_id": [1, 1, 1, 1],
            "time_seconds": [101.0, 103.0, 150.0, 201.0],  # 2 in corner-0 window, 1 outside, 1 in corner-1
            "type_id": [_SHOT, _SHOT, _SHOT, _PASS],
            "result_id": [_SUCCESS, _FAIL, _FAIL, _SUCCESS],
            "xg": [0.5, 0.2, 0.9, np.nan],
        }
    )


def test_counts_and_xg_in_window():
    out = compute_corner_chance_quality(_corners(), _actions(), xg_column="xg")
    c0 = out[out["corner_id"] == 0].iloc[0]
    assert c0["n_shots"] == 2  # the shot at 150 is outside corner-0's [100,106] window
    assert c0["n_goals"] == 1
    assert c0["sum_xg"] == 0.7  # 0.5 + 0.2
    assert list(out.columns) == list(CORNER_CHANCE_COLUMNS)


def test_corner_with_no_shots_keeps_zero_row():
    out = compute_corner_chance_quality(_corners(), _actions(), xg_column="xg")
    c1 = out[out["corner_id"] == 1].iloc[0]  # only a pass in its window
    assert c1["n_shots"] == 0
    assert c1["n_goals"] == 0
    assert c1["sum_xg"] == 0.0


def test_missing_xg_column_raises():
    try:
        compute_corner_chance_quality(_corners(), _actions(), xg_column="post_shot_xg")
    except KeyError as e:
        assert "post_shot_xg" in str(e)
    else:
        raise AssertionError("expected KeyError")


def test_model_free_omits_xg_honest_nan():
    # No xg_column: n_shots/n_goals are model-free (always observed); sum_xg is honest-NaN, never 0.0.
    out = compute_corner_chance_quality(_corners(), _actions())
    assert out["n_shots"].notna().all() and out["n_goals"].notna().all()
    assert out["sum_xg"].isna().all()  # no xG injected -> honest NaN
    assert out["chance_quality_source"].isna().all()  # source records "no xg supplied"


def test_aggregate_by_feature_is_weighted_mean_not_ranking():
    quality = compute_corner_chance_quality(_corners(), _actions(), xg_column="xg")
    features = pd.DataFrame(
        {
            "game_id": ["g1", "g1"],
            "corner_id": [0, 1],
            "routine_feat_0": [1.0, 0.0],  # feature 0 loads entirely on corner 0 (xg 0.7)
            "routine_feat_1": [0.0, 1.0],  # feature 1 loads entirely on corner 1 (xg 0.0)
        }
    )
    out = aggregate_chance_quality_by_feature(features, quality)
    assert list(out["routine_feature"]) == ["routine_feat_0", "routine_feat_1"]
    f0 = out[out["routine_feature"] == "routine_feat_0"].iloc[0]
    f1 = out[out["routine_feature"] == "routine_feat_1"].iloc[0]
    assert f0["weighted_mean_sum_xg"] == 0.7  # only corner 0 weighted in
    assert f1["weighted_mean_sum_xg"] == 0.0  # only corner 1


def test_pure_does_not_mutate():
    corners, actions = _corners(), _actions()
    cb, ab = corners.copy(deep=True), actions.copy(deep=True)
    compute_corner_chance_quality(corners, actions, xg_column="xg")
    pd.testing.assert_frame_equal(corners, cb)
    pd.testing.assert_frame_equal(actions, ab)


def test_a_corner_without_a_kick_time_has_missing_counts():
    corners = _corners().assign(t_kick=[100.0, np.nan], t_outcome=[106.0, np.nan])
    out = compute_corner_chance_quality(corners, _actions(), xg_column="xg")
    gone = out[out["corner_id"] == 1].iloc[0]
    assert pd.isna(gone["n_shots"]) and pd.isna(gone["n_goals"]) and np.isnan(gone["sum_xg"])
    kept = out[out["corner_id"] == 0].iloc[0]
    assert (kept["n_shots"], kept["n_goals"]) == (2, 1)
    assert out.dtypes.astype(str).to_dict() == {k: str(v) for k, v in CORNER_CHANCE_COLUMNS.items()}


def test_aggregate_leaves_a_corner_without_a_window_out_of_the_mean():
    corners = _corners().assign(t_kick=[100.0, np.nan], t_outcome=[106.0, np.nan])
    quality = compute_corner_chance_quality(corners, _actions(), xg_column="xg")
    feats = pd.DataFrame({"game_id": ["g1", "g1"], "corner_id": [0, 1], "routine_feat_0": [1.0, 1.0]})
    row = aggregate_chance_quality_by_feature(feats, quality).iloc[0]
    assert row["n_corners_without_window"] == 1
    assert row["weight_sum"] == 1.0
    assert row["weighted_mean_n_shots"] == 2.0
    assert np.isclose(row["weighted_mean_sum_xg"], 0.7)
