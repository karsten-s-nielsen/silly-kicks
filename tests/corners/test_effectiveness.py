"""TF-46 chance quality: per-corner shots/goals/xG + per-feature aggregate."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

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
    with pytest.raises(KeyError, match=r"post_shot_xg.*add_xg"):
        compute_corner_chance_quality(_corners(), _actions(), xg_column="post_shot_xg")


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


def test_a_shot_with_no_xg_makes_the_sum_of_its_corner_unknown():
    actions = _actions()
    actions.loc[1, "xg"] = np.nan  # the second shot of corner 0
    out = compute_corner_chance_quality(_corners(), actions, xg_column="xg")
    assert out["n_shots"].tolist() == [2, 0]
    assert np.isnan(out.loc[0, "sum_xg"]) and out.loc[1, "sum_xg"] == 0.0


def test_a_corner_with_an_unknown_metric_stays_out_of_the_mean_of_that_metric():
    quality = compute_corner_chance_quality(_corners(), _actions(), xg_column="xg")
    quality.loc[1, "sum_xg"] = np.nan
    features = _corners()[["game_id", "corner_id"]].assign(routine_feat_0=[1.0, 3.0])
    out = aggregate_chance_quality_by_feature(features, quality).iloc[0]
    assert (out["weighted_mean_n_shots"], out["weighted_mean_sum_xg"]) == (0.5, 0.7)


def test_pure_does_not_mutate():
    corners, actions = _corners(), _actions()
    cb, ab = corners.copy(deep=True), actions.copy(deep=True)
    compute_corner_chance_quality(corners, actions, xg_column="xg")
    pd.testing.assert_frame_equal(corners, cb)
    pd.testing.assert_frame_equal(actions, ab)


def test_a_shot_of_another_game_counts_for_no_corner():
    # a corner counts the shots of its own game: in a two-game table each corner keeps the counts of its game alone;
    # the ids compare by canonical value (ADR-019): game 7 as a number in one table and as text in the other is one game
    one = compute_corner_chance_quality(_corners(), _actions(), xg_column="xg")
    both = pd.concat([_actions(), _actions().assign(game_id="g2")], ignore_index=True)
    pd.testing.assert_frame_equal(compute_corner_chance_quality(_corners(), both, xg_column="xg"), one)
    mixed = compute_corner_chance_quality(_corners().assign(game_id=7), _actions().assign(game_id="7"), xg_column="xg")
    pd.testing.assert_frame_equal(mixed.drop(columns="game_id"), one.drop(columns="game_id"))


def test_a_missing_game_id_matches_no_game():
    """Guards the game ids read once: a missing game id matches no game (ADR-003), for a corner and for an
    action."""
    corners = _corners().astype({"game_id": object})
    corners.loc[0, "game_id"] = None
    out = compute_corner_chance_quality(corners, _actions(), xg_column="xg")
    assert (out.loc[0, "n_shots"], out.loc[0, "n_goals"]) == (0, 0)  # corner 0 has no game: no shot is of its game
    actions = _actions().astype({"game_id": object})
    actions.loc[0, "game_id"] = None  # the goal at 101 s has no game
    out = compute_corner_chance_quality(_corners(), actions, xg_column="xg")
    assert (out.loc[0, "n_shots"], out.loc[0, "n_goals"]) == (1, 0)  # the shot at 103 s alone


@pytest.mark.parametrize(
    ("times", "n_shots", "n_goals", "sum_xg"),
    [
        ([101.0, np.nan, 105.0, 201.0], 3, 1, 1.6),  # the shot with no time is before the end of the window
        ([101.0, np.nan, 150.0, 201.0], pd.NA, 1, np.nan),  # it can be in the window, and it is no goal
        ([90.0, np.nan, 150.0, 201.0], pd.NA, 0, np.nan),
        ([120.0, np.nan, 150.0, 201.0], 0, 0, 0.0),
    ],
)
def test_a_shot_with_no_time_can_be_in_the_window_of_a_corner(times, n_shots, n_goals, sum_xg):
    out = compute_corner_chance_quality(_corners(), _actions().assign(time_seconds=times), xg_column="xg").iloc[0]
    assert out["n_shots"] is pd.NA if n_shots is pd.NA else out["n_shots"] == n_shots
    assert out["n_goals"] == n_goals
    assert out["sum_xg"] == pytest.approx(sum_xg, nan_ok=True)
