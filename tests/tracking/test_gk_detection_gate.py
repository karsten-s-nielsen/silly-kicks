"""The keeper outputs of ``add_gk_influence`` and of rest defense: a keeper whom no camera saw
(``visibility`` False on a detection-aware provider) gives the value of their place and a true mark, and a
seen one gives the same value and a false mark (ADR-109). The verdicts of the wrapper stand in
test_detection_aware_visibility.py.

Not ``@e2e``: the committed slims are in-repo. The SkillCorner slim's detection flag was not
preserved (all-null), so ``load_provider_frames`` fills present rows as detected (True); these tests
flip the DEFENDING keeper's flag to exercise the undetected path.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.id_compat import ids_match
from tests.tracking._goal_map_helpers import goal_map_like_home_team_id
from tests.tracking._provider_inputs import SLIM_DIR, load_provider_frames, synthesize_actions

_HAS_SKILLCORNER = (SLIM_DIR / "skillcorner_slim.parquet").exists()
pytestmark = pytest.mark.skipif(not _HAS_SKILLCORNER, reason="skillcorner slim fixture not committed")

_GI_COLS = (
    "gk_pitch_control_share_weighted",
    "gk_reachable_area_m2",
    "gk_closing_time_min_s__six_yard_box",
    "gk_closing_time_mean_s__six_yard_box",
)


def _prepare_skillcorner(fitted_xt):
    from silly_kicks.tracking import play_left_to_right
    from silly_kicks.tracking.preprocess import derive_velocities, smooth_frames

    frames = load_provider_frames("skillcorner")
    if "vx" not in frames.columns:
        frames = derive_velocities(smooth_frames(frames))
    home_team_id = frames[~frames["is_ball"].astype(bool)]["team_id"].value_counts().index[0]
    frames = play_left_to_right(frames, home_team_id=home_team_id)
    actions = synthesize_actions(frames)
    return actions, frames, home_team_id, fitted_xt


def _set_all_keepers_visibility(frames: pd.DataFrame, value) -> pd.DataFrame:
    out = frames.copy()
    gk = out["is_goalkeeper"].astype("boolean").fillna(False).to_numpy()
    out.loc[gk, "visibility"] = value
    return out


_GI_MARK = "gk_influence_reads_estimate"


def _influence(fitted_xt, hide=None):
    """``add_gk_influence`` on the SkillCorner slim: ``hide`` is the player whose rows become estimates, or ``"all"``
    for each keeper. Returns the actions, the frames, the goal map and the enriched table."""
    from silly_kicks.tracking.features import add_gk_influence

    actions, frames, home, xt = _prepare_skillcorner(fitted_xt)
    frames = _set_all_keepers_visibility(frames, hide != "all")
    if hide is not None and hide != "all":
        frames.loc[ids_match(frames["player_id"], hide).to_numpy(), "visibility"] = False
    goal_map = goal_map_like_home_team_id(frames, home)
    return actions, frames, goal_map, add_gk_influence(actions, frames, xt, goal_map=goal_map)


def test_the_influence_of_an_estimated_keeper_is_the_one_of_their_place_with_a_mark(fitted_xt):
    """The places are the same in both tables, so the values are too. The mark alone says that nobody saw them."""
    *_, seen = _influence(fitted_xt)
    *_, estimated = _influence(fitted_xt, "all")
    pd.testing.assert_frame_equal(seen.drop(columns=_GI_MARK), estimated.drop(columns=_GI_MARK))
    value = seen[list(_GI_COLS)].notna().any(axis=1)
    assert value.any()
    assert seen[_GI_MARK].dtype == "boolean" == estimated[_GI_MARK].dtype
    assert seen[_GI_MARK].notna().tolist() == value.tolist() == estimated[_GI_MARK].notna().tolist()
    assert not seen[_GI_MARK][value].any() and estimated[_GI_MARK][value].all()


def test_one_estimated_keeper_marks_the_actions_against_them_alone(fitted_xt):
    actions, frames, _, seen = _influence(fitted_xt)
    keepers = frames[frames["is_goalkeeper"].astype("boolean").fillna(False)].dropna(subset=["player_id"])
    target = keepers.iloc[0]
    *_, one = _influence(fitted_xt, target["player_id"])
    marked = one[_GI_MARK].fillna(False).astype(bool)
    against = ~ids_match(actions["team_id"], target["team_id"]).to_numpy()
    assert marked.any() and not marked[~against].any()
    pd.testing.assert_frame_equal(seen.drop(columns=_GI_MARK), one.drop(columns=_GI_MARK))


def test_the_series_and_the_feature_give_the_mark_of_the_column(fitted_xt):
    """The Series needs no xT. The feature is a number: 1.0, 0.0 or missing."""
    from silly_kicks.tracking.features import gk_closing_time_min_s, gk_influence_reads_estimate, gk_influence_xfns

    actions, frames, goal_map, out = _influence(fitted_xt, "all")
    mark = out[_GI_MARK]
    pd.testing.assert_series_equal(gk_influence_reads_estimate(actions, frames, goal_map=goal_map), mark)
    closing = gk_closing_time_min_s(actions, frames, goal_map=goal_map)
    np.testing.assert_array_equal(closing, out["gk_closing_time_min_s__six_yard_box"])
    feature = gk_influence_xfns(fitted_xt, goal_map=goal_map)[0]([actions] * 3, frames)[f"{_GI_MARK}_a0"]
    assert feature.dtype == "float64"
    np.testing.assert_array_equal(feature, mark.astype("float64"))


# --- the keeper columns of rest defense ------------------------------------------------------------

_RD_GK_COLS = (
    "rd_gk_line_height",
    "rd_gk_to_line_distance",
    "rd_danger_behind_line_gk",
    "rd_gk_coverage_behind_line",
    "rd_gk_reachable_coverage_m2",
    "rd_num_superiority_gk",
    "rd_zone_occupancy",
)
_RD_MARK = "rd_gk_reads_estimate"


def _restdefense(keeper_visible, provider="skillcorner", change=lambda frames, keepers: frames):
    from silly_kicks.restdefense._compute import compute_rest_defense
    from tests.restdefense._fixtures import make_fitted_xt, make_rest_defense_fixture

    actions, frames = make_rest_defense_fixture()
    frames = frames.copy()
    frames["source_provider"] = pd.Series([provider] * len(frames), dtype="object")
    frames["visibility"] = True
    gk = frames["is_goalkeeper"].astype("boolean").fillna(False).to_numpy()
    frames.loc[gk, "visibility"] = keeper_visible
    frames = change(frames, gk)
    samples, report = compute_rest_defense(actions, frames, xt=make_fitted_xt())
    return samples, report


@pytest.mark.parametrize("provider", ["gradientsports", "skillcorner"])
def test_an_estimated_keeper_gives_the_row_of_their_place_with_a_mark(provider):
    seen, _ = _restdefense(True, provider)
    estimated, _ = _restdefense(False, provider)
    pd.testing.assert_frame_equal(seen.drop(columns=_RD_MARK), estimated.drop(columns=_RD_MARK))
    scored = seen["rd_geometry_source"] == "resolved"
    assert scored.any() and seen.loc[scored, list(_RD_GK_COLS)].notna().all(axis=None)
    assert seen[_RD_MARK].dtype == "boolean" == estimated[_RD_MARK].dtype
    assert not seen[_RD_MARK][scored].any() and estimated[_RD_MARK][scored].all()


@pytest.mark.parametrize("case", ["no row", "no place", "two"])
def test_no_place_of_a_keeper_gives_no_value_and_no_mark(case):
    """The columns that read no keeper keep their values. A frame with no sample keeps its keepers, so each team has an
    end of its own."""

    def change(frames, keepers):
        keepers = keepers & (frames["frame_id"] != 103)
        if case == "no row":
            return frames[~keepers].reset_index(drop=True)
        if case == "two":
            return pd.concat([frames, frames[keepers].assign(player_id=lambda k: k["player_id"] + 900, y=30.0)])
        frames.loc[keepers, ["x", "y"]] = np.nan
        return frames

    seen, _ = _restdefense(True)
    none, _ = _restdefense(True, change=change)
    assert none[[*_RD_GK_COLS, _RD_MARK]].isna().all(axis=None)
    pd.testing.assert_series_equal(seen["rd_num_superiority"], none["rd_num_superiority"])
    assert none["rd_num_superiority"].notna().any()


def test_a_keeper_at_the_limit_of_the_provider_keeps_the_place_and_the_mark():
    """Gradient Sports holds a keeper at 27.5 m from the goal line (ADR-083): the depth is a lower bound."""

    def change(frames, keepers):
        frames.loc[keepers, "x"] = np.where(frames.loc[keepers, "x"] < 52.5, 27.5, 77.5)
        return frames

    out, _ = _restdefense(False, "gradientsports", change)
    assert set(out["rd_gk_line_height"].dropna()) == {27.5} and out[_RD_MARK].dropna().all()


def test_the_report_of_rest_defense_counts_each_frame_with_an_estimated_keeper():
    _, report = _restdefense(False)
    assert report.n_frames_scored + sum(report.drop_reasons.values()) == report.n_frames_in
