"""TF-56 compute_positioning_gap + PositioningReport + summarize (spec sections 6/7)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.positioning import (
    PositioningParams,
    PositioningReport,
    compute_positioning_gap,
    summarize_positioning_gap,
)
from silly_kicks.positioning._report import POSITIONING_GAP_SOURCE_VALUES
from silly_kicks.typed_ids import require_typed_ids


def test_conserves_over_the_mixed_fixture(mixed_domain_frames, fitted_xt):
    samples, report = compute_positioning_gap(mixed_domain_frames, xt=fitted_xt)
    assert isinstance(report, PositioningReport)
    assert report.conserves()
    assert report.n_frames_scored + sum(report.drop_reasons.values()) == report.n_frames_in
    assert report.n_frames_in == len(samples)


def test_source_tokens_are_closed_and_per_condition(mixed_domain_frames, fitted_xt):
    samples, _ = compute_positioning_gap(mixed_domain_frames, xt=fitted_xt)
    assert set(samples["positioning_gap_source"]) <= set(POSITIONING_GAP_SOURCE_VALUES)

    by_frame = {
        (g, int(p), int(f)): s
        for g, p, f, s in zip(
            samples["game_id"],
            samples["period_id"],
            samples["frame_id"],
            samples["positioning_gap_source"],
            strict=True,
        )
    }
    assert by_frame[("1", 1, 1)] == "scored"
    assert by_frame[("1", 1, 2)] == "excluded_out_of_domain"  # ball far from the defended goal
    assert by_frame[("1", 1, 3)] == "excluded_not_two_teams"  # NOT folded into out_of_domain
    assert by_frame[("1", 1, 4)] == "velocity_unavailable"
    assert by_frame[("2", 1, 1)] == "unresolved_geometry"
    # A frame with a player row that has no position has no carrier (ADR-143 point 7), so no possession and no
    # known defending team: the row's team is missing, never a guess.
    nogeom = samples[(samples["game_id"] == "2") & (samples["frame_id"] == 1)]
    assert len(nogeom) == 1 and pd.isna(nogeom["team_id"].iloc[0])
    assert by_frame[("1", 1, 6)] == "degenerate_no_movable"


def test_an_incomplete_in_domain_frame_is_unresolved_geometry_not_out_of_domain(
    one_frame, fitted_xt, attacking_team_id
):
    """ADR-143 point 7: one attacker with no position, the defending team complete, the ball in domain.

    The blank row gives the frame no carrier, so no possession. That is missing geometry, not a football fact:
    ``unresolved_geometry`` with no defending team, never ``excluded_out_of_domain``.
    """
    complete, _ = compute_positioning_gap(one_frame, xt=fitted_xt)
    assert complete["positioning_gap_source"].tolist() == ["scored"]  # non-vacuity: the complete frame scores
    frame = one_frame.copy()
    attackers = frame.index[(frame["team_id"] == attacking_team_id) & ~frame["is_goalkeeper"].astype(bool)]
    frame.loc[attackers[-1], "x"] = np.nan  # one attacker, not the ball carrier's whole team
    samples, report = compute_positioning_gap(frame, xt=fitted_xt)
    assert samples["positioning_gap_source"].tolist() == ["unresolved_geometry"]
    assert pd.isna(samples["team_id"].iloc[0])
    assert report.drop_reasons == {"unresolved_geometry": 1}


def _at(frame: pd.DataFrame, frame_id: int, t: float, *, nobody: bool = False, no_ball: bool = False):
    """``frame`` again at another time: all of it, with no ball position, or an empty one (a ball, no position)."""
    frame = frame.assign(frame_id=frame_id, time_seconds=t)
    ball = frame["is_ball"].astype(bool)
    frame = frame[ball] if nobody else frame
    return frame.assign(x=frame["x"].mask(ball), y=frame["y"].mask(ball)) if nobody or no_ball else frame


def test_an_empty_frame_is_no_frame_to_sample(one_frame, fitted_xt):
    """The first frame of a second that holds something stands for the second; a second with none has no sample."""
    frames = pd.concat(
        [
            _at(one_frame, 100, 10.0, nobody=True),
            _at(one_frame, 101, 10.1),
            _at(one_frame, 110, 11.0, nobody=True),
            _at(one_frame, 111, 11.1, nobody=True),
        ],
        ignore_index=True,
    )
    samples, report = compute_positioning_gap(frames, xt=fitted_xt)
    assert (samples["frame_id"].unique().tolist(), report.n_frames_scored) == ([101], 1)
    every_frame, _ = compute_positioning_gap(frames, xt=fitted_xt, params=PositioningParams(sample_fps=0))
    assert every_frame["frame_id"].nunique() == 4


def test_a_frame_with_players_and_no_ball_position_stays_in_the_sample(one_frame, fitted_xt):
    frames = pd.concat([_at(one_frame, 100, 10.0, no_ball=True), _at(one_frame, 101, 10.1)], ignore_index=True)
    samples, report = compute_positioning_gap(frames, xt=fitted_xt)
    assert (samples["frame_id"].unique().tolist(), report.n_frames_scored) == ([100], 0)
    assert sum(report.drop_reasons.values()) == 1


def test_gap_ge_zero_and_honest_nan(mixed_domain_frames, fitted_xt):
    samples, _ = compute_positioning_gap(mixed_domain_frames, xt=fitted_xt)
    scored = samples[samples["positioning_gap_source"] == "scored"]
    dropped = samples[samples["positioning_gap_source"] != "scored"]
    assert (scored["positioning_gap"] >= 0.0).all()
    # Honest-NaN: every non-scored row has NaN gap (never a fabricated 0).
    assert dropped["positioning_gap"].isna().all()
    assert dropped["threat_actual"].isna().all()
    assert dropped["threat_optimum"].isna().all()


def test_scored_frame_has_a_positive_reachable_gap(mixed_domain_frames, fitted_xt):
    samples, _ = compute_positioning_gap(mixed_domain_frames, xt=fitted_xt)
    scored = samples[samples["positioning_gap_source"] == "scored"]
    assert len(scored) == 1
    assert float(scored["positioning_gap"].iloc[0]) > 0.0  # a real reachable reposition exists


def test_undeclared_missing_velocity_raises(one_frame, fitted_xt):
    broken = one_frame.drop(columns=["vx", "vy", "speed_source", "speed"])
    with pytest.raises(ValueError, match=r"vx|vy|velocit"):
        compute_positioning_gap(broken, xt=fitted_xt)


def test_declared_velocity_unavailable_is_counted_not_raised(one_frame, fitted_xt):
    declared = one_frame.copy()
    declared["speed_source"] = "unavailable"
    samples, report = compute_positioning_gap(declared, xt=fitted_xt)
    assert (samples["positioning_gap_source"] == "velocity_unavailable").all()
    assert report.drop_reasons.get("velocity_unavailable") == report.n_frames_in


def test_determinism_byte_identical_gap(mixed_domain_frames, fitted_xt):
    a, _ = compute_positioning_gap(mixed_domain_frames, xt=fitted_xt)
    b, _ = compute_positioning_gap(mixed_domain_frames, xt=fitted_xt)
    pd.testing.assert_series_equal(a["positioning_gap"], b["positioning_gap"])


def test_orientation_uses_goal_map_not_team_identity(mixed_domain_frames, fitted_xt):
    """Away-defending coherence: mirror the whole pitch (teams swap ends) and the scored gap must
    stay >= 0 and finite -- orientation is goal_map-driven, not keyed on team identity."""
    mirrored = mixed_domain_frames.copy()
    nonball = ~mirrored["is_ball"].astype(bool)
    # Point-reflect every position + the ball; velocities negate. Home now defends x=105.
    for col, flip in (("x", 105.0), ("y", 68.0)):
        mirrored[col] = np.where(mirrored[col].notna(), flip - mirrored[col], mirrored[col])
    for col in ("vx", "vy"):
        mirrored[col] = -mirrored[col]
    _ = nonball  # positions flipped for all rows incl. ball
    samples, report = compute_positioning_gap(mirrored, xt=fitted_xt)
    scored = samples[samples["positioning_gap_source"] == "scored"]
    assert report.conserves()
    assert len(scored) >= 1
    assert (scored["positioning_gap"] >= 0.0).all()
    assert np.isfinite(scored["positioning_gap"]).all()


def test_summarize_grain_and_mean_over_scored_only(mixed_domain_frames, fitted_xt):
    samples, _ = compute_positioning_gap(mixed_domain_frames, xt=fitted_xt)
    summary = summarize_positioning_gap(samples)
    assert {"game_id", "team_id", "mean_positioning_gap", "n_scored"} <= set(summary.columns)

    # The one scored frame is game 1, team 1 (home defending).
    row = summary[(summary["game_id"] == "1") & (summary["team_id"] == "1")].iloc[0]
    assert row["n_scored"] == 1
    scored_gap = float(samples.loc[samples["positioning_gap_source"] == "scored", "positioning_gap"].iloc[0])
    assert float(row["mean_positioning_gap"]) == pytest.approx(scored_gap)


@pytest.mark.parametrize("column", ["game_id", "team_id"])
def test_a_summary_with_no_id_in_a_column_is_in_the_one_id_form(mixed_domain_frames, fitted_xt, column):
    samples, _ = compute_positioning_gap(mixed_domain_frames, xt=fitted_xt)
    got = summarize_positioning_gap(samples.assign(**{column: None}))
    assert len(got) and got[column].isna().all()
    require_typed_ids("the summary goes back in", got)


def test_empty_frames_returns_empty_conserving(fitted_xt):
    empty = pd.DataFrame(
        columns=[
            "game_id",
            "period_id",
            "frame_id",
            "time_seconds",
            "team_id",
            "is_ball",
            "is_goalkeeper",
            "x",
            "y",
            "vx",
            "vy",
            "speed_source",
        ]
    )
    samples, report = compute_positioning_gap(empty, xt=fitted_xt)
    assert len(samples) == 0
    assert report.n_frames_in == 0 and report.conserves()


def test_positioning_gap_is_pure_no_mutation(mixed_domain_frames, fitted_xt):
    before = mixed_domain_frames.copy(deep=True)
    compute_positioning_gap(mixed_domain_frames, xt=fitted_xt)
    pd.testing.assert_frame_equal(mixed_domain_frames, before)


def test_a_category_team_id_gives_the_same_result_as_the_fixture_form(mixed_domain_frames, fitted_xt):
    # The library's frame schema holds ``team_id`` as ``category``; the fixture has an object column.
    assert mixed_domain_frames["team_id"].dtype != "category"  # non-vacuity: the fixture is the hiding form
    plain, plain_report = compute_positioning_gap(mixed_domain_frames, xt=fitted_xt)
    schema = mixed_domain_frames.copy()
    schema["team_id"] = schema["team_id"].astype("category")
    samples, report = compute_positioning_gap(schema, xt=fitted_xt)
    assert (plain["positioning_gap_source"] == "scored").any()  # non-vacuity: a frame reaches the scoring path
    pd.testing.assert_frame_equal(
        samples.reset_index(drop=True), plain.reset_index(drop=True), check_dtype=False, check_categorical=False
    )
    assert report == plain_report


_RELEASED_GAP = 3.8285714285714505  # the scored gap of `one_frame` and of frame (1, 1, 1) of the mixed fixture


def _blank(frame: pd.DataFrame, columns: tuple[str, ...], rows: pd.Series) -> pd.DataFrame:
    """``frame`` with ``columns`` missing in ``rows``."""
    mask = rows.fillna(False).to_numpy(dtype=bool)
    return frame.assign(**{c: frame[c].mask(mask) for c in columns})


@pytest.mark.parametrize(
    "players", [["10"], ["10", "11", "12", "13"]], ids=["one movable defender", "each movable defender"]
)
def test_a_movable_defender_with_no_velocity_gives_a_missing_gap(one_frame, fitted_xt, players):
    """A movable defender with a position and no velocity: the reach of a move is not known, so the frame is not
    scored. The source is `velocity_unavailable` (the gap needs a velocity that the frame does not hold), the gap is
    missing, `n_movable` keeps its count, and the report counts the frame under that reason. Fails with `scored` and
    a missing gap (4.159.0: the threat objective reads the velocity)."""
    complete, _ = compute_positioning_gap(one_frame, xt=fitted_xt)
    assert complete["positioning_gap_source"].tolist() == ["scored"]  # non-vacuity: with the velocity
    assert complete["positioning_gap"].iloc[0] == pytest.approx(_RELEASED_GAP, rel=1e-9)
    frame = _blank(one_frame, ("vx",), one_frame["player_id"].isin(players))
    samples, report = compute_positioning_gap(frame, xt=fitted_xt)
    assert samples["positioning_gap_source"].tolist() == ["velocity_unavailable"]
    assert samples[["positioning_gap", "threat_actual", "threat_optimum"]].isna().to_numpy().all()
    assert samples["n_movable"].tolist() == [4]
    assert report.drop_reasons == {"velocity_unavailable": 1}
    assert report.conserves()


def test_a_frame_whose_movable_defenders_all_have_a_velocity_keeps_its_result(mixed_domain_frames, fitted_xt):
    """Each frame of the mixed fixture whose movable defenders all have a velocity keeps its released source, and the
    scored frame keeps its released gap (4.159.0)."""
    samples, _ = compute_positioning_gap(mixed_domain_frames, xt=fitted_xt)
    got = {
        (g, int(p), int(f)): s
        for g, p, f, s in zip(
            samples["game_id"],
            samples["period_id"],
            samples["frame_id"],
            samples["positioning_gap_source"],
            strict=True,
        )
    }
    assert got == {
        ("1", 1, 1): "scored",
        ("1", 1, 2): "excluded_out_of_domain",
        ("1", 1, 3): "excluded_not_two_teams",
        ("1", 1, 4): "velocity_unavailable",
        ("1", 1, 6): "degenerate_no_movable",
        ("2", 1, 1): "unresolved_geometry",
    }
    scored = samples[samples["positioning_gap_source"] == "scored"]
    assert scored["positioning_gap"].tolist() == pytest.approx([_RELEASED_GAP], rel=1e-9)


def test_a_movable_defender_with_no_position_leaves_the_frame_unscored(one_frame, fitted_xt):
    """A movable defender with no position gives the frame no carrier (ADR-143 point 7), so the frame is
    `unresolved_geometry` with no defending team, and no search moves the other defenders. Since 4.159.0 a pin of
    that rule: the frame never reaches the reachability constraint."""
    frame = _blank(one_frame, ("x", "y"), one_frame["player_id"].eq("10"))
    samples, report = compute_positioning_gap(frame, xt=fitted_xt)
    assert samples["positioning_gap_source"].tolist() == ["unresolved_geometry"]
    assert pd.isna(samples["team_id"].iloc[0])
    assert report.drop_reasons == {"unresolved_geometry": 1}


@pytest.mark.parametrize("columns", [("x", "y"), ("x",)], ids=["no x and no y", "no x"])
def test_a_ball_with_no_position_gives_unresolved_geometry(one_frame, fitted_xt, columns):
    """A ball with no position: the frame's geometry is missing, so the frame is `unresolved_geometry`, not out of the
    domain. Fails with `excluded_out_of_domain` (4.159.0: a frame with no carrier and complete players)."""
    samples, report = compute_positioning_gap(_blank(one_frame, columns, one_frame["is_ball"]), xt=fitted_xt)
    assert samples["positioning_gap_source"].tolist() == ["unresolved_geometry"]
    assert pd.isna(samples["team_id"].iloc[0])
    assert report.drop_reasons == {"unresolved_geometry": 1}
