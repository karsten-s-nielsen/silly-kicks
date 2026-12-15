"""Unit tests for silly_kicks.tracking.gradientsports.convert_to_frames."""

import warnings
from pathlib import Path

import pandas as pd
import pytest

from silly_kicks.tracking.gradientsports import convert_to_frames
from silly_kicks.tracking.schema import (
    GRADIENTSPORTS_TRACKING_FRAMES_COLUMNS,
    TRACKING_CONSTRAINTS,
    TrackingConversionReport,
)

FIXTURE_DIR = Path(__file__).resolve().parent / "datasets" / "tracking" / "gradientsports"
TINY = pd.read_parquet(FIXTURE_DIR / "tiny.parquet")
MEDIUM = pd.read_parquet(FIXTURE_DIR / "medium_halftime.parquet")


def test_tiny_output_columns_match_schema():
    frames, _ = convert_to_frames(TINY, home_team_id=100, home_team_start_left=True)
    assert set(frames.columns) == set(GRADIENTSPORTS_TRACKING_FRAMES_COLUMNS)


def test_tiny_player_id_int64_team_id_category():
    # F1b (ADR-106): player_id stays nullable Int64 (dynamic post-build); team_id → category.
    frames, _ = convert_to_frames(TINY, home_team_id=100, home_team_start_left=True)
    assert str(frames["player_id"].dtype) == "Int64"
    assert str(frames["team_id"].dtype) == "category"


def test_tiny_ball_rows_have_nan_player_id():
    frames, _ = convert_to_frames(TINY, home_team_id=100, home_team_start_left=True)
    ball = frames[frames["is_ball"]]
    assert ball["player_id"].isna().all()
    assert ball["team_id"].isna().all()


def test_tiny_coordinate_bounds():
    frames, _ = convert_to_frames(TINY, home_team_id=100, home_team_start_left=True)
    lo_x, hi_x = TRACKING_CONSTRAINTS["x"]
    assert frames["x"].between(lo_x, hi_x).all()


def _convert_and_record(raw, **flags):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        frames, _ = convert_to_frames(raw, home_team_id=100, output_convention="absolute_frame", **flags)
    disagreements = [str(w.message) for w in caught if "the goalkeeper check disagrees" in str(w.message)]
    return frames, disagreements


def test_a_flag_that_agrees_with_the_keepers_gives_positions_and_no_warning():
    frames, disagreements = _convert_and_record(TINY, home_team_start_left=True)
    assert disagreements == []
    assert frames["x"].notna().all()
    assert frames["y"].notna().all()


def test_a_flag_that_the_keepers_disagree_with_gives_missing_positions_a_warning_and_every_row():
    # The owner's decision of 2026-12-13 03:23 EST (ADR-142; ADR-035's status line): the goalkeeper check
    # detects and does not correct. With no event records the adapter cannot tell a wrong flag from player
    # lists given under the wrong teams, and a reflection is wrong for the second.
    right, _ = _convert_and_record(TINY, home_team_start_left=True)
    wrong, disagreements = _convert_and_record(TINY, home_team_start_left=False)
    assert len(disagreements) == 1
    assert "game=10501 period=1:" in disagreements[0]
    assert "the home goalkeeper's median x is" in disagreements[0]
    assert len(wrong) == len(right)
    keys = ["period_id", "frame_id", "player_id", "team_id", "is_ball", "is_goalkeeper"]
    pd.testing.assert_frame_equal(wrong[keys], right[keys])
    assert wrong["x"].isna().all()
    assert wrong["y"].isna().all()
    assert wrong["team_attacking_direction"].isna().all()
    pd.testing.assert_series_equal(wrong["z"], right["z"])
    assert right["team_attacking_direction"].notna().any()


def test_the_medium_fixture_keeps_the_ends_by_design_so_its_period_2_has_no_position():
    # medium_halftime.parquet keeps each keeper at one end in both periods on purpose (ADR-028 spec D5;
    # tests/tracking/_provider_inputs.py states it). Under home_team_start_left=True the flag says the teams switch
    # ends, so the keeper check disagrees in period 2: until 4.155.0 the adapter reflected it without a word; now the
    # period keeps its rows with no position and one warning (ADR-142). Period 1 agrees and keeps its positions.
    frames, disagreements = _convert_and_record(MEDIUM, home_team_start_left=True)
    assert len(frames) == len(MEDIUM)
    assert len(disagreements) == 1 and "period=2:" in disagreements[0]
    p1, p2 = frames[frames["period_id"] == 1], frames[frames["period_id"] == 2]
    assert p1["x"].notna().all() and p1["y"].notna().all()
    assert len(p2) == 20_700
    assert p2["x"].isna().all() and p2["y"].isna().all() and p2["team_attacking_direction"].isna().all()


def test_the_extra_time_flag_reaches_period_3():
    # Period 3 is a copy of period 2's first rows, so one extra-time flag agrees with its keepers and the
    # other does not: the flag decides which period-3 rows keep their positions.
    medium_with_et = MEDIUM.copy()
    et_rows = medium_with_et[medium_with_et["period_id"] == 2].head(60).copy()
    et_rows["period_id"] = 3
    medium_with_et = pd.concat([medium_with_et, et_rows], ignore_index=True)
    agrees, _ = _convert_and_record(medium_with_et, home_team_start_left=True, home_team_start_left_extratime=True)
    disagrees, messages = _convert_and_record(
        medium_with_et, home_team_start_left=True, home_team_start_left_extratime=False
    )
    p3_agrees = agrees[agrees["period_id"] == 3]
    p3_disagrees = disagrees[disagrees["period_id"] == 3]
    assert len(p3_agrees) == len(p3_disagrees) == 60
    assert p3_agrees["x"].between(0, 105).all()
    assert p3_disagrees["x"].isna().all()
    assert any("period=3:" in m for m in messages)


def test_extratime_flag_required_when_period3_present():
    medium_with_et = MEDIUM.copy()
    et_rows = medium_with_et[medium_with_et["period_id"] == 2].head(60).copy()
    et_rows["period_id"] = 3
    medium_with_et = pd.concat([medium_with_et, et_rows], ignore_index=True)
    with pytest.raises(ValueError, match="home_team_start_left_extratime"):
        convert_to_frames(
            medium_with_et,
            home_team_id=100,
            home_team_start_left=True,
        )


def test_report_provider_is_gradientsports():
    _, report = convert_to_frames(TINY, home_team_id=100, home_team_start_left=True)
    assert isinstance(report, TrackingConversionReport)
    assert report.provider == "gradientsports"
