"""TF-24 PR-A — GS tracking jersey->roster player-id resolution."""

from __future__ import annotations

import warnings

import pandas as pd
import pytest

from silly_kicks.tracking.gradientsports import (
    GradientsportsRosterReport,
    add_gradientsports_player_ids,
)

HOME, AWAY = 366, 51


def _roster() -> pd.DataFrame:
    # team.id is string in raw GS; player.id is string; positionGroupType literal "GK".
    return pd.DataFrame(
        {
            "team_id": ["366", "366", "51", "51"],
            "shirt_number": ["8", "1", "10", "1"],
            "player_id": [8342, 8326, 940, 12],
            "position_group_type": ["AM", "GK", "FW", "GK"],
        }
    )


def _jersey_frames() -> pd.DataFrame:
    # 1 frame: home #8 (outfield), home #1 (GK), away #10 (outfield), away #1 (GK), ball.
    base = dict(
        game_id=1,
        period_id=1,
        frame_id=1,
        time_seconds=0.0,
        frame_rate=30.0,
        z=0.0,
        speed_native=1.0,
        ball_state="alive",
    )
    rows = [
        {**base, "team_side": "home", "jersey_number": "8", "is_ball": False, "x_centered": 0.0, "y_centered": 0.0},
        {**base, "team_side": "home", "jersey_number": "1", "is_ball": False, "x_centered": -40.0, "y_centered": 0.0},
        {**base, "team_side": "away", "jersey_number": "10", "is_ball": False, "x_centered": 5.0, "y_centered": 2.0},
        {**base, "team_side": "away", "jersey_number": "1", "is_ball": False, "x_centered": 40.0, "y_centered": 0.0},
        {**base, "team_side": None, "jersey_number": None, "is_ball": True, "x_centered": 1.0, "y_centered": 1.0},
    ]
    return pd.DataFrame(rows)


class TestHappyPath:
    def test_join_and_dtypes(self):
        frames = _jersey_frames()
        out, report = add_gradientsports_player_ids(frames, _roster(), home_team_id=HOME, away_team_id=AWAY)

        assert out["player_id"].dtype == object
        assert out["team_id"].dtype == object
        assert out["is_goalkeeper"].dtype == bool
        # home #8 -> 8342, home #1 -> 8326, away #10 -> 940, away #1 -> 12, ball -> NA
        assert out.loc[0, "player_id"] == "8342" and out.loc[0, "team_id"] == str(HOME)
        assert out.loc[1, "player_id"] == "8326" and bool(out.loc[1, "is_goalkeeper"]) is True
        assert out.loc[2, "player_id"] == "940" and out.loc[2, "team_id"] == str(AWAY)
        assert pd.isna(out.loc[4, "player_id"]) and pd.isna(out.loc[4, "team_id"])
        assert bool(out.loc[0, "is_goalkeeper"]) is False
        assert isinstance(report, GradientsportsRosterReport)
        assert report.n_player_rows == 4 and report.n_matched == 4 and report.n_unmatched == 0
        assert report.n_duplicate_roster_keys == 0

    def test_does_not_mutate_input(self):
        frames = _jersey_frames()
        before = frames.copy()
        add_gradientsports_player_ids(frames, _roster(), home_team_id=HOME, away_team_id=AWAY)
        pd.testing.assert_frame_equal(frames, before)

    def test_row_count_preserved(self):
        frames = _jersey_frames()
        out, _ = add_gradientsports_player_ids(frames, _roster(), home_team_id=HOME, away_team_id=AWAY)
        assert len(out) == len(frames)

    def test_missing_required_columns_raise(self):
        with pytest.raises(ValueError, match="jersey_frames"):
            add_gradientsports_player_ids(
                pd.DataFrame({"is_ball": [True]}), _roster(), home_team_id=HOME, away_team_id=AWAY
            )
        with pytest.raises(ValueError, match="roster"):
            add_gradientsports_player_ids(
                _jersey_frames(), pd.DataFrame({"team_id": [1]}), home_team_id=HOME, away_team_id=AWAY
            )


class TestRowAlignment:
    """C2 guard: resolution must be positionally exact on shuffled, multi-frame input
    (the order-safe .map contract — a reorder would misalign every player_id)."""

    def test_per_row_correct_on_shuffled_input(self):
        frames = pd.concat([_jersey_frames(), _jersey_frames().assign(frame_id=2)], ignore_index=True)
        frames = frames.sample(frac=1.0, random_state=7).reset_index(drop=True)  # shuffle rows
        out, _ = add_gradientsports_player_ids(frames, _roster(), home_team_id=HOME, away_team_id=AWAY)
        # expected per-row id from (team_side, jersey) on the SHUFFLED frame, computed independently
        expected = {("home", "8"): 8342, ("home", "1"): 8326, ("away", "10"): 940, ("away", "1"): 12}
        for i in range(len(out)):
            if bool(out.loc[i, "is_ball"]):
                assert pd.isna(out.loc[i, "player_id"])
                continue
            want = expected[(out.loc[i, "team_side"], out.loc[i, "jersey_number"])]  # type: ignore[index]
            assert out.loc[i, "player_id"] == str(want), f"row {i} misaligned"


class TestKeyNormalization:
    def test_format_drift_still_matches(self):
        # roster shirt as zero-padded string + int-typed + whitespace; normalization is
        # str().strip()-only (reconciles whitespace + int-vs-string, NOT zero-padding).
        frames = _jersey_frames()
        roster = _roster()
        roster["shirt_number"] = ["08", "1", 10, " 1 "]  # mixed str/int/padded/space
        frames.loc[0, "jersey_number"] = " 8 "
        out, _ = add_gradientsports_player_ids(frames, roster, home_team_id=HOME, away_team_id=AWAY)
        assert out.loc[2, "player_id"] == "940"  # away "10" matches int-typed roster 10 -> "10"
        assert out.loc[3, "player_id"] == "12"  # away "1" matches whitespace roster " 1 " -> "1"


class TestRosterUniqueness:
    def test_duplicate_key_no_explosion_and_warns(self):
        frames = _jersey_frames()
        roster = _roster()
        # inject a duplicate (team_id, shirt_number) for home #8
        dup = pd.DataFrame(
            {"team_id": ["366"], "shirt_number": ["8"], "player_id": [9999], "position_group_type": ["AM"]}
        )
        roster = pd.concat([roster, dup], ignore_index=True)
        with pytest.warns(UserWarning, match="duplicate"):
            out, report = add_gradientsports_player_ids(frames, roster, home_team_id=HOME, away_team_id=AWAY)
        assert len(out) == len(frames)  # no left-join explosion
        assert report.n_duplicate_roster_keys == 1
        assert out.loc[0, "player_id"] == "8342"  # keep="first" -> original, not 9999


class TestGoalkeeper:
    def test_gk_vocab_drift_all_false_and_warns(self):
        frames = _jersey_frames()
        roster = _roster()
        roster["position_group_type"] = ["AM", "Goalkeeper", "FW", "Goalkeeper"]  # not literal "GK"
        with pytest.warns(UserWarning, match="no GK found"):
            out, _ = add_gradientsports_player_ids(frames, roster, home_team_id=HOME, away_team_id=AWAY)
        assert not out["is_goalkeeper"].any()  # pins the exact-"GK" literal

    def test_position_column_absent_all_false_and_warns(self):
        frames = _jersey_frames()
        roster = _roster().drop(columns=["position_group_type"])
        with pytest.warns(UserWarning, match="position_group_type"):
            out, _ = add_gradientsports_player_ids(frames, roster, home_team_id=HOME, away_team_id=AWAY)
        assert not out["is_goalkeeper"].any()


class TestUnmatchedAndDegenerate:
    def test_unmatched_jersey_is_na_not_zero(self):
        frames = _jersey_frames()
        frames.loc[0, "jersey_number"] = "99"  # no roster entry
        out, report = add_gradientsports_player_ids(frames, _roster(), home_team_id=HOME, away_team_id=AWAY)
        assert pd.isna(out.loc[0, "player_id"])  # NA, never 0
        assert (str(HOME), "99") in report.unmatched_jerseys
        assert report.n_unmatched == 1

    def test_degenerate_match_rate_warns(self):
        frames = _jersey_frames()
        # wrong team-id space: pass team ids that match nothing in the roster
        with pytest.warns(UserWarning, match="unmatched"):
            _out, report = add_gradientsports_player_ids(frames, _roster(), home_team_id=999, away_team_id=888)
        assert report.n_matched == 0

    def test_healthy_rate_no_degenerate_warning(self):
        frames = _jersey_frames()
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # any UserWarning -> failure
            add_gradientsports_player_ids(frames, _roster(), home_team_id=HOME, away_team_id=AWAY)


def test_reexported_from_tracking():
    import silly_kicks.tracking as tk

    assert hasattr(tk, "add_gradientsports_player_ids")
    assert hasattr(tk, "GradientsportsRosterReport")
    assert "add_gradientsports_player_ids" in tk.__all__
