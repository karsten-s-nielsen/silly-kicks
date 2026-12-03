"""Unit tests for ``silly_kicks.spadl.orientation``.

Covers ``InputConvention``, ``to_spadl_ltr`` (per-convention dispatch + safety
properties), ``detect_input_convention`` (per-tier accuracy + ambiguous fallback),
and ``validate_input_convention`` (warn / raise / silent semantics).

End-to-end invariant tests against real provider fixtures live in
``tests/invariants/`` (PR-S22).
"""

from __future__ import annotations

import os
import warnings
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from silly_kicks.spadl.config import actiontype_id, field_length, field_width
from silly_kicks.spadl.orientation import (
    ABSOLUTE_FRAME_HOME_RIGHT,
    PER_PERIOD_ABSOLUTE,
    POSSESSION_PERSPECTIVE,
    InputConvention,
    detect_input_convention,
    to_spadl_ltr,
    validate_input_convention,
)

# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------

HOME = 100
AWAY = 200


def _two_team_actions(
    *,
    home_x: float = 90.0,
    away_x: float = 90.0,
    home_y: float = 50.0,
    away_y: float = 50.0,
    home_team_id: int | str = HOME,
    away_team_id: int | str = AWAY,
    period_id: int = 1,
) -> pd.DataFrame:
    """Two rows: one home, one away. Useful for verifying mirror behaviour per row."""
    return pd.DataFrame(
        [
            {
                "team_id": home_team_id,
                "period_id": period_id,
                "start_x": home_x,
                "start_y": home_y,
                "end_x": home_x + 5,
                "end_y": home_y,
            },
            {
                "team_id": away_team_id,
                "period_id": period_id,
                "start_x": away_x,
                "start_y": away_y,
                "end_x": away_x + 5,
                "end_y": away_y,
            },
        ]
    )


def _four_period_actions(
    *,
    home_p1_x: float,
    away_p1_x: float,
    home_p2_x: float,
    away_p2_x: float,
) -> pd.DataFrame:
    return pd.concat(
        [
            _two_team_actions(home_x=home_p1_x, away_x=away_p1_x, period_id=1),
            _two_team_actions(home_x=home_p2_x, away_x=away_p2_x, period_id=2),
        ],
        ignore_index=True,
    )


def _synthetic_shot_events(
    *,
    convention: str,
    n_per_group: int = 30,
    rng_seed: int = 42,
) -> pd.DataFrame:
    """Synthetic event set in one of three known conventions, x ∈ [0, 100]."""
    rng = np.random.default_rng(rng_seed)
    rows: list[dict[str, object]] = []
    if convention == "possession_perspective":
        for team in (HOME, AWAY):
            for period in (1, 2):
                for x in rng.uniform(60, 95, n_per_group):
                    rows.append({"game_id": 1, "team_id": team, "period_id": period, "start_x": x, "is_shot": True})
    elif convention == "absolute_no_switch":
        for period in (1, 2):
            for x in rng.uniform(60, 95, n_per_group):
                rows.append({"game_id": 1, "team_id": HOME, "period_id": period, "start_x": x, "is_shot": True})
            for x in rng.uniform(5, 40, n_per_group):
                rows.append({"game_id": 1, "team_id": AWAY, "period_id": period, "start_x": x, "is_shot": True})
    elif convention == "per_period_absolute":
        for x in rng.uniform(60, 95, n_per_group):
            rows.append({"game_id": 1, "team_id": HOME, "period_id": 1, "start_x": x, "is_shot": True})
        for x in rng.uniform(5, 40, n_per_group):
            rows.append({"game_id": 1, "team_id": AWAY, "period_id": 1, "start_x": x, "is_shot": True})
        for x in rng.uniform(5, 40, n_per_group):
            rows.append({"game_id": 1, "team_id": HOME, "period_id": 2, "start_x": x, "is_shot": True})
        for x in rng.uniform(60, 95, n_per_group):
            rows.append({"game_id": 1, "team_id": AWAY, "period_id": 2, "start_x": x, "is_shot": True})
    else:
        raise ValueError(convention)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# InputConvention enum
# ---------------------------------------------------------------------------


class TestInputConvention:
    def test_enum_has_three_values(self):
        assert {c.value for c in InputConvention} == {
            "possession_perspective",
            "absolute_frame_home_right",
            "per_period_absolute",
        }

    def test_module_level_aliases_match_enum(self):
        assert POSSESSION_PERSPECTIVE is InputConvention.POSSESSION_PERSPECTIVE
        assert ABSOLUTE_FRAME_HOME_RIGHT is InputConvention.ABSOLUTE_FRAME_HOME_RIGHT
        assert PER_PERIOD_ABSOLUTE is InputConvention.PER_PERIOD_ABSOLUTE

    def test_enum_is_str_subclass(self):
        # Allows "case == 'possession_perspective'" comparisons
        assert POSSESSION_PERSPECTIVE == "possession_perspective"


# ---------------------------------------------------------------------------
# to_spadl_ltr
# ---------------------------------------------------------------------------


class TestToSpadlLtrPossessionPerspective:
    def test_is_no_op_on_coords(self):
        actions = _two_team_actions(home_x=90, away_x=90, home_y=50, away_y=50)
        out = to_spadl_ltr(actions, input_convention=POSSESSION_PERSPECTIVE, home_team_id=HOME)
        # Both teams at high-x already, no change
        pd.testing.assert_frame_equal(out, actions)

    def test_returns_a_copy_not_the_same_object(self):
        actions = _two_team_actions()
        out = to_spadl_ltr(actions, input_convention=POSSESSION_PERSPECTIVE, home_team_id=HOME)
        assert out is not actions, "must return a copy to prevent caller mutation"


class TestToSpadlLtrAbsoluteFrame:
    def test_mirrors_away_team_x(self):
        # Absolute frame: home at x=90 (attacking right), away at x=10 (attacking left)
        actions = _two_team_actions(home_x=90, away_x=10, period_id=5)  # period 5, no type_id: the mirror stands
        out = to_spadl_ltr(actions, input_convention=ABSOLUTE_FRAME_HOME_RIGHT, home_team_id=HOME)
        assert out.loc[out["team_id"] == HOME, "start_x"].iloc[0] == pytest.approx(90.0)
        assert out.loc[out["team_id"] == AWAY, "start_x"].iloc[0] == pytest.approx(field_length - 10)

    def test_mirrors_away_team_y(self):
        actions = _two_team_actions(home_x=90, away_x=10).drop(columns="period_id").assign(type_id=0)
        out = to_spadl_ltr(actions, input_convention=ABSOLUTE_FRAME_HOME_RIGHT, home_team_id=HOME)
        assert out.loc[out["team_id"] == AWAY, "start_y"].iloc[0] == pytest.approx(field_width - 50)

    def test_mirrors_end_x_and_end_y(self):
        actions = _two_team_actions(home_x=90, away_x=10).assign(period_id=pd.array([1, None], "Int64"), type_id=0)
        out = to_spadl_ltr(actions, input_convention=ABSOLUTE_FRAME_HOME_RIGHT, home_team_id=HOME)
        # end_x was start_x + 5 = 15 for away; mirrored = 105 - 15 = 90
        assert out.loc[out["team_id"] == AWAY, "end_x"].iloc[0] == pytest.approx(field_length - 15)
        assert out.loc[out["team_id"] == AWAY, "end_y"].iloc[0] == pytest.approx(field_width - 50)

    def test_does_not_mutate_input(self):
        actions = _two_team_actions(period_id=5).drop(columns="start_x").assign(type_id=actiontype_id["shot"])
        actions_before = actions.copy()
        to_spadl_ltr(actions, input_convention=ABSOLUTE_FRAME_HOME_RIGHT, home_team_id=HOME)
        pd.testing.assert_frame_equal(actions, actions_before)

    def test_works_with_string_team_id_dfl_style(self):
        actions = _two_team_actions(
            home_x=90,
            away_x=10,
            home_team_id="DFL-CLU-HOME",
            away_team_id="DFL-CLU-AWAY",
        )
        out = to_spadl_ltr(
            actions,
            input_convention=ABSOLUTE_FRAME_HOME_RIGHT,
            home_team_id="DFL-CLU-HOME",
        )
        assert out.loc[out["team_id"] == "DFL-CLU-AWAY", "start_x"].iloc[0] == pytest.approx(field_length - 10)

    def test_no_away_rows_returns_unchanged_copy(self):
        # Edge case: only home team has actions
        actions = pd.DataFrame(
            [
                {
                    "team_id": HOME,
                    "period_id": 1,
                    "start_x": 90.0,
                    "start_y": 50.0,
                    "end_x": 95.0,
                    "end_y": 50.0,
                }
            ]
        )
        out = to_spadl_ltr(actions, input_convention=ABSOLUTE_FRAME_HOME_RIGHT, home_team_id=HOME)
        pd.testing.assert_frame_equal(out, actions)


class TestToSpadlLtrPerPeriod:
    def test_handles_halftime_switch(self):
        # Raw input (per-period absolute):
        #   P1: home at x=90 (attacking right), away at x=10 (attacking left)
        #   P2: home at x=10 (attacking left after switch), away at x=90 (attacking right)
        # After SPADL LTR (each team's actions oriented as if attacking right):
        #   P1: home stays at 90 (already LTR), away mirrors to 105-10=95
        #   P2: home mirrors to 105-10=95, away stays at 90
        # Net: ALL rows should land at high-x (> field_length/2 = 52.5)
        actions = _four_period_actions(home_p1_x=90, away_p1_x=10, home_p2_x=10, away_p2_x=90)
        flips = {1: True, 2: False}  # home attacks right in P1, left in P2
        out = to_spadl_ltr(
            actions,
            input_convention=PER_PERIOD_ABSOLUTE,
            home_team_id=HOME,
            home_attacks_right_per_period=flips,
        )
        # Invariant: after SPADL LTR, every team in every period attacks high-x.
        for _, row in out.iterrows():
            assert row["start_x"] > field_length / 2, (
                f"team={row['team_id']} period={row['period_id']} start_x={row['start_x']} should be > 52.5"
            )

    def test_per_period_handles_string_team_ids(self):
        actions = _four_period_actions(home_p1_x=90, away_p1_x=10, home_p2_x=10, away_p2_x=90)
        actions["team_id"] = actions["team_id"].map({HOME: "DFL-CLU-A", AWAY: "DFL-CLU-B"})
        flips = {1: True, 2: False}
        out = to_spadl_ltr(
            actions,
            input_convention=PER_PERIOD_ABSOLUTE,
            home_team_id="DFL-CLU-A",
            home_attacks_right_per_period=flips,
        )
        assert (out["start_x"] > field_length / 2).all()

    def test_handles_extra_time_periods(self):
        from silly_kicks.tracking.direction import home_attacks_right_per_period

        flips = home_attacks_right_per_period(
            home_team_start_left=True,
            home_team_start_left_extratime=False,
        )
        # P3 home attacks left (since home_team_start_left_extratime=False → False)
        rows = [
            {"team_id": HOME, "period_id": 3, "start_x": 10.0, "start_y": 50.0, "end_x": 15.0, "end_y": 50.0},
            {"team_id": AWAY, "period_id": 3, "start_x": 90.0, "start_y": 50.0, "end_x": 95.0, "end_y": 50.0},
        ]
        actions = pd.DataFrame(rows)
        out = to_spadl_ltr(
            actions,
            input_convention=PER_PERIOD_ABSOLUTE,
            home_team_id=HOME,
            home_attacks_right_per_period=flips,
        )
        # Both teams should now attack high-x in P3
        assert (out["start_x"] > 50).all(), out.to_dict("records")

    def test_requires_home_attacks_right_per_period(self):
        actions = _four_period_actions(home_p1_x=90, away_p1_x=10, home_p2_x=10, away_p2_x=90)
        with pytest.raises(ValueError, match="PER_PERIOD_ABSOLUTE requires"):
            to_spadl_ltr(actions, input_convention=PER_PERIOD_ABSOLUTE, home_team_id=HOME)

    def test_missing_period_raises(self):
        actions = _four_period_actions(home_p1_x=90, away_p1_x=10, home_p2_x=10, away_p2_x=90)
        with pytest.raises(ValueError, match="missing entries for periods"):
            to_spadl_ltr(
                actions,
                input_convention=PER_PERIOD_ABSOLUTE,
                home_team_id=HOME,
                home_attacks_right_per_period={1: True},  # missing P2
            )

    def test_does_not_mutate_input(self):
        actions = _four_period_actions(home_p1_x=90, away_p1_x=10, home_p2_x=10, away_p2_x=90)
        actions_before = actions.copy()
        to_spadl_ltr(
            actions,
            input_convention=PER_PERIOD_ABSOLUTE,
            home_team_id=HOME,
            home_attacks_right_per_period={1: True, 2: False},
        )
        pd.testing.assert_frame_equal(actions, actions_before)


# ---------------------------------------------------------------------------
# detect_input_convention
# ---------------------------------------------------------------------------


class TestDetectInputConvention:
    def test_detects_possession_perspective(self):
        events = _synthetic_shot_events(convention="possession_perspective", n_per_group=30)
        result = detect_input_convention(
            events,
            match_col="game_id",
            x_max=100,
            is_shot_col="is_shot",
        )
        assert result.convention is InputConvention.POSSESSION_PERSPECTIVE
        assert result.confidence == "high"

    def test_detects_absolute_no_switch(self):
        events = _synthetic_shot_events(convention="absolute_no_switch", n_per_group=30)
        result = detect_input_convention(
            events,
            match_col="game_id",
            x_max=100,
            is_shot_col="is_shot",
        )
        assert result.convention is InputConvention.ABSOLUTE_FRAME_HOME_RIGHT
        assert result.confidence == "high"

    def test_detects_per_period_absolute(self):
        events = _synthetic_shot_events(convention="per_period_absolute", n_per_group=30)
        result = detect_input_convention(
            events,
            match_col="game_id",
            x_max=100,
            is_shot_col="is_shot",
        )
        assert result.convention is InputConvention.PER_PERIOD_ABSOLUTE
        assert result.confidence == "high"

    def test_returns_ambiguous_on_too_few_shots(self):
        events = _synthetic_shot_events(convention="absolute_no_switch", n_per_group=2)
        result = detect_input_convention(
            events,
            match_col="game_id",
            x_max=100,
            is_shot_col="is_shot",
        )
        assert result.convention is None
        assert result.confidence in ("low", "ambiguous")

    def test_medium_confidence_on_5_to_9_shots(self):
        events = _synthetic_shot_events(convention="absolute_no_switch", n_per_group=7)
        result = detect_input_convention(
            events,
            match_col="game_id",
            x_max=100,
            is_shot_col="is_shot",
        )
        assert result.convention is InputConvention.ABSOLUTE_FRAME_HOME_RIGHT
        assert result.confidence == "medium"

    def test_high_confidence_requires_10_per_group(self):
        events_high = _synthetic_shot_events(convention="absolute_no_switch", n_per_group=10)
        result_high = detect_input_convention(
            events_high,
            match_col="game_id",
            x_max=100,
            is_shot_col="is_shot",
        )
        assert result_high.confidence == "high"

        events_just_under = _synthetic_shot_events(convention="absolute_no_switch", n_per_group=9)
        result_under = detect_input_convention(
            events_just_under,
            match_col="game_id",
            x_max=100,
            is_shot_col="is_shot",
        )
        assert result_under.confidence == "medium"

    def test_is_shot_col_filters(self):
        # Build events with shots clustered correctly but non-shots not
        rows = []
        rng = np.random.default_rng(0)
        # Shots: possession-perspective (both teams high)
        for team in (HOME, AWAY):
            for period in (1, 2):
                for x in rng.uniform(80, 95, 12):
                    rows.append({"game_id": 1, "team_id": team, "period_id": period, "start_x": x, "is_shot": True})
        # Non-shots: scattered noise
        for team in (HOME, AWAY):
            for period in (1, 2):
                for x in rng.uniform(0, 100, 50):
                    rows.append({"game_id": 1, "team_id": team, "period_id": period, "start_x": x, "is_shot": False})
        events = pd.DataFrame(rows)

        result_with_filter = detect_input_convention(
            events,
            match_col="game_id",
            x_max=100,
            is_shot_col="is_shot",
        )
        # Shots-only signal: clean possession_perspective
        assert result_with_filter.convention is InputConvention.POSSESSION_PERSPECTIVE

    def test_returns_low_when_fewer_than_2_reliable_groups(self):
        # Single (team, period) group with enough shots
        rows = [{"game_id": 1, "team_id": HOME, "period_id": 1, "start_x": 90.0, "is_shot": True}] * 10
        events = pd.DataFrame(rows)
        result = detect_input_convention(events, match_col="game_id", x_max=100, is_shot_col="is_shot")
        assert result.convention is None
        assert result.confidence == "low"

    def test_diagnostics_contain_groups(self):
        events = _synthetic_shot_events(convention="possession_perspective", n_per_group=30)
        result = detect_input_convention(
            events,
            match_col="game_id",
            x_max=100,
            is_shot_col="is_shot",
        )
        assert "groups" in result.diagnostics


# ---------------------------------------------------------------------------
# validate_input_convention
# ---------------------------------------------------------------------------


class TestValidateInputConvention:
    def test_warn_on_mismatch_default(self):
        events = _synthetic_shot_events(convention="per_period_absolute", n_per_group=30)
        with pytest.warns(UserWarning, match="declared=absolute_frame_home_right"):
            result = validate_input_convention(
                events,
                declared=ABSOLUTE_FRAME_HOME_RIGHT,
                match_col="game_id",
                x_max=100,
                is_shot_col="is_shot",
                on_mismatch="warn",
            )
        assert result.convention is InputConvention.PER_PERIOD_ABSOLUTE

    def test_raise_when_explicitly_requested(self):
        events = _synthetic_shot_events(convention="possession_perspective", n_per_group=30)
        with pytest.raises(ValueError, match="declared=absolute_frame_home_right"):
            validate_input_convention(
                events,
                declared=ABSOLUTE_FRAME_HOME_RIGHT,
                match_col="game_id",
                x_max=100,
                is_shot_col="is_shot",
                on_mismatch="raise",
            )

    def test_silent_when_match(self):
        events = _synthetic_shot_events(convention="absolute_no_switch", n_per_group=30)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = validate_input_convention(
                events,
                declared=ABSOLUTE_FRAME_HOME_RIGHT,
                match_col="game_id",
                x_max=100,
                is_shot_col="is_shot",
                on_mismatch="warn",
            )
        assert result.convention is InputConvention.ABSOLUTE_FRAME_HOME_RIGHT

    def test_silent_when_signal_too_weak(self):
        # 2 shots per group → ambiguous → defer silently
        events = _synthetic_shot_events(convention="possession_perspective", n_per_group=2)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = validate_input_convention(
                events,
                declared=ABSOLUTE_FRAME_HOME_RIGHT,
                match_col="game_id",
                x_max=100,
                is_shot_col="is_shot",
                on_mismatch="warn",
            )
        assert result.convention is None

    def test_silent_mode_suppresses_even_loud_mismatch(self):
        events = _synthetic_shot_events(convention="possession_perspective", n_per_group=30)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            validate_input_convention(
                events,
                declared=ABSOLUTE_FRAME_HOME_RIGHT,
                match_col="game_id",
                x_max=100,
                is_shot_col="is_shot",
                on_mismatch="silent",
            )

    def test_env_var_promotes_warn_to_raise(self):
        events = _synthetic_shot_events(convention="possession_perspective", n_per_group=30)
        with mock.patch.dict(os.environ, {"SILLY_KICKS_ASSERT_INVARIANTS": "1"}):
            with pytest.raises(ValueError, match="declared=absolute_frame_home_right"):
                # on_mismatch=None → resolves to "raise" under env var
                validate_input_convention(
                    events,
                    declared=ABSOLUTE_FRAME_HOME_RIGHT,
                    match_col="game_id",
                    x_max=100,
                    is_shot_col="is_shot",
                )

    def test_default_without_env_var_is_warn(self):
        events = _synthetic_shot_events(convention="possession_perspective", n_per_group=30)
        # Ensure the env var is not set
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SILLY_KICKS_ASSERT_INVARIANTS", None)
            with pytest.warns(UserWarning):
                validate_input_convention(
                    events,
                    declared=ABSOLUTE_FRAME_HOME_RIGHT,
                    match_col="game_id",
                    x_max=100,
                    is_shot_col="is_shot",
                )

    def test_requires_match_col_in_kwargs(self):
        events = _synthetic_shot_events(convention="possession_perspective", n_per_group=30)
        with pytest.raises(ValueError, match="'match_col' and 'x_max' must be"):
            validate_input_convention(
                events,
                declared=ABSOLUTE_FRAME_HOME_RIGHT,
                x_max=100,  # match_col missing
            )


# ---------------------------------------------------------------------------
# Rule 1 must require DISCRIMINATING evidence (Cycle B item 23 follow-up)
# ---------------------------------------------------------------------------


def _shot_rows(match, team, period, mean_x, n):
    return [
        {"game_id": match, "team_id": team, "period_id": period, "start_x": mean_x, "is_shot": True} for _ in range(n)
    ]


def test_rule1_does_not_fire_when_the_reliable_set_cannot_discriminate():
    """The measured Gradient Sports misfire (match 10502), reconstructed.

    Raw ball_x + 52.5, shots only: team 51 `P1 13.3 LOW -> P2 94.0 HIGH`, team 366
    `P1 95.8 HIGH -> P2 9.8 LOW`. Both teams shoot at opposite ends within a period and SWAP
    between periods -- textbook PER_PERIOD_ABSOLUTE, which is what `gradientsports.py` declares.

    The `>= min_shots_per_group_medium` filter drops both LOW groups (n=3), leaving an all-HIGH
    survivor set, and rule 1 concluded POSSESSION_PERSPECTIVE with confidence="medium" -- a
    CONFIDENTLY WRONG verdict on data whose true convention is unambiguous.

    The survivors are team 51 in P2 and team 366 in P1: **two distinct teams**, which is why a
    ">= 2 distinct teams" guard does NOT fix this and was measured not to. Under
    PER_PERIOD_ABSOLUTE those two observations are perfectly consistent -- each team swaps, and the
    pair that would reveal it is exactly the pair the filter removed. The evidence does not
    discriminate, so the rule must not conclude from it.
    """
    events = pd.DataFrame(
        _shot_rows(10502, 51, 1, 13.3, 3)  # LOW  -- dropped (n=3 < 5)
        + _shot_rows(10502, 51, 2, 94.0, 8)  # HIGH -- survives
        + _shot_rows(10502, 366, 1, 95.8, 7)  # HIGH -- survives
        + _shot_rows(10502, 366, 2, 9.8, 3)  # LOW  -- dropped (n=3 < 5)
    )

    result = detect_input_convention(events, match_col="game_id", x_max=105.0, is_shot_col="is_shot")

    assert result.convention is not InputConvention.POSSESSION_PERSPECTIVE, (
        f"rule 1 fired on evidence that cannot distinguish possession_perspective from "
        f"per_period_absolute: {result.diagnostics}. The two surviving groups are different teams "
        f"in DIFFERENT periods, which per_period_absolute produces just as readily."
    )
    assert result.convention is None, (
        f"expected a deferral (ambiguous), got {result.convention}. `validate_input_convention` "
        f"treats None as 'defer to the caller's declared convention', which is the safe answer "
        f"when the sample cannot discriminate."
    )


def test_rule1_still_fires_when_a_team_spans_two_periods():
    """NON-VACUITY, clause (b). One team reliable in BOTH periods and high in both is impossible
    under per_period_absolute (it would swap), so the evidence discriminates and rule 1 must fire.

    Without this, blocking rule 1 unconditionally would satisfy the test above.
    """
    events = pd.DataFrame(
        _shot_rows(1, "A", 1, 95.0, 6) + _shot_rows(1, "A", 2, 93.0, 6) + _shot_rows(1, "B", 1, 96.0, 6)
    )

    result = detect_input_convention(events, match_col="game_id", x_max=105.0, is_shot_col="is_shot")

    assert result.convention is InputConvention.POSSESSION_PERSPECTIVE, result.diagnostics


def test_rule1_still_fires_when_two_teams_share_a_period():
    """NON-VACUITY, clause (a). Two teams reliable in the SAME period, both high, is impossible
    under per_period_absolute -- within one period they attack OPPOSITE ends."""
    events = pd.DataFrame(_shot_rows(1, "A", 1, 95.0, 6) + _shot_rows(1, "B", 1, 96.0, 6))

    result = detect_input_convention(events, match_col="game_id", x_max=105.0, is_shot_col="is_shot")

    assert result.convention is InputConvention.POSSESSION_PERSPECTIVE, result.diagnostics


@pytest.mark.parametrize("convention", [ABSOLUTE_FRAME_HOME_RIGHT, PER_PERIOD_ABSOLUTE])
@pytest.mark.parametrize("ids", [(HOME, AWAY, str), (2**53 + 1, 2**53, int)])  # the big ids share one float
@pytest.mark.parametrize(("turned", "first"), [(False, 11.0), (True, 94.0)])
def test_a_shoot_out_faces_its_roles_on_both_mirror_paths(convention, ids, turned, first):
    """A shoot-out faces its roles by type on both mirror paths (ADR-138); a period turned by team keeps its mirror."""
    home, away, spell = ids
    kick, keeper = (11.0, 1.0) if turned else (94.0, 104.0)  # the away kick and the home keeper, raw
    rows = [(4, home, "pass", 30.0), (4, away, "pass", 30.0), (5, home, "pass", 94.0), (5, home, "shot", 94.0)]
    rows += [(5, away, "keeper_save", 104.0), (5, home, "keeper_claim", keeper), (5, away, "shot_penalty", kick)]
    rows += [(5, spell(away), "pass", kick), (5, home, "pass", kick), (5, home, "shot", np.nan)]
    actions = pd.DataFrame(rows, columns=["period_id", "team_id", "type_id", "start_x"]).assign(
        start_y=30.0, end_y=30.0
    )
    actions = actions.assign(type_id=actions["type_id"].map(actiontype_id), end_x=actions["start_x"])
    flags = {4: True, 5: True}
    out = to_spadl_ltr(actions, input_convention=convention, home_team_id=home, home_attacks_right_per_period=flags)
    np.testing.assert_array_equal(out["start_x"], [30.0, 75.0, first, 94.0, 1.0, 1.0, 94.0, 94.0, 11.0, np.nan])
