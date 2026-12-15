"""Direct unit tests for the shared adapter orientation tail (TF-23b, ADR-035)."""

import pandas as pd
import pytest

from silly_kicks.tracking import (
    GoalkeeperClampWarning,
    OrientationDisagreementWarning,
    OrientationUnresolvedWarning,
    direction,
)


def _raw(period, team, player, isgk, isball, x, y):
    return {
        "game_id": "g1",
        "period_id": period,
        "frame_id": period * 10,
        "is_ball": isball,
        "is_goalkeeper": isgk,
        "team_id": team,
        "player_id": player,
        "x": x,
        "y": y,
    }


def _p1_frame():
    # home GK deep at low x (=20); home attacks right under home_team_start_left=True.
    return pd.DataFrame(
        [
            _raw(1, "H", "hgk", True, False, 20.0, 34.0),
            _raw(1, "A", "agk", True, False, 85.0, 34.0),
            _raw(1, None, None, False, True, 50.0, 34.0),
        ]
    )


def test_finalize_correct_flag_labels_and_noop():
    out = direction.finalize_orientation(
        _p1_frame(),
        home_team_id="H",
        home_team_start_left=True,
        home_team_start_left_extratime=None,
        source="test",
    )
    hgk = out[(out.period_id == 1) & (out.player_id == "hgk")].iloc[0]
    assert hgk.x == pytest.approx(20.0)  # correct flag => no flip, no backstop
    assert hgk.team_attacking_direction == "ltr"  # period-gated label


def test_finalize_does_not_mutate_input():
    df = _p1_frame()
    before = df.copy(deep=True)
    direction.finalize_orientation(
        df,
        home_team_id="H",
        home_team_start_left=True,
        home_team_start_left_extratime=None,
        source="test",
    )
    pd.testing.assert_frame_equal(df, before)  # copy-at-entry: input untouched


def test_finalize_wrong_et_flag_self_corrects():
    df = pd.DataFrame(
        [
            _raw(3, "H", "hgk", True, False, 20.0, 34.0),  # raw: home GK deep at low x
            _raw(3, "A", "agk", True, False, 85.0, 34.0),
        ]
    )
    # extratime=False flips P3 (home GK -> x=85); the geometric backstop restores it to low x.
    out = direction.finalize_orientation(
        df,
        home_team_id="H",
        home_team_start_left=True,
        home_team_start_left_extratime=False,
        source="test",
    )
    assert out[(out.period_id == 3) & (out.player_id == "hgk")].iloc[0].x == pytest.approx(20.0)


def test_finalize_wrong_et_flag_with_blank_policy_gives_missing_positions():
    # on_disagreement="blank" (the Gradient Sports adapter, ADR-142) reaches the geometric check: the period
    # that the flag mis-orients keeps its rows with missing positions, and the warning names it.
    df = pd.DataFrame(
        [
            _raw(3, "H", "hgk", True, False, 20.0, 34.0),
            _raw(3, "A", "agk", True, False, 85.0, 34.0),
            _raw(3, None, None, False, True, 50.0, 34.0),
        ]
    )
    message = r"test game=None period=3: .*the goalkeeper check disagrees"
    with pytest.warns(OrientationDisagreementWarning, match=message):
        out = direction.finalize_orientation(
            df,
            home_team_id="H",
            home_team_start_left=True,
            home_team_start_left_extratime=False,
            source="test",
            on_disagreement="blank",
        )
    assert len(out) == 3
    assert out["x"].isna().all() and out["y"].isna().all()
    assert out["team_attacking_direction"].isna().all()


def test_the_disagreement_warning_is_its_own_category():
    # B's review of R: the message text is an interface, so the warning has a named category a consumer can
    # filter (tracking/_warnings.py); it is a UserWarning and never a subclass of another category, either way.
    assert issubclass(OrientationDisagreementWarning, UserWarning)
    for other in (OrientationUnresolvedWarning, GoalkeeperClampWarning):
        assert not issubclass(OrientationDisagreementWarning, other)
        assert not issubclass(other, OrientationDisagreementWarning)


def test_a_text_period_is_oriented_as_its_number():
    # The flip, the label and the geometric label read the period as its number (ADR-141).
    df = pd.DataFrame([_raw(1, "H", "hgk", True, False, 85.0, 34.0), _raw(1, "A", "agk", True, False, 20.0, 34.0)])

    def orient(frames: pd.DataFrame) -> pd.DataFrame:
        return direction.finalize_orientation(
            frames, home_team_id="H", home_team_start_left=False, home_team_start_left_extratime=None, source="test"
        )

    want = orient(df)
    assert want.loc[want.player_id == "hgk", "x"].iloc[0] == pytest.approx(20.0)  # non-vacuity: period 1 flips
    got = orient(df.assign(period_id="1"))
    pd.testing.assert_frame_equal(got.drop(columns="period_id"), want.drop(columns="period_id"))

    geo = df.assign(team_attacking_direction=None)
    want = direction.orient_frames_to_ltr_by_geometry(geo, home_team_id="H")
    assert want["team_attacking_direction"].notna().all()  # non-vacuity: the labels are set
    got = direction.orient_frames_to_ltr_by_geometry(geo.assign(period_id="1"), home_team_id="H")
    pd.testing.assert_frame_equal(got.drop(columns="period_id"), want.drop(columns="period_id"))
