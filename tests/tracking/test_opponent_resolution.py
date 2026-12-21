"""Shared opponents_within core (TF-51 v2, N6): the ONE nearest-opponent producer.

Returns the within-threshold opponents SORTED ascending by distance (serves all three of
resolve_responsible_defenders's modes + the press-commitment cue). GK exclusion is the caller's
choice, never baked into the core.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.tracking import add_defensive_credit
from silly_kicks.tracking._opponent_resolution import opponents_within
from tests.tracking.test_defensive_credit_aggregate import _missing, _pass_scene


def _frame(rows):
    common = dict(game_id="g1", period_id=1, frame_id=1, time_seconds=1.0, source_provider="test")
    return pd.DataFrame([{**common, **r} for r in rows])


def _opp(x, y, *, player_id, team_id=20, is_gk=False, is_ball=False):
    return dict(x=x, y=y, player_id=player_id, team_id=team_id, is_goalkeeper=is_gk, is_ball=is_ball)


def test_returns_within_threshold_sorted_by_distance():
    fr = _frame(
        [
            _opp(96.0, 34.0, player_id=901),  # 1 m
            _opp(97.0, 34.0, player_id=902),  # 2 m
            _opp(80.0, 34.0, player_id=903),  # 15 m (outside)
            dict(x=95.0, y=34.0, player_id=1, team_id=10, is_goalkeeper=False, is_ball=False),  # acting team
            dict(x=90.0, y=34.0, player_id=np.nan, team_id=np.nan, is_goalkeeper=False, is_ball=True),  # ball
        ]
    )
    out = opponents_within(fr, anchor_x=95.0, anchor_y=34.0, acting_team_id=10, threshold_m=4.5, flip=False)
    assert list(out["player_id"]) == [901, 902]  # sorted ascending; 903 dropped, acting/ball excluded
    assert list(out.columns) == ["player_id", "team_id", "distance_m"]
    assert out["distance_m"].iloc[0] == 1.0


def test_empty_when_none_within_threshold():
    fr = _frame([_opp(80.0, 34.0, player_id=901)])  # 15 m from (95,34)
    out = opponents_within(fr, anchor_x=95.0, anchor_y=34.0, acting_team_id=10, threshold_m=4.5, flip=False)
    assert out.empty


def test_exclude_goalkeeper_is_the_callers_choice():
    fr = _frame([_opp(96.0, 34.0, player_id=901, is_gk=True), _opp(97.0, 34.0, player_id=902)])
    kept = opponents_within(fr, anchor_x=95.0, anchor_y=34.0, acting_team_id=10, threshold_m=4.5, flip=False)
    assert list(kept["player_id"]) == [901, 902]  # GK kept by default (a keeper can press)
    dropped = opponents_within(
        fr, anchor_x=95.0, anchor_y=34.0, acting_team_id=10, threshold_m=4.5, flip=False, exclude_goalkeeper=True
    )
    assert list(dropped["player_id"]) == [902]  # GK excluded on request


def test_flip_reprojects_to_action_ltr():
    # an away action: frame coords reflect to action-LTR via (105-x, 68-y). A defender at frame (9,48)
    # reprojects to (96,20); with the anchor at action-LTR (95,20) it is 1 m away.
    fr = _frame([_opp(9.0, 48.0, player_id=901)])
    out = opponents_within(fr, anchor_x=95.0, anchor_y=20.0, acting_team_id=10, threshold_m=4.5, flip=True)
    assert list(out["player_id"]) == [901]
    assert out["distance_m"].iloc[0] == pytest.approx(1.0)


def _no_position(frames: pd.DataFrame, player_id, columns=("x", "y")) -> pd.DataFrame:
    """``frames`` with ``columns`` of the row of ``player_id`` missing."""
    out = frames.copy()
    out.loc[out["player_id"].isin([player_id]).to_numpy(), list(columns)] = np.nan
    return out


def _pressure_scene(fitted_xt):
    """A failed team-10 pass at (95, 34): the team-20 presser 900 stands 1 m away, and the team-20 player 901 35 m
    away; the team-10 player 800 stands at (52, 34)."""
    a, f = _pass_scene(fitted_xt)
    far = f[f["player_id"].isin([900]).to_numpy()].assign(player_id=901, x=60.0)
    return a, pd.concat([f, far], ignore_index=True)


@pytest.mark.parametrize("player_id", [900, 901], ids=["the presser", "a far opponent"])
def test_an_opponent_with_no_position_makes_the_credit_undetermined(fitted_xt, player_id):
    """`pressure_pass_fail` reads the opponents near the failed pass. When an opponent has no position, the opponents
    within the distance are not known: the rule cannot decide, so the four values of the action are missing
    (ADR-143 point 7; ADR-141, line B). Fails when the credit is made from the other rows (4.159.0: the presser with no
    position gives no presser and a credit of 0.0; the far opponent with no position leaves the presser's credit)."""
    a, f = _pressure_scene(fitted_xt)
    complete = add_defensive_credit(a, f, xg_column="xg", xt=fitted_xt)
    assert complete["defensive_credit_plus"].iloc[0] > 0  # non-vacuity: the complete frame credits the presser
    out = add_defensive_credit(a, _no_position(f, player_id), xg_column="xg", xt=fitted_xt)
    assert _missing(out, 0)


def test_a_row_of_the_acting_team_with_no_position_keeps_the_credit(fitted_xt):
    """The other side: the resolution reads the opponents only. A row of the acting team with no position leaves the
    credit of the complete frame."""
    a, f = _pressure_scene(fitted_xt)
    complete = add_defensive_credit(a, f, xg_column="xg", xt=fitted_xt)
    out = add_defensive_credit(a, _no_position(f, 800), xg_column="xg", xt=fitted_xt)
    pd.testing.assert_frame_equal(out, complete)


@pytest.mark.parametrize("columns", [("x", "y"), ("x",), ("y",)], ids=["no x and no y", "no x", "no y"])
def test_opponents_within_refuses_an_opponent_with_no_position(columns):
    """An opponent with no position may stand within the distance: the opponents within it are not known, and the
    core says so instead of answering from the other rows (4.159.0: [901]). A keeper that the caller excludes is not
    read, so a keeper with no position leaves the answer."""
    from silly_kicks.tracking._opponent_resolution import OpponentPositionMissingError

    fr = _no_position(_frame([_opp(96.0, 34.0, player_id=901), _opp(80.0, 34.0, player_id=902)]), 902, columns)
    with pytest.raises(OpponentPositionMissingError):
        opponents_within(fr, anchor_x=95.0, anchor_y=34.0, acting_team_id=10, threshold_m=4.5, flip=False)
    keeper = _no_position(
        _frame([_opp(96.0, 34.0, player_id=901), _opp(100.0, 34.0, player_id=902, is_gk=True)]), 902, columns
    )
    out = opponents_within(
        keeper, anchor_x=95.0, anchor_y=34.0, acting_team_id=10, threshold_m=4.5, flip=False, exclude_goalkeeper=True
    )
    assert list(out["player_id"]) == [901]
