"""TF-49 packing geometry core. Frame convention: home attacks +x (LTR)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.tracking import resolve_defended_goals
from silly_kicks.tracking._packing import PackingParams, compute_packing_metrics


def _frame(players):
    """players: list of (team_id, x, y, is_gk). Ball row appended automatically."""
    rows = [
        {
            "team_id": t,
            "x": x,
            "y": y,
            "is_goalkeeper": gk,
            "is_ball": False,
            "player_id": i + 1,
            "game_id": 1,
            "period_id": 1,
            "frame_id": 100,
        }
        for i, (t, x, y, gk) in enumerate(players)
    ]
    rows.append(
        {
            "team_id": None,
            "x": 50.0,
            "y": 34.0,
            "is_goalkeeper": False,
            "is_ball": True,
            "player_id": None,
            "game_id": 1,
            "period_id": 1,
            "frame_id": 100,
        }
    )
    return pd.DataFrame(rows)


HOME = 1
AWAY = 2
# 5 away outfielders at x = 40, 47, 55, 60, 90; away GK at x = 100. The defender at 47
# is LOAD-BEARING (review blocker 2): it puts a nonzero count inside every theta-probe
# and backward-pass interval, so the side/back multipliers are never multiplied by 0.
DEFENDERS = [
    (AWAY, 40.0, 30.0, False),
    (AWAY, 47.0, 40.0, False),
    (AWAY, 55.0, 20.0, False),
    (AWAY, 60.0, 50.0, False),
    (AWAY, 90.0, 34.0, False),
    (AWAY, 100.0, 34.0, True),
]

# Direction is a property of the FRAME, not of team identity (ADR-051 D3), so the map is
# built from the same fixture the metrics are computed on -- the production contract
# (resolve once, thread in). Here it resolves off the away GK at x=100: AWAY defends
# x=105, so HOME attacks x=105 and no mirror is applied.
_GM_DEFENDERS = resolve_defended_goals(_frame(DEFENDERS))


def test_packing_made_forward_count():
    m = compute_packing_metrics(
        _frame(DEFENDERS),
        attacking_team_id=HOME,
        goal_map=_GM_DEFENDERS,
        passer_xy=(50.0, 34.0),
        receiver_xy=(70.0, 34.0),
    )
    assert m["packing_made"] == 2  # 55 and 60 bypassed; 40 behind; 90 beyond


def test_include_gk_flag():
    m = compute_packing_metrics(
        _frame(DEFENDERS),
        attacking_team_id=HOME,
        goal_map=_GM_DEFENDERS,
        passer_xy=(85.0, 34.0),
        receiver_xy=(102.0, 34.0),
        params=PackingParams(include_gk=True),
    )
    assert m["packing_made"] == 2  # outfielder at 90 + GK at 100
    m2 = compute_packing_metrics(
        _frame(DEFENDERS),
        attacking_team_id=HOME,
        goal_map=_GM_DEFENDERS,
        passer_xy=(85.0, 34.0),
        receiver_xy=(102.0, 34.0),
    )
    assert m2["packing_made"] == 1  # GK excluded by default


def test_line_x_is_max_bypassed_defender_x():
    m = compute_packing_metrics(
        _frame(DEFENDERS),
        attacking_team_id=HOME,
        goal_map=_GM_DEFENDERS,
        passer_xy=(50.0, 34.0),
        receiver_xy=(70.0, 34.0),
    )
    assert m["line_x"] == pytest.approx(60.0)


def test_goal_threat_restricted_to_back_line():
    # back_line_n=2 -> the two deepest away outfielders (90, 60); pass 50->95 bypasses
    # 55,60,90 overall but only 60,90 of the back-2
    m = compute_packing_metrics(
        _frame(DEFENDERS),
        attacking_team_id=HOME,
        goal_map=_GM_DEFENDERS,
        passer_xy=(50.0, 34.0),
        receiver_xy=(95.0, 34.0),
        params=PackingParams(back_line_n=2),
    )
    assert m["packing_made"] == 3
    assert m["packing_goal_threat"] == 2


@pytest.mark.parametrize(
    ("end", "expected_mult"),
    [
        ((70.0, 34.0), 1.0),  # theta 0 -> forward
        ((70.0, 60.0), 0.5),  # theta ~52deg -> side
        ((45.0, 36.0), -1.0),
    ],  # backward
)
def test_net_direction_bands(end, expected_mult):
    m = compute_packing_metrics(
        _frame(DEFENDERS),
        attacking_team_id=HOME,
        goal_map=_GM_DEFENDERS,
        passer_xy=(50.0, 34.0),
        receiver_xy=end,
    )
    lo, hi = min(50.0, end[0]), max(50.0, end[0])
    interval = sum(1 for (_, x, _, gk) in DEFENDERS if not gk and lo < x <= hi)
    assert interval >= 1, "vacuous band probe -- fixture regression (review blocker 2)"
    assert m["packing_net"] == pytest.approx(expected_mult * interval)


def test_theta_band_boundaries():
    p = PackingParams()
    for theta_deg, mult in [(44.0, 1.0), (46.0, 0.5), (134.0, 0.5), (136.0, -1.0)]:
        dx = np.cos(np.radians(theta_deg)) * 10
        dy = np.sin(np.radians(theta_deg)) * 10
        m = compute_packing_metrics(
            _frame(DEFENDERS),
            attacking_team_id=HOME,
            goal_map=_GM_DEFENDERS,
            passer_xy=(50.0, 30.0),
            receiver_xy=(50.0 + dx, 30.0 + dy),
            params=p,
        )
        lo, hi = min(50.0, 50.0 + dx), max(50.0, 50.0 + dx)
        n = sum(1 for (_, x, _, gk) in DEFENDERS if not gk and lo < x <= hi)
        assert n >= 1, f"vacuous probe at {theta_deg} deg -- fixture regression"
        assert m["packing_net"] == pytest.approx(mult * n), theta_deg


def test_backward_x_tie_far_end_inclusive():
    """Spec s7 x-tie probe: interval is (min, max] regardless of travel direction, so a
    defender exactly at the BACKWARD pass's ORIGIN x is counted (accepted, documented
    boundary asymmetry -- review minor)."""
    m = compute_packing_metrics(
        _frame(DEFENDERS),
        attacking_team_id=HOME,
        goal_map=_GM_DEFENDERS,
        passer_xy=(60.0, 34.0),
        receiver_xy=(50.0, 33.0),
    )
    # interval (50, 60]: defenders at 55 and 60 (60 == max, inclusive); backward mult -1
    assert m["packing_net"] == pytest.approx(-2.0)


def test_away_actor_mirrors_defenders():
    """Ground-truth asymmetric: away team attacks -x in frame coords; action coords are
    attack-positive. Defender at frame x=40 is at attack-positive 65 for the away team."""
    frame = _frame([(HOME, 40.0, 30.0, False)])
    # No GK in this fixture, so HOME's end is GUESSED from its mean outfield x (40 -> nearer
    # x=0); `attacked_goal(AWAY)` is a real lookup of that HOME entry, giving AWAY an attacked
    # goal of x=0 and hence the mirror. Reached because HOME is a genuine opponent of AWAY.
    m = compute_packing_metrics(
        frame,
        attacking_team_id=AWAY,
        goal_map=resolve_defended_goals(frame),
        passer_xy=(60.0, 34.0),
        receiver_xy=(70.0, 34.0),
    )
    assert m["packing_made"] == 1  # 105-40=65 in (60, 70]


def test_no_defenders_nan():
    # HOME acting with only a HOME player present -> zero opponents, and the no-defenders
    # short-circuit returns before the goal map is ever consulted. That ordering is what keeps
    # this case NaN rather than a GoalEndUnresolvedError: `attacked_goal(HOME)` needs an AWAY
    # entry, and this fixture has none. Passing a real map keeps the test honest about which
    # branch it exercises.
    frame = _frame([(HOME, 40.0, 30.0, False)])
    m = compute_packing_metrics(
        frame,
        attacking_team_id=HOME,
        goal_map=resolve_defended_goals(frame),
        passer_xy=(50.0, 34.0),
        receiver_xy=(70.0, 34.0),
    )
    assert np.isnan(m["packing_made"])


def test_params_validation():
    with pytest.raises(ValueError):
        PackingParams(side_multiplier=-0.5)
    with pytest.raises(ValueError):
        PackingParams(back_multiplier=0.5)
    with pytest.raises(ValueError):
        PackingParams(forward_max_deg=140.0, back_min_deg=135.0)
    with pytest.raises(ValueError):
        PackingParams(action_types=("passe",))


def test_goal_threat_of_an_incomplete_back_line_is_missing():
    """Fails when the goal threat is counted from the other rows of a frame where a defending outfield row has no
    position (ADR-143 point 7): the back line is not known, so the threat is NaN. The same pass on the complete frame
    gives 2 (test_goal_threat_restricted_to_back_line), so the NaN is not the fixture's."""
    blank = [(AWAY, float("nan"), 30.0, False), *DEFENDERS[1:]]  # the outfielder at x 40, with no position
    m = compute_packing_metrics(
        _frame(blank),
        attacking_team_id=HOME,
        goal_map=_GM_DEFENDERS,
        passer_xy=(50.0, 34.0),
        receiver_xy=(95.0, 34.0),
        params=PackingParams(back_line_n=2),
    )
    assert np.isnan(m["packing_goal_threat"])


_PACKING_KEYS = ("packing_made", "packing_net", "packing_goal_threat", "line_x")
_COMPLETE_PACKING = {"packing_made": 5.0, "packing_net": 5.0, "packing_goal_threat": 4.0, "line_x": 90.0}


def _long_pass(players, *, include_gk: bool = False) -> dict[str, float]:
    """The packing of a home pass from (30, 34) to (95, 34): every away outfielder lies in the interval."""
    return compute_packing_metrics(
        _frame(players),
        attacking_team_id=HOME,
        goal_map=_GM_DEFENDERS,
        passer_xy=(30.0, 34.0),
        receiver_xy=(95.0, 34.0),
        params=PackingParams(include_gk=include_gk),
    )


@pytest.mark.parametrize("include_gk", [False, True], ids=["without the keeper", "with the keeper"])
def test_a_defender_with_no_position_makes_the_packing_count_missing(include_gk):
    """The counts read the x of every eligible defender: a defender with no x may lie in the interval, so the counts
    and the line are not known (ADR-143 point 7). The goal threat was missing already (4.156.0, the back line). Fails
    when the counts are made from the other rows (4.159.0: packing_made 4 and packing_net 4 for 5, line_x 90)."""
    assert _long_pass(DEFENDERS, include_gk=include_gk) == _COMPLETE_PACKING  # non-vacuity
    blank = [DEFENDERS[0], (AWAY, np.nan, 40.0, False), *DEFENDERS[2:]]  # the outfielder at x 47, with no x
    m = _long_pass(blank, include_gk=include_gk)
    assert all(np.isnan(m[k]) for k in _PACKING_KEYS)


def test_a_defender_with_no_y_keeps_the_packing_count():
    """The other side: packing reads the x of a defender only, so a defender with an x and no y keeps the counts."""
    blank = [DEFENDERS[0], (AWAY, 47.0, np.nan, False), *DEFENDERS[2:]]
    assert _long_pass(blank) == _COMPLETE_PACKING


def test_a_keeper_with_no_position_is_read_only_when_the_keeper_counts():
    """The other side: the keeper is an eligible defender only with ``include_gk``. Without it, a keeper with no x
    keeps every value; with it, the counts and the line are missing, and the goal threat (an outfield back line) is
    kept."""
    blank = [*DEFENDERS[:5], (AWAY, np.nan, 34.0, True)]
    assert _long_pass(blank) == _COMPLETE_PACKING
    m = _long_pass(blank, include_gk=True)
    assert all(np.isnan(m[k]) for k in ("packing_made", "packing_net", "line_x"))
    assert m["packing_goal_threat"] == 4.0
