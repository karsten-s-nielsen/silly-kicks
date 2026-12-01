"""Tiny shared fixture + the enumerated aggregator surface for the id-dtype gate (ADR-019).

`AGGREGATORS` is the list under test (per-aggregator adapters with the uniform gate signature
`(actions, frames, home_team_id) -> DataFrame`). `REGISTERED_AGGREGATORS` is derived from the
public `add_*` exports so the meta-assertion (B3) catches an aggregator added but not wired in.
"""

import pandas as pd

import silly_kicks.keeper_identity as _keeper_identity_mod
from silly_kicks.tracking import features as F
from tests.tracking._add_star_catalogue import ID_DTYPE_EXEMPT, id_dtype_aggregators


def make_actions() -> pd.DataFrame:
    """2 actions, team 5 in possession, numeric ids (int64 — the GS SPADL contract)."""
    return pd.DataFrame(
        {
            "game_id": [1, 1],
            "action_id": [0, 1],
            "period_id": [1, 1],
            "time_seconds": [10.0, 20.0],
            "team_id": pd.Series([5, 5], dtype="int64"),
            "player_id": pd.Series([10, 11], dtype="int64"),
            # defending GK = opponent (team 6) keeper = player 2; populated as int64 so the
            # asymmetric variant stringifies it (it is an entity id) and exercises the GK seam.
            "defending_gk_player_id": pd.Series([2, 2], dtype="int64"),
            "start_x": [50.0, 60.0],
            "start_y": [34.0, 30.0],
            "end_x": [60.0, 80.0],
            "end_y": [30.0, 40.0],
            "type_id": [0, 11],
            "result_id": [1, 1],
            "bodypart_id": [0, 0],
        }
    )


def make_frames() -> pd.DataFrame:
    """Non-degenerate fixture: 5 outfield + 1 GK per team (5, 6) + ball, sampled across a
    pre-window before each action time so defensive-line geometry and off-ball runs produce
    REAL (non-NaN), home_team_id/team-resolution-SENSITIVE feature values -- otherwise the
    gate false-greens on all-NaN output without exercising the seam. GS-style Int64 ids.

    Team 5 (home, defends x=0) attacks toward x=105: its outfielders advance +x across the
    window (off-ball runs toward the attacking goal). Team 6 defends x=105.
    """
    # base x positions at the START of each pre-window (team 5 lower, team 6 higher)
    team5 = {10: 50.0, 11: 45.0, 12: 30.0, 13: 25.0, 14: 20.0}  # outfield
    team6 = {20: 70.0, 21: 72.0, 22: 80.0, 23: 85.0, 24: 88.0}  # outfield
    gks = {1: (5, 4.0), 2: (6, 101.0)}  # pid -> (team, x)
    offsets = (-1.4, -1.05, -0.7, -0.35, 0.0)  # within pre_seconds=1.5

    rows = []
    for t_a in (10.0, 20.0):
        for off in offsets:
            t = round(t_a + off, 3)
            frac = (off + 1.4) / 1.4  # 0 at window start -> 1 at the action
            for pid, bx in team5.items():
                rows.append(_frow(pid, 5, False, bx + 6.0 * frac, 34.0 + pid % 3, t, t_a))
            for pid, bx in team6.items():
                rows.append(_frow(pid, 6, False, bx - 2.0 * frac, 30.0 + pid % 3, t, t_a))
            for pid, (team, x) in gks.items():
                rows.append(_frow(pid, team, True, x, 34.0, t, t_a))
            rows.append(_frow(pd.NA, pd.NA, False, 58.0 + 4.0 * frac, 32.0, t, t_a, is_ball=True))
    f = pd.DataFrame(rows)
    f["player_id"] = f["player_id"].astype("Int64")
    f["team_id"] = f["team_id"].astype("Int64")
    return f


def _frow(pid, team, gk, x, y, t, t_a, *, is_ball=False):
    # NA-safe: the ball row passes team=pd.NA, and `NA == 5` raises rather than
    # returning False ("boolean value of NA is ambiguous").
    _is_home_team = team is not None and not pd.isna(team) and team == 5
    return dict(
        game_id=1,
        period_id=1,
        frame_id=round(t * 25),
        time_seconds=t,
        frame_rate=25.0,
        player_id=pid,
        team_id=team,
        is_ball=is_ball,
        is_goalkeeper=gk,
        x=float(x),
        y=float(y),
        z=0.0,
        speed=4.3 if not is_ball else 6.0,
        vx=4.3,
        vy=0.0,
        speed_source="native",
        ball_state="alive",
        # ADR-041: per-TEAM direction. Team 5 is home; a blanket "ltr" would silently make
        # acting_team_attacks_rtl return no-flip for the away team and mis-orient its geometry.
        # (validate_period_directions does NOT reject a uniform "ltr" -- it raises only when a
        # SINGLE team self-contradicts in a period; snapshot frames use uniform "ltr" by convention.)
        team_attacking_direction="ltr" if _is_home_team else "rtl",
        confidence=None,
        visibility=True,  # Gradient Sports is detection-aware since 4.144.0: every object here detected
        source_provider="gradientsports",
        is_goalkeeper_source="native",
    )


# The swept aggregators, computed from the catalogue (tests/tracking/_add_star_catalogue.py): each takes the
# gate signature `(actions, frames, home_team_id)`; a method variant is named `name[variant]`.
AGGREGATORS = id_dtype_aggregators()


# Public add_* surface -- the meta-assertion (B3) checks AGGREGATORS covers all LINKED ones.
# `silly_kicks.keeper_identity` is enumerated alongside `tracking.features`: the keeper-identity
# resolver was promoted to that public top-level module (breaking move, no shim), so
# `add_defending_gk_player_id` lives there now, NOT in `tracking.features` -- and its id-dtype
# coverage (the NON_LINKED exemption below) is re-homed rather than silently dropped.
def _add_star_names(module) -> set[str]:
    return {name for name in dir(module) if name.startswith("add_") and callable(getattr(module, name))}


REGISTERED_AGGREGATORS = _add_star_names(F) | _add_star_names(_keeper_identity_mod)

# Aggregators that legitimately compare NO ids. Each entry MUST carry a one-line "compares no
# ids" justification (N-d). The cross-check is the enumerated id-scalar registry
# (tests/invariants/test_public_id_scalar_registry.py), which supersedes the ADR-019 AST lint
# deleted in 4.53.0 -- an entry parked here that DOES compare an id shows up there as an
# unaccounted public function rather than passing unnoticed.
NON_LINKED_AGGREGATORS: dict[str, str] = {
    # "add_xxx": "reason it compares no action/frame/home_team ids",
    **ID_DTYPE_EXEMPT,  # the catalogue's reasons: add_ball_contacts, add_visible_area_coverage
    "add_defending_gk_player_id": (
        "Takes NO frames -- its second positional is a keeper_map, not a frames DataFrame -- so this "
        "gate's permutation (which varies actions/frames/home_team_id dtypes) reaches no action-vs-"
        "frame id comparison. Its output id columns are `defending_gk_player_id` AND "
        "`defending_gk_team_id` (ADR-085), both excluded by `_is_id_col` from the value comparison, "
        "so an AGGREGATORS entry would be vacuous. "
        "Its own id-dtype hazard -- the opponent lookup routes team ids through `canonical_id` against "
        "the canonical keeper_map keys -- IS exercised across dtypes by "
        "tests/tracking/test_keeper_placement_helpers.py (int action team_id vs canonical string map "
        "keys) and tests/tracking/test_keeper_identity_contracts.py::"
        "test_roster_keys_match_across_id_dtypes_via_id_compat (int AND string roster keys both "
        "resolve). The enumerated id-scalar registry cross-check does not flag it: it has no id-scalar "
        "(`*_id`) parameter."
    ),
}
