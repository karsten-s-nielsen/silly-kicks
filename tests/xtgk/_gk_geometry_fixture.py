"""Synthetic matches with frames for the GK-distribution resolver (refit 4.144.0; spec
docs/superpowers/specs/2026-11-23-gk-distribution-geometry-design.md section 5). No real data: CI-safe.

Two matches, each one provider:
- ``trusted_match()``: Gradient Sports (a trusted provider), game 1. Rows: a goal kick with a finite native origin and a
  NaN native end; a GK pass with a NaN native end; a GK throw-in; the GS detection case (a goal kick with a NaN native
  origin, the keeper in the goal area but undetected); the ADR-135 case (a goal kick with ``time_source = "kick"`` and a
  finite start); outfield rows.
- ``distrusted_match()``: SkillCorner (a distrusted provider), game 2. Rows: a goal kick with a detected keeper in the
  goal area; a goal kick with no detected keeper; the ADR-135 case (a derived goal kick stamped ``order_only`` at the
  rule point (5.5, 34.0)) with a detected keeper and the same with none; outfield rows.

Team 5 attacks left to right; its keeper is player 1, the opponent's (team 6) is player 2. The generator of the v1
expected values (``_gen_gk_geometry_v1``) and the tests build the matches from here, so both read the same rows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

GOALKICK, PASS, THROW_IN = 22, 0, 2

#: The action rows of each match: (action_id, time_seconds, type_id, player_id, start_x, start_y, end_x, end_y,
#: time_source). Team 5 acts on every row.
_TRUSTED_ROWS = (
    (0, 10.0, GOALKICK, 1, 5.0, 30.0, np.nan, np.nan, None),  # native origin (trusted); NaN end -> next_event
    (1, 20.0, PASS, 1, 8.0, 34.0, np.nan, np.nan, None),  # GK pass, NaN end: not imputed (goal kicks only)
    (2, 21.0, PASS, 10, 30.0, 20.0, 45.0, 22.0, None),  # outfield: off scope
    (3, 30.0, THROW_IN, 1, 10.0, 40.0, 25.0, 45.0, None),  # GK throw-in: native
    (4, 31.0, PASS, 10, 26.0, 46.0, 50.0, 40.0, None),
    (5, 40.0, GOALKICK, 1, np.nan, np.nan, 45.0, 30.0, None),  # NaN origin, keeper undetected
    (6, 41.0, PASS, 10, 45.0, 30.0, 60.0, 30.0, None),
    (7, 50.0, GOALKICK, 1, 6.0, 25.0, 40.0, 20.0, "kick"),  # ADR-135: a measured kick with a finite start
    (8, 51.0, PASS, 10, 40.0, 20.0, 55.0, 25.0, None),
)
_DISTRUSTED_ROWS = (
    (0, 10.0, GOALKICK, 1, 20.0, 34.0, 50.0, 34.0, None),  # broadcast ball origin; keeper detected -> tracking_gk
    (1, 11.0, PASS, 10, 50.0, 34.0, 60.0, 30.0, None),
    (2, 20.0, GOALKICK, 1, 20.0, 30.0, 50.0, 30.0, None),  # no detected keeper -> goalkick_prior
    (3, 21.0, PASS, 10, 50.0, 30.0, 60.0, 30.0, None),
    (4, 30.0, GOALKICK, 1, 5.5, 34.0, 50.0, 40.0, "order_only"),  # ADR-135, keeper detected
    (5, 31.0, PASS, 10, 50.0, 40.0, 60.0, 40.0, None),
    (6, 40.0, GOALKICK, 1, 5.5, 34.0, 50.0, 28.0, "order_only"),  # ADR-135, no detected keeper
    (7, 41.0, PASS, 10, 50.0, 28.0, 60.0, 28.0, None),
)
#: The action times at which the team-5 keeper is NOT detected (``visibility`` False) in each match.
_UNDETECTED = {"gradientsports": (40.0, 41.0), "skillcorner": (20.0, 21.0, 40.0, 41.0)}


def _actions(rows, game_id: int) -> pd.DataFrame:
    a = pd.DataFrame(
        rows,
        columns=["action_id", "time_seconds", "type_id", "player_id", "start_x", "start_y", "end_x", "end_y", "ts"],
    )
    a.insert(0, "game_id", game_id)
    a.insert(1, "period_id", 1)
    a["team_id"] = 5
    a["result_id"] = 1
    a["bodypart_id"] = 0
    a["time_source"] = a.pop("ts").astype(object)
    return a


def _frame_row(game_id, t, pid, team, gk, x, y, *, provider, visible, is_ball=False):
    return dict(
        game_id=game_id,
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
        speed=1.0,
        vx=0.0,
        vy=0.0,
        speed_source="native",
        ball_state="alive",
        team_attacking_direction=None if is_ball else ("ltr" if team == 5 else "rtl"),
        confidence=None,
        visibility=visible,
        source_provider=provider,
        is_goalkeeper_source="native",
    )


def _frames(actions: pd.DataFrame, provider: str) -> pd.DataFrame:
    """One frame at each action time and 0.1 s either side: both keepers, an outfielder of each team and the ball."""
    game_id = int(actions["game_id"].iloc[0])
    rows = []
    for t0 in actions["time_seconds"]:
        keeper_visible = t0 not in _UNDETECTED[provider]
        for t in (round(t0 - 0.1, 1), t0, round(t0 + 0.1, 1)):
            rows += [
                _frame_row(game_id, t, 1, 5, True, 4.0, 34.0, provider=provider, visible=keeper_visible),
                _frame_row(game_id, t, 10, 5, False, 40.0, 30.0, provider=provider, visible=True),
                _frame_row(game_id, t, 2, 6, True, 100.0, 34.0, provider=provider, visible=True),
                _frame_row(game_id, t, 20, 6, False, 60.0, 34.0, provider=provider, visible=True),
                _frame_row(game_id, t, pd.NA, pd.NA, False, 50.0, 34.0, provider=provider, visible=True, is_ball=True),
            ]
    f = pd.DataFrame(rows)
    f["player_id"] = f["player_id"].astype("Int64")
    f["team_id"] = f["team_id"].astype("Int64")
    f["visibility"] = f["visibility"].astype("boolean")
    return f


def trusted_match() -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(actions, frames)`` of the Gradient Sports match (see the module docstring)."""
    actions = _actions(_TRUSTED_ROWS, game_id=1)
    return actions, _frames(actions, "gradientsports")


def distrusted_match() -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(actions, frames)`` of the SkillCorner match (see the module docstring)."""
    actions = _actions(_DISTRUSTED_ROWS, game_id=2)
    return actions, _frames(actions, "skillcorner")
