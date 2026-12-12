"""The named exceptions to line B that stay in this cycle (ADR-141, "The exceptions to line B"), held at their values.

Line B asks that each output of R's own row that needs its missing value is missing. The two outputs below need the
keeper who acted or defended at the action's time, and give a present value for an action with no time. Each test
holds the value that the library gives now, so a change of it fails here and the exception is reviewed. The missing-
value gate does not see these values: its case for each function does not reach them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from silly_kicks.spadl import add_pre_shot_gk_context
from silly_kicks.spadl import config as spadlconfig
from silly_kicks.tracking import gk_distribution_mask

PASS = spadlconfig.actiontype_id["pass"]
SHOT = spadlconfig.actiontype_id["shot"]
SAVE = spadlconfig.actiontype_id["keeper_save"]


def _row(player: float, team: float, keeper: bool, *, frame_id: int, t: float, is_ball: bool = False) -> dict:
    return {
        "game_id": 1,
        "period_id": 1,
        "frame_id": frame_id,
        "time_seconds": t,
        "frame_rate": 25.0,
        "player_id": player,
        "team_id": team,
        "is_ball": is_ball,
        "is_goalkeeper": keeper,
        "x": 50.0,
        "y": 34.0,
        "source_provider": "sportec",
        "team_attacking_direction": "ltr",
    }


def _frames() -> pd.DataFrame:
    """Team 1 has two keepers: 100 at t=5 and 150 at t=60. Team 2's keeper is 200."""
    return pd.DataFrame(
        [
            _row(np.nan, np.nan, False, frame_id=10, t=5.0, is_ball=True),
            _row(100, 1, True, frame_id=10, t=5.0),
            _row(200, 2, True, frame_id=10, t=5.0),
            _row(np.nan, np.nan, False, frame_id=90, t=60.0, is_ball=True),
            _row(150, 1, True, frame_id=90, t=60.0),
            _row(200, 2, True, frame_id=90, t=60.0),
            _row(101, 1, False, frame_id=85, t=55.0),
        ]
    )


def _actions(rows: list[dict]) -> pd.DataFrame:
    out = pd.DataFrame(rows)
    out["game_id"] = 1
    out["period_id"] = 1
    out["action_id"] = range(1, len(out) + 1)
    out["type_name"] = [spadlconfig.actiontypes[t] for t in out["type_id"]]
    out["result_id"] = 1
    out["result_name"] = "success"
    out["bodypart_id"] = 0
    out["bodypart_name"] = spadlconfig.bodyparts[0]
    out["start_x"] = out["end_x"] = 80.0
    out["start_y"] = out["end_y"] = 34.0
    out["time_seconds"] = out["time_seconds"].astype("float64")
    return out


def _without_time(actions: pd.DataFrame, row: int) -> pd.DataFrame:
    out = actions.copy()
    out.loc[row, "time_seconds"] = np.nan
    return out


def test_gk_distribution_mask_of_a_keeper_pass_with_no_time_is_false() -> None:
    """Exception: ``gk_distribution_mask`` returns a ``bool`` mask, which holds no missing value. Whether a keeper's
    pass with no time is a distribution needs the keeper who acted at that time (line B: missing); the mask gives
    False. Fails when the value changes."""
    for keeper, distributes in ((150, True), (100, False)):
        actions = _actions([{"time_seconds": 55.0, "team_id": 1, "player_id": keeper, "type_id": PASS}])
        complete = gk_distribution_mask(actions, _frames(), resolve_gk="robust")
        assert bool(complete.iloc[0]) is distributes  # non-vacuity: keeper 150 acts at t=55, keeper 100 does not
        untimed = gk_distribution_mask(_without_time(actions, 0), _frames(), resolve_gk="robust")
        assert untimed.dtype == bool
        assert bool(untimed.iloc[0]) is False


def test_add_pre_shot_gk_context_of_a_shot_with_no_time_counts_no_keeper_action() -> None:
    """Exception: ``add_pre_shot_gk_context`` gives a shot with no time a missing defending keeper (line B holds), but
    ``gk_was_distributing`` False, ``gk_was_engaged`` False and ``gk_actions_in_possession`` 0, which need that keeper
    (line B: missing). Fails when the values change."""
    actions = _actions(
        [
            {"time_seconds": 50.0, "team_id": 2, "player_id": 201, "type_id": PASS},
            {"time_seconds": 52.0, "team_id": 1, "player_id": 150, "type_id": SAVE},
            {"time_seconds": 55.0, "team_id": 2, "player_id": 201, "type_id": SHOT},
        ]
    )
    columns = ["defending_gk_player_id", "gk_was_distributing", "gk_was_engaged", "gk_actions_in_possession"]
    complete = add_pre_shot_gk_context(actions, frames=_frames())[columns].iloc[2].tolist()
    assert complete == [150, False, True, 1]  # non-vacuity: keeper 150 defends the shot and acted at t=52
    untimed = add_pre_shot_gk_context(_without_time(actions, 2), frames=_frames())[columns].iloc[2].tolist()
    assert pd.isna(untimed[0])
    assert untimed[1:] == [False, False, 0]
