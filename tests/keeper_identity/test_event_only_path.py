from __future__ import annotations

import pandas as pd
import pytest

from silly_kicks.id_compat import canonical_id
from silly_kicks.keeper_identity import (
    KEEPER_ID_SOURCE_EVENT,
    KEEPER_ID_SOURCE_ROSTER,
    resolve_keeper_identities,
)


def _actions():
    return pd.DataFrame(
        {
            "game_id": [1, 1, 1, 1],
            "period_id": [1, 1, 2, 2],
            "team_id": [10, 20, 10, 20],
            "player_id": [901, 902, 901, 902],
            "type_name": ["pass"] * 4,
            "time_seconds": [1.0, 2.0, 3.0, 4.0],
        }
    )


def test_roster_path_runs_without_frames():
    m, rep = resolve_keeper_identities(_actions(), identity="roster", roster={10: 901, 20: 902})
    assert m[(canonical_id(1), 1, canonical_id(10))].source == KEEPER_ID_SOURCE_ROSTER
    assert rep.n_resolved >= 1


def test_native_without_frames_raises():
    with pytest.raises(ValueError, match=r"(?i)native.*frames"):
        resolve_keeper_identities(_actions(), identity="native")


def test_a_goal_kick_in_a_text_period_names_the_keeper_of_the_frames_period():
    """Fails when the goal-kick override meets the roster's seed by the raw period (the roster path).

    The seed's period comes from the frames (``1``) and the goal kick's from the actions (``"1"``, numeric text, a
    spelling of its number, ADR-141). The taker names the keeper (event > roster) in both spellings; with a raw compare
    the override missed its seed, and the roster's keeper stayed, with no warning.
    """
    actions = _actions().assign(type_name=["goalkick", "pass", "pass", "pass"], player_id=[905, 902, 901, 902])
    frames = actions[["game_id", "period_id", "team_id", "player_id"]].assign(frame_id=[1, 1, 2, 2], is_ball=False)
    roster = {10: 901, 20: 902}
    want, _ = resolve_keeper_identities(actions, frames, identity="roster", roster=roster)
    key = (canonical_id(1), 1, canonical_id(10))
    assert (want[key].gk_id, want[key].source) == (
        905,
        KEEPER_ID_SOURCE_EVENT,
    )  # non-vacuous: the event wins
    as_text = actions.assign(period_id=actions["period_id"].map(str).astype(object))
    got, _ = resolve_keeper_identities(as_text, frames, identity="roster", roster=roster)
    assert got == want
