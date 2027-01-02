"""Context feature transformers.

Three transformers: ``team`` (same-team-as-actor mask per gamestate slot),
``player_possession_time`` (per-player rolling possession seconds),
``goalscore`` (cumulative score / opponent / diff at each action).
"""

import numpy as np
import pandas as pd  # type: ignore

import silly_kicks.spadl.config as spadlcfg
from silly_kicks._missing import missing_rows, numeric_key
from silly_kicks.spadl._goals import goal_mask, in_match_mask, owngoal_mask
from silly_kicks.typed_ids import require_typed_ids
from silly_kicks.vaep.feature_framework import _without_previous_state

from .core import Actions, Features, GameStates, simple

__all__ = ["goalscore", "player_possession_time", "team"]


@simple
def player_possession_time(actions: Actions) -> Features:
    """Get the time (sec) a player was in ball possession before attempting the action.

    We only look at the dribble preceding the action and reset the possession
    time after a defensive interception attempt or a take-on.

    Parameters
    ----------
    actions : Actions
        The actions of a game.

    Returns
    -------
    Features
        The 'player_possession_time' of each action.

    Examples
    --------
    Extract per-action player-possession duration (seconds) features::

        from silly_kicks.vaep.features import player_possession_time

        feats = player_possession_time(states)
    """
    actions = require_typed_ids("player_possession_time", actions)
    cur_action = actions[["period_id", "time_seconds", "player_id", "type_id"]]
    df = pd.concat([cur_action, cur_action.shift(1).add_suffix("_prev")], axis=1)
    same_player = df.player_id == df.player_id_prev
    same_period = df.period_id == df.period_id_prev
    prev_dribble = df.type_id_prev == spadlcfg.actiontype_id["dribble"]
    mask = same_period & same_player & prev_dribble
    # A row after its player's dribble with no period on either side needs that period: is the dribble in its
    # period? Its value is missing (line B, ADR-141).
    unknown = same_player & prev_dribble & (df.period_id.isna() | df.period_id_prev.isna())
    df.loc[mask, "player_possession_time"] = numeric_key(df.loc[mask, "time_seconds"]) - numeric_key(
        df.loc[mask, "time_seconds_prev"]
    )
    # Only a row with no dribble of its player before it gets 0.0. A row that follows such a dribble needs both
    # times, so with one of them missing its value is missing (line B, ADR-141).
    out = df[["player_possession_time"]].mask(~mask.to_numpy(dtype=bool, na_value=False)[:, None], 0.0)
    return out.mask(unknown.to_numpy(dtype=bool, na_value=False)[:, None])


def team(gamestates: GameStates) -> Features:
    """Check whether the possession changed during the game state.

    For each action in the game state, 1.0 if the team that performed the
    action is the same team that performed the last action of the game state;
    otherwise 0.0. Missing (NaN) where one of the two team ids is missing, and
    where the action has no period (it has no previous state). The column is
    ``float64`` in every table.

    Parameters
    ----------
    gamestates : GameStates
        The game states of a game.

    Returns
    -------
    Features
        A dataframe with a column 'team_ai' for each <nb_prev_actions> indicating
        whether the team that performed action a0 is in possession.

    Examples
    --------
    Extract team-of-actor features per gamestate slot::

        from silly_kicks.vaep.features import team

        feats = team(states)
    """
    a0, *before = [require_typed_ids("team", state) for state in gamestates]
    teamdf = pd.DataFrame(index=a0.index)
    for i, a in enumerate(before):
        same = pd.Series(a.team_id.to_numpy() == a0.team_id.to_numpy(), index=a0.index, dtype="float64")
        # With one of the two team ids missing it is not known whether the team is the same: the value is missing
        # (NaN), not 0.0 (line B, ADR-141). The column is float64 in each table, a row of no
        # period included (``_without_previous_state`` makes it NaN), so per-game features join with one dtype and
        # each learner reads NaN as a missing value.
        same = same.mask(missing_rows(a, "team_id") | missing_rows(a0, "team_id"))
        teamdf["team_" + (str(i + 1))] = _without_previous_state(same.to_frame("team"), a0)["team"]
    return teamdf


def goalscore(gamestates: GameStates) -> Features:
    """Get the number of goals scored by each team after the action.

    Parameters
    ----------
    gamestates : GameStates
        The gamestates of a game.

    Returns
    -------
    Features
        The number of goals scored by the team performing the last action of the
        game state ('goalscore_team'), by the opponent ('goalscore_opponent'),
        and the goal difference between both teams ('goalscore_diff'). A row with
        no team has no side: its three values are missing (``Int64``; ruling 143).

    Examples
    --------
    Extract per-action goal-difference features (own goals scored vs conceded)::

        from silly_kicks.vaep.features import goalscore

        feats = goalscore(states)
    """
    actions = gamestates[0]
    # the library goal rule (spadl/_goals.py): an own goal of any type counts for the other team, and a shoot-out row
    # (period 5) counts no goal (the owner, 2026-11-19): it holds the end score of the match
    in_match = in_match_mask(actions)
    goals = goal_mask(actions) & in_match
    owngoals = owngoal_mask(actions) & in_match
    return _goalscore(actions, goals=goals, owngoals=owngoals)


def _goalscore(actions: pd.DataFrame, *, goals: pd.Series, owngoals: pd.Series) -> Features:
    """The body of :func:`goalscore`, shared with the atomic twin, which passes its goal and own-goal atoms.

    The first row with a team names side A. A team-less row's goal or own goal counts for no team (owner ruling
    143)."""
    actions = require_typed_ids("goalscore", actions)
    codes = pd.factorize(actions["team_id"])[0]  # one pass for both masks; a missing id is -1
    known = codes >= 0
    is_a = codes == codes[known.argmax()] if known.any() else known
    is_b = known & ~is_a
    g, og = goals.to_numpy(dtype=bool, na_value=False), owngoals.to_numpy(dtype=bool, na_value=False)
    goals_a, goals_b = (g & is_a) | (og & is_b), (g & is_b) | (og & is_a)
    score_a = np.cumsum(goals_a, dtype=np.int64) - goals_a
    score_b = np.cumsum(goals_b, dtype=np.int64) - goals_b
    team, opp = np.where(is_a, score_a, score_b), np.where(is_a, score_b, score_a)
    cols = {"goalscore_team": team, "goalscore_opponent": opp, "goalscore_diff": team - opp}
    if not known.all():
        cols = {k: pd.arrays.IntegerArray(v, ~known) for k, v in cols.items()}
    return pd.DataFrame(cols, index=actions.index)
