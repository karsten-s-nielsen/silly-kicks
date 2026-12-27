"""Event-only game-state derivation for the in-game win-probability model.

Per action, the PRE-action state: cumulative score (id-based, ADR-018 own-goal-by-result), absolute
match minute (rebuilt from the period-relative ``time_seconds``), ``score_diff`` in the acting-team
perspective, ``home`` flag, and the ``man_advantage`` red-card differential (direct red + second
yellow). No ``add_names``, no ``vaep`` import -- the id-based goal rule mirrors ``match_outcome``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from silly_kicks._missing import float_values, time_range
from silly_kicks.id_compat import canonical_id, canonical_id_series, same_id
from silly_kicks.spadl import config as _spadl
from silly_kicks.spadl._goals import goal_mask, in_match_mask, owngoal_mask
from silly_kicks.spadl.utils import _chronological_order

from ._config import WinProbabilityParams

_RED = _spadl.result_id["red_card"]
_YELLOW = _spadl.result_id["yellow_card"]
_FOUL = _spadl.actiontype_id["foul"]

# Absolute-minute offset per period start (regulation + extra time). Period 5 (the shoot-out) is no part of the
# match (`spadl._goals.in_match_mask`): its rows hold the end state.
_PERIOD_OFFSET_MIN = {1: 0, 2: 45, 3: 90, 4: 105, 5: 120}


def _home_team_map(actions: pd.DataFrame, games: pd.DataFrame | None) -> dict:
    """{canonical game: home team} (ADR-019): ``games`` may spell a game id another way than ``actions``."""
    if games is not None:
        return dict(zip(canonical_id_series(games["game_id"]), games["home_team_id"], strict=False))
    if "home_team_id" in actions.columns:
        return dict(zip(canonical_id_series(actions["game_id"]), actions["home_team_id"], strict=False))
    raise ValueError(
        "derive_match_states: home_team_id required via `games` (game_id, home_team_id) "
        "or an actions['home_team_id'] column"
    )


def derive_match_states(
    actions: pd.DataFrame,
    *,
    games: pd.DataFrame | None = None,
    params: WinProbabilityParams,
) -> pd.DataFrame:
    """Per-action PRE-action game state. Pure -- never mutates ``actions``.

    A shoot-out row (period 5) is no part of the match: it moves no score, adds no card and sets no
    final minute, and its state is the end state of the match: the final score, 0 minutes remaining, and its clock at
    the final minute.

    An action with no time has no ``absolute_minute``. Its state is resolved where its earliest and its latest moment
    are in one interval of the model, and ``minutes_remaining`` is then that of its earliest moment. Where such an
    action comes after the last one with a time, ``end_unknown`` is true: the minutes are those to that last action.
    """
    home_map = _home_team_map(actions, games)
    # One game per canonical id (ADR-019). A game spelled two ways sorts by its canonical key, so it stays one block;
    # otherwise the raw sort keeps today's order. Each state row keeps its own spelling.
    cg = canonical_id_series(actions["game_id"])
    by = "_cg" if cg.nunique() != actions["game_id"].nunique() else "game_id"
    a = actions.assign(_cg=cg.to_numpy())
    a = a.iloc[_chronological_order(a.assign(game_id=a[by]))].reset_index(drop=True)
    # The period and the time read once (ADR-141): each game takes its rows of them by position.
    period_all, (first_all, last_all) = float_values(a["period_id"]), time_range(a)

    rows: list[dict] = []
    for game_key, g in a.groupby("_cg", sort=False):
        game_ids = g["game_id"].to_numpy()
        home_id = home_map.get(game_key)
        teams = list(pd.unique(canonical_id_series(g["team_id"]).dropna()))
        goals = {t: 0 for t in teams}
        reds = {t: 0 for t in teams}
        yellows: dict = {t: {} for t in teams}
        scored_np = goal_mask(g).to_numpy(dtype=bool)
        og_np = owngoal_mask(g).to_numpy(dtype=bool)
        g_pos = g.index.to_numpy()
        period_np = period_all[g_pos]
        first_np, last_np = first_all[g_pos], last_all[g_pos]
        in_match = in_match_mask(g)
        timed = in_match & (first_np == last_np)  # a row with no time sets no clock (ADR-141)
        if timed.any():
            last_period = int(period_np[timed].max())
            last_time = float(first_np[timed & (period_np == last_period)].max())
            final_min = _PERIOD_OFFSET_MIN.get(last_period, 90) + last_time / 60.0
        else:
            final_min = 0.0
        final_min = max(final_min, params.regulation_minutes)
        # an action with no time in the last period with one, or in a later period, and no action with a time after it
        end_unknown = bool((in_match & np.isinf(last_np) & ~(period_np < period_np[timed].max(initial=0))).any())
        for j, (_, r) in enumerate(g.iterrows()):
            t = r["team_id"]
            key = canonical_id(t)  # the tallies key the team canonically (ADR-019); the row keeps its spelling
            opp_candidates = [x for x in teams if not same_id(x, t)]
            opp = opp_candidates[0] if len(opp_candidates) == 1 else None
            shootout = not bool(in_match[j])
            minutes = [final_min] * 2  # the earliest and the latest minute of the row
            if not shootout:
                offset = _PERIOD_OFFSET_MIN.get(int(period_np[j]), 0)
                minutes = [offset + float(edge[j]) / 60.0 for edge in (first_np, last_np)]
            left = [max(final_min - minute, 0.0) for minute in minutes]
            # The model reads the minute through the number of its interval alone.
            one_interval = bool(
                np.ceil(left[0] / params.interval_minutes) == np.ceil(left[1] / params.interval_minutes)
            )
            own_s = goals.get(key, 0)
            opp_s = goals.get(opp, 0) if opp is not None else 0
            man = (reds.get(opp, 0) - reds.get(key, 0)) if opp is not None else 0
            # no one interval or no period: the state is not resolved (ADR-141)
            resolved = home_id is not None and opp is not None and one_interval and period_np[j] == period_np[j]
            rows.append(
                {
                    "game_id": game_ids[j],
                    "action_id": int(r["action_id"]),
                    "period_id": int(period_np[j]) if period_np[j] == period_np[j] else pd.NA,
                    "team_id": t,
                    "absolute_minute": minutes[0] if minutes[0] == minutes[1] else np.nan,
                    "minutes_remaining": left[0] if one_interval else np.nan,
                    "own_score": own_s,
                    "opp_score": opp_s,
                    "score_diff": own_s - opp_s,
                    "home": (home_id is not None and same_id(t, home_id)),
                    "man_advantage": int(man),
                    "state_source": "resolved" if resolved else "unresolved",
                    "end_unknown": end_unknown and not shootout,
                }
            )
            # advance running tallies AFTER recording the pre-action state; a shoot-out row advances none
            if shootout:
                continue
            if bool(scored_np[j]):
                goals[key] = goals.get(key, 0) + 1
            elif bool(og_np[j]) and opp is not None:
                goals[opp] = goals.get(opp, 0) + 1
            if r["type_id"] == _FOUL and r["result_id"] == _RED:
                reds[key] = reds.get(key, 0) + 1
            elif r["type_id"] == _FOUL and r["result_id"] == _YELLOW:
                pid = canonical_id(r.get("player_id"))  # one player however the rows spell the id (ADR-019)
                if isinstance(pid, str):
                    yellows[key][pid] = yellows[key].get(pid, 0) + 1
                    if yellows[key][pid] >= 2:
                        reds[key] = reds.get(key, 0) + 1  # second yellow -> red
    return pd.DataFrame(rows).astype({"man_advantage": "int64", "home": "boolean"})
