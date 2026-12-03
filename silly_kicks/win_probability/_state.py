"""Event-only game-state derivation for the in-game win-probability model.

Per action, the PRE-action state: cumulative score (id-based, ADR-018 own-goal-by-result), absolute
match minute (rebuilt from the period-relative ``time_seconds``), ``score_diff`` in the acting-team
perspective, ``home`` flag, and the ``man_advantage`` red-card differential (direct red + second
yellow). No ``add_names``, no ``vaep`` import -- the id-based goal rule mirrors ``match_outcome``.
"""

from __future__ import annotations

import pandas as pd

from silly_kicks.id_compat import canonical_id, canonical_id_series, same_id
from silly_kicks.spadl import config as _spadl
from silly_kicks.spadl._goals import goal_mask, in_match_mask, owngoal_mask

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
    """
    home_map = _home_team_map(actions, games)
    # One game per canonical id (ADR-019). A game spelled two ways sorts by its canonical key, so it stays one block;
    # otherwise the raw sort keeps today's order. Each state row keeps its own spelling.
    cg = canonical_id_series(actions["game_id"])
    by = "_cg" if cg.nunique() != actions["game_id"].nunique() else "game_id"
    a = actions.assign(_cg=cg.to_numpy()).sort_values([by, "period_id", "time_seconds", "action_id"])
    a = a.reset_index(drop=True)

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
        # a card is a foul row with a card result; a missing result is no card (NA-safe, as the goal masks)
        foul = (g["type_id"] == _FOUL).to_numpy(dtype=bool)
        red_np = foul & g["result_id"].eq(_RED).fillna(False).to_numpy(dtype=bool)
        yellow_np = foul & g["result_id"].eq(_YELLOW).fillna(False).to_numpy(dtype=bool)
        period_np = g["period_id"].to_numpy()
        time_np = g["time_seconds"].to_numpy()
        in_match = in_match_mask(g)
        if in_match.any():
            last_period = int(period_np[in_match].max())
            last_time = float(time_np[in_match & (period_np == last_period)].max())
            final_min = _PERIOD_OFFSET_MIN.get(last_period, 90) + last_time / 60.0
        else:
            final_min = 0.0
        final_min = max(final_min, params.regulation_minutes)
        for j, (_, r) in enumerate(g.iterrows()):
            t = r["team_id"]
            key = canonical_id(t)  # the tallies key the team canonically (ADR-019); the row keeps its spelling
            opp_candidates = [x for x in teams if not same_id(x, t)]
            opp = opp_candidates[0] if len(opp_candidates) == 1 else None
            shootout = not bool(in_match[j])
            abs_min = (
                final_min
                if shootout
                else _PERIOD_OFFSET_MIN.get(int(r["period_id"]), 0) + float(r["time_seconds"]) / 60.0
            )
            own_s = goals.get(key, 0)
            opp_s = goals.get(opp, 0) if opp is not None else 0
            man = (reds.get(opp, 0) - reds.get(key, 0)) if opp is not None else 0
            rows.append(
                {
                    "game_id": game_ids[j],
                    "action_id": int(r["action_id"]),
                    "period_id": int(r["period_id"]),
                    "team_id": t,
                    "absolute_minute": abs_min,
                    "minutes_remaining": max(final_min - abs_min, 0.0),
                    "own_score": own_s,
                    "opp_score": opp_s,
                    "score_diff": own_s - opp_s,
                    "home": (home_id is not None and same_id(t, home_id)),
                    "man_advantage": int(man),
                    "state_source": "resolved" if (home_id is not None and opp is not None) else "unresolved",
                }
            )
            # advance running tallies AFTER recording the pre-action state; a shoot-out row advances none
            if shootout:
                continue
            if bool(scored_np[j]):
                goals[key] = goals.get(key, 0) + 1
            elif bool(og_np[j]) and opp is not None:
                goals[opp] = goals.get(opp, 0) + 1
            if red_np[j]:
                reds[key] = reds.get(key, 0) + 1
            elif yellow_np[j]:
                pid = canonical_id(r.get("player_id"))  # one player however the rows spell the id (ADR-019)
                if isinstance(pid, str):
                    yellows[key][pid] = yellows[key].get(pid, 0) + 1
                    if yellows[key][pid] >= 2:
                        reds[key] = reds.get(key, 0) + 1  # second yellow -> red
    return pd.DataFrame(rows).astype({"man_advantage": "int64", "home": "boolean"})
