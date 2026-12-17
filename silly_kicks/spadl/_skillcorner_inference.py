"""SkillCorner derived action inference.

Produces SPADL actions that are not directly mapped from ``player_possession``
dispatch but inferred from cross-referencing event types:

- Defensive actions (interceptions, tackles) from ``start_type`` + OBE
- Keeper saves from shot -> opponent-possession sequences
- Restarts and penalties from the markers of the possessions around them (ADR-146)
- The goals that no possession shows, from the goal markers, the score and the result (ADR-146)

All returned DataFrames have partial SPADL columns (at minimum:
``period_id``, ``time_seconds``, ``team_id``, ``player_id``, ``start_x``,
``start_y``, ``type_id``, ``result_id``, ``bodypart_id``,
``action_provenance``). The caller merges them into the main action stream.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from silly_kicks._frame_index import group_rows
from silly_kicks._missing import float_values
from silly_kicks.id_compat import canonical_id, ids_equal

from . import config as spadlconfig
from ._goals import goal_mask
from ._restart_kicks import SHORT_RESTART_M

_OBE_TEMPORAL_WINDOW: float = 2.0  # seconds


def _is_defensive_start_type(start_type: pd.Series) -> pd.Series:
    """True for start_type values that indicate a possession win."""
    return start_type.str.endswith("_interception", na=False) | (start_type == "recovery")


def infer_defensive_actions(
    pp: pd.DataFrame,
    obe: pd.DataFrame,
) -> pd.DataFrame:
    """Infer interceptions and tackles from start_type + OBE cross-referencing.

    Parameters
    ----------
    pp : pd.DataFrame
        ``player_possession`` rows, sorted chronologically.
        Required columns: ``event_id``, ``period``, ``time_seconds``,
        ``team_id``, ``player_id``, ``start_type``, ``x_start``, ``y_start``.
    obe : pd.DataFrame
        ``on_ball_engagement`` rows.
        Required columns: ``period``, ``time_seconds``, ``team_id``,
        ``player_id``, ``end_type``, ``x_start``, ``y_start``.

    Returns
    -------
    pd.DataFrame
        Derived defensive actions with partial SPADL columns. A possession with no period or no time, in
        any spelling (NaN, None, ``pd.NA``), gives an interception with the same missing value; with no
        period it pairs with no ``direct_regain`` engagement (ADR-141, Part 3).
    """
    defensive_mask = _is_defensive_start_type(pp["start_type"])
    if not defensive_mask.any():
        return pd.DataFrame()

    rows: list[dict] = []
    obe_regains = obe[obe["end_type"] == "direct_regain"] if len(obe) > 0 else pd.DataFrame()
    # ADR-068: pre-group the direct_regain OBE rows by (period, team_id) ONCE, instead of
    # re-filtering the whole obe_regains table per defensive row (was O(n_defensive * n_obe)). The
    # per-row candidate set is then an O(1) group lookup + the temporal-window filter; the exact
    # (|dt|, time_seconds, player_id) sort/pick below is unchanged -> byte-identical.
    obe_groups = group_rows(obe_regains, ("period", "team_id")) if len(obe_regains) > 0 else None

    # One read of each column (ADR-141): a missing value in any spelling as NaN, numeric text as its number.
    periods = float_values(pp["period"])
    times = float_values(pp["time_seconds"])
    positions = np.flatnonzero(defensive_mask.to_numpy(dtype=bool))
    for pos, idx in zip(positions, pp.index[defensive_mask], strict=True):
        row = pp.loc[idx]
        period = row["period"]
        t = row["time_seconds"]

        # Default: interception from start_type
        action_type = spadlconfig.actiontype_id["interception"]
        player = row["player_id"]
        team = row["team_id"]
        x = row["x_start"]
        y = row["y_start"]

        # OBE upgrade: check for direct_regain within temporal window + same team. A row with no period pairs
        # with no engagement (ADR-141): it stays an interception.
        if obe_groups is not None and not pd.isna(period):
            same_period_team = obe_groups.get(period, row["team_id"])  # O(1): same (period, team_id)
            candidates = same_period_team[(same_period_team["time_seconds"] - t).abs() <= _OBE_TEMPORAL_WINDOW]
            if len(candidates) > 0:
                # Order-insensitive pick (ADR-065): nearest in time, ties broken by CONTENT columns
                # that are always present on an OBE row (``time_seconds`` then ``player_id``), NOT by
                # positional ``argmin()`` (first-on-tie in obe's INPUT row order, so two equidistant
                # same-team ``direct_regain`` rows would flip the tackle's attributed
                # player/team/coords when the input is permuted). ``event_id`` is deliberately NOT
                # used: it is not a guaranteed OBE column at this seam.
                best = (
                    candidates.assign(_dt=(candidates["time_seconds"] - t).abs())
                    .sort_values(["_dt", "time_seconds", "player_id"], kind="mergesort")
                    .iloc[0]
                )
                action_type = spadlconfig.actiontype_id["tackle"]
                player = best["player_id"]
                team = best["team_id"]
                x = best["x_start"]
                y = best["y_start"]

        rows.append(
            {
                "event_id": row["event_id"],
                "period_id": periods[pos],
                "time_seconds": times[pos] - 0.01,  # just before the native action
                "team_id": team,
                "player_id": player,
                "start_x": float(x),
                "start_y": float(y),
                "end_x": float(x),
                "end_y": float(y),
                "type_id": action_type,
                "result_id": spadlconfig.result_id["success"],
                "bodypart_id": spadlconfig.bodypart_id["foot"],
                "action_provenance": "derived",
            }
        )

    return pd.DataFrame(rows)


#: The restarts that a marker can name, each with its type, its type when it is short, and its type when it is a goal.
_RESTART_TYPES = {
    "corner": ("corner_crossed", "corner_short"),
    "free_kick": ("freekick_crossed", "freekick_short", "shot_freekick"),
    "goal_kick": ("goalkick", "goalkick"),
    "throw_in": ("throw_in", "throw_in"),
    "penalty": ("shot_penalty", "shot_penalty", "shot_penalty"),
}
_MARKER = f"^({'|'.join(_RESTART_TYPES)})_(for|against)$"
#: A restart sits this far before the next possession starts, so it follows each action of the possession before. A
#: restart with no possession of its own comes before the next restart of its gap.
TO_TOUCH_S, _TO_NEXT_RESTART_S = 0.02, 0.03


def infer_restarts(pp: pd.DataFrame) -> pd.DataFrame:
    """One row for each restart of a SkillCorner match: corner, free kick, goal kick, throw-in and penalty (ADR-146).

    The files have no restart event. A marker stands on the possession before the gap, on the one after it, or on both.
    The marker after one possession and the same marker before the next one are one restart. A marker after the last
    possession of a period is none.

    ``pp``: the possessions in the order of their start, with ``event_id``, ``period``, ``start_seconds``,
    ``end_seconds``, ``team_id``, the two marker columns ``game_interruption_before`` and ``game_interruption_after``,
    the two scores, and the places ``x_start``, ``y_start``, ``x_end``, ``y_end`` in SPADL metres, each in the
    direction of its own team.

    - **Player:** none, because the files do not name the taker.
    - **Place:** the spot of a goal kick and of a penalty is the rule's. A throw-in and a free kick are where the
      possession before ended. It is missing when that possession ended in another restart. A corner has no ``y``:
      only the ball shows its side.
    - **End and result:** the start of the first possession, and if that possession is the restart team's. A penalty,
      and a restart with no possession of its own, end at their start. Where the next possession has the marker of the
      penalty, the ball stayed in play: no goal, and a goal of that possession is a rebound. But when that possession is
      the other team's and the score rises, it is the kick-off after the goal. Else they are a success when the team's
      score rises. A penalty or a free kick is a goal also when the next possession has the goal marker of its team and
      is not that goal, and such a free kick is a ``shot_freekick``.
    - **Time:** ``time_source`` is ``"reception"``: the time is a limit, 0.02 s before the first touch. It is missing
      for a restart with no possession of its own. The time of that row gives its place in the order and nothing else.
    - ``gap_start``, ``touch`` **and** ``own``: the end of the possession before, the start of the one after, and if
      that one is the restart's own. Such a restart is the last thing in its gap.

    Examples
    --------
    The ball goes out for a corner, and the next possession is the corner team's:

    >>> import pandas as pd
    >>> pp = pd.DataFrame({"event_id": ["e0", "e1"], "period": [1, 1], "start_seconds": [10.0, 33.0],
    ...     "end_seconds": [12.0, 35.0],
    ...     "team_id": ["A", "A"], "x_start": [50.0, 100.0], "y_start": [34.0, 30.0], "x_end": [104.0, 90.0],
    ...     "y_end": [60.0, 34.0], "game_interruption_before": [None, "corner_for"],
    ...     "game_interruption_after": ["corner_for", None], "team_score": [0, 0], "opponent_team_score": [0, 0]})
    >>> infer_restarts(pp)[["original_event_id", "time_seconds", "start_x", "end_x", "time_source"]].values.tolist()
    [['e1', 32.98, 105.0, 100.0, 'reception']]
    """
    from silly_kicks.tracking._gk_geometry import _PENALTY_SPOT, _RULE_POINT

    length, width = spadlconfig.field_length, spadlconfig.field_width
    p = pp.reset_index(drop=True)
    before, after = (
        p[f"game_interruption_{side}"].astype("string").str.extract(_MARKER).fillna("").to_numpy(dtype=object)
        for side in ("before", "after")
    )
    period, start, stop = (float_values(p[c]) for c in ("period", "start_seconds", "end_seconds"))
    timed = ~np.isnan(period) & ~np.isnan(start)
    # A possession of the same period comes before. One with no period or time has no neighbour (ADR-141).
    follows = np.r_[False, timed[1:] & timed[:-1] & (period[1:] == period[:-1])][: len(p)]
    own = np.flatnonzero(before[:, 0] != "")
    other = np.flatnonzero((after[:-1, 0] != "") & follows[1:] & (after[:-1, 0] != before[1:, 0]))
    # the first restart of a gap comes before the second, also in the table
    marked, b = np.r_[other, own], np.r_[other + 1, own]  # the possession with the marker, and the one after the gap
    touched = np.arange(len(b)) >= len(other)  # the possession after the gap is the restart's own
    kind, sign = np.r_[after[other], before[own]].T

    ids = p["team_id"].to_numpy(dtype=object)
    teams = p["team_id"].dropna().unique()
    opponent = dict(zip(teams, teams[::-1], strict=True)) if len(teams) == 2 else {}
    team = np.array(
        [t if s == "for" else opponent.get(t) for t, s in zip(ids[marked], sign, strict=True)], dtype=object
    )

    def same(i: np.ndarray) -> np.ndarray:
        return ids_equal(pd.Series(ids[i]), pd.Series(team, dtype=object)).to_numpy()

    def place(i: np.ndarray, at: str) -> tuple[np.ndarray, np.ndarray]:
        x, y = (p[f"{axis}_{at}"].to_numpy(dtype=float)[i] for axis in "xy")
        return np.where(same(i), x, length - x), np.where(same(i), y, width - y)

    def score(i: np.ndarray) -> np.ndarray:
        own_score, opponent_score = (float_values(p[c])[i] for c in ("team_score", "opponent_team_score"))
        return np.where(same(i), own_score, opponent_score)

    a = np.where(follows[b], b - 1, 0)
    rises = follows[b] & (score(b) > score(a))
    known = follows[b] & ((after[a, 0] == "") | (after[a, 0] == kind))
    x, y = (np.where(known, v, np.nan) for v in place(a, "end"))
    corner, goal_kick, penalty = (kind == name for name in ("corner", "goal_kick", "penalty"))
    touched &= ~(penalty & rises & ~same(b))  # that possession is the kick-off after the goal
    touchline = np.where(np.isnan(y), np.nan, np.where(y < width / 2, 0.0, width))
    start_x = np.select([corner, goal_kick, penalty], [length, _RULE_POINT[0], _PENALTY_SPOT[0]], x)
    start_y = np.select(
        [corner, goal_kick, penalty, kind == "throw_in"], [np.nan, _RULE_POINT[1], _PENALTY_SPOT[1], touchline], y
    )

    passed = touched & ~penalty
    touch_x, touch_y = place(b, "start")
    marker, end = (p[f"game_interruption_{side}"].to_numpy(dtype=object)[b] for side in ("before", "after"))
    goal = (penalty | (kind == "free_kick")) & (marker == np.where(same(b), "goal_for", "goal_against"))
    goal &= ~(same(b) & (end == "goal_for"))  # the next possession is the goal
    success = np.where(passed, same(b), goal | (~touched & rises))
    to_y = np.where(corner, np.minimum(touch_y, width - touch_y), touch_y - start_y)  # a corner: to the nearer flag
    short = passed & success & (np.hypot(touch_x - start_x, to_y) < SHORT_RESTART_M)
    return pd.DataFrame(
        {
            "original_event_id": p["event_id"].to_numpy(dtype=object)[b],
            "period_id": period[b],
            "time_seconds": start[b] - np.where(touched, TO_TOUCH_S, _TO_NEXT_RESTART_S),
            "team_id": team,
            "player_id": pd.NA,
            "start_x": start_x,
            "start_y": start_y,
            "end_x": np.where(passed, touch_x, start_x),
            "end_y": np.where(passed, touch_y, start_y),
            "type_id": [
                spadlconfig.actiontype_id[_RESTART_TYPES[k][i]]
                for k, i in zip(kind, np.where(goal, 2, short.astype(int)), strict=True)
            ],
            "result_id": np.where(success, spadlconfig.result_id["success"], spadlconfig.result_id["fail"]),
            "result_source": "inferred",
            "bodypart_id": np.where(
                kind == "throw_in", spadlconfig.bodypart_id["other"], spadlconfig.bodypart_id["foot"]
            ),
            "action_provenance": "derived",
            "time_source": np.where(touched & timed[b], "reception", None),
            "gap_start": np.where(follows[b], np.fmax(start[a], stop[a]), -np.inf),
            "touch": start[b],
            "own": touched,
        }
    )


def infer_goals(
    pp: pd.DataFrame, restarts: pd.DataFrame, result: dict, players: Sequence[Mapping]
) -> tuple[np.ndarray, pd.DataFrame]:
    """The goals of the match file: the marker after each possession, and ``restarts`` with a row for each other goal.

    The files show a goal in three ways: ``goal_for`` after the shot, a goal marker on a possession beside the gap, or a
    rise of the score alone. The first is a goal already, and so is a penalty or a free kick of ``restarts`` that
    scored. Each other goal, in the order of the match and up to the ``result``, is the shot of its team beside the gap.
    With no such shot it is a row of its own (ADR-146), with no place and no time, because the files give none. It is a
    shot, or an own goal when the goals of the team's own players are all found. It stands before the kick of a restart
    with a possession of its own, and after a restart with none, which can have led to it.
    A shot with ``goal_for`` is no goal when its player has fewer goals in the match file and the other team has an own
    goal: that own goal is the row, and the shot gets the marker ``goal_of_another``.

    ``pp`` as in :func:`infer_restarts`, with ``end_type`` and ``player_id``. ``result``: the goals that count for each
    team. ``players`` as in the match file, with ``id``, ``team_id``, ``goal`` and ``own_goal``. They name the scorer of
    a goal or an own goal with no player, also of a penalty, when one player is possible. A goal that no player of the
    team has left is an own goal. Without the ``goal`` counts, a goal can name no player or become an own goal.

    Examples
    --------
    Team A wins 1-0, and the one trace of the goal is the marker on the kick-off of team B:

    >>> import pandas as pd
    >>> pp = pd.DataFrame({"event_id": ["e0", "e1"], "period": [1, 1], "start_seconds": [10.0, 70.0],
    ...     "end_seconds": [12.0, 72.0], "team_id": ["A", "B"], "player_id": [1, 2], "end_type": ["pass", "pass"],
    ...     "game_interruption_before": [None, "goal_against"], "game_interruption_after": [None, None],
    ...     "team_score": [0, 0], "opponent_team_score": [0, 1]})
    >>> columns = ["original_event_id", "time_seconds", "team_id", "type_id", "result_id", "own"]
    >>> no_restart = pd.DataFrame(columns=columns)
    >>> after, rows = infer_goals(pp, no_restart, {"A": 1, "B": 0}, [])
    >>> after.tolist(), rows[["original_event_id", "team_id", "type_id", "result_id"]].values.tolist()
    ([None, None], [['e1', 'A', 11, 1]])
    """
    p = pp.reset_index(drop=True)
    n, shot, success = len(p), (p["end_type"] == "shot").to_numpy(dtype=bool), spadlconfig.result_id["success"]
    period, start, stop = (float_values(p[c]) for c in ("period", "start_seconds", "end_seconds"))
    scored = restarts[goal_mask(restarts)]
    end, rows, own_left = p["game_interruption_after"].to_numpy(dtype=object, copy=True), [], {}
    last = restarts["own"].to_numpy(dtype=bool)
    kicks = dict(zip(restarts["original_event_id"][last], restarts["time_seconds"][last], strict=True))
    taker = p["player_id"]
    left = {canonical_id(q["id"]): q["goal"] for q in players if q.get("goal") is not None}  # goals with no row yet
    squad = [(canonical_id(q["team_id"]), canonical_id(q["id"]), q.get("own_goal") or 0) for q in players]
    for team, other in zip(result, reversed(result), strict=True):
        own = (p["team_id"] == team).to_numpy(dtype=bool)
        by = [i for side, i, own_goals in squad if side == other for _ in range(own_goals)]
        n_own, known, own_scorer = len(by), [], by[0] if len(set(by)) == 1 else pd.NA
        for_it = np.where(own, "goal_for", "goal_against")
        before, after = ((p[f"game_interruption_{side}"] == for_it).to_numpy(bool) for side in ("before", "after"))
        after_restart = p["event_id"].isin(scored["original_event_id"][scored["team_id"] == team])
        for j in np.flatnonzero(own & shot & after):
            if left.get(taker[j], 1) > 0 or len(by) == 0:
                left[taker[j]] = left.get(taker[j], 1) - 1
                known.append(j)
            else:
                end[j] = "goal_of_another"
        known += [*(np.flatnonzero(after_restart) - 1)]
        missing = result[team] - len(known)
        # Gap i comes after possession i. The score rises at the gap of its marker, or one gap before it.
        marked, score = after | np.r_[before[1:], False], p["team_score"].where(own, p["opponent_team_score"])
        rises = np.diff(np.r_[float_values(score), result[team]]) > 0
        for i in np.flatnonzero(marked | (rises & ~np.r_[marked[1:], False])):
            beside = [j for j in (i, i + 1, i - 1, i - 2) if 0 <= j < n]
            shown = [j for j in beside if j in known]
            shots = [j for j in beside if shot[j] and own[j] and end[j] != "goal_for"]
            scorers = [j for j in shots if left.get(taker[j], 1) > 0 and end[j] != "goal_of_another"]
            if shown:
                known.remove(shown[0])
            elif missing > 0 and scorers:
                end[scorers[0]], missing = "goal_for", missing - 1
                left[taker[scorers[0]]] = left.get(taker[scorers[0]], 1) - 1
            elif missing > 0:
                own_goal = n_own > 0 and (len(shots) > 0 or missing <= n_own)
                n_own, missing = n_own - own_goal, missing - 1
                end[shots[:1]] = "goal_of_another"  # no goal, and no keeper saved it
                ends = i + 1 == n or period[i + 1] != period[i]  # the last possession of its period
                event = p["event_id"][i if ends else i + 1]
                rows.append(
                    {
                        "original_event_id": event,
                        "period_id": period[i],
                        "time_seconds": np.fmax(start[i], stop[i]) + TO_TOUCH_S
                        if ends
                        else kicks.get(event, start[i + 1] - TO_TOUCH_S),
                        "team_id": other if own_goal else team,
                        "player_id": own_scorer if own_goal else pd.NA,
                        **dict.fromkeys(("start_x", "start_y", "end_x", "end_y"), np.nan),
                        "type_id": spadlconfig.actiontype_id["bad_touch" if own_goal else "shot"],
                        "result_id": spadlconfig.result_id["owngoal"] if own_goal else success,
                        "result_source": "inferred",
                        "bodypart_id": spadlconfig.bodypart_id["foot"],
                        "action_provenance": "derived",
                        "time_source": None,
                    }
                )
        own_left[other] = n_own, own_scorer
    # At one time the order of the table decides.
    table = (
        pd.concat([restarts[~last], pd.DataFrame(rows), restarts[last]], ignore_index=True) if rows else restarts.copy()
    )
    for team, other in zip(result, reversed(result), strict=True):
        nameless = goal_mask(table) & (table["team_id"] == team) & table["player_id"].isna()
        names = [i for side, i, _ in squad if side == team and left.get(i, 0) > 0]
        if len(names) == 1 and nameless.sum() <= left[names[0]]:
            table.loc[nameless, "player_id"] = names[0]
        elif left and not names and 0 < nameless.sum() <= own_left[other][0]:
            table.loc[nameless, ["start_x", "start_y", "end_x", "end_y"]] = np.nan
            table.loc[nameless, "type_id"] = spadlconfig.actiontype_id["bad_touch"]
            table.loc[nameless, "result_id"] = spadlconfig.result_id["owngoal"]
            table.loc[nameless, "team_id"] = other
            table.loc[nameless, "player_id"] = own_left[other][1]
    return end, table


def infer_keeper_saves(pp: pd.DataFrame) -> pd.DataFrame:
    """Infer keeper saves from shot -> opponent-possession sequences.

    Parameters
    ----------
    pp : pd.DataFrame
        ``player_possession`` rows, sorted chronologically.
        Required columns: ``period``, ``time_seconds``, ``team_id``,
        ``player_id``, ``end_type``, ``x_start``, ``y_start``.
        Optional: ``game_interruption_after``.

    Returns
    -------
    pd.DataFrame
        Derived keeper_save actions with partial SPADL columns.

    Notes
    -----
    Keeper save is attributed to whoever starts the next possession, which is
    typically an outfield player (e.g. CB taking the goal kick), NOT the actual
    GK. This is a data limitation -- SkillCorner does not tag saves natively.
    """
    rows: list[dict] = []
    end_types = pp["end_type"].to_numpy()
    team_ids = pp["team_id"].to_numpy()
    periods = float_values(pp["period"])  # one read of the column (ADR-141)
    gia = (
        pp["game_interruption_after"].to_numpy() if "game_interruption_after" in pp.columns else np.full(len(pp), None)
    )

    for i in range(len(pp) - 1):
        if end_types[i] != "shot":
            continue
        # Only infer save for on-target shots: gi_after is NaN (plausible save)
        # or corner_for (deflected behind goal line by GK/defender).
        # Skip: goal_for (scored), goal_kick_against (missed wide/over bar),
        # free_kick_against (foul), throw_in_* (unusual -- not a save).
        if gia[i] == "goal_for":
            continue
        if not (pd.isna(gia[i]) or gia[i] == "corner_for"):
            continue
        if team_ids[i] == team_ids[i + 1]:
            continue

        next_row = pp.iloc[i + 1]
        rows.append(
            {
                "period_id": periods[i + 1],
                "time_seconds": float(next_row["time_seconds"]) - 0.01,
                "team_id": next_row["team_id"],
                "player_id": next_row["player_id"],
                "start_x": float(next_row["x_start"]),
                "start_y": float(next_row["y_start"]),
                "end_x": float(next_row["x_start"]),
                "end_y": float(next_row["y_start"]),
                "type_id": spadlconfig.actiontype_id["keeper_save"],
                "result_id": spadlconfig.result_id["success"],
                "bodypart_id": spadlconfig.bodypart_id["foot"],
                "action_provenance": "derived",
            }
        )

    return pd.DataFrame(rows)
