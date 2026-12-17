"""SkillCorner derived action inference.

Produces SPADL actions that are not directly mapped from ``player_possession``
dispatch but inferred from cross-referencing event types:

- Defensive actions (interceptions, tackles) from ``start_type`` + OBE
- Keeper saves from shot -> opponent-possession sequences
- Restarts and penalties from the markers of the possessions around them (ADR-146)

All returned DataFrames have partial SPADL columns (at minimum:
``period_id``, ``time_seconds``, ``team_id``, ``player_id``, ``start_x``,
``start_y``, ``type_id``, ``result_id``, ``bodypart_id``,
``action_provenance``). The caller merges them into the main action stream.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from silly_kicks._frame_index import group_rows
from silly_kicks._missing import float_values
from silly_kicks.id_compat import ids_equal

from . import config as spadlconfig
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


#: The restarts that a marker can name, each with its type and its type when it is short.
_RESTART_TYPES = {
    "corner": ("corner_crossed", "corner_short"),
    "free_kick": ("freekick_crossed", "freekick_short"),
    "goal_kick": ("goalkick", "goalkick"),
    "throw_in": ("throw_in", "throw_in"),
    "penalty": ("shot_penalty", "shot_penalty"),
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
      and a restart with no possession of its own, end at their start and are a success when the team's score rises.
    - **Time:** ``time_source`` is ``"reception"``: the time is a limit, 0.02 s before the first touch. It is missing
      for a restart with no possession of its own. The time of that row gives its place in the order and nothing else.
    - ``gap_start`` **and** ``touch``: the end of the possession before and the start of the one after.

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
    known = follows[b] & ((after[a, 0] == "") | (after[a, 0] == kind))
    x, y = (np.where(known, v, np.nan) for v in place(a, "end"))
    corner, goal_kick, penalty = (kind == name for name in ("corner", "goal_kick", "penalty"))
    touchline = np.where(np.isnan(y), np.nan, np.where(y < width / 2, 0.0, width))
    start_x = np.select([corner, goal_kick, penalty], [length, _RULE_POINT[0], _PENALTY_SPOT[0]], x)
    start_y = np.select(
        [corner, goal_kick, penalty, kind == "throw_in"], [np.nan, _RULE_POINT[1], _PENALTY_SPOT[1], touchline], y
    )

    passed = touched & ~penalty
    touch_x, touch_y = place(b, "start")
    success = np.where(passed, same(b), follows[b] & (score(b) > score(a)))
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
            "type_id": [spadlconfig.actiontype_id[_RESTART_TYPES[k][int(s)]] for k, s in zip(kind, short, strict=True)],
            "result_id": np.where(success, spadlconfig.result_id["success"], spadlconfig.result_id["fail"]),
            "result_source": "inferred",
            "bodypart_id": np.where(
                kind == "throw_in", spadlconfig.bodypart_id["other"], spadlconfig.bodypart_id["foot"]
            ),
            "action_provenance": "derived",
            "time_source": np.where(touched & timed[b], "reception", None),
            "gap_start": np.where(follows[b], np.fmax(start[a], stop[a]), -np.inf),
            "touch": start[b],
        }
    )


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
