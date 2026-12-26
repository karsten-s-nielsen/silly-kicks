"""Implements the label tranformers of the VAEP framework."""

from __future__ import annotations

import warnings
from typing import Any, Literal

import numpy as np
import pandas as pd

import silly_kicks.spadl.config as spadl
from silly_kicks._missing import agreed, float_values, in_each_reading, missing_rows, scan_rows, time_range
from silly_kicks.id_compat import ids_differ, ids_equal, ids_match
from silly_kicks.spadl._goals import goal_mask as _is_goal
from silly_kicks.spadl._goals import owngoal_mask as _is_owngoal

# The goal and own-goal predicates are the library's one goal rule (ADR-138, ADR-018), in
# silly_kicks.spadl._goals, imported above as _is_goal / _is_owngoal. They read type_id, else type_name,
# so the label input contract (type_name + result_id) holds.


def _warn_if_nr_actions_ignored(nr_actions: int, window: str) -> None:
    if nr_actions != 10 and window != "action":
        warnings.warn(
            f"nr_actions={nr_actions} is ignored when window={window!r}; only window='action' uses nr_actions",
            UserWarning,
            stacklevel=3,
        )


def _require_column(actions: pd.DataFrame, col: str, window: str) -> None:
    if col not in actions.columns:
        raise ValueError(
            f"window={window!r} requires a '{col}' column. "
            + (
                "Call add_possessions() first."
                if col == "possession_id"
                else f"Ensure '{col}' is present in the actions DataFrame."
            )
        )


def _label_xg(actions: pd.DataFrame, xg_column: str, goal: pd.Series | np.ndarray) -> pd.Series:
    """The xG that a label reads. A goal with no xG keeps the missing value, so each label that sees it is missing (with
    0 the label would say that no chance came); any other row with none, an own goal too, has 0."""
    xg = pd.Series(float_values(actions[xg_column]), index=actions.index)
    return xg.where(xg.notna() | np.asarray(goal, dtype=bool), 0.0)


def scores(
    actions: pd.DataFrame,
    nr_actions: int = 10,
    xg_column: str | None = None,
    *,
    window: Literal["action", "possession", "time"] = "action",
    window_seconds: float = 15.0,
) -> pd.DataFrame:
    """Determine whether the team possessing the ball scored a goal within the next window.

    Parameters
    ----------
    actions : pd.DataFrame
        The actions of a game.
    nr_actions : int, default=10  # noqa: DAR103
        Number of actions after the current action to consider.
        Only used when ``window="action"``.
    xg_column : str or None, default=None  # noqa: DAR103
        If provided, return xG-weighted scoring probability instead of boolean labels.
    window : {"action", "possession", "time"}, default="action"
        Lookahead window mode. ``"action"`` uses ``nr_actions`` (original VAEP).
        ``"possession"`` looks within the same ``possession_id`` chain (requires
        column; call ``add_possessions()`` first — use default params for DTAI-naive,
        or ``merge_brief_opposing_actions=2, brief_window_seconds=2.0,
        defensive_transition_types=("interception", "clearance")`` for DTAI-extended).
        ``"time"`` looks within ``window_seconds`` of the current action's
        ``time_seconds``, bounded by ``period_id``.
    window_seconds : float, default=15.0
        Time window in seconds. Only used when ``window="time"``.

    Returns
    -------
    pd.DataFrame
        A dataframe with a column 'scores' and a row for each action set to
        True if a goal was scored by the team possessing the ball within the
        next window; otherwise False. If xg_column is provided, the column
        contains the maximum xG value instead of a boolean, and is missing where a goal in the window has no xG.
        A label by possession that hangs on an action with no ``possession_id`` is missing too.

    Examples
    --------
    Compute "scores" labels for VAEP training::

        from silly_kicks.spadl import add_names
        from silly_kicks.vaep.labels import scores

        actions_with_names = add_names(actions)
        y_scores = scores(actions_with_names, nr_actions=10)

    Possession-based windowing::

        from silly_kicks.spadl import add_possessions
        actions = add_possessions(actions)
        y_scores = scores(actions, window="possession")

    Time-based windowing (15-second lookahead)::

        y_scores = scores(actions, window="time", window_seconds=15.0)
    """
    _warn_if_nr_actions_ignored(nr_actions, window)

    if window == "action":
        if xg_column is not None:
            return _scores_xg(actions, nr_actions, xg_column)
        return _scores_action(actions, nr_actions)
    elif window == "possession":
        _require_column(actions, "possession_id", window)
        return _scores_possession(actions, xg_column)
    elif window == "time":
        _require_column(actions, "time_seconds", window)
        return _scores_time(actions, window_seconds, xg_column)
    else:
        raise ValueError(f"Unknown window mode: {window!r}")


def _scores_action(actions: pd.DataFrame, nr_actions: int) -> pd.DataFrame:
    """Original VAEP action-count windowed scoring labels."""
    goal = _is_goal(actions)
    owngoal = _is_owngoal(actions)
    team_id = actions["team_id"]

    result = goal.copy()
    for i in range(1, nr_actions):
        shifted_goal = goal.shift(-i, fill_value=False)
        shifted_owngoal = owngoal.shift(-i, fill_value=False)
        shifted_team = team_id.shift(-i)
        same_team = pd.Series(ids_equal(team_id, shifted_team).to_numpy(), index=team_id.index)
        other_team = pd.Series(ids_differ(team_id, shifted_team).to_numpy(), index=team_id.index)
        result = result | (shifted_goal & same_team) | (shifted_owngoal & other_team)

    return pd.DataFrame({"scores": result})  # by name: with no shift step (nr_actions=1) the mask keeps its own name


def concedes(
    actions: pd.DataFrame,
    nr_actions: int = 10,
    xg_column: str | None = None,
    *,
    window: Literal["action", "possession", "time"] = "action",
    window_seconds: float = 15.0,
) -> pd.DataFrame:
    """Determine whether the team possessing the ball conceded a goal within the next window.

    Parameters
    ----------
    actions : pd.DataFrame
        The actions of a game.
    nr_actions : int, default=10  # noqa: DAR103
        Number of actions after the current action to consider.
        Only used when ``window="action"``.
    xg_column : str or None, default=None  # noqa: DAR103
        If provided, return xG-weighted conceding probability.
    window : {"action", "possession", "time"}, default="action"
        Lookahead window mode. See :func:`scores` for details.
    window_seconds : float, default=15.0
        Time window in seconds. Only used when ``window="time"``.

    Returns
    -------
    pd.DataFrame
        A dataframe with a column 'concedes' and a row for each action set to
        True if a goal was conceded by the team possessing the ball within the
        next window; otherwise False. If xg_column is provided, the column
        contains the maximum xG value instead of a boolean, and is missing where a goal in the window has no xG.
        A label by possession that hangs on an action with no ``possession_id`` is missing too.

    Examples
    --------
    Compute "concedes" labels (the dual of ``scores``) for VAEP training::

        from silly_kicks.spadl import add_names
        from silly_kicks.vaep.labels import concedes

        actions_with_names = add_names(actions)
        y_concedes = concedes(actions_with_names, nr_actions=10)
        # y_concedes["concedes"] is bool: True iff the team in possession
        # concedes within the next 10 actions.
    """
    _warn_if_nr_actions_ignored(nr_actions, window)

    if window == "action":
        if xg_column is not None:
            return _concedes_xg(actions, nr_actions, xg_column)
        return _concedes_action(actions, nr_actions)
    elif window == "possession":
        _require_column(actions, "possession_id", window)
        return _concedes_possession(actions, xg_column)
    elif window == "time":
        _require_column(actions, "time_seconds", window)
        return _concedes_time(actions, window_seconds, xg_column)
    else:
        raise ValueError(f"Unknown window mode: {window!r}")


def _concedes_action(actions: pd.DataFrame, nr_actions: int) -> pd.DataFrame:
    """Original VAEP action-count windowed conceding labels."""
    goal = _is_goal(actions)
    owngoal = _is_owngoal(actions)
    team_id = actions["team_id"]

    result = owngoal.copy()
    for i in range(1, nr_actions):
        shifted_goal = goal.shift(-i, fill_value=False)
        shifted_owngoal = owngoal.shift(-i, fill_value=False)
        shifted_team = team_id.shift(-i)
        same_team = pd.Series(ids_equal(team_id, shifted_team).to_numpy(), index=team_id.index)
        other_team = pd.Series(ids_differ(team_id, shifted_team).to_numpy(), index=team_id.index)
        result = result | (shifted_goal & other_team) | (shifted_owngoal & same_team)

    return pd.DataFrame({"concedes": result})  # by name: with no shift step (nr_actions=1) the mask keeps its own name


def _scores_xg(
    actions: pd.DataFrame,
    nr_actions: int,
    xg_column: str,
    *,
    goal: pd.Series | None = None,
    owngoal: pd.Series | None = None,
) -> pd.DataFrame:
    """Compute xG-weighted scoring labels using shift-based vectorization.

    The atomic twin passes its own ``goal``/``owngoal`` masks (atomic SPADL has goal and own-goal atoms)."""
    goal = _is_goal(actions) if goal is None else goal
    owngoal = _is_owngoal(actions) if owngoal is None else owngoal
    xg = _label_xg(actions, xg_column, goal)
    team_id = actions["team_id"]

    # i = 0 is the row itself, whatever its team id: its own goal is in its window, as in the boolean label
    result = xg.where(goal, 0.0)
    for i in range(1, nr_actions):
        shifted_goal = goal.shift(-i, fill_value=False)
        shifted_owngoal = owngoal.shift(-i, fill_value=False)
        shifted_xg = xg.shift(-i, fill_value=0.0)
        shifted_team = team_id.shift(-i)
        same_team = pd.Series(ids_equal(team_id, shifted_team).to_numpy(), index=team_id.index)
        other_team = pd.Series(ids_differ(team_id, shifted_team).to_numpy(), index=team_id.index)
        score_xg = shifted_xg.where(shifted_goal & same_team, 0.0)
        owngoal_xg = shifted_xg.where(shifted_owngoal & other_team, 0.0)
        result = np.maximum(result, score_xg + owngoal_xg)
    return pd.DataFrame({"scores": result})


def _concedes_xg(
    actions: pd.DataFrame,
    nr_actions: int,
    xg_column: str,
    *,
    goal: pd.Series | None = None,
    owngoal: pd.Series | None = None,
) -> pd.DataFrame:
    """Compute xG-weighted conceding labels using shift-based vectorization.

    The atomic twin passes its own ``goal``/``owngoal`` masks (atomic SPADL has goal and own-goal atoms)."""
    goal = _is_goal(actions) if goal is None else goal
    owngoal = _is_owngoal(actions) if owngoal is None else owngoal
    xg = _label_xg(actions, xg_column, goal)
    team_id = actions["team_id"]

    # i = 0 is the row itself, whatever its team id: its own own goal is in its window, as in the boolean label
    result = xg.where(owngoal, 0.0)
    for i in range(1, nr_actions):
        shifted_goal = goal.shift(-i, fill_value=False)
        shifted_owngoal = owngoal.shift(-i, fill_value=False)
        shifted_xg = xg.shift(-i, fill_value=0.0)
        shifted_team = team_id.shift(-i)
        same_team = pd.Series(ids_equal(team_id, shifted_team).to_numpy(), index=team_id.index)
        other_team = pd.Series(ids_differ(team_id, shifted_team).to_numpy(), index=team_id.index)
        concede_xg = shifted_xg.where(shifted_goal & other_team, 0.0)
        owngoal_xg = shifted_xg.where(shifted_owngoal & same_team, 0.0)
        result = np.maximum(result, concede_xg + owngoal_xg)
    return pd.DataFrame({"concedes": result})


def _suffix_after(ev: np.ndarray) -> np.ndarray:
    """``rev[i]`` = aggregate of ``ev[i+1:]`` (max for float, OR for bool); 0/False past the end.

    ``np.maximum.accumulate`` is OR on bool and max on float, so one implementation serves both the
    boolean (any downstream eligible event) and the xG (max downstream eligible xG) label paths.
    """
    rev = np.zeros_like(ev)
    if len(ev) > 1:
        suffix = np.maximum.accumulate(ev[::-1])[::-1]  # suffix[i] = agg(ev[i:])
        rev[:-1] = suffix[1:]  # rev[i] = agg(ev[i+1:])  (strictly downstream)
    return rev


def _possession_labels(
    actions: pd.DataFrame,
    xg: np.ndarray | None,
    *,
    col_name: str,
    same_event: np.ndarray,
    other_event: np.ndarray,
    self_event: np.ndarray,
) -> pd.DataFrame:
    """Vectorized possession-chain windowed label (ADR-068; replaces the O(k^2) scalar-``.loc`` loop).

    A position labels 1 iff a downstream ``same_event`` by its OWN team, or a downstream
    ``other_event`` by the opposing team, occurs within the same possession -- plus a ``self_event``
    at the position itself. **Team-aware:** a possession holds at most two teams (carve-outs can add a
    second to a mostly-one-team chain), so per team present we take the reverse-cumulative aggregate
    of that team's eligible downstream events and index each position by its OWN team. Semantics are
    byte-identical to the prior nested loop: ``same_id`` for same-team (``ids_match``), both-present-
    and-different for opponent (``pd.notna & ~ids_match``); xG path takes the MAX over eligible
    downstream events (the old loop's no-break ``max``), boolean path the OR.
    """
    team = actions["team_id"].to_numpy()
    group_cols = ["game_id", "possession_id"] if "game_id" in actions.columns else ["possession_id"]
    # A row with a NaN group key is dropped by groupby(dropna=True), so the prior nested loop never
    # visited it and its self-event never applied. Gate the GLOBAL self-event init the same way, or a
    # NaN-key goal/owngoal would score itself where the old loop left it 0.0/False (byte-identity).
    valid_key = actions[group_cols].notna().all(axis=1).to_numpy()
    if xg is not None:
        out = np.where(self_event & valid_key, xg, 0.0)  # self-scoring / self-conceding pass
    else:
        out = self_event & valid_key  # bool
    for pos_idx in actions.groupby(group_cols, sort=False).indices.values():
        if len(pos_idx) < 2:
            continue  # no strictly-downstream position exists
        g_team = team[pos_idx]
        g_same = same_event[pos_idx]
        g_other = other_event[pos_idx]
        for tteam in pd.unique(g_team):
            if pd.isna(tteam):
                continue  # a NULL-team position matches no team (same_id NA-never-equal) -> self only
            # ndarray (not Series) so the boolean-index reads below stay positional
            same_team = np.asarray(ids_match(g_team, tteam))  # team[j] == tteam (NA-never-equal)
            other_team = pd.notna(g_team) & ~same_team  # opponent: both present AND different
            eligible = (g_same & same_team) | (g_other & other_team)
            ev = np.where(eligible, xg[pos_idx], 0.0) if xg is not None else eligible
            rev = _suffix_after(ev)
            local = pos_idx[same_team]  # global positions of this team
            if xg is not None:
                out[local] = np.maximum(out[local], rev[same_team])
            else:
                out[local] = out[local] | rev[same_team]

    return pd.DataFrame({col_name: out}, index=actions.index)


def _in_each_possession(name: str, actions: pd.DataFrame, **events: Any) -> pd.DataFrame:
    """:func:`_possession_labels` where the possession of a row can be open: a label that hangs on it is missing."""
    return in_each_reading(actions, lambda table: _possession_labels(table, col_name=name, **events)[name]).to_frame()


def _scores_possession(actions: pd.DataFrame, xg_column: str | None) -> pd.DataFrame:
    """Possession-chain windowed scoring labels."""
    goal = _is_goal(actions).to_numpy()
    owngoal = _is_owngoal(actions).to_numpy()
    xg = None if xg_column is None else _label_xg(actions, xg_column, goal).to_numpy()
    # scores: downstream same-team GOAL, or downstream opponent OWNGOAL; self = a goal action.
    return _in_each_possession("scores", actions, xg=xg, same_event=goal, other_event=owngoal, self_event=goal)


def _concedes_possession(actions: pd.DataFrame, xg_column: str | None) -> pd.DataFrame:
    """Possession-chain windowed conceding labels."""
    goal = _is_goal(actions).to_numpy()
    owngoal = _is_owngoal(actions).to_numpy()
    xg = None if xg_column is None else _label_xg(actions, xg_column, goal).to_numpy()
    # concedes: downstream opponent GOAL, or downstream same-team OWNGOAL; self = an owngoal action.
    return _in_each_possession("concedes", actions, xg=xg, same_event=owngoal, other_event=goal, self_event=owngoal)


def _in_each_window(
    name: str,
    actions: pd.DataFrame,
    window_seconds: float,
    *,
    xg: np.ndarray | None,
    same_event: np.ndarray,
    other_event: np.ndarray,
    self_event: np.ndarray,
) -> pd.DataFrame:
    """Time-windowed labels: a later event at less than ``window_seconds`` in the same game and period, a
    ``same_event`` of the action's own team or an ``other_event`` of the other team, or a ``self_event`` of the action.

    An action with no time stands in the order of its neighbours. The largest event of the rows that are in the window
    at each second between them is the label where it is also the largest one of the rows that can be in it; else the
    label is missing, and so is that of an action with no period (ADR-141): ``<NA>``, or ``NaN`` for xG."""
    first, last = time_range(actions)
    keys = [c for c in ("game_id", "period_id") if c in actions.columns]
    no_place = np.isnan(first) | (missing_rows(actions, "period_id") if "period_id" in keys else False)
    team, worth = actions["team_id"].to_numpy(), np.ones(len(actions)) if xg is None else xg
    place = np.arange(len(actions)) if first is last else np.argsort(scan_rows(actions, first))
    sure, possible = np.zeros(len(actions)), np.zeros(len(actions))
    for pos in actions.groupby(keys).indices.values() if keys else [place]:
        rows = np.asarray(pos, dtype=np.intp)
        rows = rows[~no_place[rows]]
        if not (np.diff(first[rows][first[rows] == last[rows]]) >= -1e-9).all():
            raise ValueError(
                "time_seconds must be non-decreasing within each (game_id, period_id) group. "
                "Sort actions by (game_id, period_id, time_seconds) before calling."
            )
        rows = rows[np.argsort(place[rows])]
        for k in np.flatnonzero(same_event[rows] | other_event[rows]):
            at, before = rows[k], rows[:k]
            same = np.asarray(ids_match(team[before], team[at]))
            other = pd.notna(team[before]) & pd.notna(team[at]) & ~same
            hit = (same_event[at] & same) | (other_event[at] & other)
            for label, since, until in ((sure, first, last), (possible, last, first)):
                near = before[hit & (until[at] < since[before] + window_seconds)]
                label[near] = np.maximum(label[near], worth[at])
        own = rows[self_event[rows]]
        for label in (sure, possible):
            label[own] = np.maximum(label[own], worth[own])
    kind = bool if xg is None else float
    labels = agreed(*(pd.Series(label.astype(kind), actions.index, name=name) for label in (sure, possible)))
    if no_place.any():
        labels = labels.astype("boolean" if xg is None else "float64").mask(no_place)
    return labels.to_frame()


def _scores_time(actions: pd.DataFrame, window_seconds: float, xg_column: str | None) -> pd.DataFrame:
    """Time-windowed scoring labels, with the events of :func:`_scores_possession`."""
    goal, owngoal = _is_goal(actions), _is_owngoal(actions).to_numpy()
    xg = None if xg_column is None else _label_xg(actions, xg_column, goal).to_numpy()
    goal = goal.to_numpy()
    events = {"same_event": goal, "other_event": owngoal, "self_event": goal}
    return _in_each_window("scores", actions, window_seconds, xg=xg, **events)


def _concedes_time(actions: pd.DataFrame, window_seconds: float, xg_column: str | None) -> pd.DataFrame:
    """Time-windowed conceding labels, with the events of :func:`_concedes_possession`."""
    goal, owngoal = _is_goal(actions), _is_owngoal(actions).to_numpy()
    xg = None if xg_column is None else _label_xg(actions, xg_column, goal).to_numpy()
    events = {"same_event": owngoal, "other_event": goal.to_numpy(), "self_event": owngoal}
    return _in_each_window("concedes", actions, window_seconds, xg=xg, **events)


def goal_from_shot(actions: pd.DataFrame) -> pd.DataFrame:
    """Determine whether a goal was scored from the current action.

    This label can be use to train an xG model.

    Parameters
    ----------
    actions : pd.DataFrame
        The actions of a game.

    Returns
    -------
    pd.DataFrame
        A dataframe with a column 'goal' and a row for each action set to
        True if a goal was scored from the current action; otherwise False.

    Examples
    --------
    Build per-action goal labels for an xG model::

        from silly_kicks.spadl import add_names
        from silly_kicks.vaep.labels import goal_from_shot

        actions_with_names = add_names(actions)
        y = goal_from_shot(actions_with_names)
        # y["goal_from_shot"] is True only on shot rows that resulted in a goal.
    """
    goals = _is_goal(actions)

    return pd.DataFrame(goals, columns=["goal_from_shot"])


def save_from_shot(actions: pd.DataFrame) -> pd.DataFrame:
    """Determine whether the goalkeeper saved the current shot.

    This label can be used to train an Expected Saves (xS) model.

    Parameters
    ----------
    actions : pd.DataFrame
        The actions of a game.

    Returns
    -------
    pd.DataFrame
        A dataframe with a column 'save_from_shot' and a row for each action
        set to True if the action is a keeper save; otherwise False.

    Examples
    --------
    Build per-action keeper-save labels for an Expected Saves (xS) model::

        from silly_kicks.spadl import add_names
        from silly_kicks.vaep.labels import save_from_shot

        actions_with_names = add_names(actions)
        y = save_from_shot(actions_with_names)
        # y["save_from_shot"] is True only on successful keeper_save rows.
    """
    saves = actions["type_name"].str.contains("keeper_save") & (actions["result_id"] == spadl.result_id["success"])
    return pd.DataFrame(saves, columns=["save_from_shot"])


def claim_from_cross(actions: pd.DataFrame) -> pd.DataFrame:
    """Determine whether the goalkeeper claimed the current cross.

    This label can be used to train an Expected Claims (xC) model.

    Parameters
    ----------
    actions : pd.DataFrame
        The actions of a game.

    Returns
    -------
    pd.DataFrame
        A dataframe with a column 'claim_from_cross' and a row for each action
        set to True if the action is a keeper claim; otherwise False.

    Examples
    --------
    Build per-action keeper-claim labels for an Expected Claims (xC) model::

        from silly_kicks.spadl import add_names
        from silly_kicks.vaep.labels import claim_from_cross

        actions_with_names = add_names(actions)
        y = claim_from_cross(actions_with_names)
        # y["claim_from_cross"] is True only on successful keeper_claim rows.
    """
    claims = actions["type_name"].str.contains("keeper_claim") & (actions["result_id"] == spadl.result_id["success"])
    return pd.DataFrame(claims, columns=["claim_from_cross"])
