"""The library's one goal rule (ADR-138; ADR-018 own goal by result).

A goal is a successful shot-class row: ``shot``, ``shot_penalty`` or ``shot_freekick`` with result ``success``. An own
goal is any row whose result is ``owngoal``, whatever its type: every converter emits own goals as ``bad_touch``, so
a shot-type gate would miss them. Every reader of a goal in the library (labels, the game state, the running score,
the win-probability state) reads these two masks; no module keeps a private copy of the rule.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from silly_kicks._missing import float_values, numeric_key

from . import config as spadlconfig

_SHOT_TYPE_NAMES: tuple[str, ...] = ("shot", "shot_penalty", "shot_freekick")
_SHOT_TYPE_IDS: tuple[int, ...] = tuple(spadlconfig.actiontype_id[name] for name in _SHOT_TYPE_NAMES)


def _is_result(actions: pd.DataFrame, name: str) -> pd.Series:
    """A plain ``bool`` mask: a missing result (``<NA>`` in a nullable column) is no match, so it is no goal."""
    if "result_id" in actions.columns:
        match = actions["result_id"].eq(spadlconfig.result_id[name])
    else:
        match = actions["result_name"].eq(name)
    return match.fillna(False).astype(bool)


def goal_mask(actions: pd.DataFrame) -> pd.Series:
    """True on a goal: a ``shot``, ``shot_penalty`` or ``shot_freekick`` row with result ``success``.

    Reads ``type_id`` (else ``type_name``) and ``result_id`` (else ``result_name``). The mask keeps the index of
    ``actions``.

    Examples
    --------
    >>> import pandas as pd
    >>> goal_mask(pd.DataFrame({"type_name": ["shot", "pass"], "result_name": ["success", "success"]})).tolist()
    [True, False]
    """
    if "type_id" in actions.columns:
        shot = actions["type_id"].isin(_SHOT_TYPE_IDS)
    else:
        shot = actions["type_name"].isin(_SHOT_TYPE_NAMES)
    return shot.fillna(False).astype(bool) & _is_result(actions, "success")


def owngoal_mask(actions: pd.DataFrame) -> pd.Series:
    """True on an own goal: any row whose result is ``owngoal``, with no type gate (ADR-018).

    Examples
    --------
    >>> import pandas as pd
    >>> owngoal_mask(pd.DataFrame({"type_name": ["bad_touch", "shot"], "result_name": ["owngoal", "fail"]})).tolist()
    [True, False]
    """
    return _is_result(actions, "owngoal")


#: The penalty shoot-out: no part of the match for its shots and goals.
SHOOTOUT_PERIOD = 5


def in_match_mask(actions: pd.DataFrame) -> np.ndarray:
    """True where a row is in the match: its period is present and is not the shoot-out (period 5).

    All ``True`` when the table has no ``period_id`` column.

    Examples
    --------
    >>> import pandas as pd
    >>> in_match_mask(pd.DataFrame({"period_id": [1, 5, None]})).tolist()
    [True, False, False]
    """
    if "period_id" not in actions.columns:
        return np.ones(len(actions), dtype=bool)
    period = numeric_key(actions["period_id"])  # numeric text is its number (ADR-141)
    return (period.notna() & period.ne(SHOOTOUT_PERIOD)).to_numpy(dtype=bool)


def scoring_team_keys(match: pd.DataFrame) -> pd.Series:
    """The team key (``_id_keys``) that each row's goal counts for in ONE match by the library rule, else missing.

    A goal of a match row counts for its own team; an own goal for the other team when the match has exactly two
    teams. A shoot-out row, a row with no team or no period, and every other row count for no team.
    :func:`match_goal_counts` and the ghost models' score lookup read it.

    Examples
    --------
    The team that each row's goal counts for, in one match (missing where the row is no goal)::

        from silly_kicks.spadl._goals import scoring_team_keys

        scorer = scoring_team_keys(match_actions)
        goals_per_team = scorer.dropna().value_counts()
    """
    return pd.Series(_scorers(match)[0], index=match.index, dtype=object)


def match_goal_counts(match: pd.DataFrame) -> dict:
    """Goals per team of ONE match: each goal counts for the team that :func:`scoring_team_keys` names.

    Every team of the match is a key, with 0 when it scored none. A team spelled two ways (366 and ``"366"``, ADR-019)
    is one team, keyed by its first spelling in row order; a one-type team column keys by its raw ids.

    Examples
    --------
    >>> import pandas as pd
    >>> from silly_kicks.spadl import config as c
    >>> m = pd.DataFrame({"period_id": [1, 2], "team_id": [1, 2], "type_id": [c.actiontype_id["shot"]] * 2,
    ...     "result_id": [c.result_id["success"], c.result_id["fail"]]})
    >>> match_goal_counts(m)
    {1: 1, 2: 0}
    """
    out, first = _scorers(match)
    counts = dict.fromkeys(first, 0)
    for key in out[pd.notna(out)]:
        counts[key] += 1
    return {first[k]: n for k, n in counts.items()}


def score_times(actions: pd.DataFrame) -> np.ndarray:
    """The second of its period from which each row counts in a score by time, as float64, for any number of matches.

    A row with a time counts from it. A goal can have no time: a SkillCorner penalty with no possession of its own
    (ADR-146). Its row counts from the next row of its period, in ``action_id`` order, that has a time; from the last
    one before it when none follows; and from the start of a period that has no time at all. The value is for the score
    alone, and it goes into no table: the time of the row stays missing.

    Examples
    --------
    The penalty has no time, so its goal counts from the kick-off after it:

    >>> import pandas as pd
    >>> m = pd.DataFrame({"game_id": 7, "period_id": 1, "action_id": [0, 1, 2], "time_seconds": [60.0, None, 125.0]})
    >>> score_times(m).tolist()
    [60.0, 125.0, 125.0]
    """
    from silly_kicks.id_compat import _id_keys

    from .utils import _chronological_order

    times = float_values(actions["time_seconds"])
    if not np.isnan(times).any():
        return times
    game = _id_keys(actions["game_id"])  # a match spelled two ways is one match (ADR-019)
    order = _chronological_order(actions.assign(game_id=game))
    period = [game.to_numpy()[order], numeric_key(actions["period_id"]).to_numpy()[order]]
    placed = pd.Series(times[order]).groupby(period, dropna=False)
    out = np.empty(len(actions))
    out[order] = placed.bfill().fillna(placed.ffill()).fillna(0.0)
    return out


def _scorers(match: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """Each row's scoring team key (or None), and the match's teams as ``{key: first raw spelling}`` in row order."""
    from silly_kicks.id_compat import _id_keys

    keys = _id_keys(match["team_id"]).to_numpy()
    first: dict = {}  # {team key: its first raw spelling in row order}
    for key, raw in zip(keys, match["team_id"].tolist(), strict=True):
        if not pd.isna(key):
            first.setdefault(key, raw)
    live = in_match_mask(match) & ~pd.isna(keys)
    out = np.full(len(match), None, dtype=object)
    goal = goal_mask(match).to_numpy(dtype=bool) & live
    out[goal] = keys[goal]
    own = owngoal_mask(match).to_numpy(dtype=bool) & live
    if len(first) == 2:
        a, b = first
        out[own] = [b if k == a else a for k in keys[own]]
    return out, first
