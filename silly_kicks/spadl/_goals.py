"""The library's one goal rule (ADR-135; ADR-018 own goal by result).

A goal is a successful shot-class row: ``shot``, ``shot_penalty`` or ``shot_freekick`` with result ``success``. An own
goal is any row whose result is ``owngoal``, whatever its type: every converter emits own goals as ``bad_touch``, so
a shot-type gate would miss them. Every reader of a goal in the library (labels, the game state, the running score,
the win-probability state) reads these two masks; no module keeps a private copy of the rule.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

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
    period = actions["period_id"]
    return (period.notna() & period.ne(SHOOTOUT_PERIOD)).to_numpy(dtype=bool)


def match_goal_counts(match: pd.DataFrame) -> dict:
    """Goals per team of ONE match by the library rule, over its match rows.

    A goal of a shoot-out row (period 5) is no goal of the match. An own goal counts for the other team when the match
    has exactly two teams. Every team of the match is a key, with 0 when it scored none. A team spelled two ways (366
    and ``"366"``, ADR-019) is one team, keyed by its first spelling in row order; a one-type team column keys by its
    raw ids. A goal on a row with no team counts for no team.

    Examples
    --------
    >>> import pandas as pd
    >>> from silly_kicks.spadl import config as c
    >>> m = pd.DataFrame({"period_id": [1, 2], "team_id": [1, 2], "type_id": [c.actiontype_id["shot"]] * 2,
    ...     "result_id": [c.result_id["success"], c.result_id["fail"]]})
    >>> match_goal_counts(m)
    {1: 1, 2: 0}
    """
    from silly_kicks.id_compat import _id_keys

    keys = _id_keys(match["team_id"]).to_numpy()
    first: dict = {}  # {team key: its first raw spelling in row order}
    for key, raw in zip(keys, match["team_id"].tolist(), strict=True):
        if not pd.isna(key):
            first.setdefault(key, raw)
    counts = dict.fromkeys(first, 0)
    in_match = in_match_mask(match)
    for key in keys[goal_mask(match).to_numpy(dtype=bool) & in_match]:
        if not pd.isna(key):
            counts[key] += 1
    for key in keys[owngoal_mask(match).to_numpy(dtype=bool) & in_match]:
        other = [k for k in counts if k != key]
        if not pd.isna(key) and len(other) == 1:
            counts[other[0]] += 1
    return {first[k]: n for k, n in counts.items()}
