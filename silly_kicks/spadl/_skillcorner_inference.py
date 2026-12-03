"""SkillCorner derived action inference.

Produces SPADL actions that are not directly mapped from ``player_possession``
dispatch but inferred from cross-referencing event types:

- Defensive actions (interceptions, tackles) from ``start_type`` + OBE
- Keeper saves from shot -> opponent-possession sequences

All returned DataFrames have partial SPADL columns (at minimum:
``period_id``, ``time_seconds``, ``team_id``, ``player_id``, ``start_x``,
``start_y``, ``type_id``, ``result_id``, ``bodypart_id``,
``action_provenance``). The caller merges them into the main action stream.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from silly_kicks._frame_index import group_rows
from silly_kicks.id_compat import same_id

from . import config as spadlconfig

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
        Derived defensive actions with partial SPADL columns.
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

    for idx in pp.index[defensive_mask]:
        row = pp.loc[idx]
        period = row["period"]
        t = row["time_seconds"]

        # Default: interception from start_type
        action_type = spadlconfig.actiontype_id["interception"]
        player = row["player_id"]
        team = row["team_id"]
        x = row["x_start"]
        y = row["y_start"]

        # OBE upgrade: check for direct_regain within temporal window + same team
        if obe_groups is not None:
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
                "period_id": int(period),
                "time_seconds": float(t) - 0.01,  # just before the native action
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


# --- Restart and penalty rows (ADR-135; action-time repair spec sections 4.2, 4.17, 4.18) -------------------------

_RESTART_KINDS: tuple[str, ...] = ("corner", "free_kick", "goal_kick", "throw_in")
_PENALTY_KINDS: tuple[str, ...] = ("penalty",)
_GOAL_KINDS: tuple[str, ...] = ("goal",)
#: The converter's ``is_short`` threshold: a corner or free kick whose first reception by its own team lies within
#: this distance (m) of the start is the short subtype.
_SHORT_RESTART_M: float = 15.0
#: The derived row sits just before the next reception: a restart with a first possession 0.02 s before it (after a
#: start-of-possession interception at 0.01 s), an "after"-only row 0.03 s before it, so it precedes the next restart.
_PLACEHOLDER_OFFSET_S: float = 0.02
_ORDER_ONLY_OFFSET_S: float = 0.03
_PERIOD_END_OFFSET_S: float = 0.01

_DERIVED_COLUMNS: tuple[str, ...] = (
    "original_event_id",
    "period_id",
    "time_seconds",
    "team_id",
    "player_id",
    "start_x",
    "start_y",
    "end_x",
    "end_y",
    "type_id",
    "result_id",
    "result_source",
    "bodypart_id",
    "action_provenance",
    "time_source",
)


def _marker(value: object, kinds: tuple[str, ...]) -> tuple[str, bool] | None:
    """``(kind, is_for)`` of a ``<kind>_for`` / ``<kind>_against`` marker whose kind is in ``kinds``, else ``None``."""
    if not isinstance(value, str):
        return None
    for kind in kinds:
        if value == f"{kind}_for":
            return kind, True
        if value == f"{kind}_against":
            return kind, False
    return None


class _Possessions:
    """Array views of the ``player_possession`` rows (reception order) that the restart and penalty rules read."""

    def __init__(self, pp: pd.DataFrame, match_metadata: dict | None = None):
        self.n = len(pp)
        self.event_id = pp["event_id"].to_numpy(dtype=object)
        self.period = pp["period"].to_numpy()
        self.team = pp["team_id"].to_numpy(dtype=object)
        self.reception_t = pp["start_seconds"].to_numpy(dtype="float64")
        self.row_t = pp["time_seconds"].to_numpy(dtype="float64")
        self.x_start = pp["x_start"].to_numpy(dtype="float64")
        self.y_start = pp["y_start"].to_numpy(dtype="float64")
        self.x_end = pp["x_end"].to_numpy(dtype="float64")
        self.y_end = pp["y_end"].to_numpy(dtype="float64")
        empty = np.full(self.n, "", dtype=object)
        self.before = (
            pp["game_interruption_before"].to_numpy(dtype=object) if "game_interruption_before" in pp else empty
        )
        self.after = pp["game_interruption_after"].to_numpy(dtype=object) if "game_interruption_after" in pp else empty
        self.has_score = "team_score" in pp.columns and "opponent_team_score" in pp.columns
        if self.has_score:
            self.team_score = pd.to_numeric(pp["team_score"], errors="coerce").to_numpy(dtype="float64")
            self.opp_score = pd.to_numeric(pp["opponent_team_score"], errors="coerce").to_numpy(dtype="float64")
        self.teams = list(pd.unique(pp["team_id"].dropna()))
        # The metadata names both teams even when one has no possession in ``pp``; a team id of the possessions
        # keeps its own spelling (the converter's ``str``), so the rows of one match share one id dtype.
        for side in ("home_team", "away_team"):
            mid = ((match_metadata or {}).get(side) or {}).get("id")
            if mid is not None and not any(same_id(mid, t) for t in self.teams):
                self.teams.append(str(mid))

    def other(self, team: object) -> object:
        """The other team of the match, or ``None`` when the possessions name no second team."""
        others = [t for t in self.teams if not same_id(t, team)]
        return others[0] if len(others) == 1 else None

    def same_period_next(self, i: int) -> int | None:
        return i + 1 if i + 1 < self.n and self.period[i + 1] == self.period[i] else None

    def same_period_prev(self, i: int) -> int | None:
        return i - 1 if i > 0 and self.period[i - 1] == self.period[i] else None

    def in_frame(self, i: int, x: float, y: float, team: object) -> tuple[float, float]:
        """A place of possession ``i`` (in its own team's frame) in ``team``'s frame."""
        if same_id(self.team[i], team):
            return x, y
        return spadlconfig.field_length - x, spadlconfig.field_width - y

    def score_of(self, i: int, team: object) -> float:
        """``team``'s running score at possession ``i`` (NaN without the running-score fields)."""
        if not self.has_score:
            return float("nan")
        return float(self.team_score[i] if same_id(self.team[i], team) else self.opp_score[i])

    def goal_scorer(self, i: int) -> object:
        """The scoring team that a goal marker on possession ``i`` names (``goal_for``: its own team), or ``None``."""
        goal = _marker(self.before[i], _GOAL_KINDS)
        if goal is None:
            return None
        return self.team[i] if goal[1] else self.other(self.team[i])


def _marker_gaps(
    g: _Possessions, kinds: tuple[str, ...], *, period_end: bool
) -> list[tuple[str, int | None, int | None, str, object]]:
    """One ``(kind, a, b, class, team)`` per marked gap, in reception order.

    ``a`` is the possession before the gap, ``b`` the one after it. ``class``: ``"paired"`` (an "after" marker on
    ``a`` and a "before" marker of the same kind on ``b``), ``"before_only"``, ``"after_only"`` (``b`` is the next
    possession), ``"period_end"`` (an "after" marker with no possession after it in its period; counted only when
    ``period_end``). The team follows the "before" marker where there is one (its possession is the receiver's).
    """
    out: list[tuple[str, int | None, int | None, str, object]] = []
    for i in range(g.n):
        before = _marker(g.before[i], kinds)
        if before is not None:
            a = g.same_period_prev(i)
            after_a = _marker(g.after[a], kinds) if a is not None else None
            cls = "paired" if after_a is not None and after_a[0] == before[0] else "before_only"
            team = g.team[i] if before[1] else g.other(g.team[i])
            out.append((before[0], a, i, cls, team))
        after = _marker(g.after[i], kinds)
        if after is not None:
            b = g.same_period_next(i)
            team = g.team[i] if after[1] else g.other(g.team[i])
            if b is not None:
                before_b = _marker(g.before[b], kinds)
                if before_b is None or before_b[0] != after[0]:
                    out.append((after[0], i, b, "after_only", team))
            elif period_end:
                out.append((after[0], i, None, "period_end", team))
    return out


def _derived_frame(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame({c: pd.Series(dtype="object") for c in _DERIVED_COLUMNS})
    return pd.DataFrame(rows, columns=list(_DERIVED_COLUMNS))


def _row(
    g: _Possessions,
    *,
    b: int,
    t: float,
    time_source: str,
    team: object,
    type_id: int,
    start: tuple[float, float],
    end: tuple[float, float],
    success: bool,
    bodypart: str,
) -> dict:
    return {
        "original_event_id": g.event_id[b],
        "period_id": int(g.period[b]),
        "time_seconds": float(t),
        "team_id": team,
        "player_id": pd.NA,  # the data has no taker
        "start_x": float(start[0]),
        "start_y": float(start[1]),
        "end_x": float(end[0]),
        "end_y": float(end[1]),
        "type_id": type_id,
        "result_id": spadlconfig.result_id["success" if success else "fail"],
        "result_source": "inferred",
        "bodypart_id": spadlconfig.bodypart_id[bodypart],
        "action_provenance": "derived",
        "time_source": time_source,
    }


def _restart_type(kind: str, *, short: bool) -> int:
    name = {
        "corner": "corner_short" if short else "corner_crossed",
        "free_kick": "freekick_short" if short else "freekick_crossed",
        "goal_kick": "goalkick",
        "throw_in": "throw_in",
    }[kind]
    return spadlconfig.actiontype_id[name]


def restart_subtype(type_id: int, start: tuple[float, float], end: tuple[float, float], *, success: bool) -> int:
    """The corner and free-kick subtype rule (spec section 4.2), shared by the converter and the time step.

    A corner or free kick is ``*_short`` when its result is ``success`` (the first possession is the restart
    team's) and its end (the first reception) lies within 15 m of its start, else ``*_crossed``. A corner with no
    known side (``start_y`` NaN) measures to the nearer of the two flags at the attacked goal line; a free kick with
    no known spot is crossed. Any other type is returned unchanged.

    Examples
    --------
    >>> from silly_kicks.spadl import config as c
    >>> restart_subtype(c.actiontype_id["corner_crossed"], (105.0, 0.0), (100.0, 5.0), success=True) == (
    ...     c.actiontype_id["corner_short"])
    True
    """
    from silly_kicks.tracking._gk_geometry import _CORNER_X

    names = spadlconfig.actiontypes
    name = names[type_id] if 0 <= type_id < len(names) else ""
    family = "corner" if name.startswith("corner_") else "freekick" if name.startswith("freekick_") else None
    if family is None:
        return type_id
    if not success:
        dist = float("nan")
    elif family == "corner" and np.isnan(start[1]):
        dist = min(float(np.hypot(end[0] - _CORNER_X, end[1] - y)) for y in (0.0, spadlconfig.field_width))
    else:
        dist = float(np.hypot(end[0] - start[0], end[1] - start[1]))
    short = bool(dist < _SHORT_RESTART_M)  # a NaN distance (no known spot) is the crossed subtype
    return spadlconfig.actiontype_id[f"{family}_{'short' if short else 'crossed'}"]


def infer_restarts(pp: pd.DataFrame, *, match_metadata: dict | None = None) -> pd.DataFrame:
    """One derived row per SkillCorner restart marker (corner, free kick, goal kick, throw-in; spec section 4.2).

    ``pp`` holds the ``player_possession`` rows in reception order: ``event_id``, ``period``, ``start_seconds`` (the
    reception), ``time_seconds`` (the row time, the possession's end), ``team_id``, ``x_start``/``y_start`` and
    ``x_end``/``y_end`` as SPADL places in the possession team's own frame, ``game_interruption_before`` and
    ``game_interruption_after``.

    - The count: every ``<kind>_for`` / ``<kind>_against`` marker; an "after" marker on ``a`` and a "before" marker
      of the same kind on the next possession ``b`` are one restart. An "after" marker at a period end is not a
      restart (the period ends before it is taken).
    - The team: ``_for`` is the marked possession's team, ``_against`` the other team; the "before" marker wins.
    - The start is a rule point (not measured): a corner at the flag on the side of ``a``'s end, a goal kick at the
      six-yard rule point, a throw-in at ``a``'s end x on its touchline, a free kick at ``a``'s end. When ``a``
      carries the "after" marker of another restart kind, its end gives no place (NaN; the corner keeps its x); a
      missing end of ``a`` gives no side (``start_y`` NaN).
    - The end is ``b``'s reception; an "after"-only restart ends at its start. The result is ``success`` when ``b`` is
      the restart team's; an "after"-only restart succeeds only on a goal of its team that follows it.
    - The time is ``b``'s reception less 0.02 s (``"placeholder"``), or less 0.03 s for an "after"-only restart
      (``"order_only"``). ``original_event_id`` is ``b``'s event id (section 4.18); ``player_id`` is ``<NA>``.
    - ``match_metadata`` (optional) names the two teams (``home_team`` / ``away_team`` ``id``) when the possessions
      do not show both.

    Examples
    --------
    >>> import pandas as pd
    >>> pp = pd.DataFrame({"event_id": ["e0", "e1"], "period": [1, 1], "start_seconds": [10.0, 13.0],
    ...     "time_seconds": [12.0, 15.0], "team_id": ["A", "A"], "x_start": [50.0, 100.0], "y_start": [34.0, 60.0],
    ...     "x_end": [100.0, 90.0], "y_end": [60.0, 34.0], "game_interruption_before": ["", "corner_for"],
    ...     "game_interruption_after": ["corner_for", ""]})
    >>> infer_restarts(pp)[["original_event_id", "time_source"]].values.tolist()
    [['e1', 'placeholder']]
    """
    from silly_kicks.tracking._gk_geometry import _CORNER_X, _RULE_POINT

    g = _Possessions(pp, match_metadata)
    width = spadlconfig.field_width
    rows: list[dict] = []
    for kind, a, b, cls, team in _marker_gaps(g, _RESTART_KINDS, period_end=False):
        if b is None:  # never: a restart gap without period-end markers has a possession after it
            raise RuntimeError(f"skillcorner restart gap without a next possession (after {a})")
        first_possession = cls in ("paired", "before_only")
        prior = _marker(g.after[a], _RESTART_KINDS) if a is not None else None
        place_known = a is not None and (prior is None or prior[0] == kind)
        end_xy = g.in_frame(a, g.x_end[a], g.y_end[a], team) if place_known and a is not None else (np.nan, np.nan)
        # a missing end of a gives no side (NaN): `NaN < width / 2` is False and would pick the far side
        side = (0.0 if end_xy[1] < width / 2 else width) if place_known and not np.isnan(end_xy[1]) else np.nan
        start = {
            "corner": (float(_CORNER_X), side),
            "goal_kick": (float(_RULE_POINT[0]), float(_RULE_POINT[1])),
            "throw_in": (end_xy[0], side),
            "free_kick": end_xy,
        }[kind]
        if first_possession:
            end = g.in_frame(b, g.x_start[b], g.y_start[b], team)
            success = same_id(g.team[b], team)
            t, source = g.reception_t[b] - _PLACEHOLDER_OFFSET_S, "placeholder"
        else:
            end = start
            success = same_id(g.goal_scorer(b), team) if g.goal_scorer(b) is not None else False
            t, source = g.reception_t[b] - _ORDER_ONLY_OFFSET_S, "order_only"
        crossed = _restart_type(kind, short=False)
        type_id = restart_subtype(crossed, start, end, success=bool(success)) if first_possession else crossed
        rows.append(
            _row(
                g,
                b=b,
                t=t,
                time_source=source,
                team=team,
                type_id=type_id,
                start=start,
                end=end,
                success=bool(success),
                bodypart="other" if kind == "throw_in" else "foot",
            )
        )
    return _derived_frame(rows)


def infer_penalties(pp: pd.DataFrame, match_metadata: dict) -> pd.DataFrame:
    """One derived ``shot_penalty`` row per SkillCorner penalty marker (spec section 4.17).

    ``pp`` as for :func:`infer_restarts`, with the optional running-score fields ``team_score`` and
    ``opponent_team_score``. An "after" marker at a period end counts (a penalty is taken when time is up). The row
    starts and ends at the penalty mark of the attacked end; its team follows the marker rule; ``player_id`` is
    ``<NA>``. The result: a paired or "before"-only penalty is ``fail`` (the ball stayed in play); an "after"-only
    one is ``success`` when the team's running score is higher at the next possession than at ``a`` (without the
    running-score fields: when the next possession carries a goal marker of the team); at the end of the last
    period with no later event, when the metadata final score (``home_team_score`` / ``away_team_score``) is higher
    than the running score at ``a`` (``fail`` without it). The time: the next reception less 0.02 s
    (``"placeholder"``) or 0.03 s (``"order_only"``); a period-end penalty, ``a``'s row time plus 0.01 s
    (``"order_only"``), keyed to ``a``'s event id.

    Examples
    --------
    >>> import pandas as pd
    >>> pp = pd.DataFrame({"event_id": ["e0"], "period": [1], "start_seconds": [10.0], "time_seconds": [12.0],
    ...     "team_id": ["A"], "x_start": [50.0], "y_start": [34.0], "x_end": [90.0], "y_end": [34.0],
    ...     "game_interruption_before": [""], "game_interruption_after": ["penalty_for"]})
    >>> infer_penalties(pp, {"home_team": {"id": "A"}})[["original_event_id", "time_source"]].values.tolist()
    [['e0', 'order_only']]
    """
    from silly_kicks.tracking._gk_geometry import _PENALTY_SPOT

    g = _Possessions(pp, match_metadata)
    spot = (float(_PENALTY_SPOT[0]), float(_PENALTY_SPOT[1]))
    home_id = (match_metadata.get("home_team") or {}).get("id")
    rows: list[dict] = []
    for _kind, a, b, cls, team in _marker_gaps(g, _PENALTY_KINDS, period_end=True):
        if cls in ("paired", "before_only"):
            if b is None:  # never: a "before" marker sits on the possession after the gap
                raise RuntimeError("skillcorner penalty gap with a 'before' marker but no possession")
            success, key, t, source = False, b, g.reception_t[b] - _PLACEHOLDER_OFFSET_S, "placeholder"
        else:
            if a is None:  # never: an "after" marker sits on the possession before the gap
                raise RuntimeError("skillcorner penalty gap with an 'after' marker but no possession")
            nxt = b if b is not None else (a + 1 if a + 1 < g.n else None)  # a period end: the next period's first
            if nxt is not None and g.has_score:
                success = g.score_of(nxt, team) > g.score_of(a, team)
            elif nxt is not None:
                scorer = g.goal_scorer(nxt)
                success = scorer is not None and same_id(scorer, team)
            else:  # the last period, no later event: the metadata final score
                side = "home_team_score" if home_id is not None and same_id(team, home_id) else "away_team_score"
                final = match_metadata.get(side)
                success = final is not None and float(final) > g.score_of(a, team)
            if b is not None:
                key, t = b, g.reception_t[b] - _ORDER_ONLY_OFFSET_S
            else:
                key, t = a, g.row_t[a] + _PERIOD_END_OFFSET_S
            source = "order_only"
        rows.append(
            _row(
                g,
                b=key,
                t=t,
                time_source=source,
                team=team,
                type_id=spadlconfig.actiontype_id["shot_penalty"],
                start=spot,
                end=spot,
                success=bool(success),
                bodypart="foot",
            )
        )
    return _derived_frame(rows)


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
                "period_id": int(next_row["period"]),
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
