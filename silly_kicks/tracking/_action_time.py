"""The time step: set each action's time from the tracking where the tracking shows it (ADR-135).

``sync_action_times(actions, frames)`` applies four rules in order (action-time repair spec r15 section 4.3):

1. ELASTIC (``align_events_to_frames``) for the rows on the provider's event clock (``time_source`` ``"event"``):
   an aligned row takes its frame's time and becomes ``"elastic"``.
2. The corner kick and the penalty kick (sections 4.4, 4.17): a derived corner or penalty row with an unmeasured
   time (``"placeholder"`` / ``"order_only"``) and a rest-and-release of the detected ball inside its gap takes the
   kick time and the rest point, and becomes ``"kick"``.
3. A synthetic dribble (``"derived"``) takes the midpoint of its neighbours, the ``_add_dribbles`` rule.
4. The rows are sorted chronologically (the ADR-065 sorter, ties by the old ``action_id``) and renumbered.

The ``"elastic"`` accuracy is measured on idsse only; Metrica or kloppy actions with frames get ``"elastic"`` with no
measurement in this cycle.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from silly_kicks.id_compat import _id_keys, canonical_id, canonical_id_series
from silly_kicks.spadl import config as spadlconfig
from silly_kicks.spadl._skillcorner_inference import restart_subtype
from silly_kicks.spadl.base import sort_actions_chronologically
from silly_kicks.spadl.schema import is_time_unmeasured, restart_kind

from ._elastic_sync import align_events_to_frames
from ._provider_visibility import _FULLY_OBSERVED_PROVIDERS, detected_mask, validate_provider

__all__ = ["restart_gaps", "sync_action_times"]

#: The rest: a run of detected ball frames of at least 0.5 s within 0.5 m of its first point (TF-46 design 6.4;
#: ``restart_release_reach.py``). The release: a detected frame more than 2 m from the rest point within 1 s after
#: the run. The flag radius 2 m (the author's choice inside the TF-46 bound); the mark radius 1.5 m
#: (``sc_penalty_check.py``: the rest lies a median 0.55 m from the mark).
REST_MIN_S = 0.5
REST_RADIUS_M = 0.5
RELEASE_WITHIN_S = 1.0
RELEASE_DISTANCE_M = 2.0
FLAG_RADIUS_M = 2.0
MARK_RADIUS_M = 1.5

_GAP_OFFSET_S = {"placeholder": 0.02, "order_only": 0.03}
_KICK_KINDS = ("corner", "penalty")
_RESTART_KINDS = frozenset({"corner", "free_kick", "goal_kick", "throw_in", "penalty"})
#: A follower that cannot rest at a flag: a goal kick (its rule point lies 25 m or more from a flag) or a penalty.
_FOLLOWERS_THAT_CANNOT_REST_AT_A_FLAG = frozenset({"goal_kick", "penalty"})
_L, _W = spadlconfig.field_length, spadlconfig.field_width
_FLAGS = np.array([[0.0, 0.0], [0.0, _W], [_L, 0.0], [_L, _W]])
_MARKS = np.array([[11.0, _W / 2], [_L - 11.0, _W / 2]])
_GAP_COLUMNS = [
    "game_id",
    "original_event_id",
    "action_provenance",
    "kind",
    "time_source",
    "period_id",
    "gap_start",
    "gap_end",
    "period_end",
]


def _item(value: object) -> Any:
    """A plain Python scalar of a pandas or numpy cell (the pandas stubs type a cell as ``Scalar``)."""
    return np.asarray(value).item()


def _cell(df: pd.DataFrame, label: object, col: str) -> Any:
    return _item(df.at[label, col])


def _is_derived(actions: pd.DataFrame) -> np.ndarray:
    if "action_provenance" not in actions.columns:
        return np.zeros(len(actions), dtype=bool)
    return actions["action_provenance"].eq("derived").fillna(False).to_numpy(dtype=bool)


def _period_bounds(frames: pd.DataFrame) -> dict[tuple[object, int], tuple[float, float]]:
    if len(frames) == 0:
        return {}
    # keyed by the canonical game id: one game id spelled two ways is one game (ADR-019)
    keyed = frames.assign(_game_key=canonical_id_series(frames["game_id"].reset_index(drop=True)).to_numpy())
    g = keyed.groupby(["_game_key", "period_id"], sort=False, observed=True)["time_seconds"]
    lo, hi = g.min(), g.max()
    return {(k[0], int(k[1])): (float(lo[k]), float(hi[k])) for k in lo.index}


def restart_gaps(actions: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
    """The gap of each derived restart or penalty row with an unmeasured time (spec section 4.4).

    Read from ``actions`` BEFORE any rule of the step changes a time, and from ``frames``. ``gap_start`` is the time
    of the previous non-derived row of the same period (``a``'s row time, its possession's end), or the period's
    first frame time when none exists. ``gap_end`` is the row's unmeasured time plus its offset (0.02 s
    ``"placeholder"``, 0.03 s ``"order_only"``), that is ``b``'s reception, or the period's last frame time when no
    non-derived row follows in the period (a period-end penalty, ``period_end`` True). The first four columns are
    the key of spec section 4.18.

    Examples
    --------
    >>> import pandas as pd
    >>> restart_gaps(pd.DataFrame(columns=["game_id", "period_id", "time_seconds", "action_id", "type_id",
    ...     "original_event_id", "action_provenance", "time_source"]), pd.DataFrame()).empty
    True
    """
    if len(actions) == 0 or "time_source" not in actions.columns:
        return pd.DataFrame(columns=_GAP_COLUMNS)
    # one game id spelled two ways is one game, and a missing game id is a group of its own (ADR-019, ADR-003)
    a = actions.assign(_game_key=_id_keys(actions["game_id"]).to_numpy())
    a = a.sort_values(["_game_key", "period_id", "time_seconds", "action_id"], kind="mergesort")
    a = a.reset_index(drop=True)
    derived = _is_derived(a)
    # a row with no period is out of the match (owner ruling 135): it has no gap and keeps its time
    target = np.flatnonzero(is_time_unmeasured(a) & derived & a["period_id"].notna().to_numpy())
    if len(target) == 0:
        return pd.DataFrame(columns=_GAP_COLUMNS)
    times = a["time_seconds"].to_numpy(dtype="float64")
    periods = a["period_id"].to_numpy()
    type_ids = a["type_id"].to_numpy()
    group = a.groupby(["_game_key", "period_id"], sort=False, dropna=False).ngroup().to_numpy()
    pos = np.arange(len(a))
    anchor = ~derived
    # The previous anchor's position within the same group, by one forward fill (no rescan per row).
    prev = pd.Series(np.where(anchor, pos, np.nan)).groupby(group).transform(lambda s: s.ffill().shift(1))
    prev = prev.to_numpy()
    nxt = pd.Series(np.where(anchor, pos, np.nan)).groupby(group).transform(lambda s: s.bfill().shift(-1))
    nxt = nxt.to_numpy()
    bounds = _period_bounds(frames)
    rows = []
    for i in target:
        gid, pid = a.at[i, "game_id"], int(periods[i])
        lo, hi = bounds.get((canonical_id(gid), pid), (np.nan, np.nan))
        src = str(a.at[i, "time_source"])
        period_end = bool(np.isnan(nxt[i]))
        rows.append(
            {
                "game_id": gid,
                "original_event_id": a.at[i, "original_event_id"],
                "action_provenance": a.at[i, "action_provenance"],
                "kind": restart_kind(int(type_ids[i])),
                "time_source": src,
                "period_id": pid,
                "gap_start": float(times[int(prev[i])]) if not np.isnan(prev[i]) else lo,
                "gap_end": hi if period_end else float(times[i]) + _GAP_OFFSET_S[src],
                "period_end": period_end,
            }
        )
    return pd.DataFrame(rows, columns=_GAP_COLUMNS)


def _detected(ball: pd.DataFrame) -> np.ndarray:
    """Detected ball frames only (ADR-109). An all-null ``visibility`` of a detection-aware feed: none detected."""
    if len(ball) == 0:
        return np.zeros(0, dtype=bool)
    provider = str(ball["source_provider"].iloc[0]) if "source_provider" in ball.columns else None
    if provider is not None:
        validate_provider(provider)
        if provider in _FULLY_OBSERVED_PROVIDERS:
            return np.ones(len(ball), dtype=bool)
    if "visibility" not in ball.columns or ball["visibility"].isna().all():
        return np.zeros(len(ball), dtype=bool) if provider is not None else np.ones(len(ball), dtype=bool)
    if provider is None:
        return ball["visibility"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    return detected_mask(ball["visibility"], provider=provider)


def _rest_runs(t: np.ndarray, x: np.ndarray, y: np.ndarray, fps: float) -> list[tuple[int, int]]:
    """Maximal rest runs followed by a release: ``(first index, last index)``, in time order."""
    n_min = max(2, round(REST_MIN_S * fps))
    max_step = 1.5 / fps + 1e-6
    runs: list[tuple[int, int]] = []
    s, n = 0, len(t)
    while s <= n - n_min:
        e = s + n_min - 1
        if t[e] - t[s] > REST_MIN_S + 1.5 / fps or np.any(
            np.hypot(x[s : e + 1] - x[s], y[s : e + 1] - y[s]) >= REST_RADIUS_M
        ):
            s += 1
            continue
        while e + 1 < n and t[e + 1] - t[e] <= max_step and np.hypot(x[e + 1] - x[s], y[e + 1] - y[s]) < REST_RADIUS_M:
            e += 1
        hi = int(np.searchsorted(t, t[e] + RELEASE_WITHIN_S, side="right"))
        if np.any(np.hypot(x[e + 1 : hi] - x[s], y[e + 1 : hi] - y[s]) > RELEASE_DISTANCE_M):
            runs.append((s, e))
        s = e + 1
    return runs


def _near(points: np.ndarray, x: float, y: float, radius: float) -> bool:
    return bool(np.min(np.hypot(points[:, 0] - x, points[:, 1] - y)) <= radius)


def _find_kick(
    ball: tuple[np.ndarray, np.ndarray, np.ndarray, float],
    lo: float,
    hi: float,
    kind: str,
    *,
    first_run_rule: bool,
    follower_cannot_rest: bool,
) -> tuple[float, float, float] | None:
    """``(kick time, rest x, rest y)`` in the frames' own coordinates, or ``None``."""
    t_all, x_all, y_all, fps = ball
    i0, i1 = int(np.searchsorted(t_all, lo, side="left")), int(np.searchsorted(t_all, hi, side="right"))
    t, x, y = t_all[i0:i1], x_all[i0:i1], y_all[i0:i1]
    if len(t) < 2:
        return None
    runs = _rest_runs(t, x, y, fps)
    if not runs:
        return None
    points, radius = (_FLAGS, FLAG_RADIUS_M) if kind == "corner" else (_MARKS, MARK_RADIUS_M)
    if first_run_rule:  # an "order_only" corner: the first run, at a flag, and not the follower's
        s, e = runs[0]
        if not _near(points, x[s], y[s], radius):
            return None
        if not (len(runs) > 1 or follower_cannot_rest):
            return None
        return float(t[e]), float(x[s]), float(y[s])
    for s, e in reversed(runs):  # the last run at the spot (a retaken penalty: the last one counts)
        if _near(points, x[s], y[s], radius):
            return float(t[e]), float(x[s]), float(y[s])
    return None


def _to_attacking_end(x: float, y: float) -> tuple[float, float]:
    """A corner or penalty rest point in the restart team's frame: it lies at the end that team attacks."""
    if x < _L / 2:
        return _L - x, _W - y
    return x, y


def _ball_by_period(
    frames: pd.DataFrame,
) -> dict[tuple[object, int], tuple[np.ndarray, np.ndarray, np.ndarray, float]]:
    """The detected ball frames of each (game, period), sorted by time, built once (no per-row filter)."""
    if len(frames) == 0 or "is_ball" not in frames.columns:
        return {}
    ball = frames[frames["is_ball"].fillna(False).to_numpy(dtype=bool)]
    # keyed by the canonical game id: one game id spelled two ways is one game (ADR-019)
    ball = ball.assign(_game_key=canonical_id_series(ball["game_id"].reset_index(drop=True)).to_numpy())
    out = {}
    for (gid, pid), g in ball.groupby(["_game_key", "period_id"], sort=False, observed=True):
        g = g[_detected(g)].sort_values("time_seconds", kind="mergesort")
        t = g["time_seconds"].to_numpy(dtype="float64")
        steps = np.diff(t)
        fps = 1.0 / float(np.median(steps[steps > 0])) if np.any(steps > 0) else 10.0
        out[(gid, int(_item(pid)))] = (
            t,
            g["x"].to_numpy(dtype="float64"),
            g["y"].to_numpy(dtype="float64"),
            fps,
        )
    return out


def _apply_elastic(out: pd.DataFrame, frames: pd.DataFrame, params: Any) -> None:
    """Rule 1, in place on ``out``: ELASTIC once per match with an ``"event"`` row (the match rows are its context)."""
    is_event = out["time_source"].eq("event").to_numpy()
    if not is_event.any() or len(frames) == 0:
        return
    frame_time = (
        frames.drop_duplicates(["game_id", "period_id", "frame_id"])
        .assign(_g=lambda d: d["game_id"].map(canonical_id))[["_g", "period_id", "frame_id", "time_seconds"]]
        .rename(columns={"time_seconds": "_frame_t"})
    )
    for gid in out.loc[is_event, "game_id"].map(canonical_id).unique():
        in_match = (out["game_id"].map(canonical_id) == gid).to_numpy()
        match_frames = frames[(frames["game_id"].map(canonical_id) == gid).to_numpy()]
        aligned = align_events_to_frames(out[in_match], match_frames, params=params)
        if aligned is None or len(aligned) == 0:
            continue
        hits = aligned.loc[aligned["elastic_frame_id"].notna(), ["action_id", "elastic_frame_id"]]
        # One merge (refit spec 5.8): the aligned frame's time per action of the match.
        rows = out[in_match & is_event][["action_id", "period_id"]].reset_index()
        rows = rows.merge(hits, on="action_id", how="inner")
        rows["frame_id"] = rows["elastic_frame_id"].astype("int64")
        rows["_g"] = gid
        rows = rows.merge(frame_time, on=["_g", "period_id", "frame_id"], how="inner")
        out.loc[rows["index"].to_numpy(), "time_seconds"] = rows["_frame_t"].to_numpy()
        out.loc[rows["index"].to_numpy(), "time_source"] = "elastic"


def _apply_kicks(out: pd.DataFrame, gaps: pd.DataFrame, frames: pd.DataFrame) -> None:
    """Rule 2, in place on ``out``: the corner and penalty kick inside each derived row's gap."""
    if len(gaps) == 0:
        return
    balls = _ball_by_period(frames)
    if not balls:
        return
    kinds = out["type_id"].map(restart_kind)
    derived = _is_derived(out)
    gid_c = out["game_id"].map(canonical_id)
    oid_c = out["original_event_id"].map(canonical_id)
    # The kinds of the derived restart rows of each gap (an "after"-only corner's follower shares its b key).
    gap_kinds: dict[tuple[Any, Any], set[str]] = {}
    for g, o, k, d in zip(gid_c, oid_c, kinds, derived, strict=True):
        if d and k in _RESTART_KINDS:
            gap_kinds.setdefault((g, o), set()).add(k)
    by_key = {
        (canonical_id(r["game_id"]), canonical_id(r["original_event_id"]), str(r["kind"])): r
        for r in gaps.to_dict("records")
    }
    for label, g, o, kind, d in zip(out.index, gid_c, oid_c, kinds, derived, strict=True):
        src = out.at[label, "time_source"]
        if not d or kind not in _KICK_KINDS or src not in _GAP_OFFSET_S:
            continue
        gap = by_key.get((g, o, str(kind)))
        period = _cell(out, label, "period_id")
        if gap is None or pd.isna(period):  # a row with no period has no gap (owner ruling 135)
            continue
        ball = balls.get((g, int(period)))
        if ball is None:
            continue
        first_run_rule = kind == "corner" and src == "order_only"
        followers = gap_kinds.get((g, o), set()) - {kind}
        follower_cannot_rest = not followers or followers <= _FOLLOWERS_THAT_CANNOT_REST_AT_A_FLAG
        kick = _find_kick(
            ball,
            float(gap["gap_start"]),
            float(gap["gap_end"]),
            str(kind),
            first_run_rule=first_run_rule,
            follower_cannot_rest=follower_cannot_rest,
        )
        if kick is None:
            continue
        t_kick, rx, ry = kick
        sx, sy = _to_attacking_end(rx, ry)
        out.at[label, "time_seconds"] = t_kick
        out.at[label, "start_x"], out.at[label, "start_y"] = sx, sy
        if src == "order_only" or kind == "penalty":
            out.at[label, "end_x"], out.at[label, "end_y"] = sx, sy  # a row whose end is its start
        else:  # a first-possession corner keeps its end (the reception) and takes the subtype rule again
            success = out.at[label, "result_id"] == spadlconfig.result_id["success"]
            out.at[label, "type_id"] = restart_subtype(
                int(_cell(out, label, "type_id")),
                (sx, sy),
                (float(_cell(out, label, "end_x")), float(_cell(out, label, "end_y"))),
                success=bool(success),
            )
        out.at[label, "time_source"] = "kick"


def _apply_dribbles(out: pd.DataFrame) -> None:
    """Rule 3, in place on ``out``: a synthetic dribble takes the midpoint of its neighbours by ``action_id``."""
    dribble = (
        out["time_source"].eq("derived").to_numpy() & out["type_id"].eq(spadlconfig.actiontype_id["dribble"]).to_numpy()
    )
    if not dribble.any():
        return
    by_id = out.assign(_game_key=_id_keys(out["game_id"]).to_numpy())
    by_id = by_id.sort_values(["_game_key", "period_id", "action_id"], kind="mergesort")
    t = by_id["time_seconds"].to_numpy(dtype="float64")
    period = by_id["period_id"].to_numpy()
    game = by_id["game_id"].map(canonical_id).to_numpy()
    prev_t, next_t = np.roll(t, 1), np.roll(t, -1)
    same = np.zeros(len(t), dtype=bool)
    same[1:-1] = (
        (period[:-2] == period[1:-1])
        & (period[2:] == period[1:-1])
        & (game[:-2] == game[1:-1])
        & (game[2:] == game[1:-1])
    )
    mid = pd.Series((prev_t + next_t) / 2, index=by_id.index)
    take = pd.Series(same, index=by_id.index) & pd.Series(dribble, index=out.index).reindex(by_id.index)
    out.loc[take[take].index, "time_seconds"] = mid[take].to_numpy()


def sync_action_times(actions: pd.DataFrame, frames: pd.DataFrame, *, params: Any | None = None) -> pd.DataFrame:
    """Set each action's time from the tracking where the tracking shows it (spec section 4.3; ADR-135).

    Pure: returns a new table. Refuses an ``actions`` table without ``time_source`` (stored actions without it
    would read as ``"event"`` and be synced by ELASTIC, which is poor on Gradient Sports and SkillCorner). The
    rules, in order: ELASTIC for ``"event"`` rows (``params`` is its ``ElasticSyncParams``); the corner and penalty
    kick inside each derived row's gap (:func:`restart_gaps`, read before any rule); the dribble midpoint; the
    chronological order, with ``action_id`` renumbered per game. A match with no tracking keeps every unmeasured
    source.

    Examples
    --------
    >>> import pandas as pd
    >>> a = pd.DataFrame({"game_id": [1], "period_id": [1], "time_seconds": [3.0], "action_id": [0], "type_id": [0],
    ...     "original_event_id": ["e"], "action_provenance": ["native"], "time_source": ["tracking"],
    ...     "start_x": [50.0], "start_y": [34.0], "end_x": [60.0], "end_y": [34.0], "result_id": [1]})
    >>> sync_action_times(a, pd.DataFrame())["time_source"].tolist()
    ['tracking']
    """
    if "time_source" not in actions.columns:
        raise ValueError(
            "sync_action_times: the actions have no `time_source` column (ADR-135). Convert them with a converter of "
            "a silly-kicks release after 4.145.0; a table without it would read as 'event' and be retimed by ELASTIC."
        )
    out = actions.copy()
    if len(out) == 0:
        return out
    gaps = restart_gaps(actions, frames)  # before any rule changes a time
    _apply_elastic(out, frames, params)
    _apply_kicks(out, gaps, frames)
    _apply_dribbles(out)
    # one game id spelled two ways is one game; a missing game id is a game of its own (ADR-019, ADR-003)
    out = out.assign(_game_key=_id_keys(out["game_id"]).to_numpy())
    out = sort_actions_chronologically(out, by=("_game_key", "period_id", "time_seconds"), tiebreak=("action_id",))
    out = out.reset_index(drop=True)
    out["action_id"] = out.groupby("_game_key", sort=False, dropna=False).cumcount().astype("int64")
    return out.drop(columns="_game_key")


def skillcorner_kick_map(
    pre: pd.DataFrame, post: pd.DataFrame, frames: pd.DataFrame, events: pd.DataFrame
) -> tuple[dict[tuple[str, str], tuple[int, str]], int]:
    """Map each ``"kick"`` row of the stepped table to its gap and side (ADR-135; spec sections 4.9, 4.18). The
    pining loader calls it per SkillCorner match, and the moved acceptance check calls it on a stage.

    Returns ``(kicks, outside)``. ``kicks`` maps ``(canonical_id(original_event_id), kind)`` to ``(kick frame,
    side)``: the stage frame whose ``(period_id, time_seconds)`` equals the kick time, and the side ``"period_end"``
    (a period-end penalty), ``"before"`` (the gap's ``b`` carries a "before" marker of the row's kind) or
    ``"after"``. Each kick is checked against ``restart_gaps`` of the PRE-step table; a kick outside its gap is a
    defect, counted in ``outside`` and not mapped.

    Examples
    --------
    Per SkillCorner match, between the restart step's input and output tables::

        kicks, outside = skillcorner_kick_map(pre, post, frames, events)  # pre/post: the stepped tables
        assert outside == 0  # every kick sits inside its restart gap
        frame_id, side = kicks[(canonical_id(event_id), "corner")]  # side: "before", "after" or "period_end"
    """
    kick_rows = post[post["time_source"].eq("kick").to_numpy()]
    if kick_rows.empty:  # no kick: nothing to map or check
        return {}, 0
    gaps = {
        (canonical_id(r["original_event_id"]), str(r["kind"])): r for r in restart_gaps(pre, frames).to_dict("records")
    }
    before = {
        canonical_id(eid): str(m)
        for eid, m in zip(
            events.get("event_id", pd.Series(dtype=object)),
            events.get("game_interruption_before", pd.Series(dtype=object)),
            strict=False,
        )
        if isinstance(m, str)
    }
    frame_at = {
        (int(pid), round(float(t), 6)): int(fid)
        for pid, t, fid in frames[["period_id", "time_seconds", "frame_id"]].drop_duplicates().itertuples(index=False)
    }
    kicks: dict[tuple[str, str], tuple[int, str]] = {}
    outside = 0
    cols = ["original_event_id", "type_id", "period_id", "time_seconds"]
    for oid, type_id, pid, t in kick_rows[cols].itertuples(index=False):
        key = (canonical_id(oid), restart_kind(int(type_id)))
        gap = gaps.get(key)
        if gap is None or not (float(gap["gap_start"]) <= float(t) <= float(gap["gap_end"])):
            outside += 1
            continue
        if bool(gap["period_end"]):
            side = "period_end"
        elif before.get(key[0], "") in (f"{key[1]}_for", f"{key[1]}_against"):
            side = "before"
        else:
            side = "after"
        frame = frame_at.get((int(pid), round(float(t), 6)))
        if frame is None:  # the kick time is a frame time by construction (the rest run's last frame)
            outside += 1
            continue
        kicks[(str(key[0]), key[1])] = (frame, side)
    return kicks, outside
