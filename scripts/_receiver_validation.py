"""Task 4: failure-mode classification + the trajectory-weak-labelled failed-pass validation set (H1).

The receiver model trains on completed passes but is DEPLOYED on failed passes; completed-pass
accuracy cannot bound failed-pass error (H1). For **intercepted** failures whose ball travelled a
usable distance toward a teammate before being cut out, the release->intercept trajectory weak-labels
the intended lane -- a DIRECT, if partial, failed-pass accuracy estimate. Two honesty limits ride on
every number:

- **R1** -- the covered subset is the EASY TAIL (clear-trajectory interceptions), so the accuracy is an
  UPPER BOUND, not an estimate; the uncovered failures (foot-blocked, immediately-out, ambiguous) are
  the hard cases the model is still applied to.
- **R4** -- the label uses a FORWARD-PROJECTED meeting point (not the endpoint), so through-balls
  conflate model error with (reduced) label error.

The trajectory is used for VALIDATION only; the model never sees it (the leakage ban is a
training-feature constraint).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from silly_kicks.id_compat import canonical_id, ids_match, same_id
from silly_kicks.spadl.config import actiontypes, results
from silly_kicks.tracking import link_actions_to_frames
from silly_kicks.tracking._receiver import NoReleaseDirectionError, geometric_proxy_receiver

_T = {n: i for i, n in enumerate(actiontypes)}
_R = {n: i for i, n in enumerate(results)}
_PASS_TYPES = {_T["pass"], _T["cross"]}
_RESTART_TYPES = {_T["throw_in"], _T["goalkick"], _T["corner_crossed"], _T["corner_short"]}

R1_CAVEAT = "accuracy is an UPPER BOUND on the easy tail (clear-trajectory interceptions), not an estimate"
R4_CAVEAT = "weak label uses a forward-projected meeting point; through-balls conflate model + label error"


def _isna(v) -> bool:
    return v is pd.NA or (isinstance(v, float) and np.isnan(v))


def classify_failure_mode(actions: pd.DataFrame) -> pd.Series:
    """Per-action failure mode from the chronological NEXT TOUCH, indexed by ``action_id``.

    ``intercepted`` (opponent won it in open play) / ``out`` (dead-ball restart) / ``other`` (incl. every
    non-failed pass). Routes through the 4.89.0 chronological sort so a non-chronological mart is robust.

    The "next" is the next TOUCH within the failed pass's ``(game_id, period_id)`` group -- ``non_action``
    and ``foul`` rows are SKIPPED (GS emits non-touch ``non_action`` rows; neither is a ball touch, M1),
    and the group-scoped shift never crosses a period/game boundary (M2). This mirrors
    ``_resolve_next_touch_positions``' "next touch" notion, so an interspersed noise row cannot false-tag
    an interception, nor a period-end pass borrow the next period's kickoff.
    """
    from silly_kicks.spadl.utils import _sort_actions_chronological_or_action_id

    non_touch = {_T["non_action"], _T["foul"]}
    a = _sort_actions_chronological_or_action_id(actions).reset_index(drop=True)
    touch = a[~a["type_id"].isin(non_touch)]  # a failed pass is itself a touch, so it is retained
    g = touch.groupby(["game_id", "period_id"])
    next_type = g["type_id"].shift(-1).reindex(a.index)  # NaN on non-touch rows + period-last touches
    next_team = g["team_id"].shift(-1).reindex(a.index)
    is_failed_pass = a["type_id"].isin(_PASS_TYPES) & (a["result_id"] == _R["fail"])
    out_mask = next_type.isin(_RESTART_TYPES)
    opp_mask = pd.Series(
        [(not _isna(nt)) and (not same_id(t, nt)) for t, nt in zip(a["team_id"], next_team, strict=True)],
        index=a.index,
    )
    mode = np.where(out_mask, "out", np.where(opp_mask, "intercepted", "other"))
    labelled = pd.Series(np.where(is_failed_pass, mode, "other"), index=a["action_id"].to_numpy())
    return labelled.reindex(actions["action_id"].to_numpy())


def row_series(table: pd.DataFrame, values: np.ndarray, p: int) -> pd.Series:
    """Row ``p`` of ``table`` exactly as ``table.iterrows()`` yields it: the Series of ``values[p]`` (``values`` is
    ``table.to_numpy()``, the array ``iterrows`` reads) over the columns, named by the row's index label. A loop
    builds it only for the rows it hands to a function that takes a row (refit spec 5.8)."""
    return pd.Series(values[p], index=table.columns, name=table.index[p]).__finalize__(table)


def _nearest_on_ray(teammates: pd.DataFrame, release: np.ndarray, u: np.ndarray):
    """``(perpendicular distance, canonical id)`` of the teammate nearest the ray from ``release`` along ``u``,
    forward of the passer only; ``(inf, NA)`` when none is forward. The teammates' values as ``iterrows`` gave them
    (``tolist``: Python scalars), each through the same arithmetic."""
    best_perp, best_id = np.inf, pd.NA
    for x, y, pid in zip(
        teammates["x"].tolist(), teammates["y"].tolist(), teammates["player_id"].tolist(), strict=True
    ):
        rel = np.array([float(x) - release[0], float(y) - release[1]], dtype=np.float64)
        proj = float(rel @ u)
        if proj <= 0.0:  # forward of the passer only (projected meeting point)
            continue
        perp = float(np.linalg.norm(rel - proj * u))
        if perp < best_perp:
            best_perp, best_id = perp, canonical_id(pid)
    return best_perp, best_id


def _teammates(frame: pd.DataFrame, team, passer_id) -> pd.DataFrame:
    non_ball = frame[~frame["is_ball"].to_numpy(dtype=bool)]  # to_numpy NOT astype on a possibly-object col (ADR-019)
    return non_ball[ids_match(non_ball["team_id"], team) & ~ids_match(non_ball["player_id"], passer_id)]


def trajectory_weak_labels(
    actions: pd.DataFrame, frames: pd.DataFrame, *, links: pd.DataFrame | None = None, min_travel_m: float = 5.0
) -> pd.DataFrame:
    """One row per intercepted failed pass: the weak-labelled intended receiver + a ``covered`` flag.

    ``covered`` iff the ball travelled >= ``min_travel_m`` toward an unambiguous teammate on the
    forward-projected release->intercept ray (R4). Uncovered rows are the R1 hard tail.
    """

    if links is None:
        links, _ = link_actions_to_frames(actions, frames)
    labels, _rows = _weak_labels_by_row(actions, frames, links, min_travel_m=min_travel_m)
    return labels


def _failure_modes_by_row(actions: pd.DataFrame) -> np.ndarray:
    """``classify_failure_mode`` per ``actions`` ROW. Its values follow the chronological sort, and its index is
    ``action_id``, which repeats across games, so the values go back to the rows through the sort permutation."""
    from silly_kicks.spadl.utils import _chronological_order

    by_row = np.empty(len(actions), dtype=object)
    by_row[_chronological_order(actions)] = classify_failure_mode(actions).to_numpy(dtype=object)
    return by_row


def _weak_labels_by_row(
    actions: pd.DataFrame, frames: pd.DataFrame, pointers: pd.DataFrame, *, min_travel_m: float
) -> tuple[pd.DataFrame, list[int]]:
    """``trajectory_weak_labels`` and the ``actions`` row of each label row (spec 2026-11-08 tracking-batch
    section 4.9 W9.4, R8: each pass reads its own game's frame by position, never by ``action_id``).

    ``pointers`` are the linker's output for ``actions``; the public callers link first."""
    from scripts._rq_corpus import _acting_attacks_rtl, to_frame_coords
    from silly_kicks.tracking._link_identity import linked_frame_rows

    fmode = _failure_modes_by_row(actions)
    frames_of = linked_frame_rows(actions, frames, pointers)
    rows = []
    label_rows: list[int] = []
    # Every value by position from its column (an iterrows row upcasts an all-numeric table to float; no
    # Series per row).
    action_ids = actions["action_id"].to_numpy()
    team_ids, passer_ids = actions["team_id"].tolist(), actions["player_id"].tolist()
    sx, sy = actions["start_x"].tolist(), actions["start_y"].tolist()
    ex, ey = actions["end_x"].tolist(), actions["end_y"].tolist()
    for p in range(len(actions)):
        aid = action_ids[p]
        if fmode[p] != "intercepted":
            continue
        start = np.array([float(sx[p]), float(sy[p])], dtype=np.float64)
        end = np.array([float(ex[p]), float(ey[p])], dtype=np.float64)
        travel = float(np.linalg.norm(end - start))  # magnitude is reflection-invariant -> gate in either frame
        weak_id, covered = pd.NA, False
        fr = frames_of[p]
        if travel >= min_travel_m and not fr.empty:
            # Reproject the action-LTR release+end into the FRAME convention (ADR-028) so the ray and the
            # frame teammates share one coordinate system; otherwise an away action mixes an action-LTR
            # release with frame teammates and weak-labels the wrong lane (C-H1).
            attacks_rtl = _acting_attacks_rtl(fr, team_ids[p])
            release = np.array(to_frame_coords(start[0], start[1], attacks_rtl), dtype=np.float64)
            end_f = np.array(to_frame_coords(end[0], end[1], attacks_rtl), dtype=np.float64)
            u = (end_f - release) / travel
            best_perp, best_id = _nearest_on_ray(_teammates(fr, team_ids[p], passer_ids[p]), release, u)
            if best_id is not pd.NA and best_perp <= min_travel_m:  # unambiguous: within a lane width
                weak_id, covered = best_id, True
        rows.append({"action_id": aid, "weak_receiver_id": weak_id, "covered": covered})
        label_rows.append(p)
    return pd.DataFrame(rows, columns=["action_id", "weak_receiver_id", "covered"]), label_rows


def receiver_failed_pass_accuracy(model, actions: pd.DataFrame, frames: pd.DataFrame, *, links=None) -> dict:
    """Model vs geometric-proxy top-1 on the trajectory-validated failed subset (H1) -- an UPPER BOUND (R1)."""
    from silly_kicks.tracking._link_identity import linked_frame_rows

    if links is None:
        links, _ = link_actions_to_frames(actions, frames)
    labels, label_rows = _weak_labels_by_row(actions, frames, links, min_travel_m=5.0)
    covered = labels[labels["covered"]]
    frames_of = linked_frame_rows(actions, frames, links)  # each label reads its OWN game's frame by row (R8)
    action_values = actions.to_numpy()  # a covered action's row is built from it as iterrows builds it
    n = model_hits = proxy_hits = 0
    flags, receivers = labels["covered"].tolist(), labels["weak_receiver_id"].tolist()
    for covered_flag, lab_receiver, p in zip(flags, receivers, label_rows, strict=True):
        if not covered_flag:
            continue
        fr = frames_of[p]
        if fr.empty:
            continue
        act = row_series(actions, action_values, p)
        ranked = model.rank(act, fr)
        if ranked.empty:
            continue
        n += 1
        truth = str(lab_receiver)
        if str(ranked.index[0]) == truth:
            model_hits += 1
        try:
            proxy = geometric_proxy_receiver(act, fr)
        except NoReleaseDirectionError:
            proxy = None  # ball-less frame -> the velocity-based proxy can't compute (Q5); model still scored
        if proxy is not None and str(proxy) == truth:
            proxy_hits += 1
    n_intercepted = int((classify_failure_mode(actions) == "intercepted").sum())
    return {
        "top1": model_hits / n if n else float("nan"),
        "top1_proxy": proxy_hits / n if n else float("nan"),
        "n_scored": n,
        "n_covered": int(covered.shape[0]),
        "n_intercepted": n_intercepted,
        "coverage": (covered.shape[0] / n_intercepted) if n_intercepted else float("nan"),
        "r1_caveat": R1_CAVEAT,
        "r4_caveat": R4_CAVEAT,
    }
