"""Dense-grid reindex machinery for the smoother/velocity path (TF-65 §4.1).

A tracking frame is one row per DETECTED frame; a non-detection is a MISSING ROW, not a
NaN-position row. Row-order smoothing therefore treats the last pre-gap and first post-gap
detections as adjacent and fabricates a through-gap velocity. These helpers reindex each
``(game_id, period_id, is_ball, player_id)`` group to its contiguous ``frame_id`` range so a
non-detection becomes a NaN-position run the existing ``max_gap_seconds`` policy handles, then
``segments`` splits the series at runs longer than the cap so no filter window spans a big gap.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from silly_kicks._flags import _flag
from silly_kicks._missing import _NUMBERED, by_number


def densify_group(g: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reindex one group to its contiguous ``frame_id`` range.

    Duplicate ``frame_id`` within the group (GS emits them) are de-duplicated **keep-first**
    (TF-65 §4.1, owner-approved; matches ``_elastic_sync.py`` / ``features.py`` precedent). Missing
    frames become NaN-position rows.

    Returns ``(full_frame_ids, x_dense, y_dense, real_mask)`` where ``real_mask`` marks the rows that
    existed in the input (the rest are the inserted NaN-position rows).
    """
    g = g.drop_duplicates("frame_id")
    f = g["frame_id"].to_numpy()
    full = np.arange(int(f.min()), int(f.max()) + 1)
    gi = g.set_index("frame_id")
    x = gi["x"].reindex(full).to_numpy(dtype=float)
    y = gi["y"].reindex(full).to_numpy(dtype=float)
    real = np.isin(full, f)
    return full, x, y, real


def segments(isvalid: np.ndarray, max_gap_frames: int) -> list[tuple[int, int]]:
    """Dense-grid ``[start, end)`` ranges split at NaN runs longer than ``max_gap_frames``.

    Each returned segment starts and ends on a valid row; interior NaN runs are ``<= max_gap_frames``.
    """
    n = len(isvalid)
    out: list[tuple[int, int]] = []
    i = 0
    while i < n:
        while i < n and not isvalid[i]:
            i += 1
        if i >= n:
            break
        start = i
        gap = 0
        last_valid = i
        while i < n:
            if isvalid[i]:
                last_valid = i
                gap = 0
            else:
                gap += 1
                if gap > max_gap_frames:
                    break
            i += 1
        out.append((start, last_valid + 1))
    return out


def bridge_small(values: np.ndarray, max_gap_frames: int) -> np.ndarray:
    """Linear-bridge interior NaN runs ``<= max_gap_frames``; leave longer runs NaN.

    Uses row-index interpolation within the (already dense) grid. Runs touching an endpoint are
    left untouched (no anchor on one side).
    """
    out = values.copy()
    isnan = np.isnan(out)
    if not isnan.any():
        return out
    n = len(out)
    idx = np.arange(n)
    i = 0
    while i < n:
        if isnan[i]:
            j = i
            while j < n and isnan[j]:
                j += 1
            if i > 0 and j < n and (j - i) <= max_gap_frames:
                out[i:j] = np.interp(idx[i:j], [i - 1, j], [out[i - 1], out[j]])
            i = j
        else:
            i += 1
    return out


def entity_order(frames: pd.DataFrame, sort_cols: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    """``frames`` sorted on ``sort_cols`` (a stable sort; the index kept), and ``is_ball`` read through the flag seam
    (``silly_kicks._flags``) in that order. Two spellings of one flag key one entity, and a flag the seam cannot read
    is refused (ADR-139). A plain ``bool`` column is the seam's reading already, so the frame sorts as before; any
    other class sorts on its reading. A ``frame_id`` of numeric text sorts on its number, a numeric one as before. The
    caller's columns are not touched."""
    numbered = all(pd.api.types.is_numeric_dtype(frames[c]) for c in sort_cols if c in _NUMBERED)
    if frames["is_ball"].dtype == np.bool_ and numbered:
        ordered = frames.sort_values(sort_cols, kind="mergesort")
        return ordered, ordered["is_ball"].to_numpy()
    ball = _flag(frames["is_ball"]).to_numpy()
    read = {c: by_number(frames[c]) for c in sort_cols if c != "is_ball"}
    keys = pd.DataFrame({c: (ball if c == "is_ball" else read[c].reset_index(drop=True)) for c in sort_cols})
    pos = keys.sort_values(sort_cols, kind="mergesort").index.to_numpy()
    return frames.iloc[pos], ball[pos]


def sorted_group_slices(frame: pd.DataFrame, keys: list[str], *, ball: np.ndarray | None = None) -> list[slice]:
    """The row slices of each ``keys`` group of ``frame``, which is sorted on ``keys`` first (spec 2026-11-08
    tracking-batch W7.3: one sort, no per-group index lists). A missing key value is its own group, as
    ``groupby(dropna=False)`` makes it (the ball's ``player_id`` is NA). ``ball``, when given, is the ``is_ball`` key
    read through the flag seam (:func:`entity_order`)."""
    n = len(frame)
    if n == 0:
        return []
    cols = [ball if (k == "is_ball" and ball is not None) else frame[k] for k in keys]
    codes = np.column_stack([pd.factorize(c, use_na_sentinel=True)[0] for c in cols])
    change = np.ones(n, dtype=bool)
    change[1:] = (codes[1:] != codes[:-1]).any(axis=1)
    starts = np.flatnonzero(change)
    stops = np.append(starts[1:], n)
    return [slice(int(lo), int(hi)) for lo, hi in zip(starts, stops, strict=True)]
