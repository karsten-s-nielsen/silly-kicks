"""Collapse consecutive-duplicate trajectory samples.

The ADR-120 gap-handling sibling: that reindex/segment machinery fixes frame *gaps*
corrupting velocity; this fixes frame *duplicates*. A duplicate ball frame yields a
per-frame velocity of 0, so a run of duplicates makes a 0<->real velocity sawtooth
that masks a real break. Collapsing consecutive duplicates before any consecutive-frame
differencing removes the sawtooth. Pure (numpy in, numpy out; no I/O, no state).
"""

from __future__ import annotations

import numpy as np


def repeats_previous(*coords: np.ndarray, tol_m: float = 0.0) -> np.ndarray:
    """True where a sample repeats the sample before it; the first sample repeats nothing.

    The first two coordinates are the position: it is known in both samples and moved no more than ``tol_m``. Each
    other coordinate (a height, a speed) is equal in both samples, or missing in both. The caller passes the
    coordinates that it reads: ``(x, y)`` for a flat track, ``(x, y, z)`` for a fit in three dimensions.
    """
    x, y, *rest = (np.asarray(c, dtype=np.float64) for c in coords)
    out = np.zeros(len(x), dtype=bool)
    if len(x) < 2:
        return out
    known = np.isfinite(x) & np.isfinite(y)
    same = known[1:] & known[:-1] & (np.hypot(np.diff(x), np.diff(y)) <= tol_m)
    for c in rest:
        same &= (c[1:] == c[:-1]) | (np.isnan(c[1:]) & np.isnan(c[:-1]))
    out[1:] = same
    return out


def feed_mask(repeats: np.ndarray, known: np.ndarray) -> np.ndarray:
    """True on each feed sample of one track in one period.

    A run is a known sample and the repeats that follow it. The hold count ``h`` is the most frequent run length (the
    smaller one on a tie); a feed sample is the first of each block of ``h`` samples of a run. With ``h = 1`` each
    known sample is a feed sample, so a still ball or player keeps each of its samples.
    """
    run = np.cumsum(~repeats) - 1
    lengths = np.bincount(run)
    known_runs = lengths[np.unique(run[known])]
    if known_runs.size == 0:
        return known.copy()
    values, counts = np.unique(known_runs, return_counts=True)
    h = int(values[counts == counts.max()].min())
    place = np.arange(len(repeats)) - np.concatenate([[0], np.cumsum(lengths)[:-1]])[run]
    return known & (place % h == 0)


def fill_held_samples(frame_ids: np.ndarray, *coords: np.ndarray) -> tuple[np.ndarray, ...]:
    """The coordinates of one track in one period, each held sample on the line between its feed samples.

    ``coords`` are ``(x, y)`` and then the other coordinates that a held sample repeats (a height, a speed); a repeat
    repeats each of them (:func:`repeats_previous`), and counts only one frame after the sample it repeats. A held
    sample takes the line between the feed sample that it copies and the next feed sample only when no row with no
    position lies between them, their frames follow without a gap, and, per coordinate, both feed samples have a
    value. Else it keeps its value: the provider's copy. New arrays; the inputs are not changed.
    """
    fids = np.asarray(frame_ids, dtype=np.int64)
    out = tuple(np.asarray(c, dtype=np.float64).copy() for c in coords)
    n = len(fids)
    if n < 2:
        return out
    repeats = repeats_previous(*out) & np.concatenate([[False], np.diff(fids) == 1])
    known = np.isfinite(out[0]) & np.isfinite(out[1])
    feed = feed_mask(repeats, known)
    held = known & ~feed
    if not held.any():
        return out
    idx = np.arange(n)
    prev = np.maximum.accumulate(np.where(feed, idx, -1))  # the feed sample that a held sample copies
    nxt = np.minimum.accumulate(np.where(feed, idx, n)[::-1])[::-1]  # the next feed sample
    p, r = np.clip(prev, 0, n - 1), np.clip(nxt, 0, n - 1)
    unknown_before = np.concatenate([[0], np.cumsum(~known)])
    no_row_without_position = (unknown_before[r] - unknown_before[np.minimum(p + 1, n)]) == 0
    no_gap_of_frames = (fids[r] - fids[p]) == (r - p)
    on_line = held & (prev >= 0) & (nxt < n) & no_row_without_position & no_gap_of_frames
    w = (fids - fids[p]) / np.where(on_line, fids[r] - fids[p], 1).astype(np.float64)
    for c in out:
        cp, cr = c[p], c[r]
        m = on_line & np.isfinite(cp) & np.isfinite(cr)
        c[m] = cp[m] + (cr[m] - cp[m]) * w[m]
    return out


def trajectory_dedup_mask(x: np.ndarray, y: np.ndarray, *, tol_m: float = 1e-6) -> np.ndarray:
    """Keep-mask collapsing runs of consecutive-duplicate positions.

    Keep index 0; keep ``i > 0`` iff the point moved more than ``tol_m`` from the
    IMMEDIATELY preceding point (``hypot(x[i]-x[i-1], y[i]-y[i-1]) > tol_m``), so a genuine
    ``A -> B -> A`` oscillation is preserved while a run ``A -> A -> A -> B`` collapses to
    ``A -> B``. ``tol_m`` defaults to ``1e-6`` m: coordinates are float32 storage (ADR-106),
    so true consecutive duplicates differ by exactly 0; a sub-micrometre tolerance removes
    only non-moving repeats, never real motion. It is NOT a smoothing threshold.

    Returns a boolean ndarray of length ``len(x)``. A NaN (non-detection) frame is NOT a duplicate, so
    detection-quality and gap handling downstream are unchanged (:func:`repeats_previous`).
    """
    return ~repeats_previous(x, y, tol_m=tol_m)
