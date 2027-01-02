"""What a gap in the picture does to the position that the coordination signals read."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from silly_kicks._flags import _flag
from silly_kicks._missing import float_values, frame_rate, require_rate, with_values
from silly_kicks.coordination._config import CoordinationParams
from silly_kicks.coordination._report import CoordinationCoverageWarning
from silly_kicks.coordination._signals import _in_intervals, _period_stoppages, _read_run, _split_at_blanks
from silly_kicks.coordination._windows import _i, resolve_stoppages
from silly_kicks.typed_ids import require_typed_ids


def detection_gap_errors(
    frames: pd.DataFrame, *, params: CoordinationParams, candidates_s: Sequence[float]
) -> pd.DataFrame:
    """How far the read position of a player is off inside a gap, for the choice of ``max_detection_gap_s``.

    ``frames`` is one match in which each player is seen, with a flag ``seen`` for the rows that a camera shows. The
    library fills a gap with a straight line and then filters the run. So each candidate is judged on its own band of
    gaps, those longer than the candidate before it, and ``candidates_s`` must rise. Goalkeepers and long stoppages do
    not count, and a row with no position ends the run, as in the signals.

    Returns one row for each axis and candidate: ``n_gaps``, ``error`` (the root mean square over the hidden frames, in
    metres; NaN with no gap) and ``swing`` (the middle swing of the players, in metres). A phase needs an error that is
    small against the swing.

    Examples
    --------
    Hide a player for 2 s and read the error of that band (needs a real match)::

        frames = frames.assign(seen=camera_shows)
        errors = detection_gap_errors(frames, params=CoordinationParams(), candidates_s=(0.5, 1.0, 2.0))
    """
    frames, where = require_typed_ids("detection_gap_errors", frames), "detection_gap_errors"
    # a frame row with no period or no time is no sample (ADR-141)
    frames = with_values(frames, "period_id", "time_seconds", where=where, category=CoordinationCoverageWarning)
    frames = frames.assign(time_seconds=float_values(frames["time_seconds"]), seen=_flag(frames["seen"]))
    hz, candidates = require_rate(frame_rate(frames), where), np.asarray(candidates_s, dtype=np.float64)
    if not (np.diff(candidates, prepend=0.0) > 0).all():
        raise ValueError(f"{where}: candidates_s must be positive and rise, got {candidates.tolist()}")
    provider = str(frames["source_provider"].iloc[0])
    dead = resolve_stoppages(frames, actions=None, provider=provider, max_stoppage_s=params.max_stoppage_s).intervals

    def read(t: np.ndarray, xy: np.ndarray, at: np.ndarray) -> np.ndarray | None:
        """The position that the signals read from the samples ``t`` of one run, at the times ``at``."""
        run = _read_run(t, xy, hz, params.butterworth_cutoff_hz, params.butterworth_order)
        return None if run is None else np.stack([np.interp(at, run[0], row) for row in run[1]])

    n_gaps, n_hidden, squares = (np.zeros((k, candidates.size)) for k in (1, 1, 2))
    moved: dict[object, list[np.ndarray]] = {}
    outfield = ~_flag(frames["is_ball"]) & ~_flag(frames["is_goalkeeper"]) & frames["player_id"].notna()
    rows = frames[outfield.to_numpy()].sort_values("time_seconds", kind="stable")
    for (game, period, player), own in rows.groupby(["game_id", "period_id", "player_id"], sort=True, observed=True):
        own = own[~_in_intervals(own["time_seconds"].to_numpy(), _period_stoppages(dead, game, _i(period)))]
        time, position = own["time_seconds"].to_numpy(), own[["x", "y"]].to_numpy(dtype=np.float64).T
        seen, blank = own["seen"].to_numpy(), ~np.isfinite(position).all(axis=0)
        for s, e in _split_at_blanks(time, blank, hz, params.max_stoppage_s):
            t, xy = time[s:e], position[:, s:e]
            truth = read(t, xy, t)
            if truth is None:
                continue
            moved.setdefault(player, []).append(truth - truth.mean(axis=1, keepdims=True))
            shown = np.flatnonzero(seen[s:e])
            length = np.diff(t[shown])
            band = np.searchsorted(candidates + 0.5 / hz, length)  # the tolerance of `_split_at_blanks`
            band[(length <= 1.5 / hz) | (band == candidates.size)] = -1  # no gap, or longer than each candidate
            for k in np.unique(band[band >= 0]):
                n_gaps[0, k] += (band == k).sum()
                for a, b in _split_at_blanks(t[shown], None, hz, float(candidates[k])):
                    part = shown[a:b]
                    hidden = np.concatenate(
                        [np.arange(int(part[i]) + 1, int(part[i + 1])) for i in np.flatnonzero(band[a : b - 1] == k)]
                        or [part[:0]]
                    )
                    got = read(t[part], xy[:, part], t[hidden])
                    if got is not None:
                        n_hidden[0, k] += hidden.size
                        squares[:, k] += ((got - truth[:, hidden]) ** 2).sum(axis=1)
    swings = [np.sqrt(2.0) * np.concatenate(parts, axis=1).std(axis=1) for parts in moved.values()]
    swing = np.median(swings, axis=0) if swings else np.full(2, np.nan)
    with np.errstate(invalid="ignore"):
        error = np.sqrt(squares / n_hidden)
    gaps = n_gaps[0].astype(int)
    parts = [
        {"axis": a, "candidate_s": candidates, "n_gaps": gaps, "error": error[i], "swing": swing[i]}
        for i, a in enumerate("xy")
    ]
    return pd.concat([pd.DataFrame(part) for part in parts], ignore_index=True)
