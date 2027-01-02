"""How much of a signal must be seen before a coordination metric counts: the rule of the visibility bars (spec 8.2).

D1 scores each fully observed match two times: with every player, and with the players hidden that a broadcast camera
does not show. Each row of a result table then has the metric's ``value``, its value under the camera
(``value_camera``), and the ``share`` of the signal that the camera saw. The bar of a construct is the lowest share from
which both tests hold:

- **A row.** In each decile of the share from the bar upward, the median size of the error is at most half of the spread
  of the decile's own values. A row where the camera is right by construction leaves this test: each player is seen, or
  both values rest at the same end of the column's range.
- **A match.** Over the rows that the bar lets through, the median size of the error of a match mean is at most half of
  the spread of the match means, and no higher bar has an error to the same side in each match.

A construct where they do not hold keeps the bar 1.0, with the cause. Nothing here reads a file or a frame.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

import scripts._coordination_thresholds as thr
from silly_kicks.coordination import CoordinationParams

#: The deciles of the share, each named by its lower edge, which belongs to it: the gate withholds ``share < bar``.
DECILES = tuple(round(0.1 * k, 1) for k in range(10))
_NORMAL = 1.4826  # the SD of a normal spread over its median distance from the middle
_ANGLE_LIMIT = (
    thr.OCCLUSION_ERROR_LIMIT * _NORMAL * 90.0
)  # the median error of an angle at random is 90 degrees, so it never passes

_LAG = CoordinationParams().xcorr_max_lag_s
#: The ends of each column's range, by its definition in the feature glossary. D1 draws no surrogates, so their columns
#: have no value to judge.
_ENDS: tuple[tuple[str, tuple[float, ...]], ...] = (
    (r"coord_rp_(hist_bin_\w+|pct_near_in_phase|resultant_length)|coord_vc_pct_\w+_phase", (0.0, 1.0)),
    (r"coord_rho_group_mean|coord_xc_max_abs_r|coord_coh_band_mean|coord_rsi_fraction_positive", (0.0, 1.0)),
    (r"coord_rp_circ_sd_deg|coord_vc_angle_variability_deg|coord_rsi_switch_rate_per_min", (0.0,)),
    (r"coord_rho_group_sampen|coord_team_sync_cross_sampen", (0.0,)),
    (r"coord_rho_group_sd", (0.0, 0.5)),
    (r"coord_team_sync_pearson_r|coord_xc_r_at_max|coord_xc_r_lag0", (-1.0, 1.0)),
    (r"coord_xc_lag_s", (-_LAG, _LAG)),
    (r"coord_rp_mean_deg|coord_vc_mean_angle_deg|coord_rsi_mean_m|coord_rsi_bimodality_coefficient", ()),
    (r"coord_median_freq_cpm|coord_coh_peak_freq_cpm", ()),
)


def without_bars(params: CoordinationParams) -> CoordinationParams:
    """``params`` that score each row, whatever share of it is seen: a bar must not hide what is judged or compared."""
    bars = dict.fromkeys(params.min_observed_fraction, 0.0)
    return dataclasses.replace(params, min_observed_fraction=bars, min_observed_fraction_by_construct={})


def ends_of(column: str) -> tuple[float, ...]:
    """The ends of ``column``'s range; a column with no entry is refused."""
    for names, ends in _ENDS:
        if re.fullmatch(names, column):
            return ends
    raise ValueError(f"{column} has no range in _ENDS")


def decile_of(share: np.ndarray) -> np.ndarray:
    """The place in :data:`DECILES` of each share."""
    return np.clip(np.searchsorted(DECILES, share, side="right") - 1, 0, 9)


# --------------------------------------------------------------------------- the measures (``w``: one weight per value)
def weighted_quantile(values: np.ndarray, q: float | np.floating, weights: np.ndarray) -> float:
    """The ONE quantile definition every reducer uses: numpy 2's ``np.quantile(..., weights=, method="inverted_cdf")``
    steps (its checks, NaN for a NaN value) with a STABLE sort, so the result depends on the input and its row order
    alone: one result on every machine and numpy version (numpy 1.26 has no ``weights=``). It is numpy 2's result
    (numpy>=2.4) where no tie meets the quantile; at a tie numpy's own sort decides numpy's result, by machine.

    Examples
    --------
    >>> import numpy as np
    >>> v = np.array([1.0, 2.0, 3.0, 4.0])
    >>> weighted_quantile(v, 0.5, np.ones(4))
    2.0
    """
    values, weights, qa = np.asarray(values, dtype=np.float64), np.asarray(weights, dtype=np.float64), np.asarray(q)
    if not 0 <= qa <= 1:
        raise ValueError("Quantiles must be in the range [0, 1]")
    if np.any(weights < 0):
        raise ValueError("Weights must be non-negative.")
    order = np.argsort(values, kind="stable")  # tied values keep their row order, so the sums round the same everywhere
    values, cdf = values[order], np.cumsum(weights[order], dtype=np.float64)
    cdf /= cdf[-1]
    if np.isnan(cdf[-1]):
        raise ValueError("Weights included NaN, inf or were all zero.")
    cdf = cdf.astype(qa.dtype) if qa.dtype.kind == "f" else cdf
    if cdf[0] == 0:
        cdf[cdf == 0] = -1  # a leading zero weight never holds the quantile
    return float("nan") if np.isnan(values[-1]) else float(values[min(int(np.searchsorted(cdf, qa)), values.size - 1)])


def match_weights(match: np.ndarray) -> np.ndarray:
    """Weights that give each match the same total."""
    _names, code, count = np.unique(match, return_inverse=True, return_counts=True)
    return 1.0 / count[code] / len(count)


def _error(camera: np.ndarray, value: np.ndarray, kind: str) -> np.ndarray:
    """The error with its sign, for an angle the short way round."""
    d = camera - value
    return (d + 180.0) % 360.0 - 180.0 if kind == "circular" else d


def _mean(v: np.ndarray, kind: str, w: np.ndarray | None = None) -> float:
    if kind != "circular":
        return float(np.average(v, weights=w))
    return float(np.degrees(np.angle(np.average(np.exp(1j * np.radians(v)), weights=w))))


def _sd(v: np.ndarray, w: np.ndarray, kind: str, *, ddof: int = 0) -> float:
    if kind == "circular":
        r = min(1.0, float(np.abs(np.sum(w * np.exp(1j * np.radians(v)))) / np.sum(w)))
        return float(np.degrees(np.sqrt(-2.0 * np.log(r)))) if r > 0 else float("inf")
    centre = np.sum(w * v) / np.sum(w)
    return float(np.sqrt(np.sum(w * (v - centre) ** 2) / np.sum(w) * len(v) / (len(v) - ddof)))


def half_width(v: np.ndarray, w: np.ndarray, kind: str) -> float:
    """Half the length of the shortest interval (for an angle: arc) with half of the weight. It is the smallest median
    error that one guess for each row can have."""
    order = np.argsort(v, kind="stable")
    v, w, n = v[order], w[order] / np.sum(w), len(v)
    if kind == "circular":
        v, w = np.r_[v, v + 360.0], np.r_[w, w]
    held = np.cumsum(w)
    last = np.searchsorted(held, held[:n] - w[:n] + 0.5 - 1e-12)
    inside = last < len(v)
    return float(np.min(v[last[inside]] - v[:n][inside])) / 2.0


def spread(v: np.ndarray, w: np.ndarray, kind: str) -> float:
    """The smaller of the SD and 1.4826 x :func:`half_width`, which are equal for a normal spread."""
    return min(_sd(v, w, kind), _NORMAL * half_width(v, w, kind))


def error_interval(error: np.ndarray, match: np.ndarray) -> list[float]:
    """The 95% interval of the median error. Each draw takes whole matches again, because the rows of one match are not
    independent; the seed is fixed."""
    order = np.argsort(error, kind="stable")
    _names, code, rows = np.unique(match[order], return_inverse=True, return_counts=True)
    n = len(rows)
    draws = np.random.default_rng(thr.OCCLUSION_INTERVAL_SEED).multinomial(n, np.full(n, 1 / n), size=1000)
    held = np.cumsum((draws / rows)[:, code], axis=1)
    medians = error[order][np.argmax(held >= n / 2 - 1e-9, axis=1)]
    return [float(q) for q in np.quantile(medians, (0.025, 0.975), method="inverted_cdf")]


def _limit(of: float, kind: str) -> float:
    limit = thr.OCCLUSION_ERROR_LIMIT * of
    return min(limit, _ANGLE_LIMIT) if kind == "circular" else limit


# --------------------------------------------------------------------------- the two tests and the bar
#: Four columns of the same rows: the value, the value with the hidden players, the detected share, the match.
_Rows = tuple[np.ndarray, ...]


def _row_test(rows: _Rows, kind: str, ends: tuple[float, ...]) -> tuple[str, dict[str, Any]]:
    """``"pass"``, ``"fail"`` or the cause of no estimate for the rows of one decile, with its numbers."""
    value, camera, share, match = rows
    if not len(value):
        return "no row", {}
    judged = ~(np.isin(value, ends) & (camera == value)) & (share < 1.0 - 1e-9)
    numbers: dict[str, Any] = {"rows": int(judged.sum()), "matches": len(np.unique(match[judged]))}
    if numbers["matches"] < thr.OCCLUSION_MIN_MATCHES_PER_BIN:
        return "too few matches", numbers
    w = match_weights(match[judged])
    own = spread(value[judged], w, kind)
    if not own > 1e-9:  # half of the rows hold one value that ``ends`` does not name: a guess could be right there
        return "resting value", numbers
    size = np.abs(_error(camera, value, kind)[judged])
    error = weighted_quantile(size, 0.5, w)
    numbers.update(error=error, interval=error_interval(size, match[judged]), spread=own, limit=_limit(own, kind))
    return ("pass" if error <= numbers["limit"] else "fail"), numbers


def _match_test(rows: _Rows, kind: str, bar: float, between: float) -> tuple[str, dict[str, Any]]:
    """The same for the match means of the rows that ``bar`` lets through; ``biased`` = each error on the same side."""
    value, camera, share, match = rows
    through = [
        i for m in np.unique(match) if (i := (match == m) & (share >= bar)).sum() >= thr.OCCLUSION_MIN_ROWS_PER_MATCH
    ]
    numbers: dict[str, Any] = {"matches": len(through), "biased": False}
    if len(through) < thr.OCCLUSION_MIN_MATCHES_PER_BIN:
        return "too few matches", numbers
    if not (np.isfinite(between) and between > 0):
        return "no measure", numbers
    seen, true = (np.array([_mean(v[i], kind) for i in through]) for v in (camera, value))
    d = _error(seen, true, kind)
    one_side = bool(abs(np.sign(d).sum()) == len(d))
    numbers.update(error=float(np.median(np.abs(d))), limit=_limit(between, kind), biased=one_side)
    return ("pass" if numbers["error"] <= numbers["limit"] else "fail"), numbers


def judge(rows: pd.DataFrame, column: str, kind: str) -> dict[str, Any]:
    """The bar of one construct from its rows (``value``, ``value_camera``, ``share``, ``match_id``), and its ground."""
    match = pd.factorize(rows["match_id"])[0]
    value, camera, share = (rows[c].to_numpy(dtype=np.float64) for c in ("value", "value_camera", "share"))
    means = np.array([_mean(value[match == m], kind) for m in np.unique(match)])
    between = _sd(means, np.ones(len(means)), kind, ddof=1) if len(means) > 1 else float("nan")
    seen = np.isfinite(camera) & np.isfinite(share)  # a row that the camera empties stays in its match mean
    kept = value[seen], camera[seen], share[seen], match[seen]
    decile, ends = decile_of(kept[2]), ends_of(column)
    row = {d: _row_test(tuple(v[decile == k] for v in kept), kind, ends) for k, d in enumerate(DECILES)}
    mean = {d: _match_test(kept, kind, d, between) for d in DECILES}

    bar, cause, says = 1.0, None, set()  # ``says``: the answers of the second test
    for d in reversed(DECILES):  # from the top down, to the first decile that does not pass
        if row[d][0] != "pass":
            cause = row[d][0] if not says else None
            break
        says.add(mean[d][0])
        if mean[d][0] == "pass":
            bar = d
        elif mean[d][0] == "fail" and mean[d][1]["biased"]:
            break
    if bar == 1.0:
        causes = ("fail", "error of a mean"), ("no measure", "no measure"), ("too few matches", "too few matches")
        cause = {"fail": "error of a row", "no row": "no row above a share"}.get(cause or "", cause)
        cause = cause or next(name for word, name in causes if word in says)
    return {
        "bar": bar,
        "cause": None if bar < 1.0 else cause,
        "between_match_sd": between,
        "rows": {str(d): numbers for d, (_says, numbers) in row.items() if numbers},
        "matches": {str(d): numbers for d, (_says, numbers) in mean.items()},
    }


def judge_all(rows: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """:func:`judge` for each construct that has a row with a share (the possession spectrum has none)."""
    seen = rows["share"].notna() & rows["value_camera"].notna()
    out = {}
    for name, own in rows.groupby("construct", sort=True, observed=True):
        if seen.loc[own.index].any():
            first = own.iloc[0]
            out[str(name)] = {"family": str(first["family"]), **judge(own, str(first["column"]), str(first["kind"]))}
    return out


def derive_bars(rows: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """:func:`judge_all`; each bar is the highest of the one with all matches and those with one match left out."""
    bars = judge_all(rows)
    without = [judge_all(rows[rows["match_id"] != m]) for m in sorted(rows["match_id"].unique())]
    for name, own in bars.items():
        out = [d[name]["bar"] if name in d else 1.0 for d in without]
        own["one_match_out"] = [min(out), max(out)]
        if max(out) > own["bar"]:
            own["bar"], own["cause"] = max(out), "one match out" if max(out) == 1.0 else None
    return bars


# --------------------------------------------------------------------------- the table of the measured error
def _rest(rows: _Rows, ends: tuple[float, ...]) -> dict[str, float | None]:
    """The part of the rows whose value stands at an end of its range, and the part of these where the camera agrees."""
    value, camera, _share, match = rows
    w, at = match_weights(match), np.isin(value, ends)
    agreed = float(w[at & (camera == value)].sum() / w[at].sum()) if at.any() else None
    return {"rest": float(w[at].sum()), "rest_agreed": agreed}


def measured_error(rows: pd.DataFrame, bars: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """What the page of the measured error says of each construct of ``bars`` beside its bar. ``cells``: the numbers of
    the first test for each tenth of the share, from possessions alone, and one for the whole halves. ``signed``: how
    far the camera moves the mean, from the bar up. ``sign_right``: how often the sign of a difference of stretch holds
    there, with a hidden player. Each match has the same weight."""
    out: dict[str, dict[str, Any]] = {}
    seen = rows[rows["value_camera"].notna() & rows["share"].notna()]
    for name, own in seen.groupby("construct", sort=True, observed=True):
        column, kind, bar = str(own["column"].iloc[0]), str(own["kind"].iloc[0]), bars[str(name)]["bar"]
        value, camera, share = (own[c].to_numpy(dtype=np.float64) for c in ("value", "value_camera", "share"))
        kept, ends = (value, camera, share, pd.factorize(own["match_id"])[0]), ends_of(column)
        cell = np.where(own["window_kind"] == "period", len(DECILES), decile_of(share))
        cells = {}
        for k, at in enumerate((*map(str, DECILES), "halves")):
            if (cell == k).any():
                part = tuple(v[cell == k] for v in kept)
                cells[at] = {**_rest(part, ends), **_row_test(part, kind, ends)[1]}
        out[str(name)] = {"cells": cells, **_rest(kept, ends), "signed": None}
        through = (share >= bar) & (bar < 1.0)
        if through.any():
            w = match_weights(kept[3][through])
            moved = _error(np.array(_mean(camera[through], kind, w)), np.array(_mean(value[through], kind, w)), kind)
            out[str(name)]["signed"] = float(moved)
        hidden = through & (share < 1.0 - 1e-9) & (value != 0)
        if column == "coord_rsi_mean_m" and hidden.any():
            right = np.sign(camera[hidden]) == np.sign(value[hidden])
            out[str(name)]["sign_right"] = float(np.average(right, weights=match_weights(kept[3][hidden])))
    return out
