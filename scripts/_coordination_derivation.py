"""The derivation of the coordination parameters (spec 8.2): the unit functions and the reducers.

The stages of ``scripts.validate_team_coordination`` call them, one unit for each match:
  ``cutoffs``     raw positions at the native rate -> the cutoff of each run by the residual analysis
                  (``cutoffs_match``)
  ``camera``      a match in which each player is seen -> how many players a camera of each width sees
                  (``camera_match``)
  ``gap``         the same matches -> the error of a position inside a gap, for each camera (``gap_match``)
  ``signals``     with that cutoff and that gap -> noise, decorrelation, rhythm and the curve of the possession gap
                  (``signals_match``)
  ``parameters``  the values that come from ``cutoffs``, ``gap`` and ``signals`` (``parameters_record``)
  ``occlusion``   the measures with each player seen against the measures under the camera (``occlusion_match``)
  ``derivation``  the record of all values (``derivation_record``)

The pooled base is PROVIDER-NEUTRAL (one draw/provider; TF58-PLAN-02/A3): a provider absent from the generated
map is by construction unseen, and Tier-B quantities are properties of a provider's DATA, so the base must not inherit
SkillCorner's signature (895 of 966 matches). Per-provider values are match-weighted within that provider. One weighting
scheme (`unit_weights`) and one quantile definition (`weighted_quantile`) serve both, so they are directly comparable.
"""

from __future__ import annotations

import copy
import dataclasses
import math
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from scripts import _coordination_thresholds as thr
from scripts._coordination_bars import derive_bars, measured_error, weighted_quantile, without_bars
from scripts._coordination_corpus import TF58_PROVIDERS, build_windows, params_token
from scripts._coordination_hypotheses import gaps_decided_right
from scripts._coordination_occlusion import (
    fov_mask,
    mean_share,
    possession_share,
    simulate_broadcast_occlusion,
)
from scripts._coordination_params_codegen import INTERIM_BASE, params_from_derivation
from scripts._coordination_reliability import CONSTRUCT_KEY_COLS, reliability_scored_columns
from scripts._stages import combine_frames
from silly_kicks.coordination import (
    CoordinationParams,
    build_coordination_signals,
    detection_gap_errors,
    possession_windows_from_actions,
    reliability_kind,
    score_coordination_signals,
)
from silly_kicks.coordination._columns import COORD_METHOD_FAMILIES, TEAM_SIGNALS
from silly_kicks.coordination._kernels._spectral import (
    median_frequency_cpm,
    min_spectral_samples,
    pooled_median_frequency,
)
from silly_kicks.coordination._kernels._surrogates import key_words
from silly_kicks.coordination._signals import _build_coordination_signals, _split_indices
from silly_kicks.tracking import DETECTION_AWARE_PROVIDERS, detected_mask, residual_analysis_cutoff

#: The residual-analysis grid (spec 8.2): [0.1, 5.0] Hz in 0.05 steps, 5.0 INCLUSIVE (review A-52; it stopped at
#: 4.95). residual_analysis_cutoff clips it to the evaluable sub-grid at each run's native rate (C18), so the same
#: grid serves every provider.
RESIDUAL_GRID = np.round(np.arange(0.1, 5.0 + 0.025, 0.05), 2)
#: The candidates of ``possession_gap_s``: {0.2, 0.4, ..., 25.0} s, up to the stoppage that ends a run.
POSSESSION_GAP_GRID = tuple(round(0.2 * k, 1) for k in range(1, 126))
#: A best ``possession_gap_s`` is a limit if it leads the end of the grid by more than this many standard errors. The
#: best of 125 candidates leads by chance too: with 2.0 in about one of ten cases, with 3.0 in 1 to 4 of a hundred.
POSSESSION_GAP_NOISE_SE = 3.0


# --------------------------------------------------------------------------- Pass A reducer
def residual_cutoff_for_run(values: np.ndarray, fs: float) -> float:
    """Winter (2009) residual-analysis cutoff for one player-axis run on the spec 8.2 grid (clipped, C18).

    Thin wrapper over :func:`residual_analysis_cutoff`: one grid, and the filter design of the signals; raises the same
    ``ValueError`` when the run is too short or noise-free (the caller drops that run).

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> t = np.arange(4000) / 25.0
    >>> x = np.sin(2 * np.pi * 0.3 * t) + rng.normal(0, 0.05, t.size)
    >>> bool(0.3 < residual_cutoff_for_run(x, 25.0) < 1.2)
    True
    """
    return residual_analysis_cutoff(np.asarray(values, dtype=np.float64), fs, RESIDUAL_GRID, prewarp=True)


# --------------------------------------------------------------------------- weighting + quantiles (single-sourced)
def unit_weights(provider: np.ndarray, match: np.ndarray, *, provider_neutral: bool) -> np.ndarray:
    """Per-unit weights: ``1 / U_m`` within each match (each match counts once); times ``1 / M_p`` within each
    provider when ``provider_neutral`` (each provider counts once); normalised to sum 1.

    ``provider_neutral=True`` -> each provider carries total weight ``1/P`` (the pooled base, A3/TF58-PLAN-02);
    ``provider_neutral=False`` on one provider's units -> match-weighted within that provider. Matches are keyed by
    ``(provider, match)`` so a match id reused across providers never merges.

    Examples
    --------
    >>> import numpy as np
    >>> p = np.array(["a", "a", "b"])
    >>> m = np.array([1, 1, 9])
    >>> w = unit_weights(p, m, provider_neutral=True)
    >>> [round(float(x), 4) for x in w]  # a: two units in one match -> 1/4 each; b: one unit -> 1/2
    [0.25, 0.25, 0.5]
    """
    df = pd.DataFrame({"p": np.asarray(provider), "m": np.asarray(match)})
    grp = df.groupby(["p", "m"], sort=False, observed=True)
    u_m = grp["m"].transform("size").to_numpy(dtype=np.float64)  # units in each (provider, match)
    w = 1.0 / u_m
    if provider_neutral:
        matches_per_p = df.drop_duplicates(["p", "m"]).groupby("p", sort=False, observed=True).size()  # M_p
        m_p = df["p"].map(matches_per_p).to_numpy(dtype=np.float64)
        w = w / m_p
    total = w.sum()
    return w / total if total > 0 else w


def provider_cutoff(cutoffs: np.ndarray, weights: np.ndarray) -> float:
    """The provider's Butterworth cutoff: the weighted median over its runs (spec 8.2)."""
    return weighted_quantile(cutoffs, 0.5, weights)


# --------------------------------------------------------------------------- Pass B reducers
def vc_epsilon_for_signal(raw_resampled: np.ndarray, filtered: np.ndarray) -> float:
    """One match's vector-coding epsilon: ``1.4826 * MAD`` of the first differences of ``raw - filtered`` (spec 8.2).

    The noise-induced change per sample; combined across matches by weighted median in the reduce step.
    """
    resid = np.asarray(raw_resampled, dtype=np.float64) - np.asarray(filtered, dtype=np.float64)
    d = np.diff(resid)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return float("nan")
    return float(1.4826 * np.median(np.abs(d - np.median(d))))


def first_acf_zero_crossing_s(x: np.ndarray, fs: float) -> float:
    """The first lag (seconds) at which the autocorrelation crosses zero, linear-interpolated (spec 8.2).

    On a sinusoid this is a quarter period (ACF is a cosine).

    Examples
    --------
    >>> import numpy as np
    >>> t = np.arange(4000) / 25.0
    >>> x = np.sin(2 * np.pi * 0.5 * t)  # period 2 s -> quarter period 0.5 s
    >>> bool(abs(first_acf_zero_crossing_s(x, 25.0) - 0.5) < 0.02)
    True
    """
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return float("nan")
    x = x - x.mean()
    acf = np.correlate(x, x, mode="full")[x.size - 1 :]
    if acf[0] == 0:
        return float("nan")
    acf = acf / acf[0]
    neg = np.flatnonzero(acf <= 0.0)
    if neg.size == 0:
        return float((x.size - 1) / fs)  # never crosses on this run -> its full length
    k = int(neg[0])
    if k == 0:
        return 0.0
    a0, a1 = acf[k - 1], acf[k]
    frac = a0 / (a0 - a1)  # a0 > 0 >= a1, so frac in [0, 1]
    return float((k - 1 + frac) / fs)


def min_shift_for_signal(zero_crossings_s: np.ndarray, weights: np.ndarray) -> float:
    """``min_shift_s`` per signal: weighted 95th percentile over match-halves of the ACF zero crossing (spec 8.2)."""
    return weighted_quantile(zero_crossings_s, 0.95, weights)


def band_from_median_frequencies(values_cpm: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    """``(band_low_cpm, band_high_cpm)``: weighted 5th and 95th percentiles of team-signal median freqs (spec 8.2)."""
    return weighted_quantile(values_cpm, 0.05, weights), weighted_quantile(values_cpm, 0.95, weights)


def welch_segment_rule(band_low_cpm: float, band_high_cpm: float, half_s: float = 2700.0) -> tuple[float, bool]:
    """``welch_segment_s`` (spec 8.2): the segment giving frequency resolution <= (band width)/4, rounded UP to the
    next 10 s, and whether >= 8 Welch segments per half at 50% overlap also holds.

    Resolution sets the length (``60 / L`` cpm <= band_width / 4  =>  ``L >= 240 / band_width``). If that length
    yields fewer than 8 segments, resolution wins (the length is kept) and the returned flag is ``False`` to record
    the shortfall; when both hold the flag is ``True``.

    Examples
    --------
    >>> welch_segment_rule(0.22, 0.83, 2700.0)  # resolution needs >= 393.4 s -> 400; 12 segments >= 8 holds
    (400.0, True)
    """
    band_width = band_high_cpm - band_low_cpm
    if band_width <= 0:
        raise ValueError(f"welch_segment_rule: band width must be positive, got {band_width}")
    res_min_s = 240.0 / band_width  # 60 / L <= band_width / 4
    segment_s = math.ceil(res_min_s / 10.0) * 10.0  # round UP to the next 10 s
    step = segment_s / 2.0  # 50% overlap
    n_segments = 1 + math.floor((half_s - segment_s) / step) if half_s >= segment_s else 0
    return float(segment_s), bool(n_segments >= 8)


def possession_gap_argmax(right_by_gap: Mapping[float, float]) -> float:
    """``possession_gap_s`` (spec 8.2): the gap that decides most stretches right; ties resolve to the SMALLER gap.
    Where one possession is the less likely the longer the stretch, it is the length from which a bridge is wrong more
    often than right."""
    return float(min(right_by_gap, key=lambda g: (-right_by_gap[g], g)))


# --------------------------------------------------------------------------- Thin-provider precision (TF58-PLAN-03)
def provider_bootstrap_se(
    units: pd.DataFrame,
    reducer: Callable[[pd.DataFrame], float],
    *,
    seed_key: tuple,
    n_boot: int = 1000,
) -> float:
    """The match-level standard error of a provider's Tier-B estimate (TF58-PLAN-03).

    Resamples the provider's MATCHES with replacement (seeded via ``SeedSequence(entropy=thr.PROVIDER_SE_SEED,
    spawn_key=key_words(seed_key))`` so a given ``seed_key`` is reproducible), re-applies ``reducer`` to each
    resample, and returns the std (``ddof=1``) of the ``n_boot`` values. ``units`` must carry a ``match`` column;
    ``reducer`` re-derives its own per-provider ``unit_weights`` from the resampled units.

    A provider whose runs vary only WITHIN matches (identical per-match reducer values) has SE 0 -- match resampling
    cannot move a match-weighted statistic when every match agrees.
    """
    units = units.reset_index(drop=True)
    matches = np.asarray(pd.unique(units["match"]))
    rng = np.random.default_rng(np.random.SeedSequence(entropy=thr.PROVIDER_SE_SEED, spawn_key=key_words(seed_key)))
    # F2 (speed): resample per-match ROW-INDEX arrays and take ONE .iloc per draw, rather than
    # pd.concat-ing per-match frames 1000x. Row order within a draw is identical to the concat
    # (drawn-match order, each match's rows in situ) -> byte-identical reducer input (ADR-105).
    pos = {m: np.flatnonzero((units["match"] == m).to_numpy()) for m in matches}
    vals = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        drawn = rng.choice(matches, size=matches.shape[0], replace=True)
        rows = np.concatenate([pos[m] for m in drawn])
        own = units.iloc[rows].reset_index(drop=True)
        label = np.repeat(np.arange(len(drawn)), [len(pos[m]) for m in drawn])  # a match drawn twice is two matches
        vals[i] = reducer(own.assign(**{c: label for c in ("match", "match_id") if c in own}))
    return float(np.std(vals, ddof=1))


def thin_provider_flags(per_provider: Mapping[str, float], se: Mapping[str, float]) -> dict[str, str]:
    """Per Tier-B quantity, flag a provider whose estimate is noisier than the between-provider spread.

    ``"flagged"`` when ``se[p]`` exceeds the ``ddof=1`` SD of the per-provider values (its own uncertainty exceeds
    the spread it contributes to, so it is too noisy to count as one clean draw); ``"ok"`` otherwise; every provider
    ``"not_assessable"`` when fewer than 2 providers carry the quantity, and a provider whose error has no value too.
    REPORTS only -- never drops or re-weights.
    """
    providers = list(per_provider)
    if len(providers) < 2:
        return {p: "not_assessable" for p in providers}
    spread = float(np.std(np.asarray(list(per_provider.values()), dtype=np.float64), ddof=1))
    judged = {p: "flagged" if se[p] > spread else "ok" for p in providers}
    return {p: said if np.isfinite(se[p]) else "not_assessable" for p, said in judged.items()}


# --------------------------------------------------------------------------- input contract (declare_inputs)
def _coordination_params_defaults() -> dict:
    """The interim base D1 computes with (:func:`_interim_params`) as a JSON-able dict. ``dataclasses.asdict`` cannot
    be used: the map fields freeze to ``MappingProxyType`` in ``__post_init__`` (C16), which asdict's deepcopy refuses
    to pickle."""
    p = _interim_params()
    return {k: (dict(v) if isinstance(v, MappingProxyType) else v) for k, v in vars(p).items() if not k.startswith("_")}


#: The names in ``_coordination_thresholds`` of the rules that find a parameter.
_RULE_PREFIXES = ("DETECTION_GAP_", "OCCLUSION_", "POSSESSION_GAP_", "PROVIDER_SE_")


def contract_inputs() -> dict:
    """The symbols that the derived values depend on (ADR-056), a part of the input contract of the pipeline."""
    return {
        "grid": RESIDUAL_GRID.tolist(),
        "possession_gap_grid": list(POSSESSION_GAP_GRID),
        "possession_gap_noise_se": POSSESSION_GAP_NOISE_SE,
        "percentiles": {"band": [0.05, 0.95], "min_shift": 0.95},
        "params_defaults": _coordination_params_defaults(),
        "rules": {n: v for n, v in sorted(vars(thr).items()) if n.startswith(_RULE_PREFIXES)},
        "camera_widths_m": list(_WIDTH_GRID),
        "quantile": "weighted inverted_cdf, stable sort",  # weighted_quantile's definition (owner ruling 2026-12-03)
    }


# =============================================================================== the unit functions and the records
#: The occlusion leg needs a provider that sees every player (spec 8.2, D9). Gradient Sports has estimated positions.
OCCLUSION_PROVIDERS = tuple(p for p in TF58_PROVIDERS if p not in DETECTION_AWARE_PROVIDERS)
#: The providers that have a camera of their own.
CAMERAS = tuple(sorted(DETECTION_AWARE_PROVIDERS))
#: The widths (m) of the curve that gives each camera its width.
_WIDTH_GRID = tuple(float(w) for w in range(10, 106, 5))
#: Bootstrap resamples for the thin-provider SE (TF58-PLAN-03; Efron & Tibshirani's >=200 for a standard error).
THIN_PROVIDER_N_BOOT = 1000

#: Each method family's representative metric column + its result table, for the occlusion error (spec 8.2).
_FAMILY_METRIC: Mapping[str, tuple[str, str]] = {
    "relative_phase": ("pair", "coord_rp_resultant_length"),
    "cross_correlation": ("pair", "coord_xc_max_abs_r"),
    "vector_coding": ("pair", "coord_vc_pct_in_phase"),
    "coherence": ("pair", "coord_coh_band_mean"),
    "spectral": ("spectral", "coord_median_freq_cpm"),
    "cluster": ("cluster_team", "coord_rho_group_mean"),
    "team_sync": ("team_sync", "coord_team_sync_pearson_r"),
    "rsi": ("rsi", "coord_rsi_mean_m"),
}
_TABLE_KEYS: Mapping[str, tuple[str, ...]] = {
    "pair": (
        *("game_id", "period_id", "window_kind", "window_id", "level", "signal_a", "signal_b", "axis"),
        *("team_a_id", "team_b_id", "player_a_id", "player_b_id"),
    ),
    "spectral": ("game_id", "period_id", "window_kind", "window_id", "team_id", "signal"),
    "cluster_team": ("game_id", "period_id", "window_kind", "window_id", "team_id", "axis"),
    "team_sync": ("game_id", "period_id", "window_kind", "window_id", "axis"),
    "rsi": ("game_id", "period_id", "window_kind", "window_id", "axis"),
}
#: The min_shift_s signals that are not team signals (player + cluster series).
_EXTRA_SHIFT_SIGNALS = ("player_x", "player_y", "cluster_amplitude")

#: The id columns of the unit rows, for ``combine_frames``.
ID_COLUMNS = ("match_id", "team_id", "player_id")
_PASS_A_COLUMNS = ["provider", "match_id", "period_id", "team_id", "player_id", "axis", "run_index", "cutoff_hz"]
_SHARES = ("share", "keeper_share")
_PASS_B_COLUMNS = [
    "provider",
    "match_id",
    "period_id",
    "team_id",
    "player_id",
    "quantity",
    "signal",
    "value",
    "gap_s",
    "duration_s",
    "cutoff_hz",  # the cutoff and the gap that the signals were made with
    "max_detection_gap_s",
]
_OCC_COLUMNS = [
    "provider",
    "match_id",
    "window_kind",
    "construct",
    "column",
    "family",
    "kind",
    "share",
    "value",
    "value_camera",
    "camera",
    "params_token",
]

#: Column-prefix -> method family (A-09: the occlusion gate is consumed per family; a construct's column names it).
_FAMILY_BY_PREFIX: tuple[tuple[str, str], ...] = (
    ("coord_rp_", "relative_phase"),
    ("coord_xc_", "cross_correlation"),
    ("coord_vc_", "vector_coding"),
    ("coord_coh_", "coherence"),
    ("coord_median_freq", "spectral"),
    ("coord_rho_", "cluster"),
    ("coord_phi_", "cluster"),
    ("coord_team_sync_", "team_sync"),
    ("coord_rsi_", "rsi"),
)


def _column_family(column: str) -> str | None:
    """The method family a metric column belongs to (its ``min_observed_fraction`` gate), or None if ungoverned."""
    for prefix, family in _FAMILY_BY_PREFIX:
        if column.startswith(prefix):
            return family
    return None


def _construct_str(column: str, key_cols: list[str], key_vals) -> str:
    """A stable per-construct identity string: the column plus its C.1 what-keys (level/signal/axis/...)."""
    vals = key_vals if isinstance(key_vals, tuple) else (key_vals,)
    parts = [f"{k}={v}" for k, v in zip(key_cols, vals, strict=True)]
    return "|".join([f"column={column}", *parts])


def _as_float(v) -> float:
    """A pandas groupby-key Scalar -> float, untyped arg to sidestep the stub's ConvertibleToFloat friction."""
    return float(v)


# --------------------------------------------------------------------------- Pass A (native-rate residual cutoffs)
def _possessions(loaded) -> pd.DataFrame | None:
    """The possessions of the event data, as the camera test builds them; ``None`` for a match with no events."""
    if loaded.actions is None or not len(loaded.actions):
        return None
    return possession_windows_from_actions(loaded.actions, loaded.frames, n_phases=_interim_params().n_phases)


def _shares(frames: pd.DataFrame, windows: pd.DataFrame | None, seen: np.ndarray) -> dict[str, float | None]:
    """:func:`possession_share` of the outfield players and of the goalkeepers."""
    if windows is None:
        return dict.fromkeys(_SHARES)
    return {c: possession_share(frames, windows, seen, keeper=c == "keeper_share") for c in _SHARES}


def cutoffs_match(loaded) -> pd.DataFrame:
    """One shard row per (period, team, player, axis, run) with that native-rate run's residual-analysis cutoff, and
    one row with no cutoff: the shares of the players that the provider shows in the possessions (:func:`_shares`).

    Reads RAW native positions (no resample/filter): detected rows with a position only (``detected_mask``), split into
    contiguous runs at any missing native frame, one :func:`residual_cutoff_for_run` per run (runs too short or
    noise-free are dropped, the reducer's ``ValueError``). Orientation-invariant, so raw ``x``/``y`` are used directly.
    """
    frames = loaded.frames
    if frames is None or not len(frames):
        return pd.DataFrame(columns=[*_PASS_A_COLUMNS, *_SHARES])
    provider, match_id = loaded.provider, str(loaded.match_id)
    native_hz = float(frames["frame_rate"].iloc[0])
    gap_s = 1.5 / native_hz  # split at any dropped native frame -> uniformly-sampled runs
    player = ~frames["is_ball"].to_numpy(bool)
    non_ball = frames[player]
    keep = np.array(detected_mask(non_ball["visibility"], provider=provider, assume_observed=False), dtype=bool)
    keep &= non_ball[["x", "y"]].notna().all(axis=1).to_numpy()  # the file does not show the player there (ADR-148)
    det = non_ball[keep]
    rows: list[dict[str, object]] = []
    for (period, team, pid), pg in det.groupby(["period_id", "team_id", "player_id"], sort=True, observed=True):
        pg = pg.sort_values("time_seconds", kind="mergesort")
        tp = pg["time_seconds"].to_numpy(dtype=np.float64)
        for axis in ("x", "y"):
            vals = pg[axis].to_numpy(dtype=np.float64)
            for run_index, (s, e) in enumerate(_split_indices(tp, native_hz, gap_s)):
                try:
                    cut = residual_cutoff_for_run(vals[s:e], native_hz)
                except ValueError:
                    continue
                rows.append(
                    {
                        "provider": provider,
                        "match_id": match_id,
                        "period_id": int(period),
                        "team_id": team,
                        "player_id": pid,
                        "axis": axis,
                        "run_index": run_index,
                        "cutoff_hz": cut,
                    }
                )
    seen = np.zeros(len(frames), dtype=bool)
    seen[player] = keep
    rows.append({"provider": provider, "match_id": match_id, **_shares(frames, _possessions(loaded), seen)})
    return pd.DataFrame(rows, columns=[*_PASS_A_COLUMNS, *_SHARES])


# --------------------------------------------------------------------------- Pass B (epsilon / ACF / freq / gap F1)
def reduce_cutoffs(results: Mapping[str, pd.DataFrame]) -> dict:
    """``cutoff_hz``: the Butterworth cutoff of each provider, the match-weighted median of its per-run cutoffs (spec
    8.2). ``seen``: the shares of its possessions (:func:`mean_share`). ``results`` holds the rows of each match."""
    rows = combine_frames(list(results.values()), ids=ID_COLUMNS)
    cutoffs: dict[str, float] = {}
    seen: dict[str, dict] = {}
    for provider, g in rows.groupby("provider", sort=True, observed=True) if len(rows) else ():
        runs, match = g[g["cutoff_hz"].notna()], g[g["cutoff_hz"].isna()].reindex(columns=_SHARES).astype("float64")
        seen[str(provider)] = mean_share(*(match[c].tolist() for c in _SHARES))
        if len(runs):
            w = unit_weights(runs["provider"].to_numpy(), runs["match_id"].to_numpy(), provider_neutral=False)
            cutoffs[str(provider)] = provider_cutoff(runs["cutoff_hz"].to_numpy(dtype=np.float64), w)
    return {"cutoff_hz": cutoffs, "seen": seen}


def _cluster_amplitude(period_signals, team) -> np.ndarray:
    """The Kuramoto order-parameter magnitude over team ``team``'s player x-phasors (NaN-aware, per grid point)."""
    phasors = [ps.phasor_x for (tm, _pid), ps in period_signals.players.items() if tm == team]
    if not phasors:
        return np.full(period_signals.t.size, np.nan)
    stack = np.vstack(phasors)  # (P, N) complex, NaN where a player has no phasor
    valid = np.isfinite(stack)
    count = valid.sum(axis=0)
    summed = np.where(valid, stack, 0.0 + 0.0j).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        amp = np.where(count > 0, np.abs(summed / np.maximum(count, 1)), np.nan)
    return amp


def _median_freq_over_segments(values: np.ndarray, segments, fs: float, min_n: int) -> tuple[float, float]:
    """Duration-weighted median frequency (cpm) over a team signal's stationary segments (mirrors compute_spectral).

    A segment shorter than ``min_n`` samples is skipped -- the SAME ``min_spectral_samples`` floor the metric applies,
    so a tiny segment cannot inflate ``band_high_cpm`` with a coarse, unresolved median (review A-39)."""
    if segments is None or len(segments) == 0:
        return float("nan"), 0.0
    mfs, durs = [], []
    for lo, hi in segments:
        seg = values[lo:hi]
        seg = seg[np.isfinite(seg)]
        if seg.size < min_n:
            continue
        mfs.append(median_frequency_cpm(seg, fs))
        durs.append(seg.size / fs)
    if not mfs:
        return float("nan"), 0.0
    return pooled_median_frequency(np.array(mfs), np.array(durs)), float(sum(durs))


def _acf_zero_over_segments(values: np.ndarray, segments, fs: float) -> float:
    """Duration-weighted mean first-ACF-zero-crossing (s) over a signal's stationary segments.

    Computed PER segment -- never over the concatenation of non-adjacent runs -- so the decorrelation estimate reads
    the signal the way the coordination families do (within a segment), not spliced across a gap or stoppage (A-39)."""
    if segments is None or len(segments) == 0:
        return float("nan")
    crossings, durs = [], []
    for lo, hi in segments:
        seg = values[lo:hi]
        seg = seg[np.isfinite(seg)]
        if seg.size < 2:
            continue
        c = first_acf_zero_crossing_s(seg, fs)
        if np.isfinite(c):
            crossings.append(c)
            durs.append(seg.size / fs)
    if not crossings:
        return float("nan")
    return float(np.average(crossings, weights=durs))


def signals_match(loaded, cutoff_hz: float, gap_s: float) -> pd.DataFrame:
    """Per-signal noise (``vc_epsilon``), decorrelation (ACF zero crossing), rhythm (median freq) and, on event
    matches, the curve of ``gaps_decided_right`` -- everything the D1 reduce needs beyond the Pass-A cutoff (spec 8.2).

    Signals are prepared ONCE, at the provider's Pass-A cutoff and the gap (``n_surrogates=0``): the filtered and the
    raw-resampled build (``apply_filter=False``) are aligned element-wise, so ``vc_epsilon`` is the MAD of their
    first-difference gap. Median frequency uses the filtered team signal over its stationary segments.
    """
    frames, actions = loaded.frames, loaded.actions
    provider, match_id = loaded.provider, str(loaded.match_id)
    made_with = {"butterworth_cutoff_hz": float(cutoff_hz), "max_detection_gap_s": float(gap_s)}
    params = dataclasses.replace(_interim_params(), **made_with, n_surrogates=0)
    windows = build_windows(frames, actions, params)
    filt = build_coordination_signals(frames, windows=windows, params=params)
    raw = _build_coordination_signals(frames, windows=windows, params=params, apply_filter=False)
    fs = filt.fs
    rows: list[dict[str, object]] = []

    def emit(period, team, pid, quantity, signal, value, *, gap_s=None, duration_s=None):
        rows.append(
            {
                "provider": provider,
                "match_id": match_id,
                "period_id": period,
                "team_id": team,
                "player_id": pid,
                "quantity": quantity,
                "signal": signal,
                "value": float(value),
                "gap_s": gap_s,
                "duration_s": duration_s,
            }
        )

    # The metric's own spectral floor: a segment shorter than this cannot resolve the low band, so D1 skips it too
    # (review A-39). Derived from the INTERIM band (pass-B runs on default params, like every other pass-B estimate).
    min_n = min_spectral_samples(fs, params.band_low_cpm)
    for pf, pr in zip(filt.periods, raw.periods, strict=True):
        period = int(pf.period_id)
        for team in pf.team_ids:
            segs = pf.segments.get(team)  # the SAME stationary segments the families read -- never splice across them
            for sig in TEAM_SIGNALS:
                a = pf.team_signal.get((team, sig))
                b = pr.team_signal.get((team, sig))
                if a is None or b is None:
                    continue
                emit(period, team, None, "vc_epsilon", sig, vc_epsilon_for_signal(b, a))
                emit(period, team, None, "acf_zero_s", sig, _acf_zero_over_segments(a, segs, fs))
                mf, dur = _median_freq_over_segments(a, segs, fs, min_n)
                emit(period, team, None, "median_freq_cpm", sig, mf, duration_s=dur)
            amp = _cluster_amplitude(pf, team)
            emit(period, team, None, "acf_zero_s", "cluster_amplitude", _acf_zero_over_segments(amp, segs, fs))
        for (team, pid), ps in pf.players.items():
            emit(period, team, pid, "acf_zero_s", "player_x", _acf_zero_over_segments(ps.x, ps.runs, fs))
            emit(period, team, pid, "acf_zero_s", "player_y", _acf_zero_over_segments(ps.y, ps.runs, fs))
    if actions is not None and len(actions):
        step_s = 1.0 / filt.native_hz
        curve = gaps_decided_right(frames, actions, POSSESSION_GAP_GRID, params=params, step_s=step_s)
        for gap, right in curve.items():
            emit(None, None, None, "gap_right", None, right, gap_s=gap)
    return pd.DataFrame(rows, columns=_PASS_B_COLUMNS).assign(
        cutoff_hz=float(cutoff_hz), max_detection_gap_s=float(gap_s)
    )


# --------------------------------------------------------------------------- Occlusion leg (spec 8.2, D9)
def camera_match(loaded) -> pd.DataFrame:
    """The shares that a camera of each width shows in the possessions of a match in which each player is seen. No
    camera hides a row with no position, so such a row counts as seen at each width."""
    frames, windows = loaded.frames, _possessions(loaded)
    rows = [{"width_m": w, **_shares(frames, windows, fov_mask(frames, width_m=w))} for w in _WIDTH_GRID]
    return pd.DataFrame(rows).assign(provider=loaded.provider, match_id=str(loaded.match_id))


def gap_match(loaded, cutoffs: Mapping[str, float], widths: Mapping[str, Mapping[str, Any]]) -> pd.DataFrame | None:
    """The errors of a position inside a gap, for each camera that has a width: :func:`detection_gap_errors` on a match
    in which each player is seen, with the filter of the provider whose camera it is."""
    parts = []
    for camera, width in widths.items():
        if width["width_m"] is None:
            continue
        params = _interim_params()
        params = dataclasses.replace(params, butterworth_cutoff_hz=cutoffs.get(camera, params.butterworth_cutoff_hz))
        frames = loaded.frames.assign(seen=fov_mask(loaded.frames, width_m=width["width_m"]))
        errors = detection_gap_errors(frames, params=params, candidates_s=thr.DETECTION_GAP_CANDIDATES)
        parts.append(errors.assign(camera=camera))
    about = {"provider": loaded.provider, "match_id": str(loaded.match_id)}
    return pd.concat(parts, ignore_index=True).assign(**about) if parts else None


def occlusion_match(loaded, width_m: float, params: CoordinationParams) -> pd.DataFrame:
    """Each row of each family table with its ``value``, its value under a camera of ``width_m`` (``value_camera``) and
    the ``share`` that the camera saw (spec 8.2). The hidden match is scored detection-aware, as production scores
    SkillCorner (owner ruling 2026-10-04, A-08), and with no bar."""
    frames = loaded.frames
    params = without_bars(dataclasses.replace(params, n_surrogates=0))
    windows = build_windows(frames, loaded.actions, params)
    mask = fov_mask(frames, width_m=width_m)
    hidden = simulate_broadcast_occlusion(frames, width_m=width_m)
    full = score_coordination_signals(build_coordination_signals(frames, windows=windows, params=params))
    occ = score_coordination_signals(
        _build_coordination_signals(hidden, windows=windows, params=params, detected_override=mask)
    )
    parts: list[pd.DataFrame] = []
    for table, keys in _TABLE_KEYS.items():  # the five family tables (they span every governed family)
        seen, shown = getattr(full, table), getattr(occ, table)
        both = seen.merge(shown, on=list(keys), suffixes=("", "_camera"), validate="one_to_one")
        if not len(both) == len(seen) == len(shown):
            raise ValueError(f"{table}: the match and its hidden copy do not have the same rows")
        names = list(CONSTRUCT_KEY_COLS[table])
        for column in reliability_scored_columns(table):
            family = _column_family(column)
            if family is None or not len(both):
                continue
            share = pd.to_numeric(both["coord_detected_share_camera"], errors="coerce")
            rows = both[[*names, "window_kind"]].assign(share=share)
            for name, source in (("value", column), ("value_camera", f"{column}_camera")):
                rows[name] = pd.to_numeric(both[source], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
            for key, own in rows[rows["value"].notna()].groupby(names, sort=True, dropna=False, observed=True):
                name = _construct_str(column, names, key)
                about = {"family": family, "construct": name, "column": column, "kind": reliability_kind(column)}
                own = own[["window_kind", "share", "value", "value_camera"]]
                parts.append(own.assign(**about))
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return out.assign(provider=loaded.provider, match_id=str(loaded.match_id)).reindex(columns=_OCC_COLUMNS)


def _interim_params() -> CoordinationParams:
    """The params that each unit of the derivation computes with: the interim base. Tier B is what D1 derives, so D1
    cannot use it.

    Pinned to the R4 ``INTERIM_BASE``: ``CoordinationParams()`` holds Tier B once D1's output is adopted, so D1
    never computes from its own adopted output, and its contract does not move with an adoption."""
    return dataclasses.replace(CoordinationParams(), **INTERIM_BASE)


# --------------------------------------------------------------------------- reduce (per-provider + pooled, A3)
def _weighted_by_signal(
    df: pd.DataFrame, q: float, *, provider_neutral: bool, key: str, why: dict[str, str], fallback: bool = True
) -> dict[str, float]:
    """Per ``signal``, the weighted ``q`` quantile of ``value`` under :func:`unit_weights` (one weighting scheme).

    Every signal of the interim base gets a value: one without a finite unit falls back to its interim value with a
    reason under ``why`` (``key.signal``), never a silent NaN (review A-32). ``fallback=False`` (the thin-provider
    report's per-provider estimates) leaves NaN instead."""
    base = dict(getattr(_interim_params(), key))
    out: dict[str, float] = {}
    groups = {str(sig): g for sig, g in df.groupby("signal", sort=True, observed=True)} if len(df) else {}
    for sig in sorted(set(base) | set(groups)):
        g = groups.get(sig)
        vals = g["value"].to_numpy(dtype=np.float64) if g is not None else np.empty(0)
        m = np.isfinite(vals)
        if g is None or not m.any():
            if fallback and sig in base:
                out[sig] = float(base[sig])
                why[f"{key}.{sig}"] = "no finite unit for this signal: the interim value stands"
            else:
                out[sig] = float("nan")
            continue
        w = unit_weights(g["provider"].to_numpy()[m], g["match_id"].to_numpy()[m], provider_neutral=provider_neutral)
        out[sig] = weighted_quantile(vals[m], q, w)
    return out


def _reduce_band(
    med_df: pd.DataFrame, *, provider_neutral: bool, why: dict[str, str], fallback: bool = True
) -> tuple[float, float]:
    vals = med_df["value"].to_numpy(dtype=np.float64) if len(med_df) else np.empty(0)
    m = np.isfinite(vals)
    base = _interim_params()
    if not m.any():
        if not fallback:
            return float("nan"), float("nan")
        why["band_low_cpm"] = why["band_high_cpm"] = "no team-signal median frequency: the interim band stands"
        return base.band_low_cpm, base.band_high_cpm
    w = unit_weights(
        med_df["provider"].to_numpy()[m], med_df["match_id"].to_numpy()[m], provider_neutral=provider_neutral
    )
    band = band_from_median_frequencies(vals[m], w)
    if not (band[0] < band[1]):
        # A degenerate band (identical median frequencies -> zero width) is unusable for the Welch rule. On the real
        # corpus the team-signal median frequencies span a range, so this bites only a thin or uniform slice.
        if not fallback:
            return float("nan"), float("nan")
        why["band_low_cpm"] = why["band_high_cpm"] = "degenerate band (zero width): the interim band stands"
        return base.band_low_cpm, base.band_high_cpm
    return band


def _right_by_match(gap_df: pd.DataFrame) -> pd.DataFrame:
    """One row for each match and one column for each candidate: the share of its stretches that is decided right."""
    return gap_df.pivot_table(index=["provider", "match_id"], columns="gap_s", values="value", observed=True)


def gap_lead_se(gap_df: pd.DataFrame, gap: float) -> float | None:
    """By how many standard errors ``gap`` decides more stretches right than the end of the grid. The lead is the mean
    over the providers of the mean over their matches, as in the curve of the base. None where it has no error: one
    match alone, or ``gap`` at the end of the grid."""
    right = _right_by_match(gap_df)
    lead = (right[gap] - right[POSSESSION_GAP_GRID[-1]]).groupby(level="provider", observed=True).agg(["mean", "sem"])
    with np.errstate(divide="ignore", invalid="ignore"):
        out = lead["mean"].mean() / (np.sqrt((lead["sem"] ** 2).sum(skipna=False)) / len(lead))
    return None if np.isnan(out) else float(out)


def possession_gap_record(gap_df: pd.DataFrame, *, provider_neutral: bool) -> dict[str, Any]:
    """What the rule of ``possession_gap_s`` reads: the curve, in which each match has the same weight (and each
    provider, if ``provider_neutral``), the best candidate and its lead (:func:`gap_lead_se`)."""
    if not len(gap_df):
        return {"curve": {}, "best_s": None, "lead_se": None}
    right = _right_by_match(gap_df)
    means = right.groupby(level="provider", observed=True).mean().mean() if provider_neutral else right.mean()
    curve = {_as_float(gap): float(share) for gap, share in means.items()}
    best = possession_gap_argmax(curve)
    return {"curve": {str(g): v for g, v in curve.items()}, "best_s": best, "lead_se": gap_lead_se(gap_df, best)}


def _reduce_possession_gap(
    gap_df: pd.DataFrame, *, provider_neutral: bool, why: dict[str, str], fallback: bool = True
) -> float:
    found = possession_gap_record(gap_df, provider_neutral=provider_neutral)
    if (found["lead_se"] or 0.0) > POSSESSION_GAP_NOISE_SE:
        return found["best_s"]
    if not fallback:
        return float("nan")
    if found["best_s"] is None:
        why["possession_gap_s"] = "no match with events has a stretch with no carrier: the interim gap stands"
        return _interim_params().possession_gap_s
    why["possession_gap_s"] = f"no limit up to {POSSESSION_GAP_GRID[-1]} s: the value of the release before stays"
    return thr.POSSESSION_GAP_WITHOUT_LIMIT_S


def _family_bars(bars: Mapping[str, Mapping[str, Any]], why: dict[str, str]) -> dict[str, float]:
    """``min_observed_fraction``: the highest bar of each family's constructs, so no metric of it is let through that
    fails (owner ruling 2026-10-04). ``why`` names the construct that keeps a family at 1.0."""
    out: dict[str, float] = {}
    for family in COORD_METHOD_FAMILIES:
        own = {name: b for name, b in bars.items() if b["family"] == family}
        out[family] = max((float(b["bar"]) for b in own.values()), default=1.0)
        if out[family] == 1.0:
            shut = next((f"{name}: {b['cause']}" for name, b in own.items() if b["bar"] == 1.0), "no occlusion rows")
            why[f"min_observed_fraction.{family}"] = shut
    return out


def _construct_bars(bars: Mapping[str, Mapping[str, Any]]) -> dict[str, float]:
    """``min_observed_fraction_by_construct``: each bar below 1.0. The spectral gate reads the family bar alone."""
    return {name: float(b["bar"]) for name, b in bars.items() if b["family"] != "spectral" and b["bar"] < 1.0}


def provider_bars(
    bars: Mapping[str, Mapping[str, Mapping[str, Any]]], why: dict[str, dict[str, str]] | None = None
) -> dict[str, dict[str, dict[str, float]]]:
    """The two fields of the bars for each provider with a camera test, and for ``"base"``, a call with no provider: it
    takes the higher bar of the providers, and a construct that one of them does not open is no entry of it. ``why``
    gets the cause of each family bar at 1.0, by the same names."""
    why = {} if why is None else why
    out = {
        provider: {
            "min_observed_fraction": _family_bars(own, why.setdefault(provider, {})),
            "min_observed_fraction_by_construct": _construct_bars(own),
        }
        for provider, own in bars.items()
    }
    entries = [own["min_observed_fraction_by_construct"] for own in out.values()]
    both = set.intersection(*(set(e) for e in entries)) if entries else set()
    families = {
        f: max((o["min_observed_fraction"][f] for o in out.values()), default=1.0) for f in COORD_METHOD_FAMILIES
    }
    base = {name: max(e[name] for e in entries) for name in sorted(both)}
    shut = [f"min_observed_fraction.{f}" for f, bar in families.items() if bar == 1.0]
    causes = {key: [f"{p}: {why[p][key]}" for p in out if key in why[p]] for key in shut}
    why["base"] = {key: "; ".join(own) or "no occlusion units" for key, own in causes.items()}
    return {"base": {"min_observed_fraction": families, "min_observed_fraction_by_construct": base}, **out}


def _of(df: pd.DataFrame, provider: str | None) -> pd.DataFrame:
    return df[df["provider"] == provider] if provider is not None and len(df) else df


def _reduce_params(
    a_df,
    b_df,
    *,
    provider_neutral: bool,
    restrict: str | None,
    why: dict[str, str] | None = None,
    welch_shortfall: dict[str, bool] | None = None,
    fallback: bool = True,
) -> dict[str, object]:
    """One Tier-B params block under one weighting scheme: each INTERIM_BASE key but the gap and the bars.

    ``why`` collects one reason per value that FELL BACK (``key`` or ``key.signal`` / ``key.family``), so
    ``derivation.json`` never carries a silent default (review A-32); ``welch_shortfall`` receives the spec-8.2
    shortfall flag of the Welch rule (resolution kept, fewer than 8 segments). ``fallback=False`` returns NaN where a
    value cannot be derived -- the thin-provider report's honest per-provider estimates."""
    why = why if why is not None else {}
    a_df, b_df = _of(a_df, restrict), _of(b_df, restrict)
    if len(a_df):
        cutoff = provider_cutoff(
            a_df["cutoff_hz"].to_numpy(dtype=np.float64),
            unit_weights(a_df["provider"].to_numpy(), a_df["match_id"].to_numpy(), provider_neutral=provider_neutral),
        )
    elif fallback:
        cutoff = _interim_params().butterworth_cutoff_hz
        why["butterworth_cutoff_hz"] = "no pass-a run: the interim cutoff stands"
    else:
        cutoff = float("nan")

    def quantity(name: str) -> pd.DataFrame:
        return b_df[b_df["quantity"] == name] if len(b_df) else b_df

    band = _reduce_band(quantity("median_freq_cpm"), provider_neutral=provider_neutral, why=why, fallback=fallback)
    welch, shortfall = welch_segment_rule(band[0], band[1]) if np.isfinite(band).all() else (float("nan"), False)
    if welch_shortfall is not None:
        welch_shortfall["shortfall"] = bool(shortfall)
    return {
        "butterworth_cutoff_hz": cutoff,
        "vc_epsilon": _weighted_by_signal(
            quantity("vc_epsilon"), 0.5, provider_neutral=provider_neutral, key="vc_epsilon", why=why, fallback=fallback
        ),
        "min_shift_s": _weighted_by_signal(
            quantity("acf_zero_s"),
            0.95,
            provider_neutral=provider_neutral,
            key="min_shift_s",
            why=why,
            fallback=fallback,
        ),
        "band_low_cpm": band[0],
        "band_high_cpm": band[1],
        "welch_segment_s": welch,
        "possession_gap_s": _reduce_possession_gap(
            quantity("gap_right"), provider_neutral=provider_neutral, why=why, fallback=fallback
        ),
    }


def _provider_weights(frames: Mapping[str, pd.DataFrame], providers) -> dict[str, dict[str, dict[str, float]]]:
    """Per provider and pass, its total weight in the provider-neutral pooled base (each provider with units carries
    an equal share, TF58-PLAN-02) and its match count -- plan Task 20's diagnostic beside ``pooled``."""
    counts = {
        name: {p: (int(_of(df, p)["match_id"].nunique()) if len(df) else 0) for p in providers}
        for name, df in frames.items()
    }
    return {
        p: {
            "weight": {name: (1.0 / sum(1 for q in providers if c[q]) if c[p] else 0.0) for name, c in counts.items()},
            "n_matches": {name: c[p] for name, c in counts.items()},
        }
        for p in providers
    }


def _summary(values: np.ndarray, provider: np.ndarray, match: np.ndarray) -> dict[str, object]:
    finite = np.isfinite(values)
    v = values[finite]
    if not v.size:
        return {"n_units": 0, "n_matches": 0}
    q = np.quantile(v, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {
        "n_units": int(v.size),
        "n_matches": len({(str(a), str(b)) for a, b in zip(provider[finite], match[finite], strict=True)}),
        "mean": float(v.mean()),
        **{name: float(x) for name, x in zip(("p05", "p25", "p50", "p75", "p95"), q, strict=True)},
    }


def _summ(df: pd.DataFrame, col: str = "value") -> dict[str, object]:
    if not len(df):
        return {"n_units": 0, "n_matches": 0}
    return _summary(df[col].to_numpy(dtype=np.float64), df["provider"].to_numpy(), df["match_id"].to_numpy())


#: The quantities of the signal rows, each with the key of its reducer.
_SIGNAL_QUANTITIES = (
    ("median_freq_cpm", "signal"),
    ("vc_epsilon", "signal"),
    ("acf_zero_s", "signal"),
    ("gap_right", "gap_s"),
)


def _distribution_summaries(df: pd.DataFrame) -> dict[str, object]:
    """Every intermediate distribution the reducers consume (plan Task 20): per quantity its unweighted descriptive
    summary, broken down by the reducer's own key (signal, gap)."""
    out: dict[str, object] = {}
    for quantity, key in _SIGNAL_QUANTITIES:
        sub = df[df["quantity"] == quantity] if len(df) else df
        by = {str(k): _summ(g) for k, g in sub.groupby(key, sort=True, observed=True)} if len(sub) else {}
        out[quantity] = {**_summ(sub), f"by_{key}": by}
    return out


def _match_weighted_quantile(q: float) -> Callable[[pd.DataFrame], float]:
    """A reducer over a single provider's units: the ``q`` quantile of ``value`` match-weighted within it."""

    def reducer(u: pd.DataFrame) -> float:
        vals = u["value"].to_numpy(dtype=np.float64)
        finite = np.isfinite(vals)
        if not finite.any():
            return float("nan")
        w = unit_weights(u["provider"].to_numpy()[finite], u["match_id"].to_numpy()[finite], provider_neutral=False)
        return weighted_quantile(vals[finite], q, w)

    return reducer


def _units_of(df: pd.DataFrame, keep: Callable[[pd.DataFrame], pd.Series] | None = None) -> Callable:
    """The rows of one provider that ``keep`` selects, with the match as the unit of the resampling."""

    def of(provider: str) -> pd.DataFrame:
        d = _of(df, provider)
        if keep is not None and len(d):
            d = d[keep(d)]
        return d.assign(match=d["match_id"]) if len(d) else d

    return of


def _thin(estimates: Mapping[str, Mapping], units_of: Callable, reducer, quantity: str, *key: str, n_boot: int) -> dict:
    """One Tier-B quantity, or one ``key`` of a map (TF58-PLAN-03): each provider's estimate, its match-level bootstrap
    SE (``provider_bootstrap_se``, matches resampled with replacement) and the resulting flag. REPORT ONLY: nothing here
    re-weights or drops a provider. ``not_assessable`` when fewer than two providers carry the quantity."""
    values = {
        p: (estimates[p][quantity].get(key[0], float("nan")) if key else estimates[p][quantity]) for p in estimates
    }
    present = {p: v for p, v in values.items() if isinstance(v, (int, float)) and np.isfinite(v)}
    se = {}
    for p in present:
        u = units_of(p)
        se[p] = (
            provider_bootstrap_se(u, reducer, seed_key=(quantity, *key, p), n_boot=n_boot) if len(u) else float("nan")
        )
    return {"values": present, "se": se, "flags": thin_provider_flags(present, se)}


def _keys_of(estimates: Mapping[str, Mapping], quantity: str) -> list[str]:
    return sorted({k for e in estimates.values() for k in e[quantity]})


def _thin_parameters(a_df: pd.DataFrame, b_df: pd.DataFrame, estimates: Mapping[str, Mapping], *, n_boot: int) -> dict:
    """:func:`_thin` for every scalar and every map entry of :func:`_reduce_params`."""

    def rows(quantity: str, signal: str | None = None) -> Callable:
        def keep(d: pd.DataFrame) -> pd.Series:
            of_quantity = d["quantity"] == quantity
            return of_quantity if signal is None else of_quantity & (d["signal"] == signal)

        return _units_of(b_df, keep)

    def band(idx: int) -> Callable[[pd.DataFrame], float]:
        return lambda u: _reduce_band(u, provider_neutral=False, why={}, fallback=False)[idx]

    def welch(u: pd.DataFrame) -> float:
        lo, hi = _reduce_band(u, provider_neutral=False, why={}, fallback=False)
        return welch_segment_rule(lo, hi)[0] if np.isfinite([lo, hi]).all() and lo < hi else float("nan")

    def gap(u: pd.DataFrame) -> float:
        return _reduce_possession_gap(u, provider_neutral=False, why={}, fallback=False)

    runs = a_df.assign(value=a_df["cutoff_hz"]) if "cutoff_hz" in a_df.columns else a_df
    rhythm = rows("median_freq_cpm")
    out: dict[str, object] = {
        quantity: _thin(estimates, units, reducer, quantity, n_boot=n_boot)
        for quantity, units, reducer in (
            ("butterworth_cutoff_hz", _units_of(runs), _match_weighted_quantile(0.5)),
            ("possession_gap_s", rows("gap_right"), gap),
            ("band_low_cpm", rhythm, band(0)),
            ("band_high_cpm", rhythm, band(1)),
            ("welch_segment_s", rhythm, welch),
        )
    }
    for quantity, source, q in (("vc_epsilon", "vc_epsilon", 0.5), ("min_shift_s", "acf_zero_s", 0.95)):
        out[quantity] = {
            s: _thin(estimates, rows(source, s), _match_weighted_quantile(q), quantity, s, n_boot=n_boot)
            for s in _keys_of(estimates, quantity)
        }
    return out


def parameters_record(
    cutoff_rows: pd.DataFrame, signal_rows: pd.DataFrame, gap: Mapping[str, Any], *, n_boot: int = THIN_PROVIDER_N_BOOT
) -> dict:
    """The values that come from the cutoffs and the signals: per provider (match-weighted) and the pooled
    provider-neutral base (A3, TF58-PLAN-02), with the thin-provider precision block. ``gap`` is the output of
    :func:`detection_gap_rule`, one value for all. :func:`derivation_record` adds the values of the camera test."""
    cutoff_rows = cutoff_rows[cutoff_rows["cutoff_hz"].notna()]  # the other row of a match holds its shares
    frames = {"a": cutoff_rows, "b": signal_rows}
    providers = sorted({str(p) for df in frames.values() if len(df) for p in df["provider"].unique()})
    pooled_why: dict[str, str] = {}
    pooled_welch: dict[str, bool] = {}
    pooled = _reduce_params(
        cutoff_rows, signal_rows, provider_neutral=True, restrict=None, why=pooled_why, welch_shortfall=pooled_welch
    )
    per_provider: dict[str, dict[str, object]] = {}
    estimates: dict[str, dict[str, object]] = {}  # honest per-provider estimates (NaN where underivable)
    provider_why: dict[str, dict[str, str]] = {p: {} for p in providers}
    provider_welch: dict[str, dict[str, bool]] = {p: {} for p in providers}
    for p in providers:
        per_provider[p] = _reduce_params(
            cutoff_rows,
            signal_rows,
            provider_neutral=False,
            restrict=p,
            why=provider_why[p],
            welch_shortfall=provider_welch[p],
        )
        estimates[p] = _reduce_params(cutoff_rows, signal_rows, provider_neutral=False, restrict=p, fallback=False)
        mine = per_provider[p]["butterworth_cutoff_hz"], gap["max_detection_gap_s"]
        for name, value in zip(("cutoff_hz", "max_detection_gap_s"), mine, strict=True):
            if len(signal_rows) and set(_of(signal_rows, p)[name]) - {value}:
                raise ValueError(f"the signals of {p} were made with another {name} than the one of this record")
    representative = _reduce_params(cutoff_rows, signal_rows, provider_neutral=False, restrict=None)
    gap_rows = signal_rows[signal_rows["quantity"] == "gap_right"]
    for block in (pooled, representative, *per_provider.values()):
        block["max_detection_gap_s"] = gap["max_detection_gap_s"]
    return {
        "pooled": pooled,
        "providers": per_provider,
        # plan Task 20: each provider's weight and match count beside `pooled`, the corpus-representative (match-
        # weighted) value of every quantity, every intermediate distribution summary -- and (review A-32) the reason
        # for every value that fell back, plus the Welch rule's spec-8.2 shortfall flag
        "provider_weights": _provider_weights(frames, providers),
        "representative": representative,
        "detection_gap": dict(gap),
        "possession_gap": {
            "pooled": possession_gap_record(gap_rows, provider_neutral=True),
            "providers": {p: possession_gap_record(_of(gap_rows, p), provider_neutral=False) for p in providers},
            # how often the rule finds a limit in 100 cases with none (made numbers; 7, 30 and 300 matches)
            "false_limits_per_100": [1, 4],
        },
        "summaries": {
            "cutoff_hz": _summ(cutoff_rows, "cutoff_hz"),
            **_distribution_summaries(signal_rows),
        },
        "fallbacks": {"pooled": pooled_why, "providers": provider_why},
        "welch_shortfall": {
            "pooled": pooled_welch.get("shortfall", False),
            "providers": {p: w.get("shortfall", False) for p, w in provider_welch.items()},
        },
        "thin_providers": _thin_parameters(cutoff_rows, signal_rows, estimates, n_boot=n_boot) if estimates else {},
    }


def derivation_record(
    parameters: Mapping[str, Any],
    occlusion_rows: pd.DataFrame,
    *,
    cameras: Mapping[str, Mapping[str, Any]],
) -> dict:
    """The record of all values: :func:`parameters_record` with the values of the camera test. ``cameras`` is the output
    of :func:`reduce_camera`: the width of each camera, or the cause why it has none. The report adds the provenance."""
    occ_df = occlusion_rows.reindex(columns=_OCC_COLUMNS)
    for camera, token in occ_df[["camera", "params_token"]].drop_duplicates().itertuples(index=False):
        if token != params_token((camera,), lambda p: params_from_derivation(p, parameters)):
            raise ValueError(f"the camera test of {camera} ran with other parameters than those of this record")
    out = copy.deepcopy(dict(parameters))
    providers = sorted(out["providers"])
    bars = {c: derive_bars(occ_df[occ_df["camera"] == c]) for c in cameras}
    causes: dict[str, dict[str, str]] = {}
    fields = provider_bars(bars, causes)
    out["fallbacks"]["pooled"].update(causes["base"])
    # a provider with no camera of its own has the values of the base (review A-05)
    base = {"min_observed_fraction": fields["base"]["min_observed_fraction"]}
    for p in providers:
        out["providers"][p].update(copy.deepcopy(fields.get(p, base)))
        out["fallbacks"]["providers"][p].update(causes.get(p, {}))
    for block in (out["pooled"], out["representative"]):
        block.update(copy.deepcopy(fields["base"]))
    for p, record in _provider_weights({"occlusion": occ_df}, providers).items():
        for name, value in record.items():
            out["provider_weights"][p][name].update(value)
    out["cameras"] = {}  # the page of the measured error reads it: each camera, its parameters and its bars
    for c, width in cameras.items():
        params = params_from_derivation(c, parameters)
        about = {n: getattr(params, n) for n in ("analysis_hz", "max_detection_gap_s")}
        seen = {"bars": bars[c], "measured": measured_error(occ_df[occ_df["camera"] == c], bars[c])}
        out["cameras"][c] = {"width": dict(width), "cutoff_hz": params.butterworth_cutoff_hz, **about, **seen}
    return out
