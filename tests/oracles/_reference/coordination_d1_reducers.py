# Group E D1 oracle reference (projection spec section 6): 12 functions of scripts/derive_coordination_params.py at 6eee84ce, copied whole (501 lines); body sha256=731374c603bab81f15ef748ad5a23eed7b16e1f00e42011a2323264721e0e6a2
# ruff: noqa
# fmt: off
"""Oracle reference (Group E projection spec, section 6): the nine D1 occlusion reducers the projection restructures
or re-routes, ``weighted_quantile``, ``provider_bootstrap_se`` (this build rewrote its draws) and ``_summary``
(this build reads codes and masks), as they stand at 6eee84ce (scripts/derive_coordination_params.py), copied
whole with their names: they call one another here,
so the old side reads main's arithmetic, and ``weighted_quantile`` is main's numpy call (np.quantile weights=,
numpy >= 2). Every other name they read is imported from the live module, equal to 6eee84ce (compared by AST
when this copy was written, with every scripts/ name those read in turn); the D1 oracle patches the live
module's ``weighted_quantile`` to this copy's for its old side. Test-only.
"""

from __future__ import annotations

import copy
from collections.abc import Callable

import numpy as np
import pandas as pd

from scripts import _coordination_thresholds as thr
from scripts.derive_coordination_params import (  # the helpers the projection does not change
    COORD_METHOD_FAMILIES,
    CoordinationParams,
    OCCLUSION_KEYS,
    _SKILLCORNER_GK_RATE,
    _as_float,
    _between_sd,
    _bootstrap_weighted_median_ci,
    _match_weighted_quantile,
    _reduce_band,
    _reduce_possession_gap,
    _weighted_by_signal,
    construct_qualifying_share,
    family_max_observed_fraction,
    input_contract,
    key_words,
    max_detection_gap_rule,
    provider_cutoff,
    thin_provider_flags,
    unit_weights,
    welch_segment_rule,
)


def weighted_quantile(values: np.ndarray, q: float, weights: np.ndarray) -> float:
    """The ONE quantile definition every reducer uses: ``np.quantile(..., method="inverted_cdf")`` (numpy>=2).

    Examples
    --------
    >>> import numpy as np
    >>> v = np.array([1.0, 2.0, 3.0, 4.0])
    >>> weighted_quantile(v, 0.5, np.ones(4))
    2.0
    """
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    return float(np.quantile(values, q, weights=weights, method="inverted_cdf"))


def provider_bootstrap_se(
    units: pd.DataFrame,
    reducer: Callable[[pd.DataFrame], float],
    *,
    seed_key: tuple,
    n_boot: int = 1000,
) -> float:
    """The match-level standard error of a provider's Tier-B estimate (TF58-PLAN-03).

    Resamples the provider's MATCHES with replacement (seeded via ``SeedSequence(entropy=<input_contract digest>,
    spawn_key=key_words(seed_key))`` so a given ``seed_key`` is reproducible), re-applies ``reducer`` to each
    resample, and returns the std (``ddof=1``) of the ``n_boot`` values. ``units`` must carry a ``match`` column;
    ``reducer`` re-derives its own per-provider ``unit_weights`` from the resampled units.

    A provider whose runs vary only WITHIN matches (identical per-match reducer values) has SE 0 -- match resampling
    cannot move a match-weighted statistic when every match agrees.
    """
    units = units.reset_index(drop=True)
    matches = np.asarray(pd.unique(units["match"]))
    entropy = int(input_contract()["digest"], 16)
    rng = np.random.default_rng(np.random.SeedSequence(entropy=entropy, spawn_key=key_words(seed_key)))
    # F2 (speed): resample per-match ROW-INDEX arrays and take ONE .iloc per draw, rather than
    # pd.concat-ing per-match frames 1000x. Row order within a draw is identical to the concat
    # (drawn-match order, each match's rows in situ) -> byte-identical reducer input (ADR-105).
    pos = {m: np.flatnonzero((units["match"] == m).to_numpy()) for m in matches}
    vals = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        drawn = rng.choice(matches, size=matches.shape[0], replace=True)
        rows = np.concatenate([pos[m] for m in drawn])
        vals[i] = reducer(units.iloc[rows].reset_index(drop=True))
    return float(np.std(vals, ddof=1))


def _per_construct_shares(
    occ_df: pd.DataFrame, *, provider_neutral: bool, min_matches: int
) -> dict[str, dict[str, dict]]:
    """Per family, per construct: the occlusion-error curve (weighted median per bin), the match count per bin, the
    between-match SD and the qualifying share + estimable verdict (A-09 / C.8.6). ``{family: {construct: record}}``."""
    if not len(occ_df) or "construct" not in occ_df.columns:
        return {}
    err = occ_df[occ_df["quantity"] == "occ_err"]
    full = occ_df[occ_df["quantity"] == "occ_full"]
    if not len(err):
        return {}
    out: dict[str, dict[str, dict]] = {}
    for (family, construct), ge in err.groupby(["family", "construct"], observed=True):
        kind = str(ge["kind"].iloc[0])
        gf = full[(full["family"] == family) & (full["construct"] == construct)] if len(full) else full
        full_vals = gf["value"].to_numpy(dtype=np.float64) if len(gf) else np.empty(0)
        if full_vals[np.isfinite(full_vals)].size < 2:
            rec = {
                "share": 1.0,
                "estimable": False,
                "reason": "insufficient_full_obs",
                "threshold": None,
                "crossing_bin": None,
                "curve": {},
                "n_by_bin": {},
                "ci_by_bin": {},
                "kind": kind,
                "between_sd": float("nan"),
            }
        else:
            sd = _between_sd(full_vals, kind)
            err_by_bin: dict[float, float] = {}
            n_by_bin: dict[float, int] = {}
            ci_by_bin: dict[float, list[float]] = {}  # B-R3-02: per-bin CI (spec/C.5 "curve + n/CI per bin")
            for ob, g in ge.groupby("obs_bin", observed=True):
                w = unit_weights(g["provider"].to_numpy(), g["match_id"].to_numpy(), provider_neutral=provider_neutral)
                vals = g["value"].to_numpy(dtype=np.float64)
                err_by_bin[_as_float(ob)] = weighted_quantile(vals, 0.5, w)
                n_by_bin[_as_float(ob)] = len(pd.unique(g["match_id"]))
                ci_by_bin[_as_float(ob)] = _bootstrap_weighted_median_ci(vals, w, g["match_id"].to_numpy())
            share = construct_qualifying_share(err_by_bin, n_by_bin, sd, min_matches=min_matches)
            rec = {
                **share,
                "curve": err_by_bin,
                "n_by_bin": n_by_bin,
                "ci_by_bin": ci_by_bin,
                "kind": kind,
                "between_sd": float(sd),
            }
        out.setdefault(str(family), {})[str(construct)] = rec
    return out


def _reduce_min_observed(
    occ_df: pd.DataFrame, *, provider_neutral: bool, why: dict[str, str], fallback: bool = True
) -> dict[str, float]:
    """Per family, the **consumed** ``min_observed_fraction`` = the fail-closed MAX over the family's constructs'
    qualifying shares (A-09 / C.8.6, owner ruling 2026-10-04). A family with no estimable construct falls back to 1.0
    (require full observation) WITH its reason; ``fallback=False`` leaves NaN (the honest per-provider estimate)."""
    shares = _per_construct_shares(
        occ_df, provider_neutral=provider_neutral, min_matches=thr.OCCLUSION_MIN_MATCHES_PER_BIN
    )
    out: dict[str, float] = {}
    for family in COORD_METHOD_FAMILIES:
        fam_constructs = shares.get(family, {})
        if not fam_constructs:
            out[family] = 1.0 if fallback else float("nan")
            if fallback:
                why[f"min_observed_fraction.{family}"] = "no occlusion constructs: 1.0 (require full observation)"
            continue
        fam = family_max_observed_fraction(fam_constructs)
        if fam["finding"] and not fallback:
            out[family] = float("nan")
        else:
            out[family] = float(fam["threshold"])
        if fallback and fam["finding"]:
            why[f"min_observed_fraction.{family}"] = (
                f"binding construct {fam['binding_construct']} non-estimable or no sub-1.0 crossing: "
                f"{fam['threshold']:.1f} (fail-closed family MAX)"
            )
    return out


def occlusion_per_construct_detail(occ_df: pd.DataFrame, *, provider_neutral: bool) -> dict[str, dict]:
    """The per-construct occlusion analysis recorded in ``derivation.json`` (A-09 / C.8.6): per family, the consumed
    family-MAX threshold, its binding construct, the over-restriction diagnostic (how much more strictly the MAX gates
    than each non-binding construct's own share -- the owner's decision input for the per-construct-consumption
    follow-up), a FINDING flag, and every construct's curve + per-bin match count + per-bin CI + estimable verdict."""
    shares = _per_construct_shares(
        occ_df, provider_neutral=provider_neutral, min_matches=thr.OCCLUSION_MIN_MATCHES_PER_BIN
    )
    detail: dict[str, dict] = {}
    for family in COORD_METHOD_FAMILIES:
        fam_constructs = shares.get(family, {})
        if not fam_constructs:
            detail[family] = {
                "threshold": 1.0,
                "binding_construct": None,
                "over_restriction": {},
                "finding": True,
                "constructs": {},
            }
            continue
        fam = family_max_observed_fraction(fam_constructs)
        detail[family] = {
            "threshold": fam["threshold"],
            "binding_construct": fam["binding_construct"],
            "over_restriction": fam["over_restriction"],
            "finding": fam["finding"],
            "constructs": {
                c: {
                    k: rec[k]
                    for k in (
                        "share",
                        "estimable",
                        "reason",
                        "crossing_bin",
                        "curve",
                        "n_by_bin",
                        "ci_by_bin",
                        "kind",
                        "between_sd",
                    )
                }
                for c, rec in fam_constructs.items()
            },
        }
    return detail


def _reduce_max_gap(
    occ_df: pd.DataFrame, *, provider_neutral: bool, why: dict[str, str], fallback: bool = True
) -> float:
    interim = CoordinationParams().max_detection_gap_s
    rmse = occ_df[occ_df["quantity"] == "bridge_rmse"] if len(occ_df) else occ_df
    noise = occ_df[occ_df["quantity"] == "noise_rms"] if len(occ_df) else occ_df
    reason = None
    if not len(occ_df):
        reason = "no occlusion units"
    elif not len(rmse) or not len(noise):
        reason = "no bridged-RMSE or noise unit"
    if reason is None:
        nv = noise["value"].to_numpy(dtype=np.float64)
        nm = np.isfinite(nv)
        if not nm.any():
            reason = "no finite noise RMS"
    if reason is None:
        nw = unit_weights(
            noise["provider"].to_numpy()[nm], noise["match_id"].to_numpy()[nm], provider_neutral=provider_neutral
        )
        noise_rms = weighted_quantile(nv[nm], 0.5, nw)
        rmse_by_gap: dict[float, float] = {}
        for gap, grp in rmse.groupby("gap_s", observed=True):
            vals = grp["value"].to_numpy(dtype=np.float64)
            m = np.isfinite(vals)
            if not m.any():
                continue
            w = unit_weights(
                grp["provider"].to_numpy()[m], grp["match_id"].to_numpy()[m], provider_neutral=provider_neutral
            )
            rmse_by_gap[_as_float(gap)] = weighted_quantile(vals[m], 0.5, w)
        if not rmse_by_gap:
            reason = "no finite bridged RMSE"
        else:
            try:
                return max_detection_gap_rule(rmse_by_gap, noise_rms)
            except ValueError:
                if fallback:
                    why["max_detection_gap_s"] = "every gap's bridged RMSE exceeds 2 x the noise: the shortest gap"
                return float(min(rmse_by_gap)) if fallback else float("nan")
    if fallback:
        why["max_detection_gap_s"] = f"{reason}: the interim gap stands"
        return interim
    return float("nan")


def _reduce_params(
    a_df,
    b_df,
    occ_df,
    *,
    provider_neutral: bool,
    restrict: str | None,
    why: dict[str, str] | None = None,
    welch_shortfall: dict[str, bool] | None = None,
    fallback: bool = True,
) -> dict[str, object]:
    """One full Tier-B params block (all INTERIM_BASE keys) under one weighting scheme.

    ``why`` collects one reason per value that FELL BACK (``key`` or ``key.signal`` / ``key.family``), so
    ``derivation.json`` never carries a silent default (review A-32); ``welch_shortfall`` receives the spec-8.2
    shortfall flag of the Welch rule (resolution kept, fewer than 8 segments). ``fallback=False`` returns NaN where a
    value cannot be derived -- the thin-provider report's honest per-provider estimates."""
    why = why if why is not None else {}
    if restrict is not None:
        a_df = a_df[a_df["provider"] == restrict] if len(a_df) else a_df
        b_df = b_df[b_df["provider"] == restrict] if len(b_df) else b_df
        occ_df = occ_df[occ_df["provider"] == restrict] if len(occ_df) else occ_df
    if len(a_df):
        cutoff = provider_cutoff(
            a_df["cutoff_hz"].to_numpy(dtype=np.float64),
            unit_weights(a_df["provider"].to_numpy(), a_df["match_id"].to_numpy(), provider_neutral=provider_neutral),
        )
    elif fallback:
        cutoff = CoordinationParams().butterworth_cutoff_hz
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
        "max_detection_gap_s": _reduce_max_gap(occ_df, provider_neutral=provider_neutral, why=why, fallback=fallback),
        "min_observed_fraction": _reduce_min_observed(
            occ_df, provider_neutral=provider_neutral, why=why, fallback=fallback
        ),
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
            quantity("boundary_f1"), provider_neutral=provider_neutral, why=why, fallback=fallback
        ),
    }


def _provider_weights(a_df, b_df, occ_df, providers) -> dict[str, dict[str, dict[str, float]]]:
    """Per provider and pass, its total weight in the provider-neutral pooled base (each provider with units carries
    an equal share, TF58-PLAN-02) and its match count -- plan Task 20's diagnostic beside ``pooled``."""
    frames = {"a": a_df, "b": b_df, "occlusion": occ_df}
    counts = {
        name: {p: (int(df.loc[df["provider"] == p, "match_id"].nunique()) if len(df) else 0) for p in providers}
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


def _distribution_summaries(a_df, b_df, occ_df) -> dict[str, object]:
    """Every intermediate distribution the reducers consume (plan Task 20): per quantity its unweighted descriptive
    summary, broken down by the reducer's own key (signal, family, gap) where it has one."""

    def summ(df: pd.DataFrame, col: str = "value") -> dict[str, object]:
        if not len(df):
            return {"n_units": 0, "n_matches": 0}
        return _summary(df[col].to_numpy(dtype=np.float64), df["provider"].to_numpy(), df["match_id"].to_numpy())

    def by(df: pd.DataFrame, key: str) -> dict[str, object]:
        return {str(k): summ(g) for k, g in df.groupby(key, sort=True, observed=True)} if len(df) else {}

    out: dict[str, object] = {
        "cutoff_hz": summ(a_df, "cutoff_hz") if "cutoff_hz" in a_df.columns else summ(a_df.iloc[0:0])
    }
    for quantity, key in (
        ("median_freq_cpm", "signal"),
        ("vc_epsilon", "signal"),
        ("acf_zero_s", "signal"),
        ("boundary_f1", "gap_s"),
    ):
        sub = b_df[b_df["quantity"] == quantity] if len(b_df) else b_df
        out[quantity] = {**summ(sub), f"by_{key}": by(sub, key)}
    for quantity, key in (
        ("bridge_rmse", "gap_s"),
        ("occ_err", "family"),
        ("occ_full", "family"),
        ("noise_rms", None),
        ("gk_rate", None),
    ):
        sub = occ_df[occ_df["quantity"] == quantity] if len(occ_df) else occ_df
        out[quantity] = {**summ(sub), **({f"by_{key}": by(sub, key)} if key else {})}
    return out


def _thin_providers(a_df, b_df, occ_df, per_provider, *, n_boot: int) -> dict[str, object]:
    """Per Tier-B quantity -- EVERY scalar AND every per-signal/per-family map entry (TF58-PLAN-03) -- each
    provider's estimate, its match-level bootstrap SE (``provider_bootstrap_se``, matches resampled with
    replacement) and the resulting flag. REPORT ONLY: nothing here re-weights or drops a provider; a flag is
    surfaced for the owner (Task 28 Step 1 stops on any). ``not_assessable`` when fewer than two providers carry
    the quantity."""
    providers = sorted(per_provider)

    def _units(df: pd.DataFrame, provider: str, mask=None) -> pd.DataFrame:
        d = df[df["provider"] == provider] if len(df) else df
        if mask is not None and len(d):
            d = d[mask(d)]
        return d.assign(match=d["match_id"]) if len(d) else d

    def _block(values: dict, units_of, reducer, tag: tuple) -> dict[str, object]:
        present = {p: v for p, v in values.items() if isinstance(v, (int, float)) and np.isfinite(v)}
        se = {}
        for p in present:
            u = units_of(p)
            se[p] = provider_bootstrap_se(u, reducer, seed_key=(*tag, p), n_boot=n_boot) if len(u) else float("nan")
        return {"values": present, "se": se, "flags": thin_provider_flags(present, se)}

    def _scalar(quantity: str, units_of, reducer) -> dict[str, object]:
        return _block({p: per_provider[p][quantity] for p in providers}, units_of, reducer, (quantity,))

    a_val = a_df.assign(value=a_df["cutoff_hz"]) if "cutoff_hz" in a_df.columns else a_df

    def _band_reducer(idx: int):
        return lambda u: _reduce_band(u, provider_neutral=False, why={}, fallback=False)[idx]

    def _welch_reducer(u: pd.DataFrame) -> float:
        lo, hi = _reduce_band(u, provider_neutral=False, why={}, fallback=False)
        return welch_segment_rule(lo, hi)[0] if np.isfinite([lo, hi]).all() and lo < hi else float("nan")

    def med(p):
        return _units(b_df, p, lambda d: d["quantity"] == "median_freq_cpm")

    out: dict[str, object] = {
        "butterworth_cutoff_hz": _scalar(
            "butterworth_cutoff_hz", lambda p: _units(a_val, p), _match_weighted_quantile(0.5)
        ),
        "possession_gap_s": _scalar(
            "possession_gap_s",
            lambda p: _units(b_df, p, lambda d: d["quantity"] == "boundary_f1"),
            lambda u: _reduce_possession_gap(u, provider_neutral=False, why={}, fallback=False),
        ),
        "max_detection_gap_s": _scalar(
            "max_detection_gap_s",
            lambda p: _units(occ_df, p, lambda d: d["quantity"].isin(["bridge_rmse", "noise_rms"])),
            lambda u: _reduce_max_gap(u, provider_neutral=False, why={}, fallback=False),
        ),
        "band_low_cpm": _scalar("band_low_cpm", med, _band_reducer(0)),
        "band_high_cpm": _scalar("band_high_cpm", med, _band_reducer(1)),
        "welch_segment_s": _scalar("welch_segment_s", med, _welch_reducer),
    }

    def _signal_map(quantity: str, source_quantity: str, reducer) -> dict[str, object]:
        keys = sorted({k for p in providers for k in per_provider[p].get(quantity, {})})
        result = {}
        for key in keys:
            values = {p: per_provider[p].get(quantity, {}).get(key, float("nan")) for p in providers}

            def units_of(p, key=key):
                return _units(b_df, p, lambda d, key=key: (d["quantity"] == source_quantity) & (d["signal"] == key))

            result[key] = _block(values, units_of, reducer, (quantity, key))
        return result

    out["vc_epsilon"] = _signal_map("vc_epsilon", "vc_epsilon", _match_weighted_quantile(0.5))
    out["min_shift_s"] = _signal_map("min_shift_s", "acf_zero_s", _match_weighted_quantile(0.95))

    fam_keys = sorted({k for p in providers for k in per_provider[p].get("min_observed_fraction", {})})
    fam_out = {}
    for fam in fam_keys:
        values = {p: per_provider[p].get("min_observed_fraction", {}).get(fam, float("nan")) for p in providers}

        def units_of(p, fam=fam):
            return _units(
                occ_df, p, lambda d, fam=fam: (d["quantity"].isin(["occ_err", "occ_full"])) & (d["family"] == fam)
            )

        fam_out[fam] = _block(
            values,
            units_of,
            lambda u, fam=fam: _reduce_min_observed(u, provider_neutral=False, why={}, fallback=False)[fam],
            ("min_observed_fraction", fam),
        )
    out["min_observed_fraction"] = fam_out
    return out


def build_derivation(
    a_df: pd.DataFrame,
    b_df: pd.DataFrame,
    occ_df: pd.DataFrame,
    prov,
    *,
    n_boot: int = 1000,
    occlusion_width_m: float | None = None,
    occlusion_n_calibrated: int | None = None,
) -> dict:
    """The full D1 derivation: per-provider (match-weighted) + pooled provider-neutral base (A3, TF58-PLAN-02),
    the thin-provider precision block, the occlusion width/gk-rate check, and provenance + the input contract.

    ``occlusion_width_m`` is the calibrated FOV width every occlusion worker used (their manifests agree); it is
    recorded in the occlusion block so the D3 validation driver can read the SAME W without re-calibrating."""
    providers = sorted(
        set(a_df.get("provider", pd.Series(dtype=str))) | set(b_df.get("provider", pd.Series(dtype=str)))
    )
    pooled_why: dict[str, str] = {}
    pooled_welch: dict[str, bool] = {}
    pooled = _reduce_params(
        a_df, b_df, occ_df, provider_neutral=True, restrict=None, why=pooled_why, welch_shortfall=pooled_welch
    )
    per_provider: dict[str, dict[str, object]] = {}
    estimates: dict[str, dict[str, object]] = {}  # honest per-provider estimates (NaN where underivable)
    provider_why: dict[str, dict[str, str]] = {}
    provider_welch: dict[str, dict[str, bool]] = {}
    for p in providers:
        why_p: dict[str, str] = {}
        welch_p: dict[str, bool] = {}
        block = _reduce_params(
            a_df, b_df, occ_df, provider_neutral=False, restrict=p, why=why_p, welch_shortfall=welch_p
        )
        for key in OCCLUSION_KEYS:  # corpus-level: the pooled occlusion-derived value, for every provider (A-05)
            block[key] = copy.deepcopy(pooled[key])
        per_provider[p] = block
        provider_why[p] = {k: v for k, v in why_p.items() if k.split(".")[0] not in OCCLUSION_KEYS}
        provider_welch[p] = welch_p
        estimates[p] = _reduce_params(a_df, b_df, occ_df, provider_neutral=False, restrict=p, fallback=False)
    gk = occ_df[occ_df["quantity"] == "gk_rate"]["value"].to_numpy(dtype=np.float64) if len(occ_df) else np.array([])
    return {
        "pooled": pooled,
        "providers": per_provider,
        # plan Task 20: each provider's weight and match count beside `pooled`, the corpus-representative (match-
        # weighted) value of every quantity, every intermediate distribution summary -- and (review A-32) the reason
        # for every value that fell back, plus the Welch rule's spec-8.2 shortfall flag
        "provider_weights": _provider_weights(a_df, b_df, occ_df, providers),
        "representative": _reduce_params(a_df, b_df, occ_df, provider_neutral=False, restrict=None),
        "summaries": _distribution_summaries(a_df, b_df, occ_df),
        "fallbacks": {"pooled": pooled_why, "providers": provider_why},
        "welch_shortfall": {
            "pooled": pooled_welch.get("shortfall", False),
            "providers": {p: w.get("shortfall", False) for p, w in provider_welch.items()},
        },
        "thin_providers": _thin_providers(a_df, b_df, occ_df, estimates, n_boot=n_boot) if estimates else {},
        "occlusion": {
            "gk_rate": float(np.nanmean(gk)) if gk.size else float("nan"),
            "gk_rate_target": _SKILLCORNER_GK_RATE,
            # A-09 / C.8.6: the per-construct curves + over-restriction diagnostic behind the per-family MAX threshold.
            "per_construct": occlusion_per_construct_detail(occ_df, provider_neutral=True),
            "min_matches_per_bin": thr.OCCLUSION_MIN_MATCHES_PER_BIN,  # C.5: the estimability floor, recorded
            "width_m": float(occlusion_width_m) if occlusion_width_m is not None else None,
            # review B m6: record WHETHER the width was calibrated from the FOV histogram or fell back to the 40 m
            # default (an empty histogram) -- a silent fallback was visible only in a worker manifest's n_calibrated.
            "n_calibrated": int(occlusion_n_calibrated) if occlusion_n_calibrated is not None else None,
            "width_source": (
                None
                if occlusion_n_calibrated is None
                else ("fallback_default" if occlusion_n_calibrated == 0 else "calibrated")
            ),
        },
        "input_contract": input_contract(),
        "run_commit": prov["commit"],
        "run_tree_dirty": prov["dirty"],
        "run_tree_state": prov.get("tree_state"),
    }
