"""Maintainer driver: shot-arm (xS) causal validation harness (TF-19 SS3.3, ADR-037).

Thin clone of scripts/validate_xcross_causal.py over ``build_opportunities(config=
shot_arm_config(...))``: the same PS-matching + GK-ablation-vs-placebo structure on the xS
confounder/GK-block columns, with the CLUSTER placebo (match-level exchangeability) as the
gate band. The measured quantity is GK-CONFOUNDER ENTANGLEMENT (the supportive-context input
to ``regate_verdict``), NOT a causal deterrence estimate. analyze() is PURE (opportunity
frame -> metrics dict) so tests can drive it; the pipeline's units do the loader I/O, its report unit the analysis
and the artifact. A null (or a refused verdict) is a valid result.

R10: the control-conversion door is narrow in real data (a control converts only via a
success-shot inside the anchor-inclusive window with no in-spell shot) -- below
``SHOT_ARM_MIN_CONTROL_CONVERSIONS`` the entanglement verdict is REFUSED (``degenerate``):
near-zero control conversions re-create P1's control-Y degeneracy as a DATA condition, making
the ATT shift confounder-insensitive by construction. The rate and count are always reported.

An ADR-128 pipeline (refit 4.144.0, the HF move) over the staged tracking corpus: one unit per match (its
opportunities, built once and resumed on a crash), then the report unit (coverage, the analysis over every unit,
the memo). The executor shards the units across workers, so the old partition flags (`--match-ids-json` slices,
`--build-only`, `--list-matches`) are not carried. Usage:
  python -m scripts.validate_xshot_causal --dataset tracking_corpus \
      [--providers skillcorner,idsse,gradientsports] [--carrier-coverage-min 0.6] [--seed 0] \
      [--max-per-provider N] [--tracking-limit N] --run-all --out <DIR>
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts._input_contract import declare_inputs
from scripts._stages import FileSet, ItemStage, Param, Pipeline, Stage, main

# --- Claim-gate constants (registered; mirror validate_xcross_causal.py) -------------------
_OVERLAP_MIN = 0.5  # min fraction of treated inside the control PS range to claim common support
# R10 (registered): minimum CONTROL conversions for the entanglement verdict to be meaningful.
SHOT_ARM_MIN_CONTROL_CONVERSIONS = 30


def input_contract() -> dict:
    """Declare WHICH SYMBOLS these numbers depend on (Cycle B).

    Both causal imports are function-local by necessity, not style: `SHOT_ARM_CONFOUNDERS` and
    `shot_arm_config` are imported inside `analyze()`, not at module scope, so a module-level
    reference would raise NameError at call time.
    """
    from silly_kicks.causal import SHOT_ARM_CONFOUNDERS, shot_arm_config
    from silly_kicks.causal.sensitivity import DEFAULT_ALPHA, DEFAULT_GAMMAS, DEFAULT_N_BOOT
    from silly_kicks.tracking import _geometry as _geo

    return declare_inputs(
        driver="validate_xshot_causal",
        covariates={
            "shot_arm": SHOT_ARM_CONFOUNDERS,
            "gk_block": shot_arm_config({}).gk_block,
        },
        geometry_version=_geo.GEOMETRY_VERSION,
        extractors=("silly_kicks.tracking._xshot_occurrence", "silly_kicks.causal.sensitivity"),
        sensitivity={
            "gammas": list(DEFAULT_GAMMAS),
            "n_boot": DEFAULT_N_BOOT,
            "alpha": DEFAULT_ALPHA,
            "reg_adjust": False,
        },  # TF-71: declare the new dependency (ADR-056)
    )


def _sensitivity_block(Z, X, Y, *, seed: int, **kwargs) -> dict:
    """TF-71 unmeasured-confounding sensitivity for the harness memo (JSON-safe). The matched ATT stays
    the headline; this is the ZSB IPW-MSM + E-value companion, with the construct-validity caveat.
    `**kwargs` (gammas / n_boot / alpha / reg_adjust) pass through; the harness uses the defaults."""
    import dataclasses
    import math

    from silly_kicks.causal.sensitivity import DegenerateBootstrapError, sensitivity_analysis

    try:
        r = sensitivity_analysis(
            np.asarray(Z, dtype=int), np.asarray(X, dtype=float), np.asarray(Y, dtype=float), seed=seed, **kwargs
        )
    except DegenerateBootstrapError as e:  # owner ruling 78: too few treated (or control) rows for the bootstrap
        return {"status": "degenerate_bootstrap", "n_treated": e.n_treated, "n_control": e.n_control,
                "missing": e.missing, "resample": e.resample, "n_boot": e.n_boot, "reason": str(e)}  # fmt: skip
    d = dataclasses.asdict(r)
    if not math.isfinite(d["gamma_star"]):
        d["gamma_star"] = "inf"  # JSON-safe (never emit a bare Infinity token)
    if d["rr_ci"] is not None and not all(math.isfinite(v) for v in d["rr_ci"]):
        d["rr_ci"] = [v if math.isfinite(v) else str(v) for v in d["rr_ci"]]  # owner ruling 86: "inf", as above
    if d["e_value_ci"] is not None and not math.isfinite(d["e_value_ci"]):
        d["e_value_ci"] = str(d["e_value_ci"])  # owner ruling 87: few resamples can make it +inf
    d["caveat"] = (
        "MSM on the IPW-ATT (faithful ZSB); gamma_star is a property of the IPW-ATT, NOT a certificate "
        "for the matched ATT (point agreement is necessary, not sufficient). E-value on the IPW RR. Does "
        "not establish causality or detect model misspecification."
    )
    return d


def _col_means_ignoring_missing(X: np.ndarray, miss: np.ndarray) -> np.ndarray:
    """Per-column mean over the finite entries; an ALL-missing column -> 0.0 (no nanmean-of-empty
    warning -- a fully-missing confounder carries no information, so 0 is the neutral fill)."""
    masked = np.where(miss, np.nan, X)
    has = np.isfinite(masked).any(axis=0)
    cm = np.zeros(X.shape[1], dtype=float)
    if has.any():
        cm[has] = np.nanmean(masked[:, has], axis=0)
    return cm


def _impute_with_indicator(X_gk: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Missing-indicator method (M2): a ``gk_missing`` column (1 if ANY GK col is NaN) + mean
    imputation. The indicator carries the missingness signal so imputation doesn't fabricate the
    confounder-of-interest. Returns (X_gk_imputed_with_indicator, indicator, nan_fraction)."""
    if X_gk.size == 0:
        return X_gk, np.zeros(len(X_gk)), 0.0
    miss = ~np.isfinite(X_gk)
    indicator = miss.any(axis=1).astype(float)
    nan_fraction = float(miss.any(axis=1).mean())
    col_mean = _col_means_ignoring_missing(X_gk, miss)
    imp = X_gk.copy()
    imp[miss] = np.take(col_mean, np.where(miss)[1])
    return np.hstack([imp, indicator.reshape(-1, 1)]), indicator, nan_fraction


def _mean_impute(X: np.ndarray) -> np.ndarray:
    if X.size == 0:
        return X
    miss = ~np.isfinite(X)
    cm = _col_means_ignoring_missing(X, miss)
    out = X.copy()
    out[miss] = np.take(cm, np.where(miss)[1])
    return out


def _overlap_fraction(ps: np.ndarray, Z: np.ndarray) -> float:
    """Fraction of treated whose PS lies within [min, max] of the control PS (common support;
    a RANGE check -- no density trimming, stated in the report, R3-L4)."""
    t, c = ps[Z == 1], ps[Z == 0]
    if len(t) == 0 or len(c) == 0:
        return 0.0
    return float(((t >= c.min()) & (t <= c.max())).mean())


def _entanglement_gate(opp: pd.DataFrame) -> dict:
    """Pure R10 gate at the opportunity-frame layer: report the control-Y rate/count and whether
    the entanglement verdict is MEASURABLE (>= SHOT_ARM_MIN_CONTROL_CONVERSIONS control
    conversions). Near-zero control conversions make the ATT shift structurally
    confounder-insensitive (P1's degeneracy as a DATA condition) -> the verdict must be
    refused, never read."""
    controls = opp[opp["Z"] == 0]
    n_conversions = int(controls["Y"].sum())
    return {
        "control_n": len(controls),
        "control_conversions": n_conversions,
        "control_y_rate": float(controls["Y"].mean()) if len(controls) else float("nan"),
        "measurable": bool(n_conversions >= SHOT_ARM_MIN_CONTROL_CONVERSIONS),
    }


def _cluster_key(opp: pd.DataFrame) -> np.ndarray:
    """The match-level cluster key, distinguishing providers that share a ``game_id`` value.

    This arm POOLS providers, and `game_id` is only unique WITHIN one. Two providers using the
    same value -- gradientsports int ``123`` and skillcorner str ``"123"`` -- would land in one
    cluster under a `game_id`-only key, fusing two unrelated matches and corrupting the
    cluster-exchangeable null. The composite is built only when `provider` is present, so a
    single-provider caller (and every existing test) keeps the previous key exactly.
    """
    if "provider" not in opp.columns:
        return opp["game_id"].to_numpy()
    return (opp["provider"].astype(str) + "\x1f" + opp["game_id"].astype(str)).to_numpy()


def analyze(opp: pd.DataFrame, *, seed: int = 0, n_seeds: int = 200) -> dict:
    """Pure: shot-arm opportunity frame -> metrics dict. No I/O. ``n_seeds`` sizes the placebo
    null (200 = the registered owner-run value; tests may shrink it)."""
    from silly_kicks.causal import SHOT_ARM_CONFOUNDERS, shot_arm_config
    from silly_kicks.causal import matching as M

    Y, Z = opp["Y"].to_numpy(float), opp["Z"].to_numpy(int)
    # M5 positivity guard -- never silently emit NaN ATT
    if int(Z.sum()) == 0 or int((1 - Z).sum()) == 0:
        return {"status": "no_variation_in_treatment", "n_opportunities": len(opp), "n_treated": int(Z.sum())}

    confounders = list(SHOT_ARM_CONFOUNDERS)
    gk_block = list(shot_arm_config({}).gk_block)  # ('GK_r', 'GK_theta') -- metadata-independent
    X_base_raw = opp[confounders].to_numpy(float)
    base_nan_frac = float((~np.isfinite(X_base_raw)).any(axis=1).mean()) if X_base_raw.size else 0.0
    X_base = _mean_impute(X_base_raw)
    X_gk_raw = opp[gk_block].to_numpy(float)
    X_gk, _ind, gk_nan_frac = _impute_with_indicator(X_gk_raw)

    ps_base, _ = M.fit_propensity(X_base, Z, seed=seed)
    att_base = M.estimate_att(Y, Z, ps_base, X_base)
    X_full = np.hstack([X_base, X_gk])
    ps_full, _ = M.fit_propensity(X_full, Z, seed=seed)
    att_full = M.estimate_att(Y, Z, ps_full, X_full)
    atnt_full = M.estimate_atnt(Y, Z, ps_full, X_full)

    gk_shift = att_full.estimate - att_base.estimate
    # The GATE reads the CLUSTER band (match-level exchangeability -- opportunities within a
    # match are dependent); the row-i.i.d. band is reported for cross-arm comparability with
    # the frozen 4.18.0 xCross record.
    cluster_ids = _cluster_key(opp)
    placebo_row = M.placebo_shift(X_base, X_gk, Y, Z, n_seeds=n_seeds, rng_seed=seed)
    placebo_cluster = M.placebo_shift(X_base, X_gk, Y, Z, n_seeds=n_seeds, rng_seed=seed, cluster_ids=cluster_ids)
    clears = abs(gk_shift) > max(placebo_cluster["band_p95"], M.GK_ABLATION_MIN_SHIFT)

    overlap = _overlap_fraction(ps_full, Z)  # M4
    smd_improved = bool(att_full.balance["smd_post"].abs().max() < att_full.balance["smd_pre"].abs().max())
    claim_supported = bool(overlap >= _OVERLAP_MIN and smd_improved)

    sensitivity = _sensitivity_block(Z, X_full, Y, seed=seed)  # TF-71: IPW-MSM + E-value companion

    gate = _entanglement_gate(opp)
    if gate["measurable"]:
        entanglement, refusal_reason = ("clears" if clears else "inside_band"), None
    else:  # R10: the verdict is REFUSED; the numbers are still reported (reported-not-gated)
        entanglement = "degenerate"
        refusal_reason = (
            f"control conversions {gate['control_conversions']} < "
            f"SHOT_ARM_MIN_CONTROL_CONVERSIONS={SHOT_ARM_MIN_CONTROL_CONVERSIONS} -- control-Y is "
            "too degenerate for the ATT shift to measure GK entanglement (R10/P1)"
        )

    return {
        "status": "ok",
        "n_opportunities": len(opp),
        "n_treated": int(Z.sum()),
        "base_rate_Y": float(Y.mean()),
        "control_n": gate["control_n"],
        "control_conversions": gate["control_conversions"],  # R10: reported alongside the verdict
        "control_y_rate": gate["control_y_rate"],
        "att_without_gk": {"estimate": att_base.estimate, "se": att_base.se},
        "att_with_gk": {"estimate": att_full.estimate, "se": att_full.se},
        "atnt_with_gk": {"estimate": atnt_full.estimate, "se": atnt_full.se},
        "gk_ablation_shift": gk_shift,
        "sensitivity": sensitivity,  # TF-71 (stale until the owner-run corpus regen; see TODO)
        "placebo_band_p95": placebo_cluster["band_p95"],  # the GATE band (cluster)
        "placebo_band_p95_cluster": placebo_cluster["band_p95"],
        "placebo_band_p95_row": placebo_row["band_p95"],
        "placebo_n_clusters": int(pd.unique(cluster_ids).size),
        "gk_clears_placebo_band": bool(clears),
        "entanglement": entanglement,  # 'clears' | 'inside_band' | 'degenerate' (regate_verdict input)
        "entanglement_refused": bool(not gate["measurable"]),
        "entanglement_refusal_reason": refusal_reason,
        "gk_nan_fraction": gk_nan_frac,
        "base_nan_fraction": base_nan_frac,
        "ps_overlap_fraction": overlap,
        "smd_max_pre": float(att_full.balance["smd_pre"].abs().max()),
        "smd_max_post": float(att_full.balance["smd_post"].abs().max()),
        "causal_claim_supported": claim_supported,
        "seed": seed,
        "estimator": "abadie_imbens_2006_with_replacement_J1",
        "caveat": (  # honesty about what the numbers do and don't mean (mirrors the cross arm)
            "GK-confounder ENTANGLEMENT, not causal deterrence: the shot arm measures whether the "
            "GK block carries Z/Y-aligned signal beyond the xS positional confounders. "
            "Anchor-INCLUSIVE 6 s success-shot outcome (second re-registration, P1); "
            "treated/control Y-windows are time-shifted (treated anchored at the in-spell shot, "
            "control at entry). The cluster placebo band gates (match-level exchangeability); "
            "the row band is reported for comparability."
        ),
    }


def coverage_and_analysis(allopp: pd.DataFrame, providers: list[str], carrier_min: float, seed: int) -> dict:
    """Per-provider carrier coverage, then `analyze` over the providers whose coverage clears ``carrier_min``."""
    coverage, eligible = {}, []
    for provider in providers:
        df = allopp[allopp["provider"] == provider] if len(allopp) else allopp
        if not len(df):
            coverage[provider] = {"n_opp": 0, "carrier_coverage": 0.0, "included": False}
            continue
        cov = float(df["carrier_resolved"].mean())
        coverage[provider] = {"n_opp": len(df), "carrier_coverage": cov, "included": cov >= carrier_min}
        if cov >= carrier_min:
            eligible.append(df[df["carrier_resolved"]])

    if not eligible:
        metrics = {"status": "no_eligible_provider", "coverage": coverage}
    else:
        metrics = analyze(pd.concat(eligible, ignore_index=True), seed=seed)
        metrics["coverage"] = coverage
    return metrics


def _load_model_metadata(variant: str = "default") -> dict:
    """xS bundled metadata: shot types + the carrier params the model was trained against."""
    p = Path(__file__).resolve().parents[1] / "silly_kicks" / "tracking" / "_xshot_weights" / variant / "metadata.json"
    return json.loads(p.read_text(encoding="utf-8"))


def _files(metrics: dict) -> dict[str, bytes]:
    """The harness's two output files: ``metrics.json`` and the ``report.md`` memo."""
    return {
        "metrics.json": json.dumps(metrics, indent=2).encode("utf-8"),
        "report.md": _render(metrics).encode("utf-8"),
    }


def _render(m: dict) -> str:
    if m.get("status") != "ok":
        return f"# Shot-arm (xS) causal validation (TF-19, ADR-037)\n\nstatus: {m.get('status')}\n"
    verdict = f"REFUSED ({m['entanglement_refusal_reason']})" if m["entanglement_refused"] else m["entanglement"]
    return (
        "# Shot-arm (xS) causal validation (TF-19, ADR-037)\n\n"
        f"- Opportunities: {m['n_opportunities']} ({m['n_treated']} treated; base Y={m['base_rate_Y']:.3f})\n"
        f"- Control Y (R10): {m['control_conversions']}/{m['control_n']} conversions "
        f"(rate {m['control_y_rate']:.4f}; floor {SHOT_ARM_MIN_CONTROL_CONVERSIONS})\n"
        f"- ATT without GK: {m['att_without_gk']['estimate']:.4f} (SE {m['att_without_gk']['se']:.4f})\n"
        f"- ATT with GK:    {m['att_with_gk']['estimate']:.4f} (SE {m['att_with_gk']['se']:.4f})\n"
        f"- GK ablation shift: {m['gk_ablation_shift']:.4f}; placebo band p95 cluster (GATE): "
        f"{m['placebo_band_p95_cluster']:.4f}; row (comparability): {m['placebo_band_p95_row']:.4f}\n"
        f"- **Entanglement verdict: {verdict}** (supportive context, not causal deterrence)\n"
        f"- NaN fraction GK/base: {m['gk_nan_fraction']:.3f}/{m['base_nan_fraction']:.3f}; "
        f"PS overlap: {m['ps_overlap_fraction']:.3f}\n"
        f"- SMD max pre/post: {m['smd_max_pre']:.3f} / {m['smd_max_post']:.3f}; "
        f"**claim supported: {m['causal_claim_supported']}**\n"
        f"- Caveat: {m['caveat']}\n"
    )


# ---- the ADR-128 pipeline (refit 4.144.0, the HF move) -------------------------------------------------------------


def _providers(ctx) -> list[str]:
    return [p for p in str(ctx.params["providers"]).split(",") if p]


def _refs(ctx):
    from scripts._driver_sources import staged_source

    return staged_source(
        ctx.data_root, ctx.params["dataset"], providers=_providers(ctx), max_per_provider=ctx.params["max_per_provider"]
    )[0]


def _load(ref, ctx):
    from scripts._driver_sources import staged_load

    return staged_load(ctx.data_root, ctx.params["dataset"], ref, tracking_limit=ctx.params["tracking_limit"])


def _work(item, ctx) -> pd.DataFrame:
    from silly_kicks.causal.opportunities import build_opportunities, shot_arm_config

    meta = _load_model_metadata()
    o = build_opportunities(
        item.frames, item.actions, home_team_id=item.home_team_id, model_metadata=meta, config=shot_arm_config(meta)
    )
    o = o.copy()
    # The provider is what `coverage` is keyed on, so it must survive the round trip rather than
    # being re-derived from the unit key -- a provider containing "__" would silently mis-split.
    o["provider"] = str(item.provider)
    o["match_id"] = str(item.match_id)
    return o  # a unit with NO opportunities is still done: "ran, produced nothing", never re-run


def _reduce(results, ctx) -> pd.DataFrame:
    parts = [results[k] for k in sorted(results) if results[k] is not None and len(results[k])]  # sorted-key reduce
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _report(key, ctx) -> FileSet:
    from scripts._stages import item_counters

    metrics = coverage_and_analysis(
        ctx.upstream("matches"), _providers(ctx), ctx.params["carrier_coverage_min"], ctx.params["seed"]
    )
    counters, _unrecorded = item_counters(ctx, "matches")
    # SCOPE, recorded explicitly: how much of the corpus the analysis saw. One run is one partition, and the stage
    # token pins the code identity, so every unit of the generation ran under one commit.
    metrics["corpus"] = {
        "n_matches": counters.get("n_matches", 0),
        "n_opportunities": counters.get("n_opportunities", 0),
        "n_partitions": 1,
        "n_shards": ctx.summary("matches")["n_done"],
        "commit_consistent": True,
    }
    metrics["input_contract"] = input_contract()
    metrics["run_commit"] = ctx.prov["commit"]
    metrics["run_tree_dirty"] = ctx.prov["dirty"]
    return FileSet(_files(metrics))


PIPELINE = Pipeline(
    name="validate_xshot_causal",
    module="scripts.validate_xshot_causal",
    params=(
        Param("dataset", str, required=True, help="the staged tracking corpus (scripts/hf_jobs/datasets.toml)"),
        Param("providers", str, "skillcorner,idsse,gradientsports", help="comma-separated providers"),
        Param("carrier_coverage_min", float, 0.6, help="a provider is analysed when its carrier coverage reaches this"),
        Param("seed", int, 0),
        Param("max_per_provider", int, None, help="the first N matches per provider (stem order)"),
        Param("tracking_limit", int, None, help="per-match frame cap (dev-smoke only; None=full)"),
    ),
    stages=(
        ItemStage(
            name="matches",
            refs=_refs,
            key=lambda ref: ref.key,
            load=_load,
            work=_work,
            counters=lambda _item, frame: {"n_matches": 1, "n_opportunities": len(frame)},
            reduce=_reduce,
            # What determines a unit's CONTENT: the opportunity builder, the shot-arm config, the model metadata
            # the config is derived from, and the frame cap. `causal/matching.py` is deliberately NOT declared -- it
            # runs in the report unit's analysis, which re-reads the units on every run, so it consumes the content
            # rather than determining it.
            # The selection joins the token too: the stage's reduce (every unit's opportunities) is reused
            # whenever the token matches, so a run over other matches must not share it.
            params=("providers", "max_per_provider", "tracking_limit"),
            declare=lambda params: {
                "build_opportunities": "v1",
                "shot_arm_config": "v1",
                "model_metadata": _load_model_metadata(),
            },
            uses_dataset=True,
        ),
        Stage(
            name="report",
            units=lambda ctx: ["only"],
            work=_report,
            needs=("matches",),
            params=("providers", "max_per_provider", "carrier_coverage_min", "seed", "tracking_limit"),
            reduce=lambda r, ctx: r["only"],
        ),
    ),
    output="report",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
