"""Train the GK-distribution retention model (rho) for xT-GK v2 (ADR-036 SPart 3).

Structured like the house per-variant distribution trainers, but the label is retains() (NOT
completion) and EVERY shipped variant is calibration-gated (ece<=0.10 AND |reliability_slope-1|<=0.25).
GS(WC2022) 'default' + SkillCorner variant, one provider per run (``--provider``, ``--variant``).

An ADR-128 pipeline over the staged ``tracking_corpus`` (refit 4.144.0): the ``cohort`` stage
builds each match's cohort from its SPADL actions and tracking frames (`scripts._retention_cohort`, the library
calls that once filled the lakehouse marts this trainer read), and the single-unit ``fit`` stage prepares, cross-
validates, gates and bundles. It reads no Databricks and no pining (the I1 gate).

    python -m scripts.train_gk_retention --dataset tracking_corpus --provider gradientsports --variant default \
        --run-all --out <dir>
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts._stages import FileSet, ItemStage, Param, Pipeline, Stage, combine_frames, main
from silly_kicks._calibration_metrics import ece, reliability_slope
from silly_kicks.xtgk._retention import GkRetentionModel
from silly_kicks.xtgk._retention_features import extract_retention_features
from silly_kicks.xtgk._retention_labels import retains

_ECE_MAX = 0.10
_SLOPE_TOL = 0.25


def prepare_retention_training_data(
    actions: pd.DataFrame, *, pressure_column: str = "pressure"
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Build (features, labels, groups) from a full attack-LTR action stream (marts-native).

    Domain = **goal-kicks** (the mart-reliable GK-distribution subset) UNION the materialized
    ``is_gk_distribution`` flag (= tracking.gk_distribution_mask, resolve_gk="robust"; NULLs coalesced
    to False -- the rollout population is out of scope, not dropped). ``retains`` is computed on the FULL
    stream then masked. Drops geometry-unscoreable + truncated-window (NaN-label) rows.
    """
    import silly_kicks.spadl.config as spadlconfig

    mask = actions["type_id"].to_numpy() == spadlconfig.actiontype_id["goalkick"]
    if "is_gk_distribution" in actions.columns:
        mask = mask | actions["is_gk_distribution"].fillna(False).to_numpy(dtype=bool)
    X_full = extract_retention_features(actions, pressure_column=pressure_column)
    y_full = retains(actions).to_numpy(dtype=float)  # 1.0 / 0.0 / NaN (truncated windows)
    domain = np.asarray(mask, dtype=bool)
    X = X_full.loc[domain].reset_index(drop=True)
    y = y_full[domain]
    groups = (actions["game_id"].to_numpy() if "game_id" in actions.columns else np.zeros(len(actions)))[domain]
    keep = np.isfinite(X["length"].to_numpy()) & np.isfinite(X["dest_x"].to_numpy()) & np.isfinite(y)
    return X.loc[keep].reset_index(drop=True), y[keep].astype(int), groups[keep]


def calibration_gate(y: np.ndarray, oof: np.ndarray) -> tuple[bool, dict]:
    e = ece(y, oof)
    s = reliability_slope(y, oof)
    ok = (e <= _ECE_MAX) and (np.isfinite(s) and abs(s - 1.0) <= _SLOPE_TOL)
    return bool(ok), {"ece": e, "reliability_slope": s, "ece_max": _ECE_MAX, "slope_tol": _SLOPE_TOL}


def cross_val_oof(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    from sklearn.model_selection import GroupKFold

    n_splits = min(5, len(np.unique(groups)))
    oof = np.full(len(y), np.nan)
    if n_splits < 2:
        return GkRetentionModel().fit(X, pd.Series(y)).predict_proba(X)
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        m = GkRetentionModel().fit(X.iloc[tr], pd.Series(y[tr]))
        oof[te] = m.predict_proba(X.iloc[te])
    return oof


# --- the pipeline (tracking_corpus -> per-match cohort -> features -> calibrate -> fit -> bundle) ------------------


class RetentionGateFailedError(RuntimeError):
    """The calibration gate failed: the trainer writes no bundle (its numbers are in ``only.metrics_FAILED.json``)."""


def _refs(ctx):
    from scripts._driver_sources import staged_source

    return staged_source(ctx.data_root, ctx.params["dataset"], providers=[ctx.params["provider"]])[0]


def _load(ref, ctx):
    from scripts._driver_sources import staged_load

    return staged_load(ctx.data_root, ctx.params["dataset"], ref)


def _cohort_work(item, ctx) -> pd.DataFrame:
    from scripts._retention_cohort import build_retention_cohort

    return build_retention_cohort(item.actions, item.frames, provider=item.provider)


def _cohort_reduce(results, ctx) -> pd.DataFrame:
    parts = [results[k] for k in sorted(results) if results[k] is not None and len(results[k])]  # sorted-key reduce
    cohort = combine_frames(parts, ids=("game_id", "team_id", "player_id"))
    if not len(cohort):
        return cohort
    # the loader's order over the whole cohort (each match's own order is kept by the stable sort)
    return cohort.sort_values(["game_id", "period_id", "time_seconds", "action_id"], kind="stable").reset_index(
        drop=True
    )


def _model_card(variant: str, provider: str, n_games: int, n_rows: int, auc: float, metrics: dict) -> str:
    return (
        f"# GK retention (rho) model -- variant `{variant}`\n\n"
        f"P(retain | GK distribution) for xT-GK v2 (ADR-036 SPart 3). Logistic, pure-numpy serve.\n\n"
        f"- Provider: **{provider}** ({n_games} matches, {n_rows} GK-distribution actions)\n"
        f"- Label: `retains(window_seconds=10)` (truncated windows excluded)\n"
        f"- Cohort from the staged tracking corpus (`scripts/_retention_cohort.py`): 8 features (geometry + "
        f"`pressure_on_actor__bekkers_pi`) on the resolved GK-distribution geometry\n"
        f"- Out-of-fold (GroupKFold by match): **AUC {auc:.3f}**, **ECE {metrics['ece']:.3f}**, "
        f"reliability slope {metrics['reliability_slope']:.2f}\n"
        f"- Calibration gate (ECE<=0.10 AND |slope-1|<=0.25): **PASS**\n"
    )


def _fit_work(key, ctx):
    import json
    import tempfile
    from pathlib import Path

    from sklearn.metrics import roc_auc_score

    p, prov = ctx.params, ctx.prov
    X, y, groups = prepare_retention_training_data(ctx.upstream("cohort"))
    n_games = len(np.unique(groups))
    print(f"CORPUS rows={len(X)} pos={int(y.sum())} ({y.mean():.3f}) n_games={n_games}")
    oof = cross_val_oof(X, y, groups)
    ok, metrics = calibration_gate(y, oof)
    auc = float(roc_auc_score(y, oof)) if len(np.unique(y)) > 1 else float("nan")
    record = {
        "auc": auc,
        **metrics,
        "n_rows": len(X),
        "n_games": n_games,
        "provider": p["provider"],
        # ADR-052: which code produced these weights.
        "run_commit": prov["commit"],
        "run_tree_dirty": prov["dirty"],
        "run_tree_state": prov.get("tree_state"),
    }
    print(f"OOF AUC={auc:.3f} ECE={metrics['ece']:.3f} slope={metrics['reliability_slope']:.2f} "
          f"GATE={'PASS' if ok else 'FAIL'}")  # fmt: skip
    if not ok:
        ctx.store.write_bytes(
            f"{ctx.generation('fit')}/only.metrics_FAILED.json", json.dumps(record, indent=2).encode("utf-8")
        )
        raise RetentionGateFailedError("CALIBRATION GATE FAILED -- not bundling (plain logistic under-calibrated)")
    model = GkRetentionModel().fit(X, pd.Series(y))
    model.shipped_variant = p["variant"]
    model.provider_list = [p["provider"]]
    with tempfile.TemporaryDirectory() as tmp:
        model.save(Path(tmp))
        files = {f.name: f.read_bytes() for f in sorted(Path(tmp).iterdir()) if f.is_file()}
    files["metrics.json"] = json.dumps(record, indent=2).encode("utf-8")
    files["MODEL_CARD.md"] = _model_card(p["variant"], p["provider"], n_games, len(X), auc, metrics).encode("utf-8")
    return FileSet(files)


_PARAMS = (
    Param("dataset", str, required=True, help="the staged tracking corpus (scripts/hf_jobs/datasets.toml)"),
    Param("provider", str, required=True, help="the one provider whose matches form the cohort"),
    Param("variant", str, "default", help="the shipped variant (default|skillcorner)"),
)

PIPELINE = Pipeline(
    name="gk_retention",
    module="scripts.train_gk_retention",
    params=_PARAMS,
    stages=(
        ItemStage(
            name="cohort",
            refs=_refs,
            key=lambda ref: ref.key,
            load=_load,
            work=_cohort_work,
            reduce=_cohort_reduce,
            params=("provider",),
            uses_dataset=True,
        ),
        Stage(
            name="fit",
            units=lambda ctx: ["only"],
            work=_fit_work,
            needs=("cohort",),
            params=("provider", "variant"),
            reduce=lambda r, ctx: r["only"],
        ),
    ),
    output="fit",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
