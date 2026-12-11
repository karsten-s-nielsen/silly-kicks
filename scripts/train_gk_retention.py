"""Train the GK-distribution retention model (rho) for xT-GK v2 (ADR-036 SPart 3).

Structured like the house per-variant distribution trainers, but the label is retains() (NOT
completion) and EVERY shipped variant is calibration-gated (ece<=0.10 AND |reliability_slope-1|<=0.25).
GS(WC2022) 'default' + SkillCorner variant via the same GS-transfer-or-bundle decision.

ADR-128 stage contract (cycle 3a): ``cohort`` (one unit: the staged dataset's ``cohort.parquet``, ``--dataset``, read
through ``_driver_sources.read_dataset_parquet`` -> the training rows) -> ``cv`` (one unit: the GroupKFold-by-match
out-of-fold forecasts) -> ``fit`` (one unit: the calibration gate, the final fit and the bundle FileSet). The uniform
CLI comes from ``scripts._stages.main``; ``--run-all --out <DIR>`` writes the four bundle files (``model.json``,
``SHA256SUMS``, ``metrics.json``, ``MODEL_CARD.md``) into ``<DIR>``. A failed calibration gate writes no bundle (the
run exits 3). The cohort's real source and its staged dataset come in cycle 3b (the Databricks marts are not an
approved source), so until then its spec stays `databricks_blocked` (no campaign runs it).

Usage:
  python -m scripts.train_gk_retention --store <DIR> --run-all --out <DIR> --data-root <DIR> --dataset <name>
      --provider <provider> --variant <default|skillcorner>
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from scripts._driver_sources import dataset_dir, read_dataset_parquet
from scripts._stages import FileSet, Param, Pipeline, Stage, main
from scripts.hf_jobs.registry import TrainerAdapter, TrainerSpec, VariantBuild
from silly_kicks.calibration_metrics import ece, reliability_slope
from silly_kicks.xtgk import GkRetentionModel, extract_retention_features, retains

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


# --- the stage-contract pipeline (ADR-128; cycle 3a) ---------------------------------------------------------------
class CalibrationGateFailedError(RuntimeError):
    """The out-of-fold calibration gate failed: no bundle is written (ADR-036 SPart 3)."""


_PARAMS = (
    Param(
        "dataset",
        str,
        required=True,
        help="the staged cohort dataset: its cohort.parquet, a full attack-LTR action stream",
    ),
    Param("provider", str, required=True, help="the provider recorded in the model and its card"),
    Param("variant", str, required=True, help="the shipped variant (default|skillcorner)"),
)


#: The staged dataset's one file (the ``cohort`` stage's ``dataset_files``).
_COHORT_FILE = "cohort.parquet"


def _cohort_work(key, ctx) -> pd.DataFrame:
    """The training rows of the cohort: the features, the label ``_y`` and the match ``_group``."""
    actions = read_dataset_parquet(dataset_dir(ctx.data_root, ctx.params["dataset"]) / _COHORT_FILE)
    print(f"loaded {len(actions)} actions ({actions['game_id'].nunique()} matches) for {ctx.params['provider']}")
    X, y, groups = prepare_retention_training_data(actions)
    print(f"\nCORPUS rows={len(X)} pos={int(y.sum())} ({y.mean():.3f}) n_games={len(np.unique(groups))}")
    return X.assign(_y=y, _group=groups)


def _rows(ctx) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rows = ctx.upstream("cohort")
    return rows.drop(columns=["_y", "_group"]), rows["_y"].to_numpy(dtype=int), rows["_group"].to_numpy()


def _cv_work(key, ctx) -> pd.DataFrame:
    """The GroupKFold-by-match out-of-fold forecasts (``cross_val_oof``), in row order."""
    X, y, groups = _rows(ctx)
    return pd.DataFrame({"oof": cross_val_oof(X, y, groups)})


def _model_card(variant: str, provider: str, n_games: int, n_rows: int, auc: float, metrics: dict) -> str:
    return (
        f"# GK retention (rho) model -- variant `{variant}`\n\n"
        f"P(retain | GK distribution) for xT-GK v2 (ADR-036 SPart 3). Logistic, pure-numpy serve.\n\n"
        f"- Provider: **{provider}** ({n_games} matches, {n_rows} GK-distribution actions)\n"
        f"- Label: `retains(window_seconds=10)` (truncated windows excluded)\n"
        f"- Marts-native 8 features (geometry + `pressure_on_actor__bekkers_pi`); tracking-frames "
        f"deprecated so the frames-only receiver-density feature is absent\n"
        f"- Out-of-fold (GroupKFold by match): **AUC {auc:.3f}**, **ECE {metrics['ece']:.3f}**, "
        f"reliability slope {metrics['reliability_slope']:.2f}\n"
        f"- Calibration gate (ECE<=0.10 AND |slope-1|<=0.25): **PASS**\n"
    )


def _fit_work(key, ctx) -> FileSet:
    """The calibration gate, the final fit at all rows, and the bundle FileSet (refused when the gate fails)."""
    from sklearn.metrics import roc_auc_score

    X, y, groups = _rows(ctx)
    oof = ctx.upstream("cv")["oof"].to_numpy(dtype=float)
    ok, metrics = calibration_gate(y, oof)
    auc = float(cast(float, roc_auc_score(y, oof))) if len(np.unique(y)) > 1 else float("nan")
    print(
        f"OOF AUC={auc:.3f} ECE={metrics['ece']:.3f} "
        f"slope={metrics['reliability_slope']:.2f} GATE={'PASS' if ok else 'FAIL'}"
    )
    if not ok:
        print("CALIBRATION GATE FAILED -- not bundling (escalate: plain logistic under-calibrated).")
        raise CalibrationGateFailedError(f"ece={metrics['ece']:.3f} slope={metrics['reliability_slope']:.2f}")
    provider, variant = ctx.params["provider"], ctx.params["variant"]
    model = GkRetentionModel().fit(X, pd.Series(y))
    model.shipped_variant = variant
    model.provider_list = [provider]
    prov = ctx.prov
    doc = {
        "auc": auc,
        **metrics,
        "n_rows": len(X),
        "n_games": len(np.unique(groups)),
        "provider": provider,
        # ADR-052: which code produced these weights.
        "run_commit": prov["commit"],
        "run_tree_dirty": prov["dirty"],
        "run_tree_state": prov.get("tree_state"),
    }
    with tempfile.TemporaryDirectory() as tmp:
        wdir = Path(tmp) / "weights"
        model.save(wdir)
        files = {p.name: p.read_bytes() for p in sorted(wdir.iterdir()) if p.is_file()}
    files["metrics.json"] = json.dumps(doc, indent=2).encode("utf-8")
    files["MODEL_CARD.md"] = _model_card(variant, provider, doc["n_games"], len(X), auc, metrics).encode("utf-8")
    print(f"bundled variant {variant}: {sorted(files)}")
    return FileSet(files)


def _only(ctx) -> list[str]:
    return ["only"]


PIPELINE = Pipeline(
    name="gk_retention",
    module="scripts.train_gk_retention",
    params=_PARAMS,
    stages=(
        Stage(
            name="cohort",
            units=_only,
            work=_cohort_work,
            reduce=lambda r, ctx: r["only"],
            uses_dataset=True,
            dataset_files=lambda ctx: (_COHORT_FILE,),
        ),
        Stage(name="cv", units=_only, work=_cv_work, needs=("cohort",), reduce=lambda r, ctx: r["only"]),
        Stage(
            name="fit",
            units=_only,
            work=_fit_work,
            needs=("cohort", "cv"),
            reduce=lambda r, ctx: r["only"],
            params=("provider", "variant"),
        ),
    ),
    output="fit",
)


# --------------------------------------------------------------------------- the HF job adapter (cycle 3a)
# What the HF job modules read of this model (spec 4.2): its registry spec, moved from scripts/hf_jobs/registry.py.
# It has no head-to-head scorer, no eval and no adopt loader (it had none before cycle 3a), and it stays blocked
# (`databricks_blocked=True`) until its real cohort source lands (cycle 3b).
ADAPTER = TrainerAdapter(
    spec=TrainerSpec(
        name="gk_retention",
        module="scripts.train_gk_retention",
        extras=(),
        base_args=(),
        builds=(VariantBuild("default", (), "xtgk/_retention_weights/default", "model"),),
        primary_metric="ece",
        metric_direction="lower_better",
        delta=0.01,
        databricks_blocked=True,
        pipeline="scripts.train_gk_retention",
    ),
    scorer=None,
    synthetic_bundle=None,
    public_eval=None,
    owner_eval=None,
    rows_eval=None,
    feature_set_eval=False,
    model_class=None,
    integrity_family=False,
    campaign_params=None,
    card_rows=None,
)

if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
