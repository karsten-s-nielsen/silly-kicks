"""Train the GK-distribution retention model (rho) for xT-GK v2 (ADR-036 Part 3).

Structured like the house per-variant distribution trainers, but the label is retains() (NOT
completion) and EVERY shipped variant is calibration-gated (ece<=0.10 AND |reliability_slope-1|<=0.25).
GS(WC2022) 'default' + SkillCorner variant via the same GS-transfer-or-bundle decision.

ADR-128 stage contract: ``cohort`` (one unit per match: the actions and the frames of the staged dataset, ``--dataset``
-> the training rows) -> ``cv`` (one unit: the GroupKFold-by-match out-of-fold forecasts) -> ``fit`` (one unit: the
calibration gate, the final fit and the bundle FileSet). The uniform CLI comes from ``scripts._stages.main``;
``--run-all --out <DIR>`` writes the four bundle files (``model.json``, ``SHA256SUMS``, ``metrics.json``,
``MODEL_CARD.md``) into ``<DIR>``. A failed calibration gate writes no bundle (the run exits 3).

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

from scripts._driver_sources import StagedRef, dataset_dir, read_dataset_parquet, staged_flat_refs
from scripts._stages import FileSet, ItemStage, Param, Pipeline, Stage, combine_frames, main
from scripts._time_sources import only_named_times, record_unit, time_source_metrics, unit_counts
from scripts.hf_jobs.headtohead import EvalDataUnavailableError, _fold_frame, _synthetic_feature_frame
from scripts.hf_jobs.registry import TrainerAdapter, TrainerSpec, VariantBuild, estimates_line
from silly_kicks.calibration_metrics import ece, reliability_slope
from silly_kicks.xtgk import GkRetentionModel, gk_retention_cohort, prepare_gk_retention_training_data

#: The marks of ``time_source`` whose actions this trainer learns from (``scripts/_time_sources.py``).
TIME_SOURCES = ("event", "derived", "kick", "reception", "elastic", "kick_estimated")
#: What the fit does with an estimated position (``TrainerAdapter.estimated_positions``): the pressure reads each. The
#: place of a goal kick reads a seen keeper alone.
ESTIMATED_POSITIONS = {"keeper": "learned", "outfield": "learned", "ball": "learned"}
_ECE_MAX = 0.10
_SLOPE_TOL = 0.25


def calibration_gate(y: np.ndarray, oof: np.ndarray) -> tuple[bool, dict]:
    e = ece(y, oof)
    s = reliability_slope(y, oof)
    gates = {"ece_within_max": bool(e <= _ECE_MAX), "slope_within_tol": bool(abs(s - 1.0) <= _SLOPE_TOL)}  # NaN fails
    metrics = {"ece": e, "reliability_slope": s, "ece_max": _ECE_MAX, "slope_tol": _SLOPE_TOL}
    return all(gates.values()), {**metrics, "acceptance": gates}  # adopt certifies a refit by these (ADR-130)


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
    """The out-of-fold calibration gate failed: no bundle is written (ADR-036 Part 3)."""


_PARAMS = (
    Param("dataset", str, required=True, help="the staged dataset: the actions and the frames of each match"),
    Param("provider", str, required=True, help="the provider recorded in the model and its card"),
    Param("variant", str, required=True, help="the shipped variant (default|skillcorner)"),
)


def _refs(ctx) -> list[StagedRef]:
    return [r for r in staged_flat_refs(ctx.data_root, ctx.params["dataset"]) if r.provider == ctx.params["provider"]]


def _load(ref, ctx) -> tuple[pd.DataFrame, pd.DataFrame]:
    root = dataset_dir(ctx.data_root, ctx.params["dataset"])
    return read_dataset_parquet(root / ref.files[1]), read_dataset_parquet(root / ref.files[0])


def _cohort_work(item, ctx) -> pd.DataFrame:
    """The training rows of one match: the features, the label ``_y`` and the match ``_group``. An action whose time
    source the trainer does not name has no time, for the fit and for the owner evaluation."""
    actions, frames = item
    actions, by_mark = only_named_times(actions, TIME_SOURCES, provider=str(frames["source_provider"].iloc[0]))
    cohort = gk_retention_cohort(actions, frames)
    X, y, groups, left_out = prepare_gk_retention_training_data(cohort, return_left_out=True)
    record_unit(by_mark, left_out)
    return X.assign(_y=y, _group=groups)


def _cohort_reduce(results, ctx) -> pd.DataFrame:
    return combine_frames([r for _, r in sorted(results.items()) if r is not None and len(r)], ids=("_group",))


def _rows(ctx) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rows = ctx.upstream("cohort")
    return rows.drop(columns=["_y", "_group"]), rows["_y"].to_numpy(dtype=int), rows["_group"].to_numpy()


def _cv_work(key, ctx) -> pd.DataFrame:
    """The GroupKFold-by-match out-of-fold forecasts (``cross_val_oof``), in row order."""
    X, y, groups = _rows(ctx)
    return pd.DataFrame({"oof": cross_val_oof(X, y, groups)})


def _model_card(variant: str, provider: str, n_games: int, n_rows: int, auc: float, metrics: dict) -> str:
    left_out = metrics["n_rows_left_out"]
    return (
        f"# GK retention (rho) model -- variant `{variant}`\n\n"
        f"P(retain | GK distribution) for xT-GK v2 (ADR-036 Part 3). Logistic, pure-numpy serve.\n\n"
        f"- Provider: **{provider}** ({n_games} matches, {n_rows} GK-distribution actions)\n"
        f"- Label: `retains(window_seconds=10)` (truncated windows excluded)\n"
        f"- Left out because an action has no time: {left_out.get('time', 0)} distributions with no time of their own, "
        f"{left_out.get('label', 0)} with an open label\n"
        f"- 8 features of the library's actions and frames (geometry + `pressure_on_actor__bekkers_pi`)\n"
        f"- {estimates_line(metrics['estimated_positions'])}\n"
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
    metrics |= time_source_metrics(ctx, "cohort", TIME_SOURCES, ESTIMATED_POSITIONS)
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
        ItemStage(
            name="cohort",
            refs=_refs,
            key=lambda ref: ref.stem,
            load=_load,
            work=_cohort_work,
            counters=lambda _item, _frame: unit_counts(),
            reduce=_cohort_reduce,
            params=("provider",),
            declare=lambda _params: {"time_sources": list(TIME_SOURCES)},
            uses_dataset=True,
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
# What the HF job modules read of this model (spec 4.2): its registry spec, its head-to-head scorer and eval, and the
# public class that loads its artifact.
def _score_gk_retention(committed_dir: Path, fresh_dir: Path, bundle: dict) -> dict:
    """The calibration error of both models on the same rows: those of the fresh model's own provider."""
    te = _fold_frame(bundle)
    fresh = GkRetentionModel.load(fresh_dir)
    te = te[np.isin(np.asarray(bundle["provider"])[te], fresh.provider_list)]
    feats, y = bundle["features"].iloc[te], np.asarray(bundle["y"])[te]
    models = {"committed": GkRetentionModel.load(committed_dir), "fresh": fresh}
    return {f"{tag}_ece": ece(y, model.predict_proba(feats)) for tag, model in models.items()}


def _owner_eval_gk_retention(shards, home, actions_dir) -> dict:
    parts = []
    for f in shards:
        item = read_dataset_parquet(actions_dir / f.name), read_dataset_parquet(f)
        parts.append(_cohort_work(item, None).assign(_provider=f.name.partition("__")[0]))
    rows = combine_frames(parts, ids=("_group",)) if parts else pd.DataFrame()
    if rows.empty:
        raise EvalDataUnavailableError("gk_retention: no shard has a distribution of a keeper")
    y, groups, provider = (rows.pop(c).to_numpy() for c in ("_y", "_group", "_provider"))
    return {"features": rows, "y": y, "groups": groups, "provider": provider}


def _synthetic_bundle_gk_retention(committed_dir: Path) -> dict:
    """A tiny in-shape eval bundle for the head-to-head feasibility test: NOT real data, test only."""
    feats = _synthetic_feature_frame(committed_dir, 16, GkRetentionModel.load)
    provider = np.repeat(GkRetentionModel.load(committed_dir).provider_list, 16)
    return {"features": feats, "y": np.arange(16) % 2, "groups": np.arange(16) % 4, "provider": provider}


ADAPTER = TrainerAdapter(
    spec=TrainerSpec(
        name="gk_retention",
        module="scripts.train_gk_retention",
        extras=(),
        base_args=(),
        builds=tuple(
            VariantBuild(v, ("--provider", p, "--variant", v), f"xtgk/_retention_weights/{v}", "")
            for v, p in (("default", "gradientsports"), ("skillcorner", "skillcorner"))
        ),
        cv_metric="ece",
        primary_metric="ece",
        metric_direction="lower_better",
        delta=0.01,
        pipeline="scripts.train_gk_retention",
    ),
    scorer=_score_gk_retention,
    synthetic_bundle=_synthetic_bundle_gk_retention,
    public_eval=None,
    owner_eval=_owner_eval_gk_retention,
    rows_eval=None,
    feature_set_eval=False,
    model_class="silly_kicks.xtgk:GkRetentionModel",
    bundle_classes=None,
    integrity_family=False,
    campaign_params=None,
    card_rows=None,
    time_sources=TIME_SOURCES,
    estimated_positions=ESTIMATED_POSITIONS,
)

if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
