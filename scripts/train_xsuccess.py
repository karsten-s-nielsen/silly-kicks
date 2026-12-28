"""Trainer: bundle the default XSuccessModel weights (TF-61).

Fits ``silly_kicks.xsuccess.XSuccessModel`` (END-BLIND, calibrated XGBoost) on the PUBLIC StatsBomb open-data
corpus. An ADR-128 pipeline (HFU spec 15.5a): ``refs`` -> ``extract`` (one store-cached unit per match: its real
on-ball rows) -> ``hpo`` (the Optuna study, its folds on the InnerPool) -> ``fit`` (36 units, one xgboost fit
each: the final fit and the GroupKFold-by-match folds with their calibration splits; the reduce gives the
out-of-fold metrics, the pickle-free booster-JSON + metadata + SHA256SUMS bundle and the card).
``python -m scripts.train_xsuccess --run-all --store <STORE> --all-competitions --hpo-trials 30 --out <DIR>``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import silly_kicks.spadl.config as spadlconfig
from scripts import _open_data_stages as od
from scripts._sb_open_data import STATSBOMB_CREDIT
from scripts._stages import FileSet, ItemStage, Param, Pipeline, Stage, main
from scripts.hf_jobs.headtohead import _public_actions, ece
from scripts.hf_jobs.registry import TrainerAdapter, TrainerSpec, VariantBuild
from silly_kicks.xsuccess import XSUCCESS_TRAINING as XS

#: The columns one match's on-ball-row shard carries (the fit corpus for that match). END-BLIND:
#: no end_x/end_y (xSuccess never reads the realized end). ``non_action`` rows are dropped here.
_SHARD_COLUMNS = ["game_id", "period_id", "type_id", "result_id", "bodypart_id", "start_x", "start_y", "time_seconds"]
_SHARD_SCHEMA_VERSION = "xsuccess-shard-2"


def onball_rows_for_match(actions: pd.DataFrame, match_id: object) -> pd.DataFrame:
    """The real on-ball rows for one match -- its fit shard (pure). ``non_action`` dropped."""
    non_action = spadlconfig.actiontype_id["non_action"]
    p = actions[actions["type_id"] != non_action]
    out = p[["period_id", "type_id", "result_id", "bodypart_id", "start_x", "start_y", "time_seconds"]].copy()
    out.insert(0, "game_id", str(match_id))
    return out.reset_index(drop=True)


def _cv_splits(pooled: pd.DataFrame) -> tuple[np.ndarray, list]:
    """The labels and the GroupKFold-by-match folds (none for fewer than 2 matches)."""
    return XS.match_folds(pooled)


_oof_metrics = XS.oof_metrics  # the oracle of the `fit` stage reads it here


def _hpo_params(pooled: pd.DataFrame, n_trials: int, *, pool=None) -> dict | None:
    """Optional Optuna HPO over XGBoost params via the ruthless CachedObjective (ADR-009). With an InnerPool of
    more than one worker, each trial's CV folds run in parallel (HFU spec 15.7); the result equals the serial one."""
    if n_trials <= 0:
        return None
    import tempfile

    import optuna

    obj = XS.objective_class()(fold={"corpus": [XS.study_arrays(pooled)]})
    inv = obj.prepare()

    def _optuna_objective(trial):
        from ruthless.result import Candidate

        params = XS.search_space(trial)
        return obj.evaluate_patch(inv, Candidate(id=str(trial.number), params=params), fold_map=fold_map)["logloss"]

    from scripts._study_shared import TrialPrinter

    printer = TrialPrinter("xsuccess", n_trials, metric="logloss")  # one line per trial (launch-4 finding F21)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:  # the children map files from here
        fold_map = _fold_map(pool, inv, Path(tmp)) if pool is not None and pool.workers > 1 else None
        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(_optuna_objective, n_trials=n_trials, callbacks=[printer.optuna_callback])
    return study.best_params


#: Per InnerPool child: the memory-mapped invariant and the fold plan, loaded once (keyed by path).
_FOLD_DATA: dict = {}


def _fold_task(x_path: str, y_path: str, plan_path: str, fold_i: int, params: dict):
    """One CV fold of one HPO trial in an InnerPool child (module-level: pickled by reference); nothing large is
    pickled: the child maps ``X``/``y`` and the fold plan from the job-local files once."""
    key = (x_path, y_path, plan_path)
    if key not in _FOLD_DATA:
        z = np.load(plan_path)  # positional: arr_{2i} = fold i's train rows, arr_{2i+1} = its test rows
        folds = [(z[f"arr_{2 * i}"], z[f"arr_{2 * i + 1}"]) for i in range(len(z.files) // 2)]
        _FOLD_DATA.clear()
        _FOLD_DATA[key] = (np.load(x_path, mmap_mode="r"), np.load(y_path), folds)
    X, y, folds = _FOLD_DATA[key]
    tr, te = folds[fold_i]
    return XS.eval_fold(X, y, tr, te, params)


def _fold_map(pool, inv, work: Path):
    """Write the invariant and the fold plan once; map each trial's folds on ``pool``, back in fold order."""
    from scripts._stages import int_key, ordered_values

    splits = XS.cv_fold_plan(inv.y, inv.groups)
    x_path, y_path, plan_path = work / "X.npy", work / "y.npy", work / "plan.npz"
    np.save(x_path, inv.X)
    np.save(y_path, inv.y)
    np.savez(plan_path, *[a for tr, te in splits for a in (tr, te)])
    paths = (str(x_path), str(y_path), str(plan_path))

    def fold_map(params: dict) -> list:
        items = {int_key(i): (*paths, i, params) for i in range(len(splits))}
        return ordered_values(pool.map_keyed(_fold_task, items))

    return fold_map


def render_model_card(metrics: dict) -> str:
    auc = float(metrics.get("auc", float("nan")))
    brier = float(metrics.get("brier", float("nan")))
    base = float(metrics.get("base_rate", float("nan")))
    commit = metrics.get("training_commit", "?")
    providers = metrics.get("providers", "?")
    n_rows = metrics.get("n_rows", "?")
    n_matches = metrics.get("n_matches", "?")
    digest = metrics.get("corpus_match_ids_sha256")  # the corpus identity verify checks (HFU spec 14.13)
    identity = f"\nCorpus identity: {metrics.get('corpus_n_matches')} matches, sha256 {digest}." if digest else ""
    return f"""# xSuccess model -- `default` variant (TF-61)

**What it is.** An event-only, END-BLIND action-completion probability `P(success | pre-action
context)` over ALL on-ball action types, from Paul/Klemp/Memmert 2025 ("Beyond Outcome Bias").
Calibrated XGBoost; xgboost + isotonic at fit, xgboost + pure-numpy isotonic at serve (no runtime
sklearn). Loaded via `silly_kicks.xsuccess.XSuccessModel.bundled()`. Consumed by
`VAEP.rate_adjusted` to remove outcome bias.

**END-BLIND (correctness, not a caveat).** Features use only start-anchored geometry + type +
bodypart + time -- NEVER the realized action end. For a failed action the SPADL end IS the outcome
(the interception/death point), so an end-using completion model would be a postdiction that
re-injects the very bias VAEP_adjusted removes. Guarded by an end-location invariance test.

**Label construct.** SPADL `result_id == success`. All on-ball action types retained (some are
structurally one-sided, e.g. clearance/bad_touch; the model learns their base rate).

**Training corpus + metrics.** {n_matches} match(es) from `{providers}` ({n_rows} on-ball rows).
GroupKFold-by-match out-of-fold: AUC {auc:.3f}, Brier {brier:.3f} vs base rate {base:.3f}. Per-type
reliability + calibration-in-the-large in `metrics.json`.{identity}

**Missing-value policy.** A non-finite feature yields a NaN probability (never fabricated).

**Provenance.** `metrics.json` records `training_commit` ({commit}) and the tree state (clean for the
bundle). Pickle-free booster-JSON + metadata + SHA256 envelope with a feature contract + chirality
probe; `load()` is fail-closed (ADR-011/016/040/050). Every bundled model carries a card (ADR-088).
Attribution: Paul/Klemp/Memmert 2025; XGBoost (Chen & Guestrin 2016) -- see NOTICE.

{STATSBOMB_CREDIT}
"""


def _extract_reduce(results, ctx) -> pd.DataFrame:
    """The per-match on-ball rows in sorted key order (the legacy sorted shard glob)."""
    from scripts._stages import combine_frames

    frames = list(results.values())
    return combine_frames(frames, ids=("game_id",)) if frames else pd.DataFrame(columns=_SHARD_COLUMNS)


def _hpo_work(key, ctx) -> dict:
    """The HPO study on the pooled rows (none for ``per_type_logistic`` or 0 trials); the folds on ``ctx.pool``."""
    pooled, n_trials = ctx.upstream("extract"), ctx.params["hpo_trials"]
    best = _hpo_params(pooled, n_trials, pool=ctx.pool) if ctx.params["family"] == "xgboost" else None
    return {"best_params": best}


#: The unit grid of the `fit` stage (HFU fit-units spec 3.2): one xgboost fit per unit (`XSuccessTraining`).
FIT_UNITS: tuple[str, ...] = XS.fit_units
#: The result of a unit that does not exist for the input: a fold beyond the fold count, a calibration split
#: beyond the fit's split count, and every calibration unit of a family without calibration.
ABSENT: dict = {"absent": True}


def fit_unit(pooled: pd.DataFrame, key: str, *, family: str, params: dict | None):
    """One `fit` unit ``<fit>-<part>`` over the folds `_cv_splits(pooled)` (`XSuccessTraining.fit_unit`): a frame,
    a `FileSet` for ``final-main``, or `ABSENT`."""
    out = XS.fit_unit(pooled, key, family=family, params=params, splits=_cv_splits(pooled)[1])
    if out is None:
        return dict(ABSENT)
    return FileSet(out) if isinstance(out, dict) else out


def fit_reduce(pooled: pd.DataFrame, results, *, family: str, params: dict | None) -> tuple[dict, dict, str]:
    """The out-of-fold metrics, the model files and the feature set from the 36 unit results
    (`XSuccessTraining.fit_reduce`), over the folds `_cv_splits(pooled)`. It never loads a booster."""
    y, splits = _cv_splits(pooled)
    files = {k: (v.files if isinstance(v, FileSet) else v) for k, v in results.items()}
    return XS.fit_reduce(pooled, files, family=family, params=params, y=y, splits=splits)


def _pooled(ctx) -> pd.DataFrame:
    pooled = ctx.upstream("extract")
    if not len(pooled):
        raise SystemExit("no on-ball rows collected from the corpus; nothing to fit")
    return pooled


def _fit_unit_work(key, ctx):
    """One xgboost fit of the `fit` stage (`fit_unit`) at the study's best parameters."""
    return fit_unit(_pooled(ctx), key, family=ctx.params["family"], params=ctx.upstream("hpo")["best_params"])


def _fit_reduce(results, ctx):
    """The bundle (model, metadata, card, metrics) from the 36 unit results (`fit_reduce`)."""
    from scripts._corpus_identity import open_data_identity

    pooled, family = _pooled(ctx), ctx.params["family"]
    best = ctx.upstream("hpo")["best_params"]
    metrics, files, feature_set = fit_reduce(pooled, results, family=family, params=best)
    # The bundled metadata.json carries the training provenance (spec S5.5, ADR-052/056); it is not in SHA256SUMS.
    meta = json.loads(files["metadata.json"])
    meta |= {"training_commit": ctx.prov["commit"], "run_tree_dirty": ctx.prov["dirty"]}
    files["metadata.json"] = (json.dumps(meta, indent=2) + "\n").encode("utf-8")
    refs = ctx.upstream("refs")
    out = {
        **metrics,
        "acceptance": od.acceptance(metrics),
        "n_rows": len(pooled),
        "n_matches": int(pooled["game_id"].nunique()),
        "providers": "statsbomb-open " + ", ".join(f"(comp {c}, season {s})" for c, s in refs["competitions"]),
        "hpo_trials": ctx.params["hpo_trials"],
        **open_data_identity([r["match_id"] for r in refs["refs"]]),  # verify compares it with the lock (14.3)
        "hpo_best_params": best,
        "feature_set": feature_set,
        "training_commit": ctx.prov["commit"],
        "run_tree_dirty": ctx.prov["dirty"],
        "run_tree_state": ctx.prov.get("tree_state"),
        **od.pass_fields(ctx),
    }
    files["MODEL_CARD.md"] = render_model_card(out).encode("utf-8")
    files["metrics.json"] = json.dumps(out, indent=2, default=str).encode("utf-8")
    print(json.dumps(out, indent=2, default=str))
    return FileSet(files)


PIPELINE = Pipeline(
    name="xsuccess",
    module="scripts.train_xsuccess",
    params=(
        *od.PARAMS,
        Param("hpo_trials", int, 0, help="Optuna HPO trials (0 = default params)"),
        Param("family", str, "xgboost", help="xgboost (default) or the per_type_logistic fallback (spec S5.4)"),
    ),
    stages=(
        Stage(
            name="refs",
            units=lambda ctx: ["only"],
            work=od.refs_work,
            reduce=lambda r, ctx: r["only"],
            params=od.REFS_PARAMS,
            uses_dataset=True,
            dataset_files=lambda ctx: (),  # open data from the snapshot: no dataset file
        ),
        ItemStage(
            name="extract",
            refs=od.extract_refs,
            key=lambda ref: ref.key,
            load=od.load_open_match,
            work=lambda lm, ctx: onball_rows_for_match(lm.actions, lm.match_id),
            needs=("refs",),
            reduce=_extract_reduce,
            declare=lambda p: {
                "model": "XSuccessModel",
                "schema": _SHARD_SCHEMA_VERSION,
                "feature_names": list(XS.feature_names),
            },
            cross_commit_version="xsuccess-shard-2",
            uses_dataset=True,
        ),
        Stage(
            name="hpo",
            units=lambda ctx: ["only"],
            work=_hpo_work,
            needs=("extract",),
            reduce=lambda r, ctx: r["only"],
            params=("hpo_trials", "family"),
            inner_parallel=True,  # each trial's 5 CV folds on the InnerPool (HFU spec 15.7)
            inner_width=5,
            timeout_s=14400,  # ~2x the projected 30-trial average (spec 15.7)
        ),
        Stage(  # 36 units: one xgboost fit each (HFU fit-units spec 3.2); the reduce assembles the bundle
            name="fit",
            units=lambda ctx: list(FIT_UNITS),
            work=_fit_unit_work,
            needs=("refs", "extract", "hpo"),
            reduce=_fit_reduce,
            params=("family",),
        ),
    ),
    output="fit",
)


# --------------------------------------------------------------------------- the HF job adapter (cycle 3a)
# What the HF job modules read of this model (spec 4.2): its registry spec, its head-to-head scorer and evals,
# and the public class that loads its artifact. Moved from scripts/hf_jobs/registry.py, headtohead.py and adopt.py.
def _score_xsuccess(committed_dir: Path, fresh_dir: Path, bundle: dict) -> dict:
    from silly_kicks.xsuccess import XSuccessModel

    actions, y = bundle["actions"], np.asarray(bundle["y"], dtype=float)
    out = {}
    for tag, d in (("committed", committed_dir), ("fresh", fresh_dir)):
        m = XSuccessModel.load(d)
        p = np.asarray(m.predict_success(actions), dtype=float)
        mask = np.isfinite(p)
        out[f"{tag}_ece"] = ece(y[mask], p[mask]) if mask.any() else float("nan")
    return out


def _public_eval_xsuccess() -> dict:  # pragma: no cover - needs statsbombpy + scripts/ (DGX/P1)
    import silly_kicks.spadl.config as spadlconfig

    acts = _public_actions()
    return {"actions": acts, "y": (acts["result_id"] == spadlconfig.result_id["success"]).to_numpy(dtype=float)}


def _synthetic_bundle_xsuccess(committed_dir: Path) -> dict:
    """A tiny in-shape eval bundle for the head-to-head feasibility test: NOT real data, test only."""
    import silly_kicks.spadl.config as spadlconfig

    k = 8
    return {
        "actions": pd.DataFrame(
            {
                "type_id": [spadlconfig.actiontype_id["pass"]] * k,
                "result_id": [spadlconfig.result_id["success"]] * k,
                "bodypart_id": [spadlconfig.bodypart_id["foot"]] * k,
                "start_x": np.linspace(20, 80, k),
                "start_y": np.linspace(10, 60, k),
                "time_seconds": np.linspace(0, 2700, k),
                "period_id": [1] * k,
            }
        ),
        "y": (np.arange(k) % 2),
    }


ADAPTER = TrainerAdapter(
    spec=TrainerSpec(
        name="xsuccess",
        module="scripts.train_xsuccess",
        extras=("statsbombpy",),
        # The committed recipe (HFU spec 14.2, F7): the whole public open-data corpus, 30 HPO trials.
        base_args=("--all-competitions", "--hpo-trials", "30"),
        builds=(VariantBuild("default", (), "xsuccess/weights", ""),),
        certification="public",
        pipeline="scripts.train_xsuccess",  # ADR-128 pipeline (HFU spec 15.5a)
        primary_metric="ece",
        metric_direction="lower_better",
        delta=0.01,
        cv_metric="brier",
    ),
    scorer=_score_xsuccess,
    synthetic_bundle=_synthetic_bundle_xsuccess,
    public_eval=_public_eval_xsuccess,
    owner_eval=None,
    rows_eval=None,
    feature_set_eval=False,
    model_class="silly_kicks.xsuccess:XSuccessModel",
    bundle_classes=None,
    integrity_family=False,
    campaign_params=None,
    card_rows=None,
    time_sources=None,
    estimated_positions=None,
)

if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
