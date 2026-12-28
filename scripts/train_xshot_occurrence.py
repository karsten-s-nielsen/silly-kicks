#!/usr/bin/env python
"""Train the xShotOccurrence (xS) model (TF-16 weights run, PR-S80).

Usage (ADR-128 stage contract; the uniform CLI from ``scripts._stages.main``)::

    python -m scripts.train_xshot_occurrence --dataset tc3 --arms-json '<launcher payload>' \
        --store <DIR> --data-root <DATA> --run-all --out <BUNDLE_DIR>

Pipeline: ``extract[match]`` (an ``ItemStage`` over the staged flat dataset: frames + the ``_actions`` shot
rows) -> ``prep`` (the study inputs + the ``--arms-json`` candidate masks) -> ``study[tag]`` (nested HPO;
each trial's CV folds run on the InnerPool) -> ``cv[arm, fold]`` -> ``select`` -> ``fit`` -> ``assemble``.

Given both arms (public + sc_extended; ADR-132) it runs the common-public-held-out PAIRED data-effect comparison
over the TWO candidates with NESTED HPO -- each candidate re-tuned per outer fold with that fold's public games
excluded (spec 4.1, reviewer M4) -- then selects the shipped corpus via the registered two-arm rule
(scripts/_paired.py). Computes FAIL-CLOSED acceptance gates (spec S3, N3) and
writes a pickle-free artifact ONLY if the gates pass. Quality numbers in metrics.json are CV/protocol
estimates, not the shipped all-data fit (N7).

Requires: silly-kicks[train,xgboost].
"""

from __future__ import annotations

import functools
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, so `from scripts._X` resolves

from scripts import _two_arm_trainer as _tat
from scripts._stages import ItemStage, Param, Pipeline, Stage, main
from scripts._time_sources import actions_by_mark, only_named_times, record_unit
from scripts._two_arm_trainer import AcceptanceGatesFailedError as AcceptanceGatesFailedError
from scripts._two_arm_trainer import (
    _build_candidate_masks,
    _cv_units,
    _extract_reduce,
    _mid_of,
    _prep_reduce,
    _public_folds,
    _source_key,
)
from scripts.hf_jobs.headtohead import _fold_frame, _synthetic_feature_frame, pr_auc
from scripts.hf_jobs.registry import TrainerAdapter, TrainerSpec, VariantBuild
from silly_kicks.tracking import XSHOT_TRAINING

sys.stdout.reconfigure(line_buffering=True)  # type: ignore[union-attr]


#: The four per-row arrays `_extract` returns alongside the feature matrix, carried as COLUMNS so
#: one match is one tidy shard. Underscore-prefixed and collision-checked below: a feature named
#: `_y` would be silently overwritten, and the model would train on the label.
_SIDE_COLS = ("_y", "_group", "_provider", "_match_id")


#: The gate-fold plan and combine live in the library (``XSHOT_TRAINING``); the tests read these names.
_cv_metrics_plan = XSHOT_TRAINING.gate_fold_plan
_cv_metrics_combine = XSHOT_TRAINING.gate_combine


def _cv_metrics_fold(X, y, fold_i, tr, te, params, negative_subsample=None, seed=42, *, return_oof=False):
    """One gate fold (``XSHOT_TRAINING.gate_fold``), with this trainer's positional ``negative_subsample, seed``."""
    return XSHOT_TRAINING.gate_fold(
        X, y, fold_i, tr, te, params, seed=seed, negative_subsample=negative_subsample, return_oof=return_oof
    )


def _cv_metrics(X, y, groups, params, *, negative_subsample=None, seed=42, providers=None) -> dict:
    return _tat.cv_metrics(
        SPEC.training, X, y, groups, params, negative_subsample=negative_subsample, seed=seed, providers=providers
    )


# ---- ADR-128 stage contract --------------------------------------------------------------------------
#
# extract[match] -> prep (one unit: the study inputs) -> study[tag] (inner_parallel: a trial's CV folds run
# on the InnerPool, ruling 4) -> cv[arm, fold] -> select (the ship decision) -> fit (gates + the final fit)
# -> assemble (one unit, the bundle). Every stage single-sources the legacy computation it replaced.
# A legacy line reference (`:N-M`) points at this file at `cd2ebcb`, the last version before the contract.

#: Decision R1 (spec 5.3), DECIDED by measurement (tests/scripts/test_study_resume_r1.py, 2026-10-18): a
#: study whose store is resumed after an interruption does NOT reproduce the uninterrupted study (ruthless
#: 0.7.0: 3 + 3 resumed trials returned the 3-trial best, not the 6-trial one). So the store lives in a
#: unit-local temp dir and an interrupted study unit restarts from trial 0 (its ledger shows attempt > 1).
STUDY_RESUME = False


#: What differs from the other trainer; the shared stages live in `scripts/_two_arm_trainer.py`.
SPEC = _tat.TwoArmSpec(
    name="train_xshot_occurrence",
    prefix="xshot",
    artifact="xshot_occurrence_v1",
    training=XSHOT_TRAINING,
    study_resume=STUDY_RESUME,
    extractor="prepare_xshot_training_data",
    region_flag="attacking_third_only",
    extra_metrics=None,
    time_sources=("event", "derived", "kick", "reception", "elastic", "kick_estimated"),
    estimated_positions=dict.fromkeys(("keeper", "outfield", "ball"), "learned"),
)


def _hpo_once(*args, **kwargs):
    return _tat.hpo_once(SPEC, *args, **kwargs)


def _fit_study_for_test(X, y, groups, tag, n_trials, seed=42):
    return _tat.fit_study_for_test(SPEC, X, y, groups, tag, n_trials, seed=seed)


def _paired_data_effect(*args, **kwargs):
    return _tat.paired_data_effect(SPEC, *args, **kwargs)


def _inputs(ctx):
    return _tat.inputs(SPEC, ctx)


def _study_rows(inp, tag: str) -> np.ndarray:
    return _tat.study_rows(SPEC, inp, tag)


def _study_work(tag, ctx) -> dict:
    return _tat.study_work(SPEC, tag, ctx)


def _select_work(key, ctx) -> dict:
    return _tat.select_work(SPEC, key, ctx)


def _fit_work(key, ctx):
    return _tat.fit_work(SPEC, key, ctx)


_PARAMS = (
    Param("dataset", str, None, required=True, help="the staged flat dataset (shards/<gen>/ + _actions/)"),
    Param(
        "arms_json",
        str,
        None,
        required=True,
        help="JSON {arms: {name: [in-job match key, ...]}, ship_order: [...]} of candidate-arm memberships, "
        "computed OFF-HF by the launcher from the public/owner taxonomy (ADR-123 Amendment B). The job applies "
        "it mechanically (np.isin) with NO public/private concept of its own.",
    ),
    Param("n_trials", int, 50),
    Param("horizon_seconds", float, 1.0),
    Param(
        "negative_subsample",
        float,
        None,
        help="Thin this fraction of negatives in TRAIN folds only (never eval), for wall-clock/memory "
        "control on very large corpora. Default OFF -- the maintainer run uses the full true balance.",
    ),
    Param("seed", int, 42, help="Seed for --negative-subsample (deterministic)."),
    Param(
        "feature_set",
        str,
        "faithful",
        choices=("faithful", "position_only"),
        help="'faithful' (velocity-bearing, 27 feats) or 'position_only' (velocity dropped, 26 feats) "
        "for a model that scores on velocity-less SB360 freeze frames.",
    ),
)


def _extract_declare(p) -> dict:
    return _tat.extract_declare(SPEC, p)


class _PergameRef(NamedTuple):
    """A staged flat unit seen as the legacy per-game item. ``(prov, mid)`` is the legacy `_source_key`:
    the shard's ``source_provider`` and the repackaged ``{provider}-{game}`` directory name, so unit keys
    and the in-job arm match keys stay byte-identical to the 4.138.0 runs."""

    prov: str
    mid: str
    stem: str
    files: tuple[str, ...]


def _extract_refs(ctx) -> list[_PergameRef]:
    from scripts._driver_sources import staged_flat_refs
    from scripts.hf_jobs.datasets import pergame_name

    refs = staged_flat_refs(ctx.data_root, ctx.params["dataset"])
    return [_PergameRef(r.source_provider, pergame_name(r.provider, r.game), r.stem, r.files) for r in refs]


def _extract_load(ref: _PergameRef, ctx):
    """``(prov, mid, actions, frames, home)``: the whole ``_actions`` shard of the unit, because an action beside a
    shot with no time bounds its time; home = the first non-null ``team_id`` of the frames (the legacy rule). An
    action whose time source the trainer does not name has no time."""
    from scripts._driver_sources import dataset_dir, read_dataset_parquet

    root = dataset_dir(ctx.data_root, ctx.params["dataset"])
    frames = read_dataset_parquet(root / ref.files[0])
    XSHOT_TRAINING.require_stoppage_state(frames, ref.prov)  # ADR-130: fail closed on a dataset staged without it
    apath = root / ref.files[1]
    actions = pd.DataFrame(columns=["type_id"])
    if apath.exists():
        actions, _ = only_named_times(read_dataset_parquet(apath), SPEC.time_sources, provider=ref.prov)
    return ref.prov, ref.mid, actions, frames, frames["team_id"].dropna().iloc[0]


def _extract_work(item, ctx) -> pd.DataFrame | None:
    """One match -> its tidy feature rows + the four side columns (the legacy `_extract._work`), or None
    ("ran, produced no usable row")."""
    collision = set(_SIDE_COLS) & set(XSHOT_TRAINING.feature_names["faithful"])
    if collision:
        raise ValueError(f"side columns {sorted(collision)} collide with feature names")
    prov, mid, actions, frames, home = item
    from scripts._study_shared import stoppage_side_columns
    from silly_kicks.spadl import config as spc

    shots = actions[actions["type_id"].isin([spc.actiontype_id[t] for t in XSHOT_TRAINING.default_action_types])]
    side = stoppage_side_columns(
        frames,
        horizon_seconds=ctx.params["horizon_seconds"],
        label_times=shots.reindex(columns=["period_id", "time_seconds"]),
    )
    X, y, groups, left_out = XSHOT_TRAINING.prepare_training_data(
        frames,
        actions,
        home_team_id=home,
        feature_set=ctx.params["feature_set"],
        horizon_seconds=ctx.params["horizon_seconds"],
        attacking_third_only=True,
        carrier_params=XSHOT_TRAINING.carrier_params,  # 4.7.0 values; shared constant (anti-drift)
        return_left_out=True,
    )
    record_unit(actions_by_mark(actions), left_out)
    if not len(X):
        return None
    return X.assign(
        _y=np.asarray(y, int),
        _group=np.asarray(groups),
        _provider=str(prov),
        _match_id=str(mid),  # per-row match id (the arm key)
        **side,  # ADR-130: the match's stoppage counts
    )


def _feature_names(feature_set: str) -> list[str]:
    return list(XSHOT_TRAINING.feature_names["position_only" if feature_set == "position_only" else "faithful"])


def _cv_n_splits(groups) -> int:
    """`_cv_metrics_plan`'s fold count for an arm's rows (the legacy ``max(2, min(5, n_games))``)."""
    return max(2, min(5, len(np.unique(groups))))


def _prep_work(key, ctx):
    """The study inputs (legacy main `:844-906`): X/y/groups/providers/match_ids, the arm masks from the
    ``--arms-json`` parameter, ``run_paired``, the D21 objective inputs -- persisted ONCE as a FileSet."""
    import tempfile

    from scripts._paired import is_paired, refuse_retired_arms
    from scripts._stages import FileSet
    from scripts._study_shared import persist_study_inputs, stoppage_block, study_tags
    from scripts.hf_jobs.arms import match_key, parse_arms

    p = ctx.params
    armspec = parse_arms(p["arms_json"])
    refuse_retired_arms(armspec.arms)  # ADR-132: `full` is retired
    combined = ctx.upstream("extract")
    X = combined[_feature_names(p["feature_set"])]
    y = combined["_y"].to_numpy(int)
    # game_id dtype can differ between providers -> normalize cross-provider groups to
    # str so np.unique / StratifiedGroupKFold can sort them (the model never uses game_id).
    groups = np.asarray(combined["_group"].to_numpy()).astype(str)
    providers = combined["_provider"].to_numpy()
    match_ids = combined["_match_id"].to_numpy()
    match_keys = np.array([match_key(str(pv), str(m)) for pv, m in zip(providers, match_ids, strict=True)])
    arms = _build_candidate_masks(match_keys, armspec)
    is_public = arms.get("public", np.zeros(len(match_keys), dtype=bool))
    run_paired = is_paired(arms)  # ADR-132: public + sc_extended
    objective_inputs = {
        "driver": "train_xshot_occurrence",
        "args": {k: v for k, v in p.items() if k not in {"dataset", "n_trials"}},
        "match_ids": sorted(map(str, match_ids.tolist())),
    }
    if run_paired:
        _, _, folds = _public_folds(X, y, groups, is_public)
        cv_arms = {name: _cv_n_splits(groups[mask]) for name, mask in sorted(arms.items())}
    else:
        folds = []
        cv_arms = {"single": _cv_n_splits(groups)}
    # ADR-131: plus one nested study per cv arm and gate fold ({arm}_gf{k}), for the cv stage's nested gate.
    tags = study_tags(list(arms), len(folds), cv_arms, run_paired=run_paired)
    config = {
        "n_trials": p["n_trials"],
        "negative_subsample": p["negative_subsample"],
        "seed": p["seed"],
        "feature_set": p["feature_set"],
        "horizon_seconds": p["horizon_seconds"],
        "run_paired": run_paired,
        "run_prov": {k: ctx.prov[k] for k in ("commit", "dirty", "tree_state")},
        "expect_variant": None,  # ADR-123 Amendment B: --expect-variant removed (pining-path preflight)
        "ship_order": list(armspec.ship_order),
        "objective_inputs": objective_inputs,
        "study_tags": tags,
        "cv_arms": cv_arms,
        # ADR-130: the stoppage rule and the per-provider counts, for metrics.json and the bundle's metadata.
        "stoppage": stoppage_block(combined),
    }
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "inputs"
        persist_study_inputs(
            root,
            X=X,
            y=y,
            groups=groups,
            providers=providers,
            match_ids=match_ids,
            is_public=is_public,
            config=config,
            arms=arms,
        )
        files = {q.relative_to(root).as_posix(): q.read_bytes() for q in sorted(root.rglob("*")) if q.is_file()}
    return FileSet(files)


def _cv_work(key, ctx):
    return _tat.cv_work(SPEC, key, ctx)


def _cv_reduce(results, ctx) -> dict:
    return _tat.cv_reduce(SPEC, results, ctx)


def _assemble_work(key, ctx):
    return _tat.assemble_work(SPEC, key, ctx)


PIPELINE = Pipeline(
    name="xshot_occurrence",
    module="scripts.train_xshot_occurrence",
    params=_PARAMS,
    stages=(
        ItemStage(
            name="extract",
            refs=_extract_refs,
            key=_source_key,
            load=_extract_load,
            work=_extract_work,
            counters=functools.partial(_tat.extract_counters, training=XSHOT_TRAINING),
            reduce=_extract_reduce,
            reduce_order=_mid_of,
            declare=_extract_declare,
            cross_commit_version="xshot-extract-2",  # ADR-130: the extract carries the stoppage gate
            uses_dataset=True,
            max_failures=0,  # the legacy raised on any failed match
        ),
        Stage(
            name="prep",
            units=lambda ctx: ["only"],
            work=_prep_work,
            needs=("extract",),
            reduce=_prep_reduce,
            params=("arms_json", "n_trials", "negative_subsample", "seed", "feature_set", "horizon_seconds"),
        ),
        Stage(
            name="study",
            units=lambda ctx: list(ctx.upstream("prep")["study_tags"]),
            work=_study_work,
            needs=("prep",),
            reduce=lambda r, ctx: dict(r),
            inner_parallel=True,
            inner_width=5,
        ),
        Stage(name="cv", units=_cv_units, work=_cv_work, needs=("prep", "study"), reduce=_cv_reduce),
        Stage(
            name="select",
            units=lambda ctx: ["only"],
            work=_select_work,
            needs=("prep", "study", "cv"),
            reduce=lambda r, ctx: r["only"],
        ),
        Stage(
            name="fit",
            units=lambda ctx: ["only"],
            work=_fit_work,
            needs=("prep", "select"),
            reduce=lambda r, ctx: r["only"],
        ),
        Stage(
            name="assemble",
            units=lambda ctx: ["only"],
            work=_assemble_work,
            needs=("extract", "prep", "select", "fit"),  # `extract`: its counters
            reduce=lambda r, ctx: r["only"],
        ),
    ),
    output="assemble",
)


# --------------------------------------------------------------------------- the HF job adapter (cycle 3a)
# What the HF job modules read of this model (spec 4.2): its registry spec, its head-to-head scorer and evals,
# and the public class that loads its artifact. Moved from scripts/hf_jobs/registry.py, headtohead.py and adopt.py.
def _score_xshot(committed_dir: Path, fresh_dir: Path, bundle: dict) -> dict:
    from silly_kicks.tracking import XShotOccurrenceModel

    te = _fold_frame(bundle)
    feats, y = bundle["features"].iloc[te], np.asarray(bundle["y"])[te]
    out = {}
    for tag, d in (("committed", committed_dir), ("fresh", fresh_dir)):
        out[f"{tag}_pr_auc"] = pr_auc(y, np.asarray(XShotOccurrenceModel.load(d).predict_proba(feats), dtype=float))
    return out


def _owner_eval_xshot(shards, home, actions_dir, feature_set: str = "faithful") -> dict:
    from silly_kicks.tracking import prepare_xshot_training_data

    return _tat._owner_eval_classifier(
        shards, home, actions_dir, prepare_xshot_training_data, feature_set, time_sources=SPEC.time_sources
    )


def _synthetic_bundle_xshot_occurrence(committed_dir: Path) -> dict:
    """A tiny in-shape eval bundle for the head-to-head feasibility test: NOT real data, test only."""
    from silly_kicks.tracking import XShotOccurrenceModel

    feats = _synthetic_feature_frame(committed_dir, 16, XShotOccurrenceModel.load)
    return {"features": feats, "y": np.arange(16) % 2, "groups": np.arange(16) % 4}


ADAPTER = TrainerAdapter(
    spec=TrainerSpec(
        name="xshot_occurrence",
        module="scripts.train_xshot_occurrence",
        extras=(),
        base_args=("--n-trials", "50"),
        visibility_gated=True,  # ships public/sc_extended/full; --arms policy computed off-HF (ADR-123 Amd B)
        # ADR-128: `--run-all --out` writes the bundle files directly (no xshot_occurrence_v1/ subdir); the
        # controller adds `--dataset` and `--arms-json` (the off-HF arm policy).
        builds=(
            VariantBuild("default", ("--feature-set", "faithful"), "tracking/_xshot_weights/default", ""),
            VariantBuild(
                "position_only",
                ("--feature-set", "position_only"),
                "tracking/_xshot_weights/position_only",
                "",
                feature_set="position_only",
            ),
        ),
        pipeline="scripts.train_xshot_occurrence",
        cv_metric="candidates.{shipped_variant}.metrics.pr_auc",
        primary_metric="pr_auc",
        metric_direction="higher_better",
        delta=0.01,
        tier_certification={"public": "public", "sc_extended": "owner"},
    ),
    scorer=_score_xshot,
    synthetic_bundle=_synthetic_bundle_xshot_occurrence,
    public_eval=None,
    owner_eval=_owner_eval_xshot,
    rows_eval=_feature_names,
    feature_set_eval=True,
    model_class="silly_kicks.tracking:XShotOccurrenceModel",
    bundle_classes=None,
    integrity_family=True,
    campaign_params=None,
    card_rows=None,
    time_sources=SPEC.time_sources,
    estimated_positions=SPEC.estimated_positions,
)

if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
