"""The code that the xShot and xCross trainers share (``scripts/train_xshot_occurrence.py``,
``scripts/train_xcross_attempt.py``).

What differs between the two comes in as a ``TwoArmSpec``: the temp-dir prefix, the artifact folder, the model's
public training interface (``silly_kicks.tracking.XSHOT_TRAINING`` / ``XCROSS_TRAINING``), the study-resume
decision, the extract token's extractor and region flag, and xCross's TF-19 metrics. Each trainer keeps its stage
names as thin functions that pass its spec, so its stage names, CLI and outputs do not change. The interface reads
the model class when it is called (a test patch of the model module reaches it) and imports the objective modules,
which need ``ruthless``, only then. The model work (fit, score, compare) lives behind the interface; this module
keeps the stages, the stores and the files.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from scripts._stages import FileSet
from scripts._study_shared import artifact_size_gate
from scripts._time_sources import only_named_times, time_source_metrics, unit_counts
from silly_kicks.tracking import TwoArmTraining, subsample_negatives


@dataclass(frozen=True)
class TwoArmSpec:
    """What differs between the two trainers."""

    name: str  # the trainer module stem, for example "train_xshot_occurrence"
    prefix: str  # the prefix of the temp dirs
    artifact: str  # the artifact folder name
    training: TwoArmTraining  # the model's public training interface
    study_resume: bool  # whether a study store outlives its unit (see tests/scripts/test_study_resume_r1.py)
    extractor: str  # the extract token's extractor name, for example "prepare_xshot_training_data"
    region_flag: str  # the extract token's region key: "attacking_third_only" (xShot) or "wide_area_only" (xCross)
    extra_metrics: Callable[..., dict] | None  # xCross: the TF-19 block of metrics.json; xShot: None
    time_sources: tuple[str, ...]  # the marks of `time_source` whose actions the trainer learns from
    estimated_positions: Mapping[str, str]  # what the fit does with an estimated position (`TrainerAdapter`)


# ---- the defs with no trainer-specific part ----------------------------------------------------


def _source_key(item):
    """The `for_each` key: a `MatchRef` -> its `.key`; a per-game item or `_PergameRef` ->
    `(provider, match_id)`. Module-level so the key-pin gate can see it (_KEY_EXCEPTIONS)."""
    key = getattr(item, "key", None)
    return key if key is not None else (str(item[0]), str(item[1]))


#: The public held-out CV split (the library's single source; the trainers and their tests read this name).
_public_folds = TwoArmTraining.public_folds


class AcceptanceGatesFailedError(RuntimeError):
    """The shipped candidate failed a fail-closed acceptance gate. main() maps this to exit 1."""


def _build_candidate_masks(match_keys, armspec) -> dict:
    """The candidate row masks, built PURELY from the --arms parameter (ADR-123 Amendment B).

    An arm is a set of dataset match-keys supplied by the launcher; the mask is set membership. NO
    provider-name and NO public/private logic in-job. ``main`` builds + persists the masks; the fan-out
    workers + the reduce read ``StudyInputs.arms``.
    """
    from scripts.hf_jobs.arms import arm_masks

    return arm_masks(match_keys, armspec)


def _extract_reduce(results, ctx) -> pd.DataFrame:
    """The legacy combine: NON-EMPTY shards in the legacy iteration order (sorted per-game dir names)."""
    from scripts._stages import combine_frames

    parts = [f for f in results.values() if len(f)]
    if not parts:
        raise RuntimeError("No usable training data.")
    # `_group` can mix str and int game ids: stored as the strings the study groups on
    return combine_frames(parts, ids=("_group",))


def _mid_of(key: str) -> str:
    """The per-game dir name of a joined `_source_key` unit key (``<prov>__<mid>``): the legacy order."""
    return key.partition("__")[2]


def _prep_reduce(results, ctx) -> dict:
    """The persisted config (incl. study_tags, cv_arms): small JSON, so `--plan` never fetches the matrix."""
    return json.loads(results["only"].files["study_config.json"])


def _cv_units(ctx) -> list[str]:
    """The cv stage's units: one per (arm, gate fold) of the prep stage's ``cv_arms``."""
    from scripts._stages import int_key, join_key

    arms = ctx.upstream("prep")["cv_arms"]
    return [join_key((arm, int_key(k))) for arm in sorted(arms) for k in range(int(arms[arm]))]


def _arm_rows(inp, arm: str) -> np.ndarray:
    return np.arange(len(inp.y)) if arm == "single" else np.flatnonzero(inp.arms[arm])


# ---- the defs that each trainer binds to its spec ------------------------------------------------------


def extract_declare(spec: TwoArmSpec, p) -> dict:
    """What determines an extract shard's CONTENT (the legacy `_extract` token inputs, unchanged, in their key order):
    the extractor, the label horizon, the region filter and the carrier params the features are built against.
    `feature_set` changes the X columns (xShot 27 vs 26, xCross 16 vs 15), so it MUST key the generation (the 4.77.1
    trap). xCross's probe provider filters are NOT declared: they select which matches are copied into a cohort, not
    what a feature row contains."""
    return {
        "extractor": spec.extractor,
        "feature_set": p["feature_set"],
        "horizon_seconds": p["horizon_seconds"],
        spec.region_flag: True,
        "carrier_params": dict(spec.training.carrier_params),
        "time_sources": list(spec.time_sources),
    }


def hpo_once(
    spec: TwoArmSpec,
    X,
    y,
    groups,
    out_dir,
    tag,
    n_trials,
    *,
    objective_inputs,
    prov,
    negative_subsample=None,
    seed=42,
    study_shard_dir=None,
    fold_map=None,
) -> dict:
    """Run ruthless HPO once for one candidate; return the frozen best-params dict.

    ``fold_map`` evaluates each trial's CV folds in parallel (an InnerPool); the objective combines them in
    sorted fold order, so the study is numerically unchanged.

    ``negative_subsample`` thins negatives in TRAIN folds only (never eval) inside the objective.
    ``objective_inputs`` carries the run's shared identity parts (driver/args/match_ids); this seam COMPLETES
    them with its per-fold ``tag`` and ``prov`` into the store's ``objective_id``, so each fold's study keys on
    its own tag (the trainer's per-site extra) and a dirty tree never resumes.

    ``study_shard_dir`` (opt-in) caches the frozen params to ``<dir>/<tag>.study.json`` -- a shard
    written under THIS call's ``objective_id`` and ``n_trials`` is returned (resume), else HPO runs and the
    shard is (re)written: the store's own resume rule, so a shard from another run is never served
    stale and a dirty tree never resumes from one (a dirty-tree parallel run recomputes in the reduce).
    Deterministic (seeded TPE + tag-keyed sqlite store), so a cached study is byte-identical to an
    in-process one; this is what lets the nested studies run as independent parallel workers. JSON
    round-trips finite floats exactly.
    """
    from scripts._input_contract import declare_inputs
    from scripts._provenance import objective_id, store_path_for
    from scripts._study_shared import TrialPrinter, read_study_shard, write_study_shard

    objective_cls = spec.training.objective_class()
    # The id depends on the objective CLASS, never its data, so it is known before the shard check.
    oid = objective_id(objective_cls, declare_inputs(**objective_inputs, tag=tag), prov=prov)
    if study_shard_dir is not None:
        cached = read_study_shard(study_shard_dir, tag, objective_id=oid, n_trials=n_trials)
        if cached is not None:
            return cached

    from ruthless import Direction, FloatRange, InProcessBackend, OptunaConfig
    from ruthless.config.common import StoreConfig
    from ruthless.strategies.optuna_ import OptunaStrategy

    obj = objective_cls(
        fold={tag: [(X, pd.Series(y), groups)]},
        negative_subsample=negative_subsample,
        subsample_seed=seed,
        fold_map=fold_map,
    )
    cfg = OptunaConfig(
        kind="optuna",
        metric="logloss",
        direction=Direction.MINIMIZE,
        n_trials=n_trials,
        sampler="tpe",
        param_space={
            "n_estimators": FloatRange(kind="float", lo=50.0, hi=400.0),
            "max_depth": FloatRange(kind="float", lo=2.0, hi=6.0),
            "learning_rate": FloatRange(kind="float", lo=0.02, hi=0.4, log=True),
            "min_child_weight": FloatRange(kind="float", lo=1.0, hi=20.0),
            "reg_lambda": FloatRange(kind="float", lo=0.0, hi=5.0),
        },
        # a dirty id opens a FRESH store (store_path_for): never resumes, never reopens a worker's store
        store=StoreConfig(
            kind="sqlite",
            path=store_path_for(out_dir / f"study_{tag}.db", oid),
            objective_id=oid,  # pyright: ignore[reportCallIssue]  # the ruthless-efficiency 0.7.0 stub omits objective_id
        ),
    )
    printer = TrialPrinter(tag, n_trials, metric=cfg.metric)  # HFU spec 14.8: one line per trial
    result = OptunaStrategy(cfg, seed=42).run(obj, backend=InProcessBackend(), observer=printer)
    if result.best is None:
        raise RuntimeError("HPO produced no best candidate")
    params = dict(result.best.candidate.params)
    if study_shard_dir is not None:
        write_study_shard(study_shard_dir, tag, params, objective_id=oid, n_trials=n_trials)
    return params


def fit_study_for_test(spec: TwoArmSpec, X, y, groups, tag, n_trials, seed=42):
    """Test-only seam: run one HPO study on ``(X, y, groups)`` and return ``(params, booster)``,
    mirroring the shipped fit path so a shared-mmap study can be proven byte-identical to an in-memory one."""
    import tempfile

    from xgboost.sklearn import XGBClassifier

    _pinned_params = spec.training.pinned_params
    y = np.asarray(y)
    d = tempfile.mkdtemp(prefix=f"{spec.prefix}_study_")  # test seam: OS temp, no lock-sensitive cleanup
    # A fixed clean identity: this seam is test-only and its store is a fresh tempdir.
    params = hpo_once(
        spec,
        X,
        y,
        np.asarray(groups),
        Path(d),
        tag,
        n_trials,
        objective_inputs={"driver": f"{spec.name}._fit_study_for_test"},
        prov={"commit": "test", "dirty": False, "tree_state": "clean"},
        seed=seed,
    )
    p_ = dict(_pinned_params(params))
    p_["base_score"] = float(y.mean())
    clf = XGBClassifier(**p_)
    clf.fit(X.to_numpy(dtype=float), y)
    booster = clf.get_booster()
    booster.feature_names = list(X.columns)
    return params, booster


def paired_data_effect(
    spec: TwoArmSpec,
    X,
    y,
    groups,
    is_public,
    match_ids,  # accepted for caller-signature symmetry; the masks arrive pre-built
    *,
    candidates,
    n_trials,
    out_dir,
    objective_inputs,
    prov,
    negative_subsample=None,
    seed=42,
    study_shard_dir=None,
    params_for=None,
    providers=None,
) -> dict:
    """Nested-HPO paired comparison on the common public held-out folds (spec 4.1): the library's
    ``TwoArmTraining.paired_data_effect``, with each ``{name}_f{fold}`` study's params from ``params_for(tag)``
    (ADR-128: the ``study`` stage's frozen params) or, without it, from ``hpo_once`` on the candidate's own fold-k
    trainable rows (looked up here at call time, so a test patch of ``hpo_once`` reaches it)."""

    def tuned(name, fold, rows):
        tag = f"{name}_f{fold}"  # real dir + unique tag -> no study-db collision
        if params_for is not None:
            return params_for(tag)
        return hpo_once(
            spec,
            X[rows],
            y[rows],
            groups[rows],
            out_dir,
            tag,
            n_trials,
            objective_inputs=objective_inputs,
            prov=prov,
            negative_subsample=negative_subsample,
            seed=seed,
            study_shard_dir=study_shard_dir,
        )

    return spec.training.paired_data_effect(
        X,
        y,
        groups,
        is_public,
        candidates=candidates,
        params_for=tuned,
        negative_subsample=negative_subsample,
        seed=seed,
        providers=providers,
    )


_INPUTS: dict = {}


def study_inputs(spec: TwoArmSpec, ctx, *, cv_n_splits, extra=None, no_input=()) -> FileSet:
    """The prep stage: X/y/groups/providers/match_ids, the arm masks from ``--arms-json``, ``run_paired`` and the D21
    objective inputs, persisted ONCE as a FileSet. ``extra(X, run_paired)`` adds a trainer's own entries to the
    config, and ``no_input`` names its parameters that are no input of the objective."""
    import tempfile

    from scripts._paired import is_paired, refuse_retired_arms
    from scripts._study_shared import persist_study_inputs, stoppage_block, study_tags
    from scripts.hf_jobs.arms import match_key, parse_arms

    p = ctx.params
    armspec = parse_arms(p["arms_json"])
    refuse_retired_arms(armspec.arms)  # ADR-132: `full` is retired
    combined = ctx.upstream("extract")
    X = combined[list(spec.training.feature_names[p["feature_set"]])]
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
    own = extra(X, run_paired) if extra else {}
    folds, cv_arms = [], {"single": cv_n_splits(groups)}
    if run_paired:
        _, _, folds = _public_folds(X, y, groups, is_public)
        cv_arms = {name: cv_n_splits(groups[mask]) for name, mask in sorted(arms.items())}
    config = {
        **{k: p[k] for k in ("n_trials", "negative_subsample", "seed", "feature_set", "horizon_seconds")},
        "run_paired": run_paired,
        "run_prov": {k: ctx.prov[k] for k in ("commit", "dirty", "tree_state")},
        "expect_variant": None,  # ADR-123 Amendment B: --expect-variant removed (pining-path preflight)
        "ship_order": list(armspec.ship_order),
        "objective_inputs": {
            "driver": spec.name,
            "args": {k: v for k, v in p.items() if k not in {"dataset", "n_trials", *no_input}},
            "match_ids": sorted(map(str, match_ids.tolist())),
        },
        # ADR-131: plus one nested study per cv arm and gate fold ({arm}_gf{k}), for the cv stage's nested gate.
        "study_tags": study_tags(list(arms), len(folds), cv_arms, run_paired=run_paired),
        "cv_arms": cv_arms,
        # ADR-130: the stoppage rule and the per-provider counts, for metrics.json and the bundle's metadata.
        "stoppage": stoppage_block(combined),
        **own,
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


def inputs(spec: TwoArmSpec, ctx):
    """The study inputs, materialised from the prep FileSet ONCE per worker (keyed by the prep token) into a
    worker-local dir that outlives the unit, so InnerPool children can memory-map the same files."""
    import atexit
    import shutil
    import tempfile

    from scripts._stages import materialize_fileset
    from scripts._study_shared import load_study_inputs

    tok = ctx.tokens["prep"]
    if tok not in _INPUTS:
        _INPUTS.clear()
        base = tempfile.mkdtemp(prefix=f"{spec.prefix}_inputs_")
        atexit.register(shutil.rmtree, base, ignore_errors=True)
        root = Path(base) / "inputs"
        materialize_fileset(ctx, "prep", "only", root)
        _INPUTS[tok] = (root, load_study_inputs(root))
    return _INPUTS[tok]


def study_rows(spec: TwoArmSpec, inp, tag: str) -> np.ndarray:
    """The row positions a study ``tag`` tunes on (the legacy `run_one_study` / main row logic); a nested gate-fold
    tag ``{arm}_gf{k}`` (ADR-131, checked first) -> the arm's rows outside gate fold k."""
    from scripts._study_shared import gate_fold_rows

    gf = gate_fold_rows(tag, lambda arm: _arm_rows(inp, arm), spec.training.gate_fold_plan, inp.y, inp.groups)
    if gf is not None:
        return gf
    if tag == "single":
        return np.arange(len(inp.y))
    name, sep, fold_s = tag.rpartition("_f")
    if sep and fold_s.isdigit() and name in inp.arms:
        _, _, folds = _public_folds(inp.X, inp.y, inp.groups, inp.is_public)
        return np.flatnonzero(inp.arms[name] & folds[int(fold_s)][1])
    return np.flatnonzero(inp.arms[tag])


#: One entry each, per spawned InnerPool child (a child serves one study): the row slice and the plan.
_FOLD_DATA: dict = {}
_FOLD_PLAN: dict = {}


def study_fold_task(training, corpus_dir, rows_path, plan_path, fold_i, params, ns, seed):
    """One CV fold of one HPO trial, in an InnerPool child (module-level: pickled by reference).

    Re-derives exactly the rows `hpo_once` hands its objective (``X.iloc[rows]``, ``y[rows]``) from the
    memory-mapped study inputs, then evaluates the SAME fold the serial objective would, with the
    ``eval_fold`` of ``training`` (the model's ``TwoArmTraining``)."""
    from scripts._corpus_mmap import load_design_matrix

    eval_fold = training.eval_fold
    dkey = (str(corpus_dir), str(rows_path))
    if dkey not in _FOLD_DATA:
        X, y, _groups = load_design_matrix(Path(corpus_dir))
        rows = np.load(rows_path)
        _FOLD_DATA.clear()
        _FOLD_DATA[dkey] = (X.iloc[rows].reset_index(drop=True), np.asarray(y)[rows].astype(int))
    if str(plan_path) not in _FOLD_PLAN:
        z = np.load(plan_path)  # positional: arr_{2i} = fold i's train rows, arr_{2i+1} = its test rows
        _FOLD_PLAN.clear()
        _FOLD_PLAN[str(plan_path)] = {i: (z[f"arr_{2 * i}"], z[f"arr_{2 * i + 1}"]) for i in range(len(z.files) // 2)}
    Xr, yr = _FOLD_DATA[dkey]
    tr, te = _FOLD_PLAN[str(plan_path)][fold_i]
    return eval_fold(Xr, yr, fold_i, tr, te, params, negative_subsample=ns, subsample_seed=seed)


def study_work(spec: TwoArmSpec, tag, ctx) -> dict:
    """ONE nested-HPO study (legacy `_hpo_once` on the tag's rows); at ``--inner-workers`` > 1 each trial's
    CV folds run on the InnerPool (the same seeded TPE, the same numbers)."""
    import tempfile

    from scripts._stages import int_key

    cv_fold_plan = spec.training.cv_fold_plan
    root, inp = inputs(spec, ctx)
    cfg = inp.config
    rows = study_rows(spec, inp, tag)
    X, y, groups = inp.X.iloc[rows], inp.y[rows], inp.groups[rows]
    ns, seed = cfg["negative_subsample"], cfg["seed"]
    # ignore_cleanup_errors: the HPO store's sqlite engine still holds the db open when the unit returns,
    # and Windows refuses to delete an open file (Linux unlinks it). The store is unit-local scratch.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        work = Path(tmp)
        fold_map: Callable[[dict], dict] | None = None
        pool = ctx.pool
        if pool is not None and pool.workers > 1:
            plan = cv_fold_plan(np.asarray(y).astype(int), groups)
            # The tag is in the file names: a child caches by path, so a reused temp-dir name can never
            # serve another study's rows.
            corpus_dir, rows_path, plan_path = root / "corpus", work / f"rows_{tag}.npy", work / f"plan_{tag}.npz"
            np.save(rows_path, rows)
            np.savez(plan_path, *[a for _i, tr, te in plan for a in (tr, te)])

            def _fold_map(params: dict) -> dict:
                items = {
                    int_key(i): (spec.training, corpus_dir, rows_path, plan_path, i, params, ns, seed)
                    for i, _, _ in plan
                }
                return pool.map_keyed(study_fold_task, items)

            fold_map = _fold_map
        store_dir = Path(ctx.store.local_path(ctx.generation("study")) or work) if spec.study_resume else work
        params = hpo_once(
            spec,
            X,
            y,
            groups,
            store_dir,
            tag,
            cfg["n_trials"],
            objective_inputs=cfg["objective_inputs"],
            prov=cfg["run_prov"],
            negative_subsample=ns,
            seed=seed,
            fold_map=fold_map,
        )
    return {"params": params, "n_trials": cfg["n_trials"]}


def cv_metrics(
    training: TwoArmTraining, X, y, groups, params, *, negative_subsample=None, seed=42, providers=None
) -> dict:
    """Label-stratified, match-grouped CV -> gate metrics on the TRUE balance (the trainers' `_cv_metrics`).

    ``params`` is one params dict for every fold, or a sequence of per-fold dicts (ADR-131 nested CV: fold k at the
    params of its study ``{arm}_gf{k}``). ``negative_subsample`` thins negatives in the TRAIN fold only; the held-out
    fold (and hence every reported metric + the base-rate baselines) always uses the true, unsubsampled balance
    (PR-S80 M3). ADR-128: the composition of the model's gate-fold plan / fold / combine (exact-equality tested; for
    xCross they are the pieces `_cv_score` composes for the GK-block ablation, M4), plus the ADR-131 ``skill`` and
    ``fold_params`` keys -- the same result as the staged `cv` reduce. ``providers`` (row-aligned) adds the ADR-132
    ``skill["by_provider"]``; without it the per-provider gates fail closed.
    """
    from scripts._study_shared import cv_skill, cv_unit

    plan = training.gate_fold_plan(y, groups)
    nested = not isinstance(params, Mapping)
    fold_params = [dict(fp) for fp in params] if nested else [dict(params)] * len(plan)
    if len(fold_params) != len(plan):
        raise ValueError(f"per-fold params: {len(fold_params)} given for {len(plan)} gate folds")
    rate = float(np.asarray(y, dtype=int).mean())
    units = [
        cv_unit(
            training.gate_fold(
                X, y, i, tr, te, fold_params[i], seed=seed, negative_subsample=negative_subsample, return_oof=True
            ),
            rate,
            tr,
            te,
            y,
            groups,
            providers,
        )
        for i, tr, te in plan
    ]
    m = training.gate_combine([u["fold"] for u in units], rate)
    return {**m, "skill": cv_skill(units, nested=nested), "fold_params": fold_params}


def cv_work(spec: TwoArmSpec, key, ctx):
    """One fold of `cv_metrics` for one arm, at the params of that gate fold's nested study ``{arm}_gf{k}``
    (ADR-131). Returns the fold's FileSet: the metrics tuple, the arm's TRUE base rate and the held-out arrays, so the
    reduce never re-loads the design matrix."""
    from scripts._study_shared import cv_unit, cv_unit_fileset, gate_fold_params

    _root, inp = inputs(spec, ctx)
    arm, _, fold_s = key.rpartition("__")
    rows = _arm_rows(inp, arm)
    X, y, groups, providers = inp.X.iloc[rows], inp.y[rows], inp.groups[rows], inp.providers[rows]
    fold_i = int(fold_s)
    _i, tr, te = spec.training.gate_fold_plan(y, groups)[fold_i]
    ns, seed, params = inp.config["negative_subsample"], inp.config["seed"], gate_fold_params(ctx, arm, fold_i)
    out = spec.training.gate_fold(X, y, fold_i, tr, te, params, seed=seed, negative_subsample=ns, return_oof=True)
    return cv_unit_fileset(cv_unit(out, float(np.asarray(y, dtype=int).mean()), tr, te, y, groups, providers))


def cv_reduce(spec: TwoArmSpec, results, ctx) -> dict:
    """``{arm: cv_metrics dict}``, each arm's folds combined in FOLD order (sorted fold keys), plus the ADR-131
    ``skill`` dict from the pooled held-out rows and the per-fold nested ``fold_params``."""
    from scripts._study_shared import cv_skill, gate_fold_params, read_cv_unit

    by_arm: dict[str, list] = {}
    for key in sorted(results):
        arm, _, _fold = key.rpartition("__")
        by_arm.setdefault(arm, []).append(read_cv_unit(results[key]))
    return {
        arm: {
            **spec.training.gate_combine([u["fold"] for u in units], units[0]["positive_rate"]),
            "skill": cv_skill(units, nested=True),
            "fold_params": [gate_fold_params(ctx, arm, k) for k in range(len(units))],
        }
        for arm, units in sorted(by_arm.items())
    }


def select_work(spec: TwoArmSpec, key, ctx) -> dict:
    """The ship decision: the paired nested deltas at the cached study params (`params_for`), the operator
    ``--ship-variant`` override, or the BROADEST arm of a non-paired corpus (``ship_order[-1]``)."""
    from scripts._corpus_identity import canonical_providers, check_shipped_variant, provider_identity
    from scripts._paired import two_arm_ship

    _root, inp = inputs(spec, ctx)
    cfg = inp.config
    studies = ctx.upstream("study")
    cv = ctx.upstream("cv")
    candidates: dict = {}
    if cfg["run_paired"]:
        cand_masks = inp.arms
        paired = paired_data_effect(
            spec,
            inp.X,
            inp.y,
            inp.groups,
            inp.is_public,
            inp.match_ids,
            candidates=cand_masks,
            n_trials=cfg["n_trials"],
            out_dir=None,
            objective_inputs=cfg["objective_inputs"],
            prov=cfg["run_prov"],
            negative_subsample=cfg["negative_subsample"],
            seed=cfg["seed"],
            params_for=lambda tag: studies[tag]["params"],
            providers=np.array([provider_identity(v) for v in inp.providers.tolist()]),
        )
        shipped, why = two_arm_ship(paired["sc_extended"]["nested"])
        print(f"Two-arm verdict: ship {shipped} -- {why}")
        ship_variant = cfg.get("ship_variant")
        if ship_variant is not None:
            why = f"operator --ship-variant override (two-arm rule verdict was: {shipped} -- {why})"
            shipped = ship_variant
            print(f"Ship-variant override: forcing ship {shipped}. {why}")
        check_shipped_variant(cfg.get("expect_variant"), shipped)
        ship_mask = cand_masks[shipped]
        candidates[shipped] = {
            "params": studies[shipped]["params"],
            "metrics": cv[shipped],
            "providers": canonical_providers(inp.providers[ship_mask]),
        }
        candidates["paired"] = {
            "nested": {n: paired[n]["nested"] for n in cand_masks},
            "shared_params": {n: paired[n]["shared_params"] for n in cand_masks},
            "by_provider": paired["sc_extended"].get("by_provider", {}),  # ADR-132: reported, not deciding
            "shipped": shipped,
            "why": why,
        }
    else:
        # ADR-123 Amendment B: ship the BROADEST arm NAME present (ship_order is narrow->broad); an owner-tier
        # 2-tier corpus ships sc_extended, NEVER the narrow public arm (the ADR-038 artifact-label control).
        shipped = cfg["ship_order"][-1]
        why = "single-candidate corpus: the broadest arm ships"
        check_shipped_variant(cfg.get("expect_variant"), shipped)
        candidates[shipped] = {
            "params": studies["single"]["params"],
            "metrics": cv["single"],
            "providers": canonical_providers(inp.providers),
        }
    return {"shipped": shipped, "why": why, "candidates": candidates}


def fit_work(spec: TwoArmSpec, key, ctx):
    """The fail-closed acceptance gates, the final fit at the shipped params, save and reload check. A
    failed gate writes the legacy ``metrics_FAILED.json`` payload beside the unit and raises."""
    import tempfile

    model_cls = spec.training.model_class()
    _root, inp = inputs(spec, ctx)
    cfg = inp.config
    sel = ctx.upstream("select")
    shipped, candidates = sel["shipped"], sel["candidates"]
    acceptance = spec.training.skill_gates(candidates[shipped]["metrics"])
    print(f"Shipped variant: {shipped}; gates: {acceptance}")
    if not all(acceptance.values()):
        failed = {"candidates": candidates, "acceptance": acceptance, "shipped_variant": shipped}
        ctx.store.write_bytes(
            f"{ctx.generation('fit')}/only.metrics_FAILED.json", json.dumps(failed, indent=2).encode("utf-8")
        )
        print("ACCEPTANCE GATES FAILED -- refusing to write the bundled artifact.", file=sys.stderr)
        raise AcceptanceGatesFailedError(shipped)
    ship_mask = inp.arms[shipped]
    X, y = inp.X, inp.y
    ns, seed = cfg["negative_subsample"], cfg["seed"]
    Xfit, yfit, _ = (
        subsample_negatives(X[ship_mask], y[ship_mask], y[ship_mask], fraction=ns, seed=seed)
        if ns
        else (X[ship_mask], y[ship_mask], None)
    )
    model = model_cls(params=candidates[shipped]["params"], feature_set=cfg["feature_set"])
    model.shipped_variant = shipped
    model.provider_list = candidates[shipped]["providers"]
    model.training_commit = cfg["run_prov"]["commit"]
    model.stoppage_provenance = cfg.get("stoppage")  # ADR-130
    model.fit(
        Xfit, pd.Series(yfit), carrier_params=spec.training.carrier_params, horizon_seconds=cfg["horizon_seconds"]
    )
    with tempfile.TemporaryDirectory() as tmp:
        art = Path(tmp) / spec.artifact
        model.save(art)
        reloaded = model_cls.load(art)
        np.testing.assert_allclose(
            model.predict_proba(X[ship_mask].head(50)), reloaded.predict_proba(X[ship_mask].head(50)), rtol=0, atol=0
        )
        files = {q.name: q.read_bytes() for q in sorted(art.iterdir()) if q.is_file()}
    size, size_ok = artifact_size_gate(files)  # ADR-132 (spec 5.6): artifact_size_lt_5mb, fail-closed
    if not size_ok:
        failed = {
            "candidates": candidates,
            "acceptance": {**acceptance, "artifact_size_lt_5mb": False},
            "shipped_variant": shipped,
            "artifact_size_bytes": size,
        }
        ctx.store.write_bytes(
            f"{ctx.generation('fit')}/only.metrics_FAILED.json", json.dumps(failed, indent=2).encode("utf-8")
        )
        print(f"ARTIFACT SIZE GATE FAILED ({size} bytes) -- refusing to write the bundled artifact.", file=sys.stderr)
        raise AcceptanceGatesFailedError(shipped)
    return FileSet(files)


def assemble_work(spec: TwoArmSpec, key, ctx):
    """The legacy metrics block + the model's ``extra_metrics`` (xCross: the TF-19 block) and the bundle FileSet."""
    from scripts._corpus_identity import canonical_providers, corpus_identity, reproducibility

    _root, inp = inputs(spec, ctx)
    cfg = inp.config
    sel = ctx.upstream("select")
    shipped, candidates = sel["shipped"], sel["candidates"]
    fit = ctx.upstream("fit")
    run_prov = cfg["run_prov"]
    metrics = {
        "run_commit": run_prov["commit"],
        "run_tree_dirty": run_prov["dirty"],
        "run_tree_state": run_prov["tree_state"],
        "shipped_variant": shipped,
        "n_rows": len(inp.X),
        "n_positive": int(np.asarray(inp.y).sum()),
        "providers": canonical_providers(inp.providers),
        # Corpus IDENTITY (spec section 5): always the digest in-job (HFU spec 17.2, owner 2026-11-09: digest only);
        # `adopt` rehydrates the canonical public ids off-HF. n_rows alone could not tell 17 public matches from 27.
        **corpus_identity(inp.providers.tolist(), inp.match_ids.tolist(), all_public=False),
        # ADR-067 M4 caveat, emitted here -- never hand-added at bundling (spec 0.11).
        **reproducibility(shipped, candidates[shipped]["providers"], training_commit=run_prov["commit"]),
        "candidates": candidates,
        "acceptance": {
            **spec.training.skill_gates(candidates[shipped]["metrics"]),
            "artifact_size_lt_5mb": artifact_size_gate(fit.files)[1],  # ADR-132 (spec 5.6)
        },
        "stoppage": cfg.get("stoppage"),  # ADR-130
        "estimates_are_cv_not_shipped_fit": True,
        "artifact_size_bytes": sum(len(b) for b in fit.files.values()),
        **time_source_metrics(ctx, "extract", spec.time_sources, spec.estimated_positions),
    }
    if spec.extra_metrics is not None:
        metrics.update(spec.extra_metrics(ctx, inp, fit, shipped, candidates))
    files = dict(fit.files)
    files["metrics.json"] = json.dumps(metrics, indent=2).encode("utf-8")  # the legacy json.dump bytes
    print(f"Wrote artifact + metrics ({sorted(files)})")
    return FileSet(files)


def extract_counters(item, _frame, *, training: TwoArmTraining) -> dict:
    """The ADR-126 integrity inputs of one match (the labelled actions by the label's own ``type_id`` set, frames,
    duration): counters only, never in a token or the artifact (ADR-128 plan Task 20). ``training`` is the model's
    public training interface (``XSHOT_TRAINING`` or ``XCROSS_TRAINING``). With them go the actions by time source and
    the rows left out, which ``metrics.json`` names."""
    from scripts._integrity_counters import integrity_counters

    actions, frames = item[2:4]
    return {**integrity_counters(frames, actions, training.default_action_types), **unit_counts()}


# ---- the head-to-head owner eval of the two models (cycle 3a: moved from scripts/hf_jobs/headtohead.py) ----


def _with_type_name(actions: pd.DataFrame) -> pd.DataFrame:
    """The xshot/xcross extractors filter shots/crosses by ``type_name``; add it from ``type_id`` if absent."""
    if "type_name" in actions.columns:
        return actions
    import silly_kicks.spadl.config as spadlconfig

    name_by_id = {v: k for k, v in spadlconfig.actiontype_id.items()}
    return actions.assign(type_name=actions["type_id"].map(name_by_id))


def _owner_eval_classifier(
    shards, home, actions_dir, prepare, feature_set: str = "faithful", *, time_sources: tuple[str, ...]
) -> dict:
    """Shared owner-eval for the xgboost occurrence classifiers (xshot/xcross): per game, frames + actions
    -> ``prepare_<model>_training_data`` -> (features, 0/1 labels, game-id groups).

    ``feature_set`` is threaded to ``prepare`` so the eval frame matches the scored variant's vintage
    (26-feat position_only vs 27-feat faithful); xgboost ``predict_proba`` is strict on feature names.
    ``time_sources``: the marks that the trainer names, so that a score rests on the rows of its fit."""
    from scripts._driver_sources import read_dataset_parquet
    from scripts.hf_jobs.headtohead import EvalDataUnavailableError, _home_for

    feats_list, y_list, groups = [], [], []
    for f in shards:
        frames = read_dataset_parquet(f)
        gid = str(frames["game_id"].iloc[0])
        hid = _home_for(gid, home)
        apath = actions_dir / f.name
        if hid is None or not apath.exists():
            continue
        actions, _ = only_named_times(read_dataset_parquet(apath), time_sources, provider=f.name.partition("__")[0])
        feats, labels, grp = prepare(frames, _with_type_name(actions), home_team_id=hid, feature_set=feature_set)
        if len(feats) == 0:
            continue
        feats_list.append(feats.reset_index(drop=True))
        y_list.append(np.asarray(labels))
        groups.append(np.asarray(grp).astype(str))
    if not feats_list:
        raise EvalDataUnavailableError("no shards with a resolvable home_team_id + labels")
    return {
        "features": pd.concat(feats_list, ignore_index=True),
        "y": np.concatenate(y_list),
        "groups": np.concatenate(groups),
    }
