"""The code that the xShot and xCross trainers share (``scripts/train_xshot_occurrence.py``,
``scripts/train_xcross_attempt.py``).

What differs between the two comes in as a ``TwoArmSpec``: the temp-dir prefix, the artifact folder, the model and
objective classes, the gate-fold plan and the study-resume decision. Each trainer keeps its stage names as thin
functions that pass its spec, so its stage names, CLI and outputs do not change. The model and objective classes
are named as ``"<module>:<class>"`` and imported when a function runs, so the trainers' imports stay lazy.
"""

from __future__ import annotations

import importlib
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts._stages import FileSet
from scripts._study_shared import artifact_size_gate
from silly_kicks.tracking._artifact_integrity import skill_gates


@dataclass(frozen=True)
class TwoArmSpec:
    """What differs between the two trainers."""

    name: str  # the trainer module stem, for example "train_xshot_occurrence"
    prefix: str  # the prefix of the temp dirs
    artifact: str  # the artifact folder name
    model: str  # "<module>:<class>"; the module also gives `_pinned_params`
    objective: str  # "<module>:<class>"; the module also gives `eval_fold` and `cv_fold_plan`
    cv_plan: Callable[[Any, Any], list]  # the gate-fold plan: (y, groups) -> [(fold, train_rows, test_rows), ...]
    study_resume: bool  # whether a study store outlives its unit (see tests/scripts/test_study_resume_r1.py)


def _load(ref: str, name: str | None = None) -> Any:
    """The object ``ref`` (``"<module>:<name>"``) names, or the attribute ``name`` of ref's module."""
    mod_name, _, attr = ref.partition(":")
    return getattr(importlib.import_module(mod_name), name or attr)


# ---- the defs with no trainer-specific part ----------------------------------------------------


def _source_key(item):
    """The `for_each` key: a `MatchRef` -> its `.key`; a per-game item or `_PergameRef` ->
    `(provider, match_id)`. Module-level so the key-pin gate can see it (_KEY_EXCEPTIONS)."""
    key = getattr(item, "key", None)
    return key if key is not None else (str(item[0]), str(item[1]))


def _public_folds(X, y, groups, is_public):
    """The public held-out CV split, single-sourced so a parallel study worker and the serial paired
    loop derive the SAME fold-k ``trainable`` mask. Returns ``(Xp, yp, [(te_idx, trainable_mask), ...])``.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    Xp, yp, gp = X[is_public], y[is_public], groups[is_public]
    k = max(2, min(5, len(np.unique(gp))))
    skf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=42)
    folds = []
    for _fold, (_tr, te) in enumerate(skf.split(Xp, yp, gp)):
        te_games = set(np.asarray(gp)[te].tolist())
        trainable = ~(is_public & np.isin(groups, list(te_games)))  # drop fold-k public games from ALL arms
        folds.append((te, trainable))
    return Xp, yp, folds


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
    # `_group` mixes kloppy str and Gradient Sports int game ids: stored as the strings the study groups on
    return combine_frames(parts, ids=("_group",))


def _mid_of(key: str) -> str:
    """The per-game dir name of a joined `_source_key` unit key (``<prov>__<mid>``): the legacy order."""
    return key.partition("__")[2]


def _prep_reduce(results, ctx) -> dict:
    """The persisted config (incl. study_tags, cv_arms): small JSON, so `--plan` never fetches the matrix."""
    return json.loads(results["only"].files["study_config.json"])


def _arm_rows(inp, arm: str) -> np.ndarray:
    return np.arange(len(inp.y)) if arm == "single" else np.flatnonzero(inp.arms[arm])


# ---- the defs that each trainer binds to its spec ------------------------------------------------------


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

    objective_cls = _load(spec.objective)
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


def fit_score(spec: TwoArmSpec, X_tr, y_tr, X_te, y_te, params, *, negative_subsample=None, seed=42) -> float:
    """Fit XGBoost at ``params`` on (X_tr, y_tr); return PR-AUC on (X_te, y_te).

    ``params`` and the eval slice are explicit, so ONE path serves both protocols: the candidate's OWN tuned
    params (nested) and the public params (shared). Degenerate (single-class) folds return NaN (the caller
    drops them). Keeps the base_score override and the train-only negative subsampling.
    """
    return fit_scores(spec, X_tr, y_tr, X_te, y_te, params, negative_subsample=negative_subsample, seed=seed)[0]


def fit_scores(spec: TwoArmSpec, X_tr, y_tr, X_te, y_te, params, *, slices=None, negative_subsample=None, seed=42):
    """`fit_score` from ONE fit, plus the PR-AUC on each named row slice of the held-out fold (ADR-132: the
    per-provider deltas). Returns ``(pooled, {name: slice_pr_auc})``; a degenerate fit, held-out fold or slice
    (one class) gives NaN. ``_pinned_params`` comes from the model's module; ``subsample_negatives`` is
    single-sourced from ``_xshot_occurrence`` for both trainers."""
    import xgboost as xgb
    from sklearn.metrics import average_precision_score

    from silly_kicks.tracking._xshot_occurrence import subsample_negatives

    _pinned_params = _load(spec.model, "_pinned_params")
    slices = dict(slices or {})
    nan = float("nan")
    if len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2:
        return nan, {name: nan for name in slices}
    if negative_subsample:  # TRAIN only; the held-out fold (X_te, y_te) is never subsampled
        X_tr, y_tr, _ = subsample_negatives(X_tr, y_tr, y_tr, fraction=negative_subsample, seed=seed)
        if len(np.unique(y_tr)) < 2:
            return nan, {name: nan for name in slices}
    p_ = dict(_pinned_params(params))
    p_["base_score"] = float(y_tr.mean())  # XGBoost's default base_score is wrong for this balance
    clf = xgb.XGBClassifier(**p_)
    clf.fit(X_tr.to_numpy(float), y_tr)
    proba = clf.predict_proba(X_te.to_numpy(float))[:, 1]
    y_te = np.asarray(y_te)
    by = {
        name: float(average_precision_score(y_te[sel], proba[sel])) if len(np.unique(y_te[sel])) == 2 else nan
        for name, sel in slices.items()
    }
    return float(average_precision_score(y_te, proba)), by


def fit_study_for_test(spec: TwoArmSpec, X, y, groups, tag, n_trials, seed=42):
    """Test-only seam: run one HPO study on ``(X, y, groups)`` and return ``(params, booster)``,
    mirroring the shipped fit path so a shared-mmap study can be proven byte-identical to an in-memory one."""
    import tempfile

    import xgboost as xgb

    _pinned_params = _load(spec.model, "_pinned_params")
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
    clf = xgb.XGBClassifier(**p_)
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
    """Nested-HPO paired comparison on the common public held-out folds (spec 4.1).

    ``params_for(tag)`` (ADR-128) serves each ``{name}_f{fold}`` study's frozen params from the ``study``
    stage instead of running ``hpo_once`` here; the studies are deterministic, so the deltas are identical.

    The historical version tuned HPO ONCE, outside the outer CV, on the public arm -- so `public`
    tuned on exactly the matches that ARE the evaluation universe (differential leakage favouring
    `public`, deciding the ship). Here, for each outer fold k, EVERY candidate is tuned on its OWN
    training data with fold k's public games EXCLUDED, then fitted at those params and scored on
    fold k. `candidates` maps name -> row mask. Returns, per candidate, per-fold PR-AUC deltas vs
    `public` under both protocols:
      * "nested"        -- PRIMARY, decides the ship (each candidate at ITS OWN tuned params)
      * "shared_params" -- REPORTED for comparability with 4.9.0/4.18.0 (candidate at PUBLIC params)
      * "by_provider"   -- with ``providers`` (row-aligned identities; ADR-132): per provider P, the nested
                           per-fold delta on P's public held-out rows, one entry per fold (NaN allowed). REPORTED,
                           never deciding.
    """
    Xp, yp, folds = _public_folds(X, y, groups, is_public)
    out: dict[str, dict] = {name: {"nested": [], "shared_params": []} for name in candidates}
    prov_p = None if providers is None else np.asarray(providers).astype(str)[is_public]
    prov_names = [] if prov_p is None else sorted(set(prov_p.tolist()))
    if prov_p is not None:
        for name in candidates:
            if name != "public":
                out[name]["by_provider"] = {pv: [] for pv in prov_names}

    for fold, (te, trainable) in enumerate(folds):
        X_te, y_te = Xp.iloc[te], yp[te]  # the PUBLIC held-out fold (positional)
        slices = {} if prov_p is None else {pv: prov_p[te] == pv for pv in prov_names}

        fold_params = {
            name: params_for(f"{name}_f{fold}")
            if params_for is not None
            else hpo_once(
                spec,
                X[mask & trainable],
                y[mask & trainable],
                groups[mask & trainable],
                out_dir,
                f"{name}_f{fold}",  # real dir + unique tag -> no study-db collision
                n_trials,
                objective_inputs=objective_inputs,
                prov=prov,
                negative_subsample=negative_subsample,
                seed=seed,
                study_shard_dir=study_shard_dir,
            )
            for name, mask in candidates.items()
        }
        d_pub, s_pub = fit_scores(
            spec,
            X[candidates["public"] & trainable],
            y[candidates["public"] & trainable],
            X_te,
            y_te,
            fold_params["public"],
            slices=slices,
            negative_subsample=negative_subsample,
            seed=seed,
        )
        for name, mask in candidates.items():
            if name == "public":
                continue
            m = mask & trainable
            d_nested, s_nested = fit_scores(
                spec,
                X[m],
                y[m],
                X_te,
                y_te,
                fold_params[name],
                slices=slices,
                negative_subsample=negative_subsample,
                seed=seed,
            )
            for pv in slices:
                out[name]["by_provider"][pv].append(float(s_nested[pv] - s_pub[pv]))
            d_shared = fit_score(
                spec, X[m], y[m], X_te, y_te, fold_params["public"], negative_subsample=negative_subsample, seed=seed
            )
            if not (np.isnan(d_pub) or np.isnan(d_nested)):
                out[name]["nested"].append(float(d_nested - d_pub))
            if not (np.isnan(d_pub) or np.isnan(d_shared)):
                out[name]["shared_params"].append(float(d_shared - d_pub))
    return out


_INPUTS: dict = {}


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

    gf = gate_fold_rows(tag, lambda arm: _arm_rows(inp, arm), spec.cv_plan, inp.y, inp.groups)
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


def study_fold_task(objective, corpus_dir, rows_path, plan_path, fold_i, params, ns, seed):
    """One CV fold of one HPO trial, in an InnerPool child (module-level: pickled by reference).

    Re-derives exactly the rows `hpo_once` hands its objective (``X.iloc[rows]``, ``y[rows]``) from the
    memory-mapped study inputs, then evaluates the SAME fold the serial objective would, with the
    ``eval_fold`` of the module of ``objective`` (``"<module>:<class>"``)."""
    from scripts._corpus_mmap import load_design_matrix

    eval_fold = _load(objective, "eval_fold")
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

    cv_fold_plan = _load(spec.objective, "cv_fold_plan")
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
                    int_key(i): (spec.objective, corpus_dir, rows_path, plan_path, i, params, ns, seed)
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

    from silly_kicks.tracking._ball_carrier import DEFAULT_CARRIER_PARAMS
    from silly_kicks.tracking._xshot_occurrence import subsample_negatives

    model_cls = _load(spec.model)
    _root, inp = inputs(spec, ctx)
    cfg = inp.config
    sel = ctx.upstream("select")
    shipped, candidates = sel["shipped"], sel["candidates"]
    acceptance = skill_gates(candidates[shipped]["metrics"])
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
    model.fit(Xfit, pd.Series(yfit), carrier_params=DEFAULT_CARRIER_PARAMS, horizon_seconds=cfg["horizon_seconds"])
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
