#!/usr/bin/env python
"""Train the xCrossAttempt (xCross) model (TF-17 weights run, PR-B).

Usage (ADR-128 stage contract; the uniform CLI from ``scripts._stages.main``)::

    python -m scripts.train_xcross_attempt --dataset tc3 --probe-dataset xcross_probe \
        --arms-json '<launcher payload>' --store <DIR> --data-root <DATA> --run-all --out <BUNDLE_DIR>

Pipeline: ``extract[match]`` (an ``ItemStage`` over the staged flat dataset: frames + the ``_actions`` SPADL
actions; ``home_teams.json`` signs score_differential) -> ``probe[match]`` (the held-out TF-19 cohort from
the staged per-game probe dataset) -> ``probe_comparison`` -> ``prep`` -> ``study[tag]`` -> ``cv[arm, fold]``
-> ``select`` -> ``fit`` -> ``assemble`` (the bundle + the GK validations).

Given both arms (public + sc_extended; ADR-132) it runs the common-public-held-out PAIRED data-effect comparison
over the TWO candidates with NESTED HPO -- each candidate re-tuned per outer fold with that fold's public games
excluded (spec 4.1, reviewer M4) -- then selects the shipped corpus via the registered two-arm rule
(scripts/_paired.py). Computes FAIL-CLOSED acceptance gates, and writes a
pickle-free artifact ONLY if the gates pass. Quality numbers in metrics.json are CV/protocol estimates, not
the shipped all-data fit.

Mirror of scripts/train_xshot_occurrence.py. Requires: silly-kicks[train,xgboost].
"""

from __future__ import annotations

import functools
import json
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, so `from scripts._X` resolves

from scripts import _two_arm_trainer as _tat
from scripts._driver_sources import home_map_or_none
from scripts._stages import FileSet, ItemStage, Param, Pipeline, Stage, join_key, main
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
from silly_kicks.tracking import XCROSS_TRAINING

sys.stdout.reconfigure(line_buffering=True)  # type: ignore[union-attr]


def _new_probe_cohort() -> dict:
    """One TF-19 probe cohort's capture state (M5): bounded frames/actions copies + provenance."""
    return {"frames": [], "actions": [], "home": None, "matches": [], "match_groups": {}}


#: The four per-row arrays `_extract` returns alongside the feature matrix, carried as COLUMNS so
#: one match is one tidy shard. Underscore-prefixed and collision-checked: a feature named `_y`
#: would be silently overwritten, and the model would train on its own label.
_SIDE_COLS = ("_y", "_group", "_provider", "_match_id")


def _write_probe_sample(ps: Path, cohort: dict, provider_filter: list) -> None:
    """Persist one probe cohort + its provenance meta.json (M5). No-op on an empty cohort
    (no match from the filtered providers seen). Extracted so the write is unit-testable
    without Databricks."""
    if not cohort["frames"]:
        return
    ps.mkdir(parents=True, exist_ok=True)
    pd.concat(cohort["frames"], ignore_index=True).to_parquet(ps / "frames.parquet")
    pd.concat(cohort["actions"], ignore_index=True).to_parquet(ps / "actions.parquet")
    meta = {
        "home_team_id": str(cohort["home"]),
        "probe_matches": cohort["matches"],  # [[provider, match_id], ...]
        "probe_providers": list(provider_filter),  # the capture filter used
        "match_groups": cohort["match_groups"],  # match_id -> [game_id, ...] (M6 fold membership)
    }
    with open(ps / "meta.json", "w") as fh:
        json.dump(meta, fh, indent=2)


def _gated_probe_matches(meta: dict, admitted: bool) -> list:
    """Pure M6 gate: the probe matches valid for the GATED tf19 statistic.

    ``admitted`` = the paired test admitted the probe provider into the SHIPPED training
    corpus. Not admitted -> every probe match is held-out by construction -> all pass
    through. Admitted -> only matches recorded OUTSIDE the shipped training folds
    (``meta["in_training_folds"]``; unknown membership counts as in-training) are valid,
    and the gate FAILS LOUD rather than emit an in-sample tf19_ready: missing provenance
    (a pre-plan probe sample) and zero held-out matches both refuse.
    """
    matches = list(meta.get("probe_matches", []))
    if not admitted:
        return matches
    if not matches:
        raise SystemExit(
            "Probe provenance missing from _probe_sample/meta.json (pre-plan probe sample) while "
            "the paired test ADMITTED the probe provider to training -> held-out status cannot be "
            "verified. Refusing to emit tf19_ready from potentially in-sample frames. Delete the "
            "feature cache + probe sample and re-extract."
        )
    membership = meta.get("in_training_folds", {})
    held = [m for m in matches if not membership.get(str(m[1]), True)]
    if not held:
        raise SystemExit(
            "Held-out gated statistic impossible (M6): the paired test admitted the probe provider "
            f"to training and every probe match {[m[1] for m in matches]} sits in the shipped "
            "training folds. Refusing to emit tf19_ready from in-sample frames. Re-extract with "
            "probe matches excluded from training, or ship the public candidate."
        )
    return held


def _cv_metrics(X, y, groups, params, *, negative_subsample=None, seed=42, providers=None) -> dict:
    return _tat.cv_metrics(
        SPEC.training, X, y, groups, params, negative_subsample=negative_subsample, seed=seed, providers=providers
    )


# ---- ADR-128 stage contract --------------------------------------------------------------------------
#
# extract[match] -> probe[match] (the held-out TF-19 cohort, from the staged probe dataset) ->
# probe_comparison (one unit: the reported-not-gated comparison cohort) -> prep -> study[tag]
# (inner_parallel) -> cv[arm, fold] -> select -> fit -> assemble (the bundle + the TF-19 block).
# Mirror of scripts/train_xshot_occurrence.py; every stage single-sources the legacy computation.

#: Decision R1 (spec 5.3): measured on the xShot twin (tests/scripts/test_study_resume_r1.py) -- the two
#: trainers share `_hpo_once`'s store mechanics, so a resumed study does not reproduce the uninterrupted one
#: here either. The store lives in a unit-local temp dir.
STUDY_RESUME = False


def _tf19_metrics(ctx, inp, fit, shipped, candidates) -> dict:
    """``SPEC.extra_metrics``: the TF-19 block of ``metrics.json`` (`_tf19_block`), on the shipped artifact itself."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        art = Path(tmp) / "xcross_attempt_v1"
        art.mkdir()
        for name, data in fit.files.items():
            (art / name).write_bytes(data)
        model = XCROSS_TRAINING.model_class().load(art)  # the shipped artifact itself: bit-identical predictions
    return _tf19_block(ctx, inp, model, shipped, candidates)


#: What differs from the other trainer; the shared stages live in `scripts/_two_arm_trainer.py`.
SPEC = _tat.TwoArmSpec(
    name="train_xcross_attempt",
    prefix="xcross",
    artifact="xcross_attempt_v1",
    training=XCROSS_TRAINING,
    study_resume=STUDY_RESUME,
    extractor="prepare_xcross_training_data",
    region_flag="wide_area_only",
    extra_metrics=_tf19_metrics,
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


#: The legacy capture budget per probe cohort (M5: bounded frames copies).
PROBE_KEEP = 2


def _csv(text: str) -> tuple[str, ...]:
    return tuple(p for p in str(text).split(",") if p)


_PARAMS = (
    Param("dataset", str, None, required=True, help="the staged flat dataset (shards/<gen>/ + _actions/)"),
    Param(
        "probe_dataset",
        str,
        None,
        required=True,
        help="the staged PER-GAME held-out TF-19 probe dataset ({game}/frames.parquet + actions.parquet); "
        "ADR-123's separate probe pass (decision P17: the in-line capture mode is gone)",
    ),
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
        help="Thin this fraction of negatives in TRAIN folds only (never eval). Default OFF "
        "(crosses have a healthy base rate -- PA-M4 -- so subsampling is usually unnecessary).",
    ),
    Param("seed", int, 42, help="Seed for --negative-subsample (deterministic)."),
    Param(
        "probe_providers",
        str,
        "gradientsports",
        help="Comma list of providers eligible for the TF-19 substitution-probe capture (M5: the GATED cohort).",
    ),
    Param(
        "probe_comparison_providers",
        str,
        "skillcorner",
        help="Comma list captured to the reported-not-gated same-population comparison cohort (M5).",
    ),
    Param(
        "feature_set",
        str,
        "faithful",
        choices=("faithful", "position_only"),
        help="'faithful' (velocity-bearing, 16 feats) or 'position_only' (velocity dropped, 15 feats) "
        "for a model that scores on velocity-less SB360 freeze frames.",
    ),
    Param(
        "ship_variant",
        str,
        None,
        choices=("public", "sc_extended"),  # ADR-132: no `full` arm exists
        help="Operator override: force-ship THIS variant regardless of the two-arm bundle-selection "
        "verdict (the paired test still runs and its verdict + deltas are recorded). Requires the "
        "multi-candidate (run_paired) corpus. Default None = normal gate-selected ship.",
    ),
)


def _extract_declare(p) -> dict:
    return _tat.extract_declare(SPEC, p)


class _PergameRef(NamedTuple):
    """A staged unit seen as the legacy per-game item. ``(prov, mid)`` is the legacy `_source_key`: the
    shard's ``source_provider`` and the per-game directory name (training: the repackaged
    ``{provider}-{game}``; probe: the staged per-game directory), so unit keys and arm keys stay
    byte-identical to the 4.138.0 runs. ``home_map`` says whether the dataset's home map applies."""

    prov: str
    mid: str
    stem: str
    files: tuple[str, ...]
    dataset_param: str


def _extract_refs(ctx) -> list[_PergameRef]:
    from scripts._driver_sources import staged_flat_refs
    from scripts.hf_jobs.datasets import pergame_name

    refs = staged_flat_refs(ctx.data_root, ctx.params["dataset"])
    return [_PergameRef(r.source_provider, pergame_name(r.provider, r.game), r.stem, r.files, "dataset") for r in refs]


def _probe_refs(ctx) -> list[_PergameRef]:
    """The probe dataset's per-game units (`staged_pergame_refs` skips dot-directories such as an
    ``hf download`` ``.cache/`` -- the 4.138.0 crash)."""
    from scripts._driver_sources import staged_pergame_refs

    refs = staged_pergame_refs(ctx.data_root, ctx.params["probe_dataset"])
    return [_PergameRef(r.source_provider, r.stem, r.stem, r.files, "probe_dataset") for r in refs]


def _load_match(ref: _PergameRef, ctx):
    """``(prov, mid, actions, frames, home)`` exactly as the legacy `_iter_matches_from_dir` built it.

    xcross USES home to sign score_differential (PA-H1), so the training dataset's ``home_teams.json``
    overrides the first-team heuristic (keyed by game_id; TF-65 C2). The probe pass never had a map.
    An action whose time source the trainer does not name has no time, for the extract and for the probe."""
    from scripts._driver_sources import dataset_dir, read_dataset_parquet

    root = dataset_dir(ctx.data_root, ctx.params[ref.dataset_param])
    frames = read_dataset_parquet(root / ref.files[0])
    # ADR-130: fail closed on a dataset staged without it; this load serves the extract and the probe stages.
    XCROSS_TRAINING.require_stoppage_state(frames, ref.prov)
    actions, _ = only_named_times(read_dataset_parquet(root / ref.files[1]), SPEC.time_sources, provider=ref.prov)
    home = None
    home_map = home_map_or_none(ctx) if ref.dataset_param == "dataset" else None
    if home_map is not None:
        gids = frames["game_id"].dropna()
        if len(gids):
            home = home_map.get(str(gids.iloc[0]))
    if home is None:
        home = frames["team_id"].dropna().iloc[0]
    return ref.prov, ref.mid, actions, frames, home


def _prepare(item, ctx):
    collision = set(_SIDE_COLS) & set(XCROSS_TRAINING.feature_names["faithful"])
    if collision:
        raise ValueError(f"side columns {sorted(collision)} collide with feature names")
    _prov, _mid, actions, frames, home = item
    return XCROSS_TRAINING.prepare_training_data(
        frames,
        actions,
        home_team_id=home,
        feature_set=ctx.params["feature_set"],
        horizon_seconds=ctx.params["horizon_seconds"],
        wide_area_only=True,
        carrier_params=XCROSS_TRAINING.carrier_params,  # 4.7.0 values; shared constant (anti-drift)
        return_left_out=True,
    )


def _extract_work(item, ctx) -> pd.DataFrame | None:
    """One match -> its tidy feature rows + the four side columns (the legacy `_extract._work`), or None."""
    prov, mid, actions, frames, _home = item
    from scripts._study_shared import stoppage_side_columns
    from silly_kicks.spadl import config as spc

    crosses = actions[actions["type_id"].isin([spc.actiontype_id[t] for t in XCROSS_TRAINING.default_action_types])]
    side = stoppage_side_columns(
        frames,
        horizon_seconds=ctx.params["horizon_seconds"],
        label_times=crosses.reindex(columns=["period_id", "time_seconds"]),
    )
    X, y, groups, left_out = _prepare(item, ctx)
    record_unit(actions_by_mark(actions), left_out)
    if not len(X):
        return None  # "ran, produced no usable row"
    return X.assign(
        _y=np.asarray(y, int),
        _group=np.asarray(groups),
        _provider=str(prov),
        _match_id=str(mid),  # per-row match id (the arm key)
        **side,  # ADR-130: the match's stoppage counts
    )


def _capture_record(prov, mid, groups) -> pd.DataFrame:
    """A cohort capture as ONE row (an ItemStage result): the legacy cohort's per-match provenance (the
    match's ``game_id`` groups, M6). Its frames are reloaded from the immutable staged dataset."""
    return pd.DataFrame(
        {
            "provider": [str(prov)],
            "match_id": [str(mid)],
            "groups": [json.dumps(sorted({str(g) for g in np.asarray(groups).tolist()}))],
        }
    )


def _probe_work(item, ctx) -> pd.DataFrame | None:
    """One probe match: its capture record when its provider is GATED (``--probe-providers``) and the
    extraction yields rows -- the legacy probe pass's capture rule -- else None."""
    prov, mid, *_rest = item
    if prov not in _csv(ctx.params["probe_providers"]):
        return None
    X, _y, groups, _left_out = _prepare(item, ctx)
    if not len(X):
        return None
    return _capture_record(prov, mid, groups)


def _cohort_files(ctx, records: list[pd.DataFrame], refs: dict, provider_filter) -> FileSet:
    """The legacy `_write_probe_sample` payload for the FIRST `PROBE_KEEP` captures (sorted key order =
    the legacy iteration order), reloading each match's frames + actions from the immutable staged dataset,
    so a resumed stage rebuilds the identical cohort (the legacy guard `res.skipped` is 0 by construction)."""
    import tempfile

    from scripts._corpus_identity import canonical_match_id

    cohort = _new_probe_cohort()
    for rec in records[:PROBE_KEEP]:
        row = rec.iloc[0]
        ref = refs[join_key((row["provider"], row["match_id"]))]
        _prov, _mid, actions, frames, home = _load_match(ref, ctx)
        cohort["frames"].append(frames.copy())
        cohort["actions"].append(actions.copy())
        cohort["home"] = home
        mid = canonical_match_id(str(row["provider"]), str(row["match_id"]))  # not the staged name (HFU spec 18.6)
        cohort["matches"].append([str(row["provider"]), mid])
        cohort["match_groups"][mid] = json.loads(row["groups"])
    with tempfile.TemporaryDirectory() as tmp:
        ps = Path(tmp) / "sample"
        _write_probe_sample(ps, cohort, list(provider_filter))
        files = {q.name: q.read_bytes() for q in sorted(ps.iterdir())} if ps.exists() else {}
    return FileSet(files)


def _probe_reduce(results, ctx) -> FileSet:
    st = ctx.pipeline.stage("probe")
    assert isinstance(st, ItemStage)  # noqa: S101 -- the pipeline declares it so
    records = [results[k] for k in results if len(results[k])]
    return _cohort_files(ctx, records, st.ref_map(ctx), _csv(ctx.params["probe_providers"]))


def _probe_comparison_work(key, ctx) -> FileSet:
    """The reported-not-gated comparison cohort (M5): the first `PROBE_KEEP` TRAINING matches of a
    ``--probe-comparison-providers`` provider whose extraction yielded rows, in the legacy iteration order
    (the legacy main pass captured it in-line). Read from the extract unit results, so nothing re-extracts."""
    from scripts._stages import read_listed, sorted_units

    st = ctx.pipeline.stage("extract")
    assert isinstance(st, ItemStage)  # noqa: S101 -- the pipeline declares it so
    gen = ctx.generation("extract")
    names = ctx.store.names(gen)  # ONE listing for the loop (HFU spec section 3); the reads below stay lazy
    providers = _csv(ctx.params["probe_comparison_providers"])
    refs = st.ref_map(ctx)
    records = []
    for k in sorted(sorted_units(ctx, st), key=_mid_of):
        ref = refs[k]
        if ref.prov not in providers or len(records) >= PROBE_KEEP:
            continue
        rows = read_listed(ctx.store, gen, k, names)
        if not isinstance(rows, pd.DataFrame) or not len(rows):
            continue
        records.append(_capture_record(ref.prov, ref.mid, rows["_group"].to_numpy()))
    return _cohort_files(ctx, records, refs, providers)


def _feature_names(feature_set: str) -> list[str]:
    return list(XCROSS_TRAINING.feature_names["position_only" if feature_set == "position_only" else "faithful"])


def _cv_n_splits(groups) -> int:
    """`_cv_metrics`'s fold count for an arm's rows (`_xcross_eval._cv_score`: ``max(2, min(5, n_games))``)."""
    return max(2, min(5, len(np.unique(np.asarray(groups).astype(str)))))


def _sd_range_probe(X: pd.DataFrame) -> dict:
    """The score_differential range probe (B6): guard the phantom-owngoal signature BEFORE any HPO."""
    sd = X["score_differential"].to_numpy(dtype=float)
    sd_fin = sd[np.isfinite(sd)]
    probe = {
        "coverage": float(np.isfinite(sd).mean()),
        "min": float(sd_fin.min()) if sd_fin.size else float("nan"),
        "max": float(sd_fin.max()) if sd_fin.size else float("nan"),
        "abs_ge_12_count": int((np.abs(sd_fin) >= 12).sum()),
    }
    if probe["abs_ge_12_count"] > 0:
        raise RuntimeError(
            f"score_differential range probe FAILED (impossible |sd|>=12): {probe}. "
            "Rebuild the feature cache on clean 4.13.0 GS events."
        )
    if sd_fin.size and np.abs(sd_fin).max() > 6:
        print(f"WARN score_differential |max|>6 (legit blowout possible): {probe}", file=sys.stderr)
    return probe


def _prep_work(key, ctx):
    """The study inputs (legacy main): X/y/groups/providers/match_ids, the arm masks from ``--arms-json``,
    ``run_paired``, the D21 objective inputs and the B6 range probe -- persisted ONCE as a FileSet."""
    import tempfile

    from scripts._paired import is_paired, refuse_retired_arms
    from scripts._study_shared import persist_study_inputs, stoppage_block, study_tags
    from scripts.hf_jobs.arms import match_key, parse_arms

    p = ctx.params
    armspec = parse_arms(p["arms_json"])
    refuse_retired_arms(armspec.arms)  # ADR-132: `full` is retired
    if set(_csv(p["probe_providers"])) & set(_csv(p["probe_comparison_providers"])):
        raise ValueError("--probe-providers and --probe-comparison-providers must be disjoint.")
    combined = ctx.upstream("extract")
    X = combined[_feature_names(p["feature_set"])]
    y = combined["_y"].to_numpy(int)
    groups = np.asarray(combined["_group"].to_numpy()).astype(str)
    providers = combined["_provider"].to_numpy()
    match_ids = combined["_match_id"].to_numpy()
    sd_probe = _sd_range_probe(X)
    match_keys = np.array([match_key(str(pv), str(m)) for pv, m in zip(providers, match_ids, strict=True)])
    arms = _build_candidate_masks(match_keys, armspec)
    is_public = arms.get("public", np.zeros(len(match_keys), dtype=bool))
    run_paired = is_paired(arms)  # ADR-132: public + sc_extended
    if p["ship_variant"] is not None and not run_paired:
        raise ValueError(
            "--ship-variant requires the two-arm (run_paired) corpus (public + sc_extended; ADR-132) "
            "so the variant masks and the TF-19 probe cohort exist."
        )
    objective_inputs = {
        "driver": "train_xcross_attempt",
        "args": {k: v for k, v in p.items() if k not in {"dataset", "probe_dataset", "n_trials"}},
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
        "objective_inputs": objective_inputs,
        "ship_variant": p["ship_variant"],
        "expect_variant": None,  # ADR-123 Amendment B: --expect-variant removed (pining-path preflight)
        "ship_order": list(armspec.ship_order),
        "score_differential_range_probe": sd_probe,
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


def _tf19_block(ctx, inp, model, shipped, candidates) -> dict:
    """The headline GK validations on the SHIPPED candidate (PR-B; legacy assemble `run_probe`): the GK-block
    ablation, the CV-held-out permutation importance and the TF-19 substitution probe on the held-out cohort."""
    import tempfile

    from scripts._parquet_bytes import read_parquet_file
    from scripts._stages import materialize_fileset

    cfg = inp.config
    ns, seed = cfg["negative_subsample"], cfg["seed"]
    X, y, groups = inp.X, inp.y, inp.groups
    ship_mask = inp.arms[shipped]
    shipped_params = candidates[shipped]["params"]
    gk_ablation = XCROSS_TRAINING.gk_block_ablation(
        X[ship_mask], y[ship_mask], groups[ship_mask], shipped_params, seed=seed, negative_subsample=ns
    )
    perm_imp = XCROSS_TRAINING.permutation_importance_report(
        X[ship_mask], y[ship_mask], groups[ship_mask], shipped_params, n_repeats=10, seed=seed
    )
    with tempfile.TemporaryDirectory() as tmp:
        ps = materialize_fileset(ctx, "probe", "_output", Path(tmp) / "_probe_sample")
        if not (ps / "frames.parquet").exists():
            raise RuntimeError(
                "the probe stage captured no cohort -> cannot run the TF-19 substitution probe (the headline "
                "deliverable). Check --probe-dataset / --probe-providers. Refusing to ship a spurious "
                "tf19_ready=False."
            )
        pf = read_parquet_file(ps / "frames.parquet")
        pa = read_parquet_file(ps / "actions.parquet")
        probe_meta = json.loads((ps / "meta.json").read_text(encoding="utf-8"))
    run_paired = cfg["run_paired"]
    phome = probe_meta["home_team_id"]
    probe_matches = probe_meta.get("probe_matches", [])
    match_groups = probe_meta.get("match_groups", {})
    train_groups = set(groups[ship_mask].tolist())
    in_training = {mid: bool(set(g) & train_groups) for mid, g in match_groups.items()}
    probe_meta["in_training_folds"] = in_training
    shipped_providers = set(candidates[shipped].get("providers", []))
    probe_provs_seen = {prov for prov, _mid in probe_matches}
    admitted = bool(run_paired and (not probe_provs_seen or probe_provs_seen & shipped_providers))
    try:
        gated_matches = _gated_probe_matches(probe_meta, admitted)
    except SystemExit as exc:  # the legacy refusal; a stage unit fails on an Exception, never exits the worker
        raise RuntimeError(str(exc)) from None
    if admitted:
        held_groups = {g for _prov, mid in gated_matches for g in match_groups.get(str(mid), [])}
        pf = pf[pf["game_id"].astype(str).isin(held_groups)]
        pa = pa[pa["game_id"].astype(str).isin(held_groups)]
        if pf.empty:
            raise RuntimeError(
                "Held-out probe matches resolved ZERO frames -- the probe sample is inconsistent with its "
                "meta.json match_groups. Re-run the probe stage."
            )
    elif probe_matches and all(in_training.get(str(m[1]), False) for m in probe_matches):
        print(
            "NOTE: every probe match sits in the shipped training corpus (single-candidate path) -- "
            "the substitution-probe statistic below is NOT held-out.",
            file=sys.stderr,
        )
    probe = XCROSS_TRAINING.gk_substitution_probe(model, pf, actions=pa, home_team_id=phome, n_frames=200, seed=seed)
    if not probe.get("tf19_ready", False):
        print(
            f"NOTE: tf19_ready=False ({probe.get('tf19_reason')}) -- surface ships, but flagged "
            "NOT TF-19-ready (loud, not silent).",
            file=sys.stderr,
        )
    return {
        "gk_block_ablation": gk_ablation,
        "gk_substitution_probe": probe,
        "permutation_importance": perm_imp,
        "score_differential_range_probe": cfg["score_differential_range_probe"],
        "probe_sample_matches": probe_matches,
        "probe_sample_in_training_folds": in_training,
        "probe_gated_on_held_out": bool(admitted),
        "tf19_ready": probe.get("tf19_ready", False),
    }


def _assemble_work(key, ctx):
    return _tat.assemble_work(SPEC, key, ctx)


PIPELINE = Pipeline(
    name="xcross_attempt",
    module="scripts.train_xcross_attempt",
    params=_PARAMS,
    stages=(
        ItemStage(
            name="extract",
            refs=_extract_refs,
            key=_source_key,
            load=_load_match,
            work=_extract_work,
            counters=functools.partial(_tat.extract_counters, training=XCROSS_TRAINING),
            reduce=_extract_reduce,
            reduce_order=_mid_of,
            declare=_extract_declare,
            cross_commit_version="xcross-extract-2",  # ADR-130: the extract carries the stoppage gate
            uses_dataset=True,
            max_failures=0,  # the legacy raised on any failed match
        ),
        ItemStage(
            name="probe",
            refs=_probe_refs,
            key=_source_key,
            load=_load_match,
            work=_probe_work,
            reduce=_probe_reduce,
            reduce_order=_mid_of,
            params=("probe_providers",),
            declare=_extract_declare,
            cross_commit_version="xcross-probe-2",  # ADR-130: the probe work filters through the stoppage gate
            uses_dataset=True,
            dataset_param="probe_dataset",
            max_failures=0,
        ),
        Stage(
            name="probe_comparison",
            units=lambda ctx: ["only"],
            work=_probe_comparison_work,
            needs=("extract",),
            reduce=lambda r, ctx: r["only"],
            params=("probe_comparison_providers",),
        ),
        Stage(
            name="prep",
            units=lambda ctx: ["only"],
            work=_prep_work,
            needs=("extract",),
            reduce=_prep_reduce,
            params=(
                "arms_json",
                "n_trials",
                "negative_subsample",
                "seed",
                "feature_set",
                "horizon_seconds",
                "probe_providers",
                "probe_comparison_providers",
                "ship_variant",
            ),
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
            needs=("extract", "prep", "select", "fit", "probe", "probe_comparison"),
            reduce=lambda r, ctx: r["only"],
        ),
    ),
    output="assemble",
)


# --------------------------------------------------------------------------- the HF job adapter (cycle 3a)
# What the HF job modules read of this model (spec 4.2): its registry spec, its head-to-head scorer and evals,
# and the public class that loads its artifact. Moved from scripts/hf_jobs/registry.py, headtohead.py and adopt.py.
def _score_xcross(committed_dir: Path, fresh_dir: Path, bundle: dict) -> dict:
    from silly_kicks.tracking import XCrossAttemptModel

    te = _fold_frame(bundle)
    feats, y = bundle["features"].iloc[te], np.asarray(bundle["y"])[te]
    out = {}
    for tag, d in (("committed", committed_dir), ("fresh", fresh_dir)):
        out[f"{tag}_pr_auc"] = pr_auc(y, np.asarray(XCrossAttemptModel.load(d).predict_proba(feats), dtype=float))
    return out


def _owner_eval_xcross(shards, home, actions_dir, feature_set: str = "faithful") -> dict:
    from silly_kicks.tracking import prepare_xcross_training_data

    return _tat._owner_eval_classifier(
        shards, home, actions_dir, prepare_xcross_training_data, feature_set, time_sources=SPEC.time_sources
    )


def _synthetic_bundle_xcross_attempt(committed_dir: Path) -> dict:
    """A tiny in-shape eval bundle for the head-to-head feasibility test: NOT real data, test only."""
    from silly_kicks.tracking import XCrossAttemptModel

    feats = _synthetic_feature_frame(committed_dir, 16, XCrossAttemptModel.load)
    return {"features": feats, "y": np.arange(16) % 2, "groups": np.arange(16) % 4}


ADAPTER = TrainerAdapter(
    spec=TrainerSpec(
        name="xcross_attempt",
        module="scripts.train_xcross_attempt",
        extras=(),
        base_args=("--n-trials", "50"),
        probe=True,  # held-out TF-19 probe from a staged per-game probe dataset (ADR-123: --probe-data-dir, no pining)
        visibility_gated=True,  # ships public/sc_extended/full; --arms policy computed off-HF (ADR-123 Amd B)
        # ADR-128: `--run-all --out` writes the bundle files directly (no xcross_attempt_v1/ subdir); the
        # controller adds `--dataset`, `--probe-dataset` and `--arms-json` (the off-HF arm policy).
        builds=(
            # No parameter match (ADR-128 item 17; owner 2026-11-09): CV parity certifies, in-sample is recorded.
            VariantBuild(
                "default", ("--feature-set", "faithful"), "tracking/_xcross_weights/default", "", in_sample_gate=False
            ),
            VariantBuild(
                "position_only",
                ("--feature-set", "position_only"),
                "tracking/_xcross_weights/position_only",
                "",
                feature_set="position_only",
            ),
        ),
        pipeline="scripts.train_xcross_attempt",
        cv_metric="candidates.{shipped_variant}.metrics.pr_auc",
        primary_metric="pr_auc",
        metric_direction="higher_better",
        delta=0.01,
        tier_certification={"public": "public", "sc_extended": "owner"},
    ),
    scorer=_score_xcross,
    synthetic_bundle=_synthetic_bundle_xcross_attempt,
    public_eval=None,
    owner_eval=_owner_eval_xcross,
    rows_eval=_feature_names,
    feature_set_eval=True,
    model_class="silly_kicks.tracking:XCrossAttemptModel",
    bundle_classes=None,
    integrity_family=True,
    campaign_params=None,
    card_rows=None,
    time_sources=SPEC.time_sources,
    estimated_positions=SPEC.estimated_positions,
)

if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
