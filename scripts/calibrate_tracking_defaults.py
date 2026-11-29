"""TF-24 calibration CLI -- orchestrates the two Optuna studies + diagnostics.

Pure objectives/CV/gates live in silly_kicks.calibration; this script owns I/O (loaders), study
orchestration, the frozen-xT artifact, and the report + data/version manifest.

Usage (all three providers come from pining: SkillCorner+IDSSE public, GS via owner token):
    python scripts/calibrate_tracking_defaults.py --stage 1 --source pining \
        --providers skillcorner idsse gradientsports --n-trials 100 --store tc3_stage1.db
    python scripts/calibrate_tracking_defaults.py --stage 2 --source pining \
        --providers skillcorner idsse gradientsports --n-trials 60 --store tc3_stage2.db \
        --xt-artifact calibration_xt.npz --carrier-best carrier_best.json

The frozen-xT corpus (bronze.spadl_actions) is fetched via Databricks regardless of --source
(it is the disjoint exogenous corpus, not calibration data) unless --xt-corpus-source pining is
used (default -- id-space-safe held-out fit); DATABRICKS_* env vars are needed only for the
databricks xT corpus, not for the pining match loads.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
from importlib.metadata import version

import pandas as pd
from ruthless import InProcessBackend, render_json, render_summary_md
from ruthless.strategies.optuna_ import OptunaStrategy

import silly_kicks
from scripts._parquet_bytes import read_parquet_file
from silly_kicks.calibration import stage1_config, stage2_config
from silly_kicks.calibration._carrier_objective import CarrierAccuracyObjective
from silly_kicks.calibration._vaep_brier_objective import AugmentedVaepBrierObjective

_XT_COLS = ["game_id", "start_x", "start_y", "end_x", "end_y", "type_id", "result_id"]


def build_manifest(*, source, seed, n_trials, match_ids, xt, stage, diagnostics=None) -> dict:
    """Data + version manifest for auditability (spec section 6 R3)."""
    manifest = {
        "stage": stage,
        "source": source,
        "seed": seed,
        "n_trials": n_trials,
        "match_ids": match_ids,
        "silly_kicks_version": silly_kicks.__version__,  # source truth (editable-install safe)
        "ruthless_version": version("ruthless-efficiency"),
        "xgboost_version": version("xgboost"),
        "generated_date": _dt.date.today().isoformat(),
    }
    if xt is not None:
        manifest["xt_artifact"] = xt.manifest()  # includes n_excluded (H2 audit)
    if diagnostics:
        manifest["diagnostics"] = diagnostics  # excluded_providers (M1) + das_degraded (M8)
    return manifest


def run_stage(*, stage, fold, n_trials, seed, store_path, xt, carrier_params, objective_id):
    """Run one Optuna stage on an already-loaded fold (the testable seam -- no I/O).

    Returns (result, objective) so the caller can read objective.diagnostics (M1/M8) for the
    manifest and the Stage-1 best params for the carrier_best.json handoff (M9).

    ``objective_id`` (D21) keys the ruthless 0.7.0 store; ``main`` derives it, tests pass a literal.
    """
    if stage == 1:
        objective = CarrierAccuracyObjective(fold)
        config = stage1_config(n_trials=n_trials, store_path=store_path, objective_id=objective_id)
    elif stage == 2:
        objective = AugmentedVaepBrierObjective(fold=fold, xt=xt, carrier_params=carrier_params, seed=seed)
        config = stage2_config(n_trials=n_trials, store_path=store_path, objective_id=objective_id)
    else:
        raise ValueError(f"unknown stage {stage}")
    result = OptunaStrategy(config, seed=seed).run(objective, backend=InProcessBackend())
    return result, objective


def _parse_match_ids(raw):
    """Parse repeatable ``--match-ids PROVIDER:id1,id2`` into ``{provider: [ids]}`` (or None)."""
    if not raw:
        return None
    parsed: dict[str, list[str]] = {}
    for entry in raw:
        provider, _, ids = entry.partition(":")
        provider = provider.strip()
        if not provider or not ids.strip():
            raise ValueError(f"--match-ids expects 'PROVIDER:id1,id2', got {entry!r}")
        parsed.setdefault(provider, []).extend(i.strip() for i in ids.split(",") if i.strip())
    return parsed


def _assert_match_game_id_consistent(provider: str, mid: str, actions, frames) -> None:
    """Fail loud if a match's actions and frames disagree on ``game_id``.

    Every tracking-feature join (ball carrier, DAS, defensive line, team shape) keys on
    ``(game_id, period_id, frame_id)``. A mismatch silently drops EVERY row for the match, so the
    provider contributes ~0 signal and is quietly excluded by ``signal_sanity`` -- calibrating on
    fewer providers than the operator requested (the IDSSE ``game_id=None`` regression). Surface it
    instead of degrading the fold in silence; the loader must stamp a consistent game_id on both.
    """
    a_ids = set(actions["game_id"].dropna().unique()) if "game_id" in actions.columns else set()
    f_ids = set(frames["game_id"].dropna().unique()) if "game_id" in frames.columns else set()
    if not a_ids or not f_ids or {str(x) for x in a_ids} != {str(x) for x in f_ids}:
        raise ValueError(
            f"{provider} match {mid}: actions game_id {sorted(map(str, a_ids)) or '[none]'} != frames "
            f"game_id {sorted(map(str, f_ids)) or '[none]'}. Tracking-feature joins key on game_id, so "
            f"this silently drops the whole match (0 carrier signal -> provider excluded). The loader "
            f"must stamp a consistent game_id on both actions and frames."
        )


def _load_budget_bytes(*, fraction: float = 0.6) -> int:
    """RAM fail-fast budget for :func:`_load_fold` (ADR-068): a fraction of AVAILABLE memory, so the
    guard fires on a constrained container (HF-Jobs, small VM) and effectively never on a large box
    (DGX). Falls back to a conservative fixed assumption when ``psutil`` is unavailable."""
    try:
        import psutil

        return int(psutil.virtual_memory().available * fraction)
    except Exception:
        return int(8 * 1e9 * fraction)  # conservative 8 GB assumption when psutil is absent


def _load_fold(args):
    """Wire the chosen loader into the {provider: [(actions, frames, home)]} fold + match_ids.

    WHY THIS LOOP HAS NO SHARDS, unlike every other corpus walk in `scripts/` (ADR-052). What it
    accumulates is not a RESULT -- it is the Optuna objective's INPUT. ``fold`` holds the raw
    ``(actions, frames, home)`` triples, which `CachedObjective` prepares once and then re-reads on
    every trial; there is no per-match output to persist, so a shard here would be a second copy of
    the tracking corpus in a second format, and resuming it would still have to hand the whole
    thing to the objective. The resilience this loop can actually have is paying the DOWNLOAD only
    once, which is what ``--cache-dir`` does through the loader's own artifact cache; the xT-corpus
    walk in `_load_xt_corpus_pining` is the one whose per-match result IS a table, and that is the
    one that shards.
    """
    if args.source == "pining":
        import scripts._loader_pining as loader
    else:
        import scripts._loader_databricks as loader
    match_ids = _parse_match_ids(getattr(args, "match_ids", None))
    # Memory bounds: tracking_limit caps frames/match; max_per_provider caps matches/provider.
    # Both default to None (load everything) for back-compat; set them to run the sweep locally.
    load_kwargs = dict(
        providers=args.providers,
        match_ids=match_ids,
        tracking_limit=getattr(args, "tracking_limit", None),
        max_per_provider=getattr(args, "max_matches_per_provider", None),
    )
    # Pining-only: the artifact cache is a downloaded-file store, which bronze has no analogue for.
    if args.source == "pining" and getattr(args, "cache_dir", None):
        load_kwargs["cache_dir"] = args.cache_dir
    fold: dict[str, list[tuple]] = {}
    used_ids: dict[str, list[str]] = {}
    # ADR-068 RAM fail-fast: the fold IS the objective's input (no shards, load-everything is
    # intentional -- see the docstring), so a SILENT cap would corrupt the sweep. Instead REFUSE
    # loudly before an OOM: accumulate the fold's footprint and raise the moment it passes a
    # fraction of available RAM, naming the existing bound flags. `--allow-large` disables it (DGX).
    budget = None if getattr(args, "allow_large", False) else _load_budget_bytes()
    fold_bytes = 0
    for provider, mid, actions, frames, home in loader.load_matches(**load_kwargs):  # type: ignore[reportArgumentType]
        _assert_match_game_id_consistent(provider, mid, actions, frames)
        fold.setdefault(provider, []).append((actions, frames, home))
        used_ids.setdefault(provider, []).append(mid)
        if budget is not None:
            fold_bytes += int(actions.memory_usage(deep=True).sum()) + int(frames.memory_usage(deep=True).sum())
            if fold_bytes > budget:
                raise RuntimeError(
                    f"_load_fold: the calibration corpus has accumulated {fold_bytes / 1e9:.1f} GB, "
                    f"past the {budget / 1e9:.1f} GB fail-fast budget (60% of available RAM). A silent "
                    f"subset would corrupt the sweep (the fold IS the objective's input), so this "
                    f"refuses BEFORE an OOM. Bound the corpus with --max-matches-per-provider / "
                    f"--tracking-limit, or pass --allow-large on a box that can hold the full corpus."
                )
    return fold, used_ids


def _resolve_xt(args, fold, used_ids):
    """Fit-and-freeze the xT artifact on a disjoint corpus, or load + sha256-verify (N1)."""
    from pathlib import Path

    from silly_kicks.calibration._xt import fit_frozen_xt, load_xt, save_xt

    if args.xt_artifact and Path(args.xt_artifact).exists():
        return load_xt(args.xt_artifact)

    calib_ids = {str(m) for ids in used_ids.values() for m in ids}
    if args.xt_corpus_source == "pining":
        corpus, corpus_ids = _load_xt_corpus_pining(args, calib_ids)
        overlap = corpus_ids & calib_ids
        if overlap:  # held-out corpus must be disjoint by construction
            raise ValueError(f"pining xT corpus overlaps calibration matches: {sorted(overlap)[:5]}")
        frozen = fit_frozen_xt(
            corpus,
            exclude_match_ids=set(),
            match_id_col="game_id",
            source="pining:held-out",
            fit_date=_dt.date.today().isoformat(),
        )
    else:  # databricks
        corpus = _load_xt_corpus_databricks()
        frozen = fit_frozen_xt(
            corpus,
            exclude_match_ids=calib_ids,
            match_id_col="game_id",
            source="bronze.spadl_actions",
            fit_date=_dt.date.today().isoformat(),
        )
    if args.xt_artifact:
        save_xt(frozen, args.xt_artifact)
    return frozen


def _load_xt_corpus_pining(args, calib_ids) -> tuple[pd.DataFrame, set[str]]:
    """Load actions from pining matches NOT in the calibration set (id-space-safe corpus, N1).

    The xT grid consumes ACTIONS only, so this is an EVENTS-ONLY pass over match REFS (ADR-052 D14):
    the resume check fires on the ref BEFORE the load, so a resumed run re-downloads nothing, and the
    frame cap is gone because no tracking is fetched at all. It routes through the admitted
    `events_only_loader`, so a SkillCorner match the S1 geometry gate excluded on the tracking side is
    admitted iff its EVENTS pass the Task-0 check -- which is why the admission artifact's digest joins
    the token (spec section 7 generation move).
    """
    from pathlib import Path

    import scripts._loader_pining as pining_loader
    from scripts._driver import for_each, shard_path
    from scripts._events_admission import events_only_loader

    per_provider_cap = 8  # bound the corpus; enough matches for a stable xT grid
    counts: dict[str, int] = {}
    held_out_refs: list = []
    for ref in pining_loader.list_match_refs(providers=args.providers):
        if str(ref.match_id) in calib_ids or counts.get(ref.provider, 0) >= per_provider_cap:
            continue
        counts[ref.provider] = counts.get(ref.provider, 0) + 1
        held_out_refs.append(ref)

    load, admission = events_only_loader(
        held_out_refs,
        cache_dir=getattr(args, "cache_dir", None),
        allow_unmeasured=getattr(args, "allow_unmeasured", False),
    )

    def _work(item):
        return item.actions[[c for c in _XT_COLS if c in item.actions.columns]]

    # What determines a shard's CONTENT: the columns kept. The held-out SELECTION is not declared --
    # it is derived from the calibration set, so narrowing the calibration corpus widens this one, and
    # re-downloading a match already on disk because a different match joined the set would be waste.
    # The admission digest joins the token because the events-only corpus now DEPENDS on the artifact
    # (it admits the sound S1-excluded SkillCorner matches); omitted when None (no SkillCorner ref).
    token_inputs: dict[str, object] = {"xt_cols": list(_XT_COLS)}
    if admission.digest is not None:
        token_inputs["admission_digest"] = admission.digest

    res = for_each(
        held_out_refs,
        key=lambda r: r.key,
        load=load,
        work=_work,
        shard_root=Path(f"{args.report_out}_xt_corpus_shards"),
        token_inputs=token_inputs,
        tag="xt_corpus",
        label="match",
    )
    if res.failures:
        raise RuntimeError(f"{len(res.failures)} xT-corpus match(es) failed: {res.failures}")

    # Combined from THIS PASS'S SHARD keys (no partition surface here -- see `reconcile`'s
    # precondition). `shard_keys`, not `keys`: an S1-excluded key has a `.excluded.json` marker and no
    # parquet. `corpus_ids` counts matches that CONTRIBUTED ACTIONS -- the set feeds one disjointness
    # assertion over ids that exclude `calib_ids` by construction, so a match contributing zero
    # actions is not in the corpus in the sense that check is about.
    parts, corpus_ids = [], set()
    for k in res.shard_keys:
        frame = read_parquet_file(shard_path(res.shard_dir, k))
        if len(frame):
            parts.append(frame)
            corpus_ids.add(k.split("__", 1)[1])
    if not parts:
        raise ValueError("the held-out xT corpus is empty -- no match contributed any actions")
    return pd.concat(parts, ignore_index=True), corpus_ids


def _load_carrier_selection(path) -> dict:
    """Read the Stage-1 selection artifact and build Stage-2's carrier params.

    `tolerance_m` is NOT read from the file -- it is a held constant sourced from
    DEFAULT_CARRIER_PARAMS (ADR-060). The upstream artifact must carry clean provenance, or Stage 2
    refuses it (missing manifest == dirty; the corpus-driver family rule).
    """
    from silly_kicks.tracking._ball_carrier import DEFAULT_CARRIER_PARAMS

    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    missing = {"beta", "gamma"} - set(data)
    if missing:
        raise ValueError(f"{path}: carrier selection missing keys {sorted(missing)} -- run Stage 1 first")
    if not data.get("run_commit"):
        raise ValueError(f"{path}: no run_commit provenance -- an unprovenanced upstream is treated as dirty")
    if data.get("run_tree_dirty") is not False:
        raise ValueError(
            f"{path}: upstream run_tree_dirty={data.get('run_tree_dirty')!r} -- refusing a dirty selection"
        )
    return {
        "tolerance_m": DEFAULT_CARRIER_PARAMS["tolerance_m"],
        "beta": float(data["beta"]),
        "gamma": float(data["gamma"]),
    }


def _load_xt_corpus_databricks() -> pd.DataFrame:
    """Load the xT-fit corpus from bronze.spadl_actions -- ONLY the columns ExpectedThreat needs (N3)."""
    import scripts._loader_databricks as databricks_loader

    conn = databricks_loader._connect()
    try:
        cur = conn.cursor()
        cols = ", ".join(_XT_COLS)
        return databricks_loader._query_param(cur, f"SELECT {cols} FROM soccer_analytics.bronze.spadl_actions")  # noqa: S608
    finally:
        conn.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="TF-24 tracking-defaults calibration")
    ap.add_argument("--stage", choices=["1", "2", "diagnostics"], required=True)
    ap.add_argument("--source", choices=["pining", "databricks", "auto"], default="pining")
    ap.add_argument("--providers", nargs="+", required=True)
    ap.add_argument("--n-trials", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--store", required=True)
    ap.add_argument("--xt-artifact", default=None)
    ap.add_argument("--xt-corpus-source", choices=["pining", "databricks"], default="pining")
    ap.add_argument(
        "--carrier-best",
        default=None,
        help="the Stage-1 SELECTION artifact carrier_selected.json (NOT the raw sweep best)",
    )
    ap.add_argument("--report-out", default="calibration_report")
    ap.add_argument(
        "--match-ids",
        action="append",
        default=None,
        metavar="PROVIDER:id1,id2",
        help="Restrict to specific match ids per provider (repeatable), e.g. "
        "--match-ids gradientsports:10517,10519 --match-ids idsse:M1",
    )
    ap.add_argument(
        "--max-matches-per-provider",
        type=int,
        default=None,
        help="Cap the number of matches loaded per provider (bounds memory; prevents the "
        "TF-24 sweep OOM when loading all matches at full tracking depth locally).",
    )
    ap.add_argument(
        "--tracking-limit",
        type=int,
        default=None,
        help="Cap frames loaded per match (passed to the kloppy parsers; bounds memory).",
    )
    ap.add_argument(
        "--cache-dir",
        default=None,
        help="Persist every downloaded pining artifact here and reuse it on re-runs. The "
        "calibration fold cannot be sharded (it IS the objective's input, see _load_fold), so "
        "this is the resilience that loop can have: a crashed sweep re-reads from disk instead "
        "of re-downloading the tracking corpus. Ignored for --source databricks.",
    )
    ap.add_argument(
        "--allow-unmeasured",
        action="store_true",
        help="admit unmeasured SkillCorner matches into the events-only held-out xT corpus "
        "(recorded; else the pass refuses, naming them).",
    )
    ap.add_argument(
        "--allow-dirty",
        action="store_true",
        help="permit a dev run from a modified tree; the report still records dirty: true",
    )
    ap.add_argument(
        "--allow-large",
        action="store_true",
        help="skip the RAM fail-fast guard in _load_fold (default: refuse BEFORE OOM when the "
        "accumulating fold would exceed available memory). Use on a box you know can hold the "
        "full corpus, e.g. DGX.",
    )
    args = ap.parse_args()

    # ADR-037: refuse BEFORE `_load_fold` downloads the pining tracking corpus. The harness
    # RECOMMENDS library defaults, so its manifest is cited in an apply-PR -- a recommendation
    # nobody can trace back to a commit cannot be reproduced or audited.
    from scripts._input_contract import declare_inputs
    from scripts._provenance import git_provenance, objective_id, require_clean_tree, store_path_for

    provenance = require_clean_tree(git_provenance(), allow_dirty=args.allow_dirty)

    fold, used_ids = _load_fold(args)

    xt = None
    carrier_params = None
    if args.stage == "2":
        xt = _resolve_xt(args, fold, used_ids)  # pining held-out (default) / databricks bronze
        # {beta, gamma} from the Stage-1 SELECTION artifact; tolerance_m is HELD (ADR-060), not read
        # from the file. Refuses an unprovenanced / dirty upstream.
        carrier_params = _load_carrier_selection(args.carrier_best)

    # D21: one ruthless store identity per (objective class, code commit, declared inputs). The two
    # stages use different objectives (distinct qualnames); `stage` is kept explicit per the per-site
    # rule. Output / resume-only knobs (store path, n_trials, allow_dirty, report_out) are excluded so
    # they never fork the store key; every other CLI arg is an input the objective depends on.
    resume_knobs = {"store", "n_trials", "allow_dirty", "report_out"}
    objective_cls = CarrierAccuracyObjective if args.stage == "1" else AugmentedVaepBrierObjective
    oid = objective_id(
        objective_cls,
        declare_inputs(
            driver="calibrate_tracking_defaults",
            args={k: v for k, v in vars(args).items() if k not in resume_knobs},
            match_ids=used_ids,
            stage=args.stage,
        ),
        prov=provenance,
    )

    result, objective = run_stage(
        stage=int(args.stage) if args.stage != "diagnostics" else "diagnostics",
        fold=fold,
        n_trials=args.n_trials,
        seed=args.seed,
        store_path=store_path_for(args.store, oid),  # a dirty id opens a fresh store, never --store itself
        xt=xt,  # FrozenXt artifact; the Stage-2 objective unwraps the inner ExpectedThreat itself
        carrier_params=carrier_params,
        objective_id=oid,
    )

    # M9: Stage 1 writes carrier_best.json so Stage 2 consumes a RECORDED artifact (not hand-typed).
    if args.stage == "1" and result.best is not None:
        best_carrier = {k: result.best.candidate.params[k] for k in ("beta", "gamma")}
        with open(args.carrier_best or "carrier_best.json", "w", encoding="utf-8") as fh:
            json.dump(best_carrier, fh, indent=2)
        print(f"Wrote carrier_best.json: {best_carrier}")

    manifest = build_manifest(
        source=args.source,
        seed=args.seed,
        n_trials=args.n_trials,
        match_ids=used_ids,
        xt=xt,
        stage=args.stage,
        diagnostics=getattr(objective, "diagnostics", None),
    )
    report = {
        "ruthless": json.loads(render_json(result)),
        "calibration_manifest": manifest,
        "run_commit": provenance["commit"],
        "run_tree_dirty": provenance["dirty"],
    }
    with open(f"{args.report_out}.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    with open(f"{args.report_out}.md", "w", encoding="utf-8") as fh:
        fh.write(render_summary_md(result))
        fh.write("\n\n## Calibration manifest\n\n```json\n")
        fh.write(json.dumps(manifest, indent=2))
        fh.write("\n```\n")
    print(render_summary_md(result))
    print(f"Best: {result.best.metrics if result.best else None}")


if __name__ == "__main__":
    main()
