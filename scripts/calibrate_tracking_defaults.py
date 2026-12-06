"""TF-24 calibration -- orchestrates the two Optuna studies + diagnostics.

Pure objectives/CV/gates live in silly_kicks.calibration; this script owns I/O (loaders), study
orchestration, the frozen-xT artifact, and the report + data/version manifest.

An ADR-128 pipeline (refit 4.144.0, the HF move). ``study`` loads the fold -- the objective's INPUT, every selected
unit's (actions, frames, home team) from the staged ``tracking_corpus`` -- in its one unit, so the fold is never a
second copy of the corpus (see `_load_fold`). Stage 2 fits its frozen xT on a HELD-OUT events corpus
(``xt_corpus``: at most 8 units per provider of ``events_corpus``, none of the calibration matches; id-space-safe)
and takes {beta, gamma} from the Stage-1 SELECTION artifact ``carrier_selected.json``, a declared campaign input
(the `check_stage1_argmax` run). Stage 1 also writes ``carrier_best.json`` (the raw sweep best).

Usage:
    python -m scripts.calibrate_tracking_defaults --run-all --out <dir> --stage 1 \
        --providers skillcorner,idsse,gradientsports --n-trials 100
    python -m scripts.calibrate_tracking_defaults --run-all --out <dir> --stage 2 \
        --providers skillcorner,idsse,gradientsports --n-trials 60     # + the declared carrier_selected.json
"""

from __future__ import annotations

import datetime as _dt
import gc
import json
import tempfile
from collections.abc import Iterable
from importlib.metadata import version
from pathlib import Path

import optuna
import pandas as pd
from ruthless import InProcessBackend, render_json, render_summary_md
from ruthless.strategies.optuna_ import OptunaStrategy

import silly_kicks
from scripts._stages import FileSet, ItemStage, Param, Pipeline, Stage, main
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


def _load_fold(loaded: Iterable[tuple], *, allow_large: bool) -> tuple[dict, dict]:
    """The {provider: [(actions, frames, home)]} fold + match_ids from ``loaded`` ``(provider, match_id, actions,
    frames, home)`` units.

    WHY THIS HAS NO SHARDS, unlike every other corpus walk in `scripts/` (ADR-052). What it accumulates is not a
    RESULT -- it is the Optuna objective's INPUT. ``fold`` holds the raw ``(actions, frames, home)`` triples, which
    `CachedObjective` prepares once and then re-reads on every trial; there is no per-match output to persist, so a
    shard here would be a second copy of the tracking corpus in a second format, and resuming it would still have to
    hand the whole thing to the objective. The held-out xT corpus is the walk whose per-match result IS a table, and
    that one is its own stage.
    """
    fold: dict[str, list[tuple]] = {}
    used_ids: dict[str, list[str]] = {}
    # ADR-068 RAM fail-fast: the fold IS the objective's input (no shards, load-everything is
    # intentional -- see the docstring), so a SILENT cap would corrupt the sweep. Instead REFUSE
    # loudly before an OOM: accumulate the fold's footprint and raise the moment it passes a
    # fraction of available RAM, naming the existing bound flags. `--allow-large` disables it (DGX).
    budget = None if allow_large else _load_budget_bytes()
    fold_bytes = 0
    for provider, mid, actions, frames, home in loaded:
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


def _held_out_refs(refs, calib_ids: set[str], *, per_provider_cap: int = 8) -> list:
    """The held-out xT corpus: per provider, the first ``per_provider_cap`` staged refs (listing order) whose
    match (``ref.game``) is not a calibration match -- enough matches for a stable xT grid, disjoint from the fold by
    construction."""
    counts: dict[str, int] = {}
    held: list = []
    for ref in refs:
        if str(ref.game) in calib_ids or counts.get(ref.provider, 0) >= per_provider_cap:
            continue
        counts[ref.provider] = counts.get(ref.provider, 0) + 1
        held.append(ref)
    return held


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


# ---- the ADR-128 pipeline (refit 4.144.0, the HF move) -------------------------------------------------------------


def stage1_trials(store: Path) -> list[dict]:
    """The COMPLETE trials of a Stage-1 store that carry ``beta`` and ``gamma``, in trial order: what
    `check_stage1_argmax` reads (its recorded optimum's neighbours). The sqlite store itself carries run timestamps,
    so the run writes this table instead of the store."""
    study = optuna.load_study(study_name=None, storage=f"sqlite:///{store}")
    return [
        {"number": t.number, "beta": float(t.params["beta"]), "gamma": float(t.params["gamma"]), "value": t.value}
        for t in sorted(study.trials, key=lambda t: t.number)
        if t.state.name == "COMPLETE" and {"beta", "gamma"} <= set(t.params)
    ]


def _providers(params) -> list[str]:
    return [p for p in (params["providers"] or "").split(",") if p]


def _calibration_refs(ctx) -> list:
    """The fold's staged units: the given providers, the ``--match-ids`` pins, at most ``--max-matches-per-provider``
    per provider."""
    from scripts._driver_sources import staged_source

    p = ctx.params
    match_ids = _parse_match_ids(p["match_ids"].split(";")) if p["match_ids"] else None
    return staged_source(
        ctx.data_root, p["dataset"], providers=_providers(p), match_ids=match_ids,
        max_per_provider=p["max_matches_per_provider"],
    )[0]  # fmt: skip


def _xt_refs(ctx) -> list:
    """Stage 2's held-out xT units of the events corpus; none for another stage."""
    from scripts._driver_sources import staged_source

    if ctx.params["stage"] != "2":
        return []
    calib_ids = {str(r.game) for r in _calibration_refs(ctx)}
    events = staged_source(
        ctx.data_root, ctx.params["probe_dataset"], providers=_providers(ctx.params), events_only=True
    )
    return _held_out_refs(events[0], calib_ids)


def _xt_load(ref, ctx):
    from scripts._driver_sources import staged_load

    return staged_load(ctx.data_root, ctx.params["probe_dataset"], ref, events_only=True)


def _xt_reduce(results, ctx) -> pd.DataFrame:
    frames = [results[k] for k in sorted(results) if len(results[k])]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=_XT_COLS)


def _study_files(ctx) -> list[str]:
    return [f for r in _calibration_refs(ctx) for f in r.files]


def _study(key, ctx) -> FileSet:
    from scripts._driver_sources import declared_run_files, staged_load
    from scripts._input_contract import declare_inputs
    from scripts._provenance import objective_id
    from silly_kicks.calibration._xt import fit_frozen_xt, save_xt

    p = ctx.params
    stage = p["stage"]
    refs = _calibration_refs(ctx)
    loaded = (
        (lm.provider, str(lm.match_id), lm.actions, lm.frames, lm.home_team_id)
        for lm in (staged_load(ctx.data_root, p["dataset"], r, tracking_limit=p["tracking_limit"]) for r in refs)
    )
    fold, used_ids = _load_fold(loaded, allow_large=p["allow_large"])

    xt = None
    carrier_params = None
    if stage == "2":
        corpus = ctx.upstream("xt_corpus")
        if not len(corpus):
            raise ValueError("the held-out xT corpus is empty -- no match contributed any actions")
        calib_ids = {str(m) for ids in used_ids.values() for m in ids}
        overlap = {str(g) for g in corpus["game_id"].unique()} & calib_ids
        if overlap:  # held-out corpus must be disjoint by construction
            raise ValueError(f"held-out xT corpus overlaps calibration matches: {sorted(overlap)[:5]}")
        xt = fit_frozen_xt(
            corpus,
            exclude_match_ids=set(),
            match_id_col="game_id",
            source="events_corpus:held-out",
            fit_date=_dt.date.today().isoformat(),
        )
        # {beta, gamma} from the Stage-1 SELECTION artifact (a declared campaign input); tolerance_m is HELD
        # (ADR-060), not read from the file. Refuses an unprovenanced / dirty upstream.
        selection = declared_run_files(("carrier_selected.json",), producer="check_stage1_argmax")
        carrier_params = _load_carrier_selection(selection["carrier_selected.json"])

    # one ruthless store identity per (objective class, code commit, declared inputs); n_trials is a resume knob.
    objective_cls = CarrierAccuracyObjective if stage == "1" else AugmentedVaepBrierObjective
    oid = objective_id(
        objective_cls,
        declare_inputs(
            driver="calibrate_tracking_defaults",
            args={k: v for k, v in p.items() if k != "n_trials"},
            match_ids=used_ids,
            stage=stage,
        ),
        prov=ctx.prov,
    )
    files: dict[str, bytes] = {}
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = str(Path(tmp_dir).resolve())
        result, objective = run_stage(
            stage=int(stage) if stage != "diagnostics" else "diagnostics",
            fold=fold,
            n_trials=p["n_trials"],
            seed=p["seed"],
            store_path=str(Path(tmp) / "tc.db"),  # a fresh temporary store per unit: no id-keyed name
            xt=xt,  # FrozenXt artifact; the Stage-2 objective unwraps the inner ExpectedThreat itself
            carrier_params=carrier_params,
            objective_id=oid,
        )
        if xt is not None:
            save_xt(xt, Path(tmp) / "calibration_xt.npz")
            files["calibration_xt.npz"] = (Path(tmp) / "calibration_xt.npz").read_bytes()
        if stage == "1":  # what check_stage1_argmax reads of the store (the store is a temporary file of the unit)
            files["stage1_trials.json"] = json.dumps(stage1_trials(Path(tmp) / "tc.db"), indent=2).encode("utf-8")
        # A finished optuna study keeps its sqlite file open until the garbage collector frees its objects (they form
        # reference cycles), and Windows cannot delete an open file: collect before the temporary folder goes. The
        # module imports optuna at its top for the same reason: optuna's import keeps the import errors of its
        # optional extras with their tracebacks, so a first import inside ruthless's study run would pin that run's
        # frame, its study and the open store for the life of the process.
        gc.collect()

    # Stage 1 writes carrier_best.json so the selection consumes a RECORDED artifact (not hand-typed).
    if stage == "1" and result.best is not None:
        best_carrier = {k: result.best.candidate.params[k] for k in ("beta", "gamma")}
        files["carrier_best.json"] = json.dumps(best_carrier, indent=2).encode("utf-8")
        print(f"Wrote carrier_best.json: {best_carrier}")

    manifest = build_manifest(
        source="tracking_corpus",
        seed=p["seed"],
        n_trials=p["n_trials"],
        match_ids=used_ids,
        xt=xt,
        stage=stage,
        diagnostics=getattr(objective, "diagnostics", None),
    )
    report = {
        "ruthless": json.loads(render_json(result)),
        "calibration_manifest": manifest,
        "run_commit": ctx.prov["commit"],
        "run_tree_dirty": ctx.prov["dirty"],
    }
    md = (
        render_summary_md(result)
        + "\n\n## Calibration manifest\n\n```json\n"
        + json.dumps(manifest, indent=2)
        + "\n```\n"
    )

    # the Optuna store's temporary path is written as <unit-temp>, so a re-run of the same inputs writes the same bytes
    def untemp(text: str) -> str:
        return text.replace(json.dumps(tmp)[1:-1], "<unit-temp>").replace(tmp, "<unit-temp>")

    files["calibration_report.json"] = untemp(json.dumps(report, indent=2)).encode("utf-8")
    files["calibration_report.md"] = untemp(md).encode("utf-8")
    print(render_summary_md(result))
    print(f"Best: {result.best.metrics if result.best else None}")
    return FileSet(files)


_SELECTION = ("stage", "providers", "match_ids", "max_matches_per_provider")

PIPELINE = Pipeline(
    name="calibrate_tracking_defaults",
    module="scripts.calibrate_tracking_defaults",
    params=(
        Param("dataset", str, "tracking_corpus", help="the staged tracking corpus (the fold)"),
        Param("probe_dataset", str, "events_corpus", help="the staged events corpus (Stage 2's held-out xT)"),
        Param("stage", str, None, help="1 (carrier) or 2 (VAEP Brier)"),
        Param("providers", str, None, help="comma-separated providers (no default: the corpus is by argument)"),
        Param("n_trials", int, 100),
        Param("seed", int, 42),
        Param("match_ids", str, None, help="PROVIDER:id1,id2[;PROVIDER:...] restricting the fold"),
        Param("max_matches_per_provider", int, None, help="cap the matches loaded per provider (bounds memory)"),
        Param("tracking_limit", int, None, help="cap the frames loaded per match (bounds memory)"),
        Param("allow_large", flag=True, help="skip the RAM fail-fast guard of the fold (a box that holds it)"),
    ),
    stages=(
        ItemStage(
            name="xt_corpus",
            refs=_xt_refs,
            key=lambda ref: ref.key,
            load=_xt_load,
            work=lambda item, ctx: item.actions[[c for c in _XT_COLS if c in item.actions.columns]],
            reduce=_xt_reduce,
            params=_SELECTION,
            declare=lambda p: {"xt_cols": list(_XT_COLS)},
            uses_dataset=True,
            dataset_param="probe_dataset",
        ),
        Stage(
            name="study",
            units=lambda ctx: ["only"],
            work=_study,
            needs=("xt_corpus",),
            reduce=lambda r, ctx: r["only"],
            params=(*_SELECTION, "n_trials", "seed", "tracking_limit", "allow_large"),
            uses_dataset=True,
            dataset_files=_study_files,
        ),
    ),
    output="study",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
