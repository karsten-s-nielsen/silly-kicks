#!/usr/bin/env python
"""The coordination pipeline (TF-58): it derives the parameters, and it validates the measures -- REPORTED, never gated.

Stages (one unit for each staged match, but for the three with the one unit ``only``):
  ``cutoffs`` -> ``camera`` -> ``gap`` -> ``signals`` -> ``parameters`` -> ``occlusion`` -> ``derivation``
      the parameters of each provider and the pooled base (``scripts._coordination_derivation``, spec 8.2)
  ``metrics``    with these parameters, all family tables, the windows and the two tables of H7
  ``stoppage``   the providers with a true ``ball_state`` (D20): the tables under each of ``STOPPAGE_MODES`` and the
                 agreement of the event-derived stoppages with the true ones
  ``numerics``   the production numerics against the reference numerics (``scripts._coordination_numerics``, ADR-111)
  ``report``     the files: ``derivation.json``, ``metrics.json``, ``numerics_noflip.json``, ``report.md`` and
                 ``camera_error.md``

``metrics.json`` holds the seven pre-registered hypotheses (H1-H7, spec 8.5), per-construct reliability, cross-provider
poolability, the stoppage leg, the occlusion error curves and the real-data liveness of every metric column. A failed
hypothesis is a RECORDED finding for the owner to rule on (ADR); nothing is auto-dropped, nothing here changes a library
default. Hypothesis thresholds live ONLY in ``scripts._coordination_thresholds`` (referenced, never inlined -- an AST
guard holds this file to it).

    python -m scripts.validate_team_coordination --run-all --store <store> --data-root <root> --dataset coordination \\
        --corpus-visibility sc_extended --out <folder>
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Literal, NamedTuple

import numpy as np
import pandas as pd

from scripts import _coordination_derivation as derivation
from scripts import _coordination_numerics as numerics
from scripts import _coordination_thresholds as thr
from scripts._coordination_bars import judge_all
from scripts._coordination_corpus import (
    TF58_PROVIDERS,
    StoredTables,
    by_provider,
    match_tables,
    params_token,
    split_tables,
    store_tables,
)
from scripts._coordination_derivation import (
    _FAMILY_METRIC,
    CAMERAS,
    OCCLUSION_PROVIDERS,
    _interim_params,
    occlusion_match,
    reduce_cutoffs,
)
from scripts._coordination_gaps import detection_gap_rule
from scripts._coordination_hypotheses import evaluate_hypotheses, gated_pass, halves_with_a_value
from scripts._coordination_numerics import numerics_match, reduce_numerics
from scripts._coordination_occlusion import reduce_camera
from scripts._coordination_params_codegen import params_from_derivation
from scripts._coordination_reliability import (
    CONSTRUCT_KEY_COLS,
    RELIABILITY_BOOTSTRAP_DRAWS,
    build_constructs_report,
)
from scripts._coordination_report import render_camera_error, render_report
from scripts._driver_sources import StagedRef, dataset_dir, read_dataset_parquet, staged_flat_refs
from scripts._input_contract import declare_inputs
from scripts._provenance import git_provenance, require_clean_tree
from scripts._stages import FileSet, ItemStage, Param, Pipeline, Stage, combine_frames, done_results
from scripts._stages import main as stages_main
from silly_kicks.coordination import (
    COORDINATION_CLUSTER_PLAYER_METRIC_COLUMNS,
    COORDINATION_CLUSTER_TEAM_METRIC_COLUMNS,
    COORDINATION_PAIR_METRIC_COLUMNS,
    COORDINATION_PAIR_PHASE_METRIC_COLUMNS,
    COORDINATION_RSI_METRIC_COLUMNS,
    COORDINATION_SPECTRAL_METRIC_COLUMNS,
    COORDINATION_TEAM_SYNC_METRIC_COLUMNS,
    CoordinationParams,
)
from silly_kicks.coordination._windows import resolve_stoppages
from silly_kicks.tracking import dead_ball_observed
from silly_kicks.tracking._geometry import GEOMETRY_VERSION

#: The metrics.json top-level ``schema_version`` (A-09 per-construct contract); bump on a schema change.
_METRICS_SCHEMA_VERSION = "tf58-metrics-3"
#: The final validation surrogate count (spec 8.5): a full baseline draw. Single-sourced in
#: _coordination_thresholds (referenced, never inlined, so the threshold-literal gate stays green; review A-41/A-56).
D3_N_SURROGATES = thr.D3_N_SURROGATES
#: The D20 stoppage leg runs only where the file shows when the ball is dead: the leg measures the error of the
#: event-derived approximation against it.
STOPPAGE_PROVIDERS = tuple(p for p in TF58_PROVIDERS if dead_ball_observed(p))
#: The three window-splitting regimes the stoppage leg compares (C12): true dead-ball, event-derived, none.
STOPPAGE_MODES = ("ball_state", "events", "none")

#: Every family's declared metric columns, for the real-data liveness sweep (spec 8.5).
_TABLE_METRIC_COLUMNS: Mapping[str, tuple[str, ...]] = {
    "pair": COORDINATION_PAIR_METRIC_COLUMNS,
    "pair_phase": COORDINATION_PAIR_PHASE_METRIC_COLUMNS,
    "spectral": COORDINATION_SPECTRAL_METRIC_COLUMNS,
    "cluster_team": COORDINATION_CLUSTER_TEAM_METRIC_COLUMNS,
    "cluster_player": COORDINATION_CLUSTER_PLAYER_METRIC_COLUMNS,
    "team_sync": COORDINATION_TEAM_SYNC_METRIC_COLUMNS,
    "rsi": COORDINATION_RSI_METRIC_COLUMNS,
}


# =============================================================================== pure reduce kernels (unit-tested)
def _interval_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection-over-union of two ``[start, end)`` intervals (0 when they do not overlap)."""
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return float(inter / union) if union > 0 else 0.0


def stoppage_interval_agreement(
    event_intervals: Mapping[tuple[object, object], np.ndarray],
    ball_state_intervals: Mapping[tuple[object, object], np.ndarray],
) -> dict:
    """Agreement of event-derived stoppages against the true ``ball_state`` stoppages (D20, spec 8.5).

    Compared per ``(game, period)`` and pooled: an event interval is a HIT when it overlaps any ball-state
    interval in the same key (precision = hits / event count); a ball-state interval is RECALLED when any event
    interval overlaps it (recall = recalled / ball-state count); ``mean_iou`` is the mean over each event
    interval's best-overlapping ball-state interval (matched pairs only). Both dicts map ``(game, period)`` to
    an ``(S, 2)`` array of ``[start, end)`` rows, as :func:`resolve_stoppages` returns.
    """
    keys = set(event_intervals) | set(ball_state_intervals)
    n_event = n_bs = event_hits = bs_recalled = 0
    ious: list[float] = []
    for key in keys:
        ev = np.asarray(event_intervals.get(key, np.empty((0, 2))), dtype=np.float64).reshape(-1, 2)
        bs = np.asarray(ball_state_intervals.get(key, np.empty((0, 2))), dtype=np.float64).reshape(-1, 2)
        n_event += len(ev)
        n_bs += len(bs)
        for e in ev:
            overlaps = [_interval_iou(e, s) for s in bs]
            best = max(overlaps) if overlaps else 0.0
            if best > 0.0:
                event_hits += 1
                ious.append(best)
        for s in bs:
            if any(_interval_iou(e, s) > 0.0 for e in ev):
                bs_recalled += 1
    return {
        "precision": float(event_hits / n_event) if n_event else float("nan"),
        "recall": float(bs_recalled / n_bs) if n_bs else float("nan"),
        "mean_iou": float(np.mean(ious)) if ious else float("nan"),
        "n_event": int(n_event),
        "n_ball_state": int(n_bs),
    }


def liveness_block(tables: Mapping[str, pd.DataFrame]) -> dict:
    """Every declared metric column: non-NaN AND non-constant somewhere in the corpus (spec 8.5). REPORTED.

    A column absent from its table, all-NaN, or constant is a ``dead`` finding for the owner -- never a drop.
    """
    columns: dict[str, dict] = {}
    dead: list[str] = []
    for table, cols in _TABLE_METRIC_COLUMNS.items():
        df = tables.get(table, pd.DataFrame())
        for col in cols:
            key = f"{table}.{col}"
            if not len(df) or col not in df.columns:
                columns[key] = {"live": False, "n_finite": 0, "n_unique": 0, "reason": "absent"}
                dead.append(key)
                continue
            v = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
            v = v[np.isfinite(v)]
            n_unique = int(np.unique(v).size)
            live = bool(v.size > 0 and n_unique > 1)
            columns[key] = {"live": live, "n_finite": int(v.size), "n_unique": n_unique}
            if not live:
                columns[key]["reason"] = "all_nan" if v.size == 0 else "constant"
                dead.append(key)
    return {"columns": columns, "dead": dead, "n_dead": len(dead)}


def stoppage_leg(tables: Mapping[str, pd.DataFrame]) -> dict:
    """Reduce the stoppage tables (D20): mean interval agreement over matches + each representative metric's mean
    under the three splitting regimes (the effect of splitting choice on the numbers, spec 8.5)."""
    empty = pd.DataFrame()
    agree = tables.get("stoppage_agreement", empty)
    agreement = {
        "precision_mean": _nanmean(agree, "precision"),
        "recall_mean": _nanmean(agree, "recall"),
        "mean_iou": _nanmean(agree, "mean_iou"),
        "n_matches": len(agree),
    }
    by_mode: dict[str, dict] = {}
    for family, (table, col) in _FAMILY_METRIC.items():
        fam_rows = tables.get(table, empty)
        if not len(fam_rows) or col not in fam_rows.columns:
            continue
        means = {mode: _nanmean(fam_rows[fam_rows["stoppage_mode"] == mode], col) for mode in STOPPAGE_MODES}
        finite = [m for m in means.values() if np.isfinite(m)]
        means["spread"] = float(max(finite) - min(finite)) if len(finite) > 1 else float("nan")
        by_mode[family] = means
    return {"interval_agreement": agreement, "metric_by_split_mode": by_mode}


def occlusion_curves(occ_df: pd.DataFrame) -> dict:
    """The occlusion error PER CONSTRUCT for the report (A-09 / C.8.6, spec section 8.5): ``camera -> family ->
    construct -> {decile of the share: median size of the error}``, by the rule of the bars and its deciles."""
    out: dict[str, dict] = {}
    for camera, own in occ_df.groupby("camera", sort=True, observed=True) if len(occ_df) else ():
        for name, judged in judge_all(own).items():
            curve = {decile: row["error"] for decile, row in judged["rows"].items() if "error" in row}
            out.setdefault(str(camera), {}).setdefault(judged["family"], {})[name] = curve
    return out


def _nanmean(df: pd.DataFrame, col: str) -> float:
    if not len(df) or col not in df.columns:
        return float("nan")
    v = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
    v = v[np.isfinite(v)]
    return float(np.mean(v)) if v.size else float("nan")


# =============================================================================== input contract (declare_inputs)
def input_contract(
    n_surrogates: int = D3_N_SURROGATES,
    n_boot: int = derivation.THIN_PROVIDER_N_BOOT,
    n_draws: int = RELIABILITY_BOOTSTRAP_DRAWS,
) -> dict:
    """What the numbers of each file of the run depend on (ADR-056)."""
    return declare_inputs(
        driver="validate_team_coordination",
        n_surrogates=n_surrogates,
        n_boot=n_boot,
        n_draws=n_draws,
        h7_seed=thr.H7_SEED,
        stoppage_leg_min_s=thr.STOPPAGE_LEG_MIN_S,
        stoppage_modes=list(STOPPAGE_MODES),
        family_metrics={fam: list(v) for fam, v in _FAMILY_METRIC.items()},  # the stoppage-leg + occlusion families
        # A-09: the per-construct reliability grain (C.1) and its pre-registered power thresholds (C.2).
        construct_key_cols={t: list(v) for t, v in CONSTRUCT_KEY_COLS.items()},
        reliability_min_n_groups=thr.RELIABILITY_MIN_N_GROUPS,
        reliability_max_ci_halfwidth=thr.RELIABILITY_MAX_CI_HALFWIDTH,
        circular_reliability_min_rbar=thr.CIRCULAR_RELIABILITY_MIN_RBAR,
        gated_hypotheses=list(thr.GATED_HYPOTHESES),
        geometry_version=GEOMETRY_VERSION,
        **derivation.contract_inputs(),
        **numerics.contract_inputs(),
    )


# =============================================================================== the unit functions and the report
def metrics_match(loaded, params: CoordinationParams, n_surrogates: int) -> pd.DataFrame:
    """One match's family tables and the two H7 switch-event tables, each stored apart."""
    return store_tables(
        split_tables(match_tables(loaded, params, n_surrogates=n_surrogates, include_switch_events=True))
    )


def stoppage_match(loaded, params: CoordinationParams) -> pd.DataFrame:
    """The tables that :func:`stoppage_leg` reads, each stored apart: the representative metric tables of one match
    under each of ``STOPPAGE_MODES`` (column ``stoppage_mode``), and the event-vs-ball_state interval agreement (the D20
    leg). No surrogate: the leg measures the effect of the splitting alone."""
    read = {table for table, _column in _FAMILY_METRIC.values()}
    parts: dict[str, list[pd.DataFrame]] = {}
    for mode in STOPPAGE_MODES:
        for name, table in split_tables(match_tables(loaded, params, n_surrogates=0, stoppage_evidence=mode)).items():
            if name in read:
                parts.setdefault(name, []).append(table.assign(stoppage_mode=mode))

    def intervals(mode: Literal["events", "ball_state"]) -> Mapping:
        return resolve_stoppages(
            loaded.frames,
            actions=loaded.actions,
            provider=loaded.provider,
            max_stoppage_s=thr.STOPPAGE_LEG_MIN_S,
            mode=mode,
        ).intervals

    agreement = stoppage_interval_agreement(intervals("events"), intervals("ball_state"))
    lead = {"provider": loaded.provider, "match_id": str(loaded.match_id)}
    tables = {name: pd.concat(tables, ignore_index=True) for name, tables in parts.items()}
    return store_tables({**tables, "stoppage_agreement": pd.DataFrame([{**lead, **agreement}])})


def build_report(
    tables: Mapping[str, pd.DataFrame],
    tables_by_provider: Mapping[str, Mapping[str, pd.DataFrame]],
    stoppage_tables: Mapping[str, pd.DataFrame],
    occ_rows: pd.DataFrame,
    *,
    draws: int = RELIABILITY_BOOTSTRAP_DRAWS,
) -> dict:
    """The report of the measures: hypotheses (recorded, never dropped), the per-construct reliability + poolability
    section (A-09), the stoppage leg, the occlusion curves and real-data liveness (spec 8.5). Each argument holds the
    tables by name. The stoppage tables are read after the others."""
    halves = halves_with_a_value(tables.get("pair", pd.DataFrame()))  # the first hypothesis reads this table next
    hypotheses = evaluate_hypotheses(tables)
    liveness = liveness_block(tables)
    constructs = build_constructs_report(tables_by_provider, draws=draws)
    return {
        "schema_version": _METRICS_SCHEMA_VERSION,
        "hypotheses": hypotheses,
        "gated_pass": gated_pass(hypotheses),
        "halves_with_a_value": halves,
        # A-09: per-construct reliability (binding def + power verdict), cross-provider poolability per construct,
        # the two honesty lines, and the descriptive per-column summary for report.md.
        "constructs": constructs["constructs"],
        "column_summary": constructs["column_summary"],
        "honesty": constructs["honesty"],
        "stoppage_leg": stoppage_leg(stoppage_tables),
        "occlusion": occlusion_curves(occ_rows),
        "liveness": liveness,
    }


# =============================================================================== the pipeline
def _load(ref, ctx) -> SimpleNamespace:
    root = dataset_dir(ctx.data_root, ctx.params["dataset"])
    frames, actions = (read_dataset_parquet(root / f) for f in ref.files)
    return SimpleNamespace(provider=ref.provider, match_id=ref.game, frames=frames, actions=actions)


class _CameraRef(NamedTuple):
    """One match under the camera of one provider. It names the files of its match, so a job fetches them."""

    match: StagedRef
    camera: str

    @property
    def key(self) -> tuple[str, str, str]:
        return (*self.match.key, self.camera)

    @property
    def files(self) -> tuple[str, ...]:
        return self.match.files


def _load_for_camera(ref: _CameraRef, ctx) -> SimpleNamespace:
    return SimpleNamespace(**vars(_load(ref.match, ctx)), camera=ref.camera)


def _rows(ctx, stage: str) -> pd.DataFrame:
    """The rows of all done units of ``stage`` that have some, in the order of the keys."""
    parts = [rows for rows in done_results(ctx, stage).values() if len(rows)]  # the store gives a `None` as no rows
    return combine_frames(parts, ids=derivation.ID_COLUMNS)


def _signals(loaded, ctx) -> pd.DataFrame:
    """The signals at the cutoff of the provider, or the interim one where it has none, and with the one gap."""
    cutoff = ctx.upstream("cutoffs")["cutoff_hz"].get(loaded.provider, _interim_params().butterworth_cutoff_hz)
    return derivation.signals_match(loaded, cutoff, ctx.upstream("gap")["max_detection_gap_s"])


def _gap(results: Mapping[str, pd.DataFrame], ctx) -> dict:
    """The one gap for all, from the matches in which each player is seen."""
    rows = [own for own in results.values() if len(own)]
    no_width = {c: width["why"] for c, width in ctx.upstream("camera").items() if width["width_m"] is None}
    return detection_gap_rule(combine_frames(rows, ids=derivation.ID_COLUMNS), no_width)


def _cameras(results: Mapping[str, pd.DataFrame], ctx) -> dict:
    """The width of the camera of each provider that the run has."""
    seen = ctx.upstream("cutoffs")["seen"]
    rows = combine_frames(list(results.values()), ids=derivation.ID_COLUMNS)
    return reduce_camera(rows, {p: seen[p] for p in CAMERAS if p in seen})


def _occlusion(loaded, ctx) -> pd.DataFrame | None:
    """The camera test with the final parameters of the provider whose camera it is. Each row names both. A camera with
    no width has no test."""
    camera = loaded.camera
    width = ctx.upstream("camera")[camera]["width_m"]
    if width is None:
        return None
    params = params_from_derivation(camera, ctx.upstream("parameters"))
    rows = occlusion_match(loaded, width, params)
    return rows.assign(camera=camera, params_token=params_token((camera,), lambda _p: params))


def _parameters(_key: str, ctx) -> dict:
    return derivation.parameters_record(
        _rows(ctx, "cutoffs"), _rows(ctx, "signals"), ctx.upstream("gap"), n_boot=ctx.params["n_boot"]
    )


def _derivation(_key: str, ctx) -> dict:
    return derivation.derivation_record(
        ctx.upstream("parameters"), _rows(ctx, "occlusion"), cameras=ctx.upstream("camera")
    )


def _params(loaded, ctx) -> CoordinationParams:
    return params_from_derivation(loaded.provider, ctx.upstream("derivation"))


def _metrics(loaded, ctx) -> pd.DataFrame:
    return metrics_match(loaded, _params(loaded, ctx), ctx.params["n_surrogates"])


def _stoppage(loaded, ctx) -> pd.DataFrame:
    return stoppage_match(loaded, _params(loaded, ctx))


def _numerics(loaded, ctx) -> pd.DataFrame:
    return numerics_match(loaded, _params(loaded, ctx), ctx.params["n_surrogates"])


def _json(value: Mapping) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _report(_key: str, ctx) -> FileSet:
    """The files of the run. Each JSON file has the one input contract, the label of the matches (ADR-038: a parameter,
    never read in a job), the population and the commit."""
    prov = require_clean_tree(git_provenance(), allow_dirty=True)
    units = {name: done_results(ctx, name) for name in ("metrics", "stoppage", "occlusion", "numerics")}
    measures = build_report(
        StoredTables(units["metrics"]),
        by_provider(units["metrics"]),
        StoredTables(units["stoppage"]),
        _rows(ctx, "occlusion"),
        draws=ctx.params["n_draws"],
    )
    stamp = {
        "corpus_visibility": ctx.params["corpus_visibility"],
        "population": {name: _population(of) for name, of in units.items()},
        "input_contract": input_contract(*(ctx.params[n] for n in ("n_surrogates", "n_boot", "n_draws"))),
        "run_commit": prov["commit"],
        "run_tree_dirty": bool(prov["dirty"]),
        "run_tree_state": prov.get("tree_state"),
    }
    found = ctx.upstream("derivation")
    return FileSet(
        {
            "derivation.json": _json({**found, **stamp}),
            "metrics.json": _json({**measures, **stamp}),
            "numerics_noflip.json": _json({**reduce_numerics(_rows(ctx, "numerics")), **stamp}),
            "report.md": render_report(measures).encode("utf-8"),
            "camera_error.md": render_camera_error(found).encode("utf-8"),
        }
    )


def _population(units: Mapping[str, pd.DataFrame]) -> dict[str, int]:
    """The matches of each provider that gave a result. A unit key starts with ``<provider>__<match>``."""
    matches = {tuple(key.split("__")[:2]) for key, rows in units.items() if len(rows)}
    return dict(sorted(Counter(provider for provider, _match in matches).items()))


def _match_stage(
    name: str, work, *, providers: Sequence[str] | None = None, cameras: bool = False, **kwargs
) -> ItemStage:
    """A stage with one unit for each staged match of ``providers``, or of every provider. With ``cameras`` it has one
    for each match and each camera of a provider that has a match in the run."""

    def refs(ctx) -> list:
        staged = staged_flat_refs(ctx.data_root, ctx.params["dataset"])
        own, have = [r for r in staged if providers is None or r.provider in providers], {r.provider for r in staged}
        return [_CameraRef(r, c) for r in own for c in CAMERAS if c in have] if cameras else own

    return ItemStage(
        name=name,
        refs=refs,
        key=lambda ref: ref.key,
        load=_load_for_camera if cameras else _load,
        work=work,
        declare=lambda p: {"metric": f"coordination_{name}", "schema": 1},
        uses_dataset=True,
        **kwargs,
    )


def _only(name: str, work, **kwargs) -> Stage:
    """A stage with one unit, and its result is the output."""
    return Stage(name=name, units=lambda ctx: ["only"], work=work, reduce=lambda r, ctx: r["only"], **kwargs)


PIPELINE = Pipeline(
    name="validate_team_coordination",
    module="scripts.validate_team_coordination",
    params=(
        Param("dataset", str, required=True, help="the staged flat dataset (scripts/hf_jobs/datasets.toml)"),
        Param("corpus_visibility", str, required=True, choices=("public", "sc_extended")),
        Param("n_surrogates", type=int, default=D3_N_SURROGATES, help="the draws of each surrogate null"),
        Param(
            "n_boot",
            type=int,
            default=derivation.THIN_PROVIDER_N_BOOT,
            help="the resamplings of the standard error of each provider",
        ),
        Param("n_draws", type=int, default=RELIABILITY_BOOTSTRAP_DRAWS, help="the draws of each reliability interval"),
    ),
    stages=(
        _match_stage(
            "cutoffs", lambda m, ctx: derivation.cutoffs_match(m), reduce=lambda results, ctx: reduce_cutoffs(results)
        ),
        _match_stage(
            "camera",
            lambda m, ctx: derivation.camera_match(m),
            providers=OCCLUSION_PROVIDERS,
            needs=("cutoffs",),
            reduce=_cameras,
        ),
        _match_stage(
            "gap",
            lambda m, ctx: derivation.gap_match(m, ctx.upstream("cutoffs")["cutoff_hz"], ctx.upstream("camera")),
            providers=OCCLUSION_PROVIDERS,
            needs=("cutoffs", "camera"),
            reduce=_gap,
        ),
        _match_stage("signals", _signals, needs=("cutoffs", "gap")),
        _only("parameters", _parameters, needs=("cutoffs", "gap", "signals"), params=("n_boot",)),
        _match_stage(
            "occlusion", _occlusion, providers=OCCLUSION_PROVIDERS, cameras=True, needs=("camera", "parameters")
        ),
        _only("derivation", _derivation, needs=("camera", "parameters", "occlusion")),
        _match_stage("metrics", _metrics, needs=("derivation",), params=("n_surrogates",)),
        _match_stage("stoppage", _stoppage, providers=STOPPAGE_PROVIDERS, needs=("derivation",)),
        _match_stage("numerics", _numerics, needs=("derivation",), params=("n_surrogates",)),
        _only(
            "report",
            _report,
            needs=("derivation", "occlusion", "metrics", "stoppage", "numerics"),
            params=("corpus_visibility", "n_surrogates", "n_boot", "n_draws"),
        ),
    ),
    output="report",
)


if __name__ == "__main__":
    raise SystemExit(stages_main(PIPELINE))
