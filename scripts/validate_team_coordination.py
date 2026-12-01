#!/usr/bin/env python
"""D3 (spec 8.5): the in-cycle coordination validation artifact -- REPORTED, never gated.

Runs the FINAL per-provider parameters -- built from D1's ``derivation.json`` and D2's ``calibration.json``
(``--derivation``/``--calibration``: the artifact handoff, owner ruling 2026-10-02, so every pass runs on the clean
commit-1 tree; ``--in-package-params`` for a dev run on the committed module) -- on the full TF-58 corpus and writes
``<--out>/{metrics.json,report.md}`` (copied into ``docs/research/tf58_team_coordination/`` at commit 2): the seven
pre-registered hypotheses
(H1-H7, spec 8.5), per-metric/per-provider reliability (ICC(1) / split-half / Type-II slope), cross-provider
poolability, the SkillCorner coverage stratification, the D20 stoppage leg, the occlusion error curves and the
real-data liveness of every metric column. A failed hypothesis is a RECORDED finding for the owner to rule on
(ADR); nothing is auto-dropped, nothing here changes a library default.

An ADR-128 pipeline (refit 4.144.0, the HF move) over the staged tracking corpus; the params come from the declared
D1/D2 campaign inputs (or ``--in-package-params``), the FOV width W from D1's declared ``derivation.json``:
  ``params``     the params provenance and W.
  ``preflight``  ADR-069 Layer 2, before any compute.
  ``metrics``    final params, ``n_surrogates=D3_N_SURROGATES`` -> all 7 family tables + windows + the H7
                 switch-event blocks (``include_switch_events=True``), per match.
  ``stoppage``   GS + IDSSE (true ``ball_state``): each match's tables under stoppage_evidence in
                 ``STOPPAGE_MODES`` plus the event-vs-ball_state interval agreement (precision/recall/IoU).
  ``occlusion``  the fully observed providers (IDSSE): the final occlusion error curves at the calibrated FOV width W.
  ``report``     ``metrics.json`` (with ``input_contract`` and the population it judged) and ``report.md``.

A failed match fails its stage: no report over a partial corpus (spec 8.3). Hypothesis thresholds live ONLY in
``scripts._coordination_thresholds`` (referenced, never inlined -- ``test_reduce_reports_every_hypothesis_
with_threshold_refs`` AST-guards this driver against a hardcoded threshold value).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping

import numpy as np
import pandas as pd

from scripts import _coordination_projection as cp
from scripts import _coordination_thresholds as thr

# Sibling driver modules imported in package form so ``python -m scripts.validate_team_coordination`` resolves
# them; tests import this driver and patch the names bound HERE (``match_tables`` / ...).
from scripts._coordination_corpus import (
    ARTIFACT_SELECTION,
    CORPUS_SELECTION,
    StageTimer,
    campaign_params,
    corpus_params,
    declared_artifact,
    match_tables,
    params_param,
    params_provenance,
    params_resolver,  # noqa: F401  re-exported: tests call the artifact-handoff resolver from this driver
    pass_providers,
    preflight_stage,
    split_tables,
    staged_load_match,
    staged_refs,
    with_unit_timing,
)
from scripts._coordination_hypotheses import evaluate_hypotheses, gated_pass
from scripts._coordination_reliability import CONSTRUCT_KEY_COLS, build_constructs_report
from scripts._stages import FileSet, ItemStage, Pipeline, Stage, main

# The representative family metric map and the occlusion kernel are single-sourced in D1 (shared driver
# discipline, ADR-052): D3 reports the SAME representative metric per family and the SAME occlusion error.
from scripts.derive_coordination_params import (
    _FAMILY_METRIC,
    OCCLUSION_PROVIDERS,
    _as_float,
    occlusion_metrics,
)
from silly_kicks.coordination import CoordinationParams
from silly_kicks.coordination._columns import (
    COORDINATION_CLUSTER_PLAYER_METRIC_COLUMNS,
    COORDINATION_CLUSTER_TEAM_METRIC_COLUMNS,
    COORDINATION_PAIR_METRIC_COLUMNS,
    COORDINATION_PAIR_PHASE_METRIC_COLUMNS,
    COORDINATION_RSI_METRIC_COLUMNS,
    COORDINATION_SPECTRAL_METRIC_COLUMNS,
    COORDINATION_TEAM_SYNC_METRIC_COLUMNS,
)
from silly_kicks.coordination._windows import resolve_stoppages
from silly_kicks.tracking._geometry import GEOMETRY_VERSION
from silly_kicks.tracking._provider_visibility import dead_ball_observed

#: Bumping this invalidates every D3 shard generation (it is in each pass's ``token_inputs``).
_SHARD_SCHEMA_VERSION = "tf58-d3-2"  # Group E: a unit result is one blob (spec 4.1)
#: The metrics.json top-level ``schema_version`` (A-09 per-construct contract); bump on a schema change.
_METRICS_SCHEMA_VERSION = "tf58-metrics-2"
#: The final validation surrogate count (spec 8.5): a full baseline draw, not the D2 layer-a 0. Single-sourced in
#: _coordination_thresholds (referenced, never inlined, so the threshold-literal gate stays green; review A-41/A-56).
D3_N_SURROGATES = thr.D3_N_SURROGATES
#: The H7 switch-surrogate seed (reproducible across runs / platforms; not a hypothesis threshold).
#: The D20 stoppage leg runs only where a true ``ball_state`` exists (GS + IDSSE): the leg measures the
#: event-derived approximation's error against it.
STOPPAGE_PROVIDERS = ("gradientsports", "idsse")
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
            # an Int64 metric column can hold <NA>; na_value holds the pandas floor (2.1 raises without)
            v = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
            v = v[np.isfinite(v)]
            n_unique = int(np.unique(v).size)
            live = bool(v.size > 0 and n_unique > 1)
            columns[key] = {"live": live, "n_finite": int(v.size), "n_unique": n_unique}
            if not live:
                columns[key]["reason"] = "all_nan" if v.size == 0 else "constant"
                dead.append(key)
    return {"columns": columns, "dead": dead, "n_dead": len(dead)}


#: Why the agreement covers only some of the leg's providers (owner ruling 2026-11-23, ADR-130).
AGREEMENT_SCOPE_NOTE = (
    "The ball_state mode and the event-vs-ball_state agreement need an independent dead-ball record; only a provider "
    "whose feed records the dead ball (dead_ball_observed) has one. A provider without one (ADR-130: SkillCorner, "
    "Gradient Sports) runs the events and none modes only: its ball state would be its events in another form."
)


def _match_key(df: pd.DataFrame) -> pd.Series:
    """One string per (provider, match) row: the match id column the tables carry (``match_id`` or ``game_id``)."""
    mid = "match_id" if "match_id" in df.columns else "game_id"
    return df["provider"].astype(str) + "/" + df[mid].astype(str)


def _mode_mean(rows: pd.DataFrame, mode: str, col: str) -> float:
    v = pd.to_numeric(rows.loc[rows["stoppage_mode"].astype(str) == mode, col], errors="coerce").to_numpy()
    v = v[np.isfinite(v)]
    return float(np.mean(v)) if v.size else float("nan")


def stoppage_leg(stoppage_df: pd.DataFrame) -> dict:
    """Reduce the stoppage shards (D20): mean interval agreement over matches + each representative metric's mean
    under the three splitting regimes (the effect of splitting choice on the numbers, spec 8.5).

    Each mode's mean keeps every match that ran it (``n_matches_by_mode``). Only an observed dead-ball provider runs
    ``ball_state``, so ``spread`` compares the modes on ONE population: the providers that ran every mode
    (``spread_population``); ``agreement_scope`` says which providers the agreement covers and why."""
    has_table = "table" in stoppage_df.columns
    agree = stoppage_df[stoppage_df["table"] == "stoppage_agreement"] if has_table else pd.DataFrame()
    agreement = {
        "precision_mean": _nanmean(agree, "precision"),
        "recall_mean": _nanmean(agree, "recall"),
        "mean_iou": _nanmean(agree, "mean_iou"),
        "n_matches": len(agree),
    }
    providers = set(stoppage_df["provider"].astype(str)) if "provider" in stoppage_df.columns else set()
    with_agreement = sorted(set(agree["provider"].astype(str))) if len(agree) else []
    scope = {
        "providers": with_agreement,
        "without_agreement": sorted(providers - set(with_agreement)),
        "note": AGREEMENT_SCOPE_NOTE,
    }
    by_mode: dict[str, dict] = {}
    if "stoppage_mode" in stoppage_df.columns:
        for family, (table, col) in _FAMILY_METRIC.items():
            fam_rows = stoppage_df[(stoppage_df["table"] == table)] if has_table else pd.DataFrame()
            if not len(fam_rows) or col not in fam_rows.columns:
                continue
            modes = fam_rows["stoppage_mode"].astype(str)
            means: dict[str, object] = {mode: _mode_mean(fam_rows, mode, col) for mode in STOPPAGE_MODES}
            means["n_matches_by_mode"] = {
                mode: int(_match_key(fam_rows[modes == mode]).nunique()) for mode in STOPPAGE_MODES
            }
            prov = fam_rows["provider"].astype(str)
            ran = {p_: set(modes[prov == p_]) for p_ in sorted(set(prov))}
            full = sorted(p_ for p_, m in ran.items() if m >= set(STOPPAGE_MODES)) or sorted(ran)
            paired = fam_rows[prov.isin(full)]
            finite = [m for m in (_mode_mean(paired, mode, col) for mode in STOPPAGE_MODES) if np.isfinite(m)]
            means["spread"] = float(max(finite) - min(finite)) if len(finite) > 1 else float("nan")
            means["spread_population"] = full
            by_mode[family] = means
    return {"interval_agreement": agreement, "agreement_scope": scope, "metric_by_split_mode": by_mode}


def occlusion_curves(occ_df: pd.DataFrame) -> dict:
    """The final occlusion error curve PER CONSTRUCT (median absolute error by observed-fraction decile) for the
    report (A-09 / C.8.6, spec section 8.5). Keyed ``family -> construct -> {bin: median error}``; a producer that
    predates the per-construct schema (no ``construct`` column) still reports per family."""
    if not len(occ_df):
        return {}
    err = occ_df[occ_df["quantity"] == "occ_err"]
    has_construct = "construct" in err.columns
    group_cols = ["family", "construct"] if has_construct else ["family"]
    out: dict[str, dict] = {}
    for key, g in err.groupby(group_cols, observed=True):
        family = str(key[0] if has_construct else key)
        curve = {}
        for ob, gg in g.groupby("obs_bin", observed=True):
            v = gg["value"].to_numpy(dtype=np.float64)
            v = v[np.isfinite(v)]
            if v.size:
                curve[f"{_as_float(ob):.1f}"] = float(np.median(v))
        if has_construct:
            out.setdefault(family, {})[str(key[1])] = curve
        else:
            out[family] = curve
    return out


def _nanmean(df: pd.DataFrame, col: str) -> float:
    if not len(df) or col not in df.columns:
        return float("nan")
    v = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
    v = v[np.isfinite(v)]
    return float(np.mean(v)) if v.size else float("nan")


# =============================================================================== input contract (declare_inputs)
def input_contract() -> dict:
    """The declared symbols D3's numbers depend on (ADR-056); written into ``metrics.json`` beside provenance."""
    from scripts._input_contract import declare_inputs

    return declare_inputs(
        driver="validate_team_coordination",
        n_surrogates=D3_N_SURROGATES,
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
    )


# =============================================================================== corpus passes + reduce
def _timed(timer: StageTimer, work):
    """Wrap a ``for_each`` work function so per-match COMPUTE accumulates in the ``compute`` stage (R8), separate
    from the outer ``corpus`` stage (which also carries per-match load/download). ``load ~= corpus - compute``."""

    def wrapped(loaded):
        with timer("compute"):
            return work(loaded)

    return wrapped


def metrics_match(
    loaded,
    *,
    params_for: Callable[[str], CoordinationParams] = CoordinationParams.for_provider,
    timer: StageTimer | None = None,
) -> pd.DataFrame:
    """One match's final family tables + the H7 switch-event blocks (``n_surrogates=D3_N_SURROGATES``).

    ``params_for`` resolves the provider's params (:func:`params_resolver`); ``timer`` receives ``match_tables``'
    per-stage breakdown (R8); the tables never depend on it.
    """
    return match_tables(
        loaded,
        params_for(loaded.provider),
        n_surrogates=D3_N_SURROGATES,
        include_switch_events=True,
        timer=timer,
    )


def stoppage_match(
    loaded,
    *,
    params_for: Callable[[str], CoordinationParams] = CoordinationParams.for_provider,
    timer: StageTimer | None = None,
) -> pd.DataFrame:
    """One match's tables under each of ``STOPPAGE_MODES`` (tagged ``stoppage_mode``) plus the event-vs-ball_state
    interval agreement row (the D20 leg). Runs at ``n_surrogates=0`` -- the leg measures splitting effect, not the
    surrogate baseline. ``timer`` receives ``match_tables``' per-stage breakdown, summed over the modes.

    A provider whose feed does not record the dead ball (``dead_ball_observed`` False: Gradient Sports since ADR-130)
    runs the ``events`` and ``none`` modes only and has NO agreement row: its ball state would be its events in
    another form, so an agreement would compare the events with themselves (owner ruling 2026-11-23)."""
    params = params_for(loaded.provider)
    observed = dead_ball_observed(loaded.provider)  # raises for an unclassified provider (fail-closed)
    parts: list[pd.DataFrame] = []
    for mode in STOPPAGE_MODES:
        if mode == "ball_state" and not observed:
            continue
        tbl = match_tables(loaded, params, n_surrogates=0, stoppage_evidence=mode, timer=timer)
        parts.append(tbl.assign(stoppage_mode=mode))
    if not observed:
        return pd.concat(parts, ignore_index=True)
    ev = resolve_stoppages(
        loaded.frames,
        actions=loaded.actions,
        provider=loaded.provider,
        max_stoppage_s=thr.STOPPAGE_LEG_MIN_S,
        mode="events",
    ).intervals
    bs = resolve_stoppages(
        loaded.frames,
        actions=loaded.actions,
        provider=loaded.provider,
        max_stoppage_s=thr.STOPPAGE_LEG_MIN_S,
        mode="ball_state",
    ).intervals
    ag = stoppage_interval_agreement(ev, bs)
    parts.append(
        pd.DataFrame(
            [
                {
                    "provider": loaded.provider,
                    "match_id": str(loaded.match_id),
                    "table": "stoppage_agreement",
                    "stoppage_mode": "n/a",
                    **ag,
                }
            ]
        )
    )
    return pd.concat(parts, ignore_index=True)


def _stage_timing(summaries: Mapping[str, dict]) -> dict:
    """Per pass, its summed ``stage_seconds`` (every worker) and per-match seconds -- the report's stage-timing summary
    against the spec 7.15 cost model. ``n_matches`` counts ATTEMPTED matches (a resumed skip did no work)."""
    out: dict[str, dict] = {}
    for pass_name, summary in summaries.items():
        stage_seconds = summary.get("stage_seconds", {})
        n = int(summary.get("n_attempted", 0) or 0)
        corpus_s = float(stage_seconds.get("corpus", 0.0))
        compute_s = float(stage_seconds.get("compute", 0.0))
        out[pass_name] = {
            "stage_seconds": stage_seconds,
            "n_matches": n,
            "seconds_per_match": (corpus_s / n) if n else float("nan"),  # incl. load/download
            "compute_seconds_per_match": (compute_s / n) if n else float("nan"),  # the spec 7.15 budget comparand
        }
    return out


def build_report(
    metrics_df: pd.DataFrame, stoppage_df: pd.DataFrame, occ_df: pd.DataFrame, prov, *, stage_timing: dict | None = None
) -> dict:
    """The full D3 report from main's combined frames (the oracle's path and the unit tests'): see
    `_assemble_report`."""
    tables_by_provider = (
        {str(p): split_tables(g) for p, g in metrics_df.groupby("provider", observed=True)} if len(metrics_df) else {}
    )
    return _assemble_report(
        split_tables(metrics_df),
        tables_by_provider,
        stoppage_leg(stoppage_df),
        occlusion_curves(occ_df),
        prov,
        stage_timing=stage_timing,
    )


def _assemble_report(
    tables: Mapping[str, pd.DataFrame],
    tables_by_provider: Mapping[str, Mapping[str, pd.DataFrame]],
    stoppage: dict,
    occlusion: dict,
    prov,
    *,
    hypothesis_tables: Mapping[str, pd.DataFrame] | None = None,
    stage_timing: dict | None = None,
) -> dict:
    """The full D3 report: hypotheses (recorded, never dropped), the per-construct reliability + poolability section,
    the stoppage leg (``stoppage``: computed by the caller, so no step here holds its frame), the occlusion
    curves, real-data liveness and the stage-timing summary (spec 8.5). The hypotheses read ``hypothesis_tables``
    when given (their Tier B projection, spec 4.2), else ``tables``."""
    hypotheses = evaluate_hypotheses(tables if hypothesis_tables is None else hypothesis_tables)
    constructs = build_constructs_report(tables_by_provider)
    return {
        "schema_version": _METRICS_SCHEMA_VERSION,
        "hypotheses": hypotheses,
        "gated_pass": gated_pass(hypotheses),
        # A-09: per-construct reliability (binding def + power verdict), cross-provider poolability per construct,
        # the two honesty lines, and the descriptive per-column summary for report.md.
        "constructs": constructs["constructs"],
        "column_summary": constructs["column_summary"],
        "honesty": constructs["honesty"],
        # A-35: H1-H7 are evaluated on the D2-gated population; the gate decides which params produced these tables.
        "d2_gate_population": (
            "H1-H7 and every construct cell are computed on the D2-gated parameter selection; a different gate "
            "outcome (Tier-B vs calibrated) would move the population these numbers are measured on."
        ),
        # A-35 (P-2): the ruled reconciliation between D2's selection objective and this report's reliability.
        "d2_objective_reconciliation": (
            "D2 selects parameters on held-out TEAM-DISCRIMINATION reliability (its calibration purpose), computed "
            "with the SAME per-construct estimator this report uses (circular reliability for circular-mean "
            "constructs, linear ICC(1) otherwise). Its grain (team discrimination across matches) differs from the "
            "binding reliability reported here (within-match split-half internal consistency); that difference is a "
            "ruled reconciliation, not a definition mismatch. D2's swept parameters affect only linear "
            "magnitude/fraction constructs, so no circular-mean construct enters D2's objective."
        ),
        "stoppage_leg": stoppage,
        "occlusion": occlusion,
        "liveness": liveness_block(tables),
        "stage_timing": stage_timing or {},
        "input_contract": input_contract(),
        "run_commit": prov["commit"],
        "run_tree_dirty": prov["dirty"],
        "run_tree_state": prov.get("tree_state"),
        "run_tree_hash": prov.get("tree_hash"),  # A-55
    }


class _LazyTables(Mapping):
    """``{table: frame}`` over the units' blobs, read on access through the projection seam, ONE table resident at a
    time (spec 4.4). ``names`` are the tables in main's `split_tables` order; ``rows`` restricts every read; with
    ``projection`` (a `PROJECTIONS` entry) only its tables, each read with its columns and rows (Tier B)."""

    def __init__(self, blobs, names, rows=None, projection=None):
        self._projection = projection or {}
        names = [n for n in names if n in self._projection] if projection is not None else names
        self._blobs, self._names, self._rows = blobs, list(names), rows
        self._last: tuple[str | None, pd.DataFrame | None] = (None, None)

    def __getitem__(self, name):
        if name not in self._names:
            raise KeyError(name)
        if self._last[0] != name:
            self._last = (None, None)  # drop the resident table before the next read
            rows, columns = self._projection.get(name, (None, None))
            self._last = (name, cp.read_table(self._blobs, name, columns, {**(self._rows or {}), **(rows or {})}))
        return self._last[1]

    def __iter__(self):
        return iter(self._names)

    def __len__(self):
        return len(self._names)


def _table_orders(blobs) -> tuple[list[str], dict[str, list[str]]]:
    """``(the tables in main's split_tables order, {provider: its tables in order})``, providers in main's
    ``groupby("provider", observed=True)`` order (the merged categories)."""
    keys = cp.read_frame(blobs, ["provider", "table"])
    if not len(keys):
        return [], {}
    names = [str(x) for x in keys["table"].unique()]
    by_provider = {
        str(p): [str(x) for x in pd.unique(keys["table"][(keys["provider"] == p).to_numpy()])]
        for p in keys["provider"].cat.categories
        if (keys["provider"] == p).any()
    }
    return names, by_provider


def occlusion_buckets(blobs) -> dict[str, bytes]:
    """The occlusion reduce: the ``occ_err`` rows in construct-range buckets (spec 4.3)."""
    rows, columns = cp.PROJECTIONS["occlusion_curves"]["occlusion"]
    return cp.construct_buckets(blobs, columns=columns, rows=rows)


def occlusion_from_buckets(occ_buckets: Mapping[str, bytes]) -> dict:
    """The occlusion curves bucket by bucket (the buckets hold whole constructs in main's groupby order, so the merged
    dict keeps main's key order; spec 4.3)."""
    occlusion: dict = {}
    for name in sorted(n for n in occ_buckets if n.startswith("bucket_")):
        for family, curves in occlusion_curves(cp.read_bucket(occ_buckets[name])).items():
            occlusion.setdefault(family, {}).update(curves)
    return occlusion


def report_from_blobs(metrics_blobs, stoppage_blobs, occ_buckets: Mapping[str, bytes], prov, *, stage_timing=None):
    """The D3 report from the projected path (spec 4.1-4.4): the hypotheses over their Tier B projection and the
    liveness over lazy table reads, the constructs one provider at a time, the occlusion curves, and the stoppage leg
    first, from the columns it declares: its frame is gone before a metric table is read."""
    names, by_provider = _table_orders(metrics_blobs)
    occlusion = occlusion_from_buckets(occ_buckets)
    stoppage = stoppage_leg(cp.read_frame(stoppage_blobs, cp.PROJECTIONS["stoppage_leg"]["stoppage"][1]))
    return _assemble_report(
        _LazyTables(metrics_blobs, names),
        {p: _LazyTables(metrics_blobs, tabs, rows={"provider": (p,)}) for p, tabs in by_provider.items()},
        stoppage,
        occlusion,
        prov,
        hypothesis_tables=_LazyTables(metrics_blobs, names, projection=cp.PROJECTIONS["hypotheses"]),
        stage_timing=stage_timing,
    )


def _render_report_md(report: dict) -> str:
    """A terse human-readable ``report.md`` from the metrics report (the owner reads this first)."""
    lines = ["# TF-58 team coordination -- D3 validation", ""]
    lines.append(f"Gated hypotheses pass: **{report['gated_pass']}** (H6 is descriptive).")
    lines.append("")
    lines.append("## Hypotheses (recorded findings; nothing dropped)")
    for h in ("H1", "H2", "H3", "H4", "H5", "H6", "H7"):
        res = report["hypotheses"].get(h, {})
        verdict = "descriptive" if res.get("pass") is None else ("PASS" if res.get("pass") else "FAIL")
        lines.append(f"- **{h}**: {verdict}")
    lines.append("")
    lines.append("## Reliability per column (DESCRIPTIVE: median + range across the column's constructs)")
    lines.append("")
    lines.append("> Not the column's reliability -- each column spans many constructs (A-09). An `unmeasurable`")
    lines.append("> cell is terminal and is never pooled up a level to rescue power.")
    lines.append("")
    summary = report.get("column_summary", {})
    for col in sorted(summary):
        s = summary[col]
        med = s["reliability_median"]
        med_str = f"{med:.2f}" if med is not None else "n/a"
        rng = (
            f"[{s['reliability_min']:.2f}, {s['reliability_max']:.2f}]" if s["reliability_min"] is not None else "[n/a]"
        )
        lines.append(
            f"- `{col}`: median {med_str} {rng} over {s['n_measured']}/{s['n_constructs']} measured constructs"
            f" ({s['n_unmeasurable']} unmeasurable)"
        )
    lines.append("")
    lines.append("## Honesty (bounds on what these reliabilities mean)")
    for line in report.get("honesty", []):
        lines.append(f"- {line}")
    lines.append("")
    lines.append(f"Dead metric columns: {report['liveness']['n_dead']}.")
    lines.append("")
    lines.append(f"Provenance: commit `{report['run_commit']}` (dirty={report['run_tree_dirty']}).")
    return "\n".join(lines) + "\n"


# =============================================================================== the ADR-128 pipeline
def _width_m() -> float:
    """The FOV width W calibrated by D1: its declared ``derivation.json``'s ``occlusion.width_m``."""
    derivation, _sha = declared_artifact("derivation.json")
    width = derivation.get("occlusion", {}).get("width_m")
    if width is None:
        raise SystemExit("the declared derivation.json has no occlusion.width_m (re-run D1's occlusion pass)")
    return float(width)


def _params_work(key, ctx) -> dict:
    """The params provenance (refused early without the artifacts) and the calibrated FOV width W."""
    return {"params": params_provenance(campaign_params(ctx.params)[1]), "width_m": _width_m()}


def _metrics_work(loaded, ctx) -> pd.DataFrame:
    params_for, _src = campaign_params(ctx.params)
    timer = StageTimer()
    table = _timed(timer, lambda m: metrics_match(m, params_for=params_for, timer=timer))(loaded)
    return cp.blob_unit(with_unit_timing(table, timer))


def _stoppage_work(loaded, ctx) -> pd.DataFrame:
    params_for, _src = campaign_params(ctx.params)
    timer = StageTimer()
    table = _timed(timer, lambda m: stoppage_match(m, params_for=params_for, timer=timer))(loaded)
    return cp.blob_unit(with_unit_timing(table, timer))


def _occlusion_work(loaded, ctx) -> pd.DataFrame:
    params_for, _src = campaign_params(ctx.params)
    width_m = ctx.upstream("params")["width_m"]
    timer = StageTimer()
    table = _timed(timer, lambda m: occlusion_metrics(m, width_m, params=params_for(m.provider)))(loaded)
    return cp.blob_unit(with_unit_timing(table, timer))


def _blobs_reduce(results, ctx) -> pd.DataFrame:
    """The units' blobs in sorted key order (each unit's whole long frame, compressed; spec 4.1)."""
    return pd.DataFrame({cp.BLOB_COLUMN: cp.unit_blobs(results)})


def _occlusion_reduce(results, ctx) -> FileSet:
    """The occlusion units' ``occ_err`` rows in construct-range buckets, plus their pairs and stage seconds."""
    blobs = cp.unit_blobs(results)
    files = dict(occlusion_buckets(blobs))
    files["units.json"] = json.dumps(cp.unit_record(blobs), sort_keys=True).encode("utf-8")
    return FileSet(files)


def _report(key, ctx) -> FileSet:
    from scripts._provenance import git_tree_hash

    params = ctx.upstream("params")
    blobs = {name: list(ctx.upstream(name)[cp.BLOB_COLUMN]) for name in ("metrics", "stoppage")}
    occ = ctx.upstream("occlusion").files
    units = {name: cp.unit_record(b) for name, b in blobs.items()}
    units["occlusion"] = json.loads(occ["units.json"])
    summaries = {}
    for name in ("metrics", "stoppage", "occlusion"):
        s = ctx.summary(name)
        summaries[name] = {
            "stage_seconds": units[name]["seconds"],
            "n_attempted": s["n_units"],
            "n_failed": s["n_failed"],
        }
    report = report_from_blobs(
        blobs["metrics"],
        blobs["stoppage"],
        occ,
        {**ctx.prov, "tree_hash": ctx.prov.get("tree_hash") or git_tree_hash()},
        stage_timing=_stage_timing(summaries),
    )
    report["population"] = {
        name: {
            "n_attempted": summaries[name]["n_attempted"],
            "n_failed": summaries[name]["n_failed"],
            "consistent": {**params["params"], **({"width_m": params["width_m"]} if name == "occlusion" else {})},
        }
        for name in summaries
    }
    report["corpus_visibility"] = ctx.params["corpus_visibility"]  # ADR-038: the launcher's label (owner ruling 74)
    print(json.dumps({"gated_pass": report["gated_pass"], "n_dead": report["liveness"]["n_dead"]}, indent=2))
    return FileSet(
        {
            "metrics.json": json.dumps(report, indent=2, default=str).encode("utf-8"),
            "report.md": _render_report_md(report).encode("utf-8"),
        }
    )


def _pass_stage(name, work, providers):
    """One corpus pass: an ItemStage over the selected staged units of ``providers`` (all selected: None)."""
    return ItemStage(
        name=name,
        refs=lambda ctx: staged_refs(ctx, pass_providers(ctx.params, providers) if providers else None),
        key=lambda ref: ref.key,
        load=staged_load_match,
        work=work,
        needs=("params", "preflight"),
        reduce=_occlusion_reduce if name == "occlusion" else _blobs_reduce,
        params=(*CORPUS_SELECTION, "in_package_params"),
        declare=lambda p: {
            "pass": name,
            "n_surrogates": D3_N_SURROGATES,
            "geometry_version": GEOMETRY_VERSION,
            "schema": _SHARD_SCHEMA_VERSION,
            **({"modes": list(STOPPAGE_MODES), "min_s": thr.STOPPAGE_LEG_MIN_S} if name == "stoppage" else {}),
        },
        uses_dataset=True,
    )


PIPELINE = Pipeline(
    name="validate_team_coordination",
    module="scripts.validate_team_coordination",
    params=(*corpus_params(), params_param()),
    stages=(
        Stage(
            name="params",
            units=lambda ctx: ["only"],
            work=_params_work,
            reduce=lambda r, ctx: r["only"],
            params=("in_package_params",),
        ),
        preflight_stage(),
        _pass_stage("metrics", _metrics_work, None),
        _pass_stage("stoppage", _stoppage_work, STOPPAGE_PROVIDERS),
        _pass_stage("occlusion", _occlusion_work, OCCLUSION_PROVIDERS),
        Stage(
            name="report",
            units=lambda ctx: ["only"],
            work=_report,
            needs=("params", "metrics", "stoppage", "occlusion"),
            reduce=lambda r, ctx: r["only"],
            params=ARTIFACT_SELECTION,
        ),
    ),
    output="report",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
