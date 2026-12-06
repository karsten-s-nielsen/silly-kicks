"""Maintainer driver: TF-56 prescriptive positioning-gap construct-validity battery (AMENDED 2026-09-22).

Owner-run corpus pass (reported-not-gated for applied numbers; the metric's COLUMN ship-status IS
gated on the composite verdict this produces). The original dose/responsiveness battery was RETIRED
(a commit-1 spike MEASURED positioning_gap non-monotonic in any dose -- it re-anchors to each
defender's reachable set -- and orthogonal to concurrent shape-badness). Per SCORED defensive frame it
measures the positioning gap under the shipped ThreatObjective and PAIRS it with the corpus-derived
conceded threat over the next window (the attacking team's realized xT progression in [t, t+dt); no
external xG). The pooled reduce computes:

* PREDICTIVE (the ship gate, ``predictive_verdict``): corr(positioning_gap_t, conceded_threat_{t+dt})
  positive AND significant -- the meaningful construct test, precisely because the gap is orthogonal
  to concurrent threat. Reported at two windows (5 s, 10 s); the primary gate is the 10 s window.
* DISCRIMINATION (``discrimination_verdict``): the gap is non-degenerate across (game_id, team_id)
  units (not all ~0 / noise).
* NON-DEGENERACY: the fraction of scored frames whose SA found a feasible proposal, + the converged rate.

Optimizer STABILITY (the other instrument-validity leg) is a CHEAP FIXTURE property (it needs no
corpus), gated by tests/positioning/test_probe.py::optimizer_stability at the shipped init_sigma_m=2.0,
not recomputed here.

**GO** (predictive AND discriminating AND non-degenerate) -> the glossaried column stays. **NO-GO**
-> the metric is DEMOTED in the same release (territorial_defense precedent); this driver only reports
the verdict, it does not edit code.

An ADR-128 pipeline (refit 4.144.0, the HF move): one unit per match of the staged tracking corpus (resumable,
conserving); the pooled predictive / discrimination / non-degeneracy census is computed in the report unit over
ALL units, never per unit.
Frame-level correctness is validated by the OWNER RUN; the unit tests pin the pooled reduce, the verdict
discrimination and the schema (``tests/scripts/test_build_tf56_positioning_validity.py``).

silly-kicks ships no xT model, so ``xt`` is fit WITHIN the corpus and injected -- the gap is a RELATIVE
measure and the conceded-threat leg is a within-corpus xT progression, so a within-corpus xT is
appropriate for a construct-validity battery. The fit is the shared EVENTS-ONLY count stage
(``_xt_corpus.xt_count_stage``, ADR-102) over the staged events corpus (``--probe-dataset``): xT reads SPADL
actions only, its per-match zone counts are additive, and the stage's reduce is byte-identical to a pooled
``ExpectedThreat().fit``. No tracking is read for the fit. The S1 geometry gate is a TRACKING admission
decision, so the events-only fit also covers SkillCorner matches that gate keeps out of scoring. Every scoring
unit reads the ONE surface of the fit stage, and the scoring stage needs the fit stage, so a changed fit corpus
is a new scoring generation (no pooling of units scored under two surfaces).

Usage:
  python -m scripts.build_tf56_positioning_validity --dataset tracking_corpus --probe-dataset events_corpus \
      --run-all --out docs/research/tf56_positioning [--providers skillcorner,idsse,gradientsports] \
      [--max-per-provider N] [--tracking-limit N] [--sa-iterations N]

``--out docs/research/tf56_positioning/`` puts the cited ``metrics.json`` where the ADR-056 staleness detector
reads it.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from scripts._input_contract import declare_inputs
from scripts._stages import FileSet, ItemStage, Param, Pipeline, Stage, main
from scripts._xt_corpus import xt_count_stage
from silly_kicks.positioning._probe import (
    MIN_DOMAIN_FRAMES,
    PREDICTIVE_ALPHA,
    discrimination_verdict,
    predictive_verdict,
)

_FRAME_KEYS = ["game_id", "period_id", "frame_id"]

#: Default provider tokens = the staged corpus's unit prefixes (the provider keys). ``idsse`` is the DFL/Sportec
#: key -- NOT "sportec" (the converter's name selects no unit).
_DEFAULT_PROVIDERS = "skillcorner,idsse,gradientsports"
#: Conceded-threat windows (seconds) paired with each scored gap; the primary predictive gate is 10 s.
_CONCEDED_WINDOWS_S: tuple[float, float] = (5.0, 10.0)
#: Discrimination floor: the gap must be non-constant across at least this many (game, team) units.
_MIN_UNITS = 2

#: The columns a per-frame shard carries. Bump _SHARD_SCHEMA_VERSION (the scoring stage declares it) whenever
#: this changes -- the 4.77.1 stale-shard trap.
_SHARD_COLUMNS = [
    "game_id",
    "period_id",
    "frame_id",
    "team_id",
    "positioning_gap",
    "conceded_threat_5s",
    "conceded_threat_10s",
    "n_feasible_proposals",
    "sa_converged",
]
_SHARD_SCHEMA_VERSION = "tf56-positioning-2"


def input_contract() -> dict:
    """Declare WHICH SYMBOLS these numbers depend on (ADR-056)."""
    from dataclasses import asdict

    from silly_kicks.positioning import PositioningParams

    return declare_inputs(
        driver="build_tf56_positioning_validity",
        params={
            "positioning": asdict(PositioningParams()),
            "min_domain_frames": MIN_DOMAIN_FRAMES,
            "predictive_alpha": PREDICTIVE_ALPHA,
            "conceded_windows_s": list(_CONCEDED_WINDOWS_S),
            "min_units": _MIN_UNITS,
            "schema": _SHARD_SCHEMA_VERSION,
        },
        extractors=(
            "silly_kicks.positioning._compute",
            "silly_kicks.positioning._probe",
            "silly_kicks.positioning._solve",
        ),
        models=(),
    )


def _nanmed(a: np.ndarray) -> float:
    return float(np.nanmedian(a)) if a.size and bool(np.isfinite(a).any()) else float("nan")


def _conceded_threat(actions, xt, *, period_id, t0: float, window_s: float, defending_team_id) -> float:
    """Attacking-team xT progression conceded in the STRICTLY-FUTURE ``(t0, t0 + window_s)`` of ``period_id``.

    The window is strictly after the frame instant ``t0`` (the positioning decision) -- an action AT
    ``t0`` is simultaneous with the decision, not conceded by it. The attacking team is everyone NOT the
    defending team (the scored sample's team_id). Sums the positive per-action ``xt.rate`` (xT added by
    a move) over the window; NaN ratings (non-move actions) are dropped. Empty actions / no in-window
    attack -> 0.0 (a real "nothing conceded"); a non-finite ``t0`` -> NaN (frame time unknown).
    """
    if actions is None or not len(actions) or "time_seconds" not in actions.columns:
        return 0.0
    if not np.isfinite(t0):
        return float("nan")
    from silly_kicks.id_compat import ids_match

    t = actions["time_seconds"].to_numpy(dtype=float)
    same_period = actions["period_id"].to_numpy() == period_id
    in_window = same_period & (t > float(t0)) & (t < float(t0) + float(window_s))
    if not bool(in_window.any()):
        return 0.0
    attacking = in_window & (~ids_match(actions["team_id"], defending_team_id).to_numpy())
    if not bool(attacking.any()):
        return 0.0
    vals = np.asarray(xt.rate(actions.loc[attacking]), dtype=float)
    pos = vals[np.isfinite(vals) & (vals > 0.0)]
    return float(pos.sum()) if pos.size else 0.0


def _measure_match(actions, frames, *, xt, params) -> tuple[pd.DataFrame, dict]:
    """One per-scored-frame (gap, conceded_threat_{t+dt}) shard for a match + conservation counts.

    ``actions`` / ``frames`` are one match's SPADL actions + tracking frames (a staged ``LoadedMatch``'s
    ``.actions`` / ``.frames``). Scores the match once via ``compute_positioning_gap``
    (the threat objective, injected ``xt``), then per scored frame derives the conceded threat over each
    window from the SAME match's SPADL actions. Returns ``(shard, counts)`` where ``counts`` carries the
    PositioningReport totals so the driver conserves.
    """
    from silly_kicks.positioning import compute_positioning_gap

    samples, report = compute_positioning_gap(frames, xt=xt, params=params)
    counts = {
        "n_frames_in": report.n_frames_in,
        "n_frames_scored": report.n_frames_scored,
        "n_frames_dropped": sum(report.drop_reasons.values()),
        "n_matches": 1,
    }
    scored = samples[samples["positioning_gap_source"] == "scored"]
    if not len(scored):
        return pd.DataFrame(columns=_SHARD_COLUMNS), counts

    # ADR-068: group the frames ONCE (never a per-scored-frame boolean-mask rescan); the `_compute.py`
    # groupby idiom, not `group_rows` (a scripts driver need not enroll in the ADR-073 SCALE_GUARDED
    # registry, and the SA scoring dominates cost ~1000:1 regardless).
    frame_by_key = {k: g for k, g in frames.groupby(_FRAME_KEYS, sort=False)}
    rows: list[dict] = []
    for _, srow in scored.iterrows():
        g, p, f, team = srow["game_id"], srow["period_id"], srow["frame_id"], srow["team_id"]
        frame = frame_by_key.get((g, p, f))
        if frame is None:  # every scored key is present by construction; defensive narrowing
            continue
        t0 = float(frame["time_seconds"].iloc[0]) if "time_seconds" in frame.columns else float("nan")
        c5 = _conceded_threat(actions, xt, period_id=p, t0=t0, window_s=_CONCEDED_WINDOWS_S[0], defending_team_id=team)
        c10 = _conceded_threat(actions, xt, period_id=p, t0=t0, window_s=_CONCEDED_WINDOWS_S[1], defending_team_id=team)
        rows.append(
            {
                "game_id": g,
                "period_id": p,
                "frame_id": f,
                "team_id": team,
                "positioning_gap": float(srow["positioning_gap"]),
                "conceded_threat_5s": c5,
                "conceded_threat_10s": c10,
                "n_feasible_proposals": srow["n_feasible_proposals"],
                "sa_converged": srow["sa_converged"],
            }
        )
    shard = pd.DataFrame(rows, columns=_SHARD_COLUMNS)
    from silly_kicks.id_compat import canonical_id_series

    for _idc in ("game_id", "team_id"):
        shard[_idc] = canonical_id_series(shard[_idc])
    return shard, counts


def pool_positioning_shards(shards: list[pd.DataFrame]) -> dict:
    """Concatenate per-frame shards -> the POOLED-corpus statistics the verdicts consume.

    Returns ``{gap, conceded_5s, conceded_10s, n_domain, gap_median, n_feasible_fraction,
    converged_fraction, n_units, unit_gaps, unit_gap_std}`` -- the paired conceded-threat legs feed the
    predictive verdict, the per-(game, team) unit means feed discrimination.
    """
    if not shards:
        return {}
    df = pd.concat(shards, ignore_index=True)
    gap = df["positioning_gap"].to_numpy(dtype=float)
    c5 = df["conceded_threat_5s"].to_numpy(dtype=float)
    c10 = df["conceded_threat_10s"].to_numpy(dtype=float)
    feas = df["n_feasible_proposals"].to_numpy(dtype=float)
    conv = df["sa_converged"].astype("boolean")
    unit = df.groupby(["game_id", "team_id"], dropna=False)["positioning_gap"].mean()
    return {
        "gap": gap,
        "conceded_5s": c5,
        "conceded_10s": c10,
        "gap_median": _nanmed(gap),
        "n_domain": len(df),
        "n_feasible_fraction": float(np.nanmean(feas > 0)) if feas.size else float("nan"),
        "converged_fraction": float(conv.mean()) if len(conv) else float("nan"),
        "n_units": int(unit.shape[0]),
        "unit_gaps": unit.to_numpy(dtype=float),
        "unit_gap_std": float(np.nanstd(unit.to_numpy(dtype=float))) if unit.shape[0] else float("nan"),
    }


def reduce_positioning_verdicts(pooled: dict) -> dict:
    """The pooled PREDICTIVE + DISCRIMINATION + NON-DEGENERACY verdicts + the GO/NO-GO composite.

    GO = predictive (10 s window, positive AND significant) AND discriminating AND non-degenerate.
    ``arm_unscoreable`` (thin domain) propagates to the composite as ``no_go``. Optimizer STABILITY is
    the fixture instrument (tests/positioning/test_probe.py), not a corpus statistic.
    """
    if not pooled or pooled.get("n_domain", 0) == 0:
        return {"composite": "no_go", "reason": "empty corpus", "n_domain": 0}

    n_domain = pooled["n_domain"]
    pred5 = predictive_verdict(pooled["gap"], pooled["conceded_5s"], n_min=MIN_DOMAIN_FRAMES, alpha=PREDICTIVE_ALPHA)
    pred10 = predictive_verdict(pooled["gap"], pooled["conceded_10s"], n_min=MIN_DOMAIN_FRAMES, alpha=PREDICTIVE_ALPHA)
    discriminating = bool(
        discrimination_verdict(pooled["unit_gaps"]) == "discriminating"
        and pooled["n_units"] >= _MIN_UNITS
        and np.isfinite(pooled["gap_median"])
        and pooled["gap_median"] > 0.0
    )
    non_degenerate = bool(np.isfinite(pooled["n_feasible_fraction"]) and pooled["n_feasible_fraction"] > 0.0)
    predictive = pred10["verdict"] == "predictive"  # primary gate = 10 s window
    go = predictive and discriminating and non_degenerate
    return {
        "predictive": pred10["verdict"],
        "predictive_5s": pred5["verdict"],
        "predictive_r": pred10["r"],
        "predictive_p": pred10["p"],
        "predictive_n": pred10["n"],
        "predictive_5s_r": pred5["r"],
        "predictive_5s_p": pred5["p"],
        "discriminating": discriminating,
        "non_degenerate": non_degenerate,
        "composite": "go" if go else "no_go",
        "n_domain": n_domain,
        "gap_median": pooled["gap_median"],
        "n_units": pooled["n_units"],
        "unit_gap_std": pooled["unit_gap_std"],
        "n_feasible_fraction": pooled["n_feasible_fraction"],
        "converged_fraction": pooled["converged_fraction"],
        "note_optimizer_stability": (
            "fixture instrument (tests/positioning/test_probe.py::optimizer_stability); not a corpus statistic"
        ),
    }


# ---- the ADR-128 pipeline (refit 4.144.0, the HF move) -------------------------------------------------------------

#: The conservation counts of the unit `_work` just measured, for `counters` of the SAME item (the executor calls
#: `work(item)` and then `counters(item, frame)` in that order, single-threaded per unit).
_META: dict = {}


def _providers(params) -> list[str]:
    return [p for p in str(params["providers"]).split(",") if p]


def _positioning_params(sa_iterations: int | None):
    """The shipped `PositioningParams`, with ``--sa-iterations`` as both the iteration count and the patience."""
    import dataclasses

    from silly_kicks.positioning import PositioningParams, SAParams

    params = PositioningParams()
    if sa_iterations is not None:
        params = dataclasses.replace(params, sa=SAParams(num_iterations=sa_iterations, patience=sa_iterations))
    return params


def _selection(ctx):
    from scripts._driver_sources import staged_source

    return staged_source(
        ctx.data_root,
        ctx.params["dataset"],
        providers=_providers(ctx.params),
        max_per_provider=ctx.params["max_per_provider"],
    )[0]


def _load(ref, ctx):
    from scripts._driver_sources import staged_load

    return staged_load(ctx.data_root, ctx.params["dataset"], ref, tracking_limit=ctx.params["tracking_limit"])


def _work(item, ctx) -> pd.DataFrame:
    from scripts._xt_corpus import xt_from_stage

    shard, counts = _measure_match(
        item.actions, item.frames, xt=xt_from_stage(ctx), params=_positioning_params(ctx.params["sa_iterations"])
    )
    _META.clear()
    _META.update(counts)
    return shard


def _reduce(results, ctx) -> pd.DataFrame:
    parts = [results[k] for k in sorted(results) if results[k] is not None and len(results[k])]  # sorted-key reduce
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=_SHARD_COLUMNS)


def _report(key, ctx) -> FileSet:
    from scripts._partition import UNPARTITIONED_TAG, pipeline_manifest_fields
    from scripts._stages import item_counters

    combined = ctx.upstream("matches")
    counters, _unrecorded = item_counters(ctx, "matches")
    # The pooled verdict is a corpus statistic over every unit: `pool_positioning_shards` concatenates, and the
    # sorted-key reduce already holds every unit's rows in that order.
    verdict = reduce_positioning_verdicts(pool_positioning_shards([combined] if len(combined) else []))
    out = {
        "verdict": verdict,
        "registered_constants": {
            "MIN_DOMAIN_FRAMES": MIN_DOMAIN_FRAMES,
            "PREDICTIVE_ALPHA": PREDICTIVE_ALPHA,
            "CONCEDED_WINDOWS_S": list(_CONCEDED_WINDOWS_S),
            "MIN_UNITS": _MIN_UNITS,
        },
        "conservation": {
            "n_frames_in": counters.get("n_frames_in"),
            "n_frames_scored": counters.get("n_frames_scored"),
            "n_frames_dropped": counters.get("n_frames_dropped"),
            "n_matches": counters.get("n_matches"),
        },
        **pipeline_manifest_fields(ctx, "matches"),
        "run_commit": ctx.prov["commit"],
        "run_tree_dirty": ctx.prov["dirty"],
        "run_tree_state": ctx.prov.get("tree_state"),
        "partition": UNPARTITIONED_TAG,  # a pipeline run is the whole corpus (units replace worker slices)
        "input_contract": input_contract(),
    }
    return FileSet({"metrics.json": json.dumps(out, indent=2, default=str).encode("utf-8")})


PIPELINE = Pipeline(
    name="build_tf56_positioning_validity",
    module="scripts.build_tf56_positioning_validity",
    params=(
        Param("dataset", str, required=True, help="the staged tracking corpus (scripts/hf_jobs/datasets.toml)"),
        Param("probe_dataset", str, required=True, help="the staged events corpus (the xT fit reads events only)"),
        Param("providers", str, _DEFAULT_PROVIDERS, help="comma-separated providers"),
        Param("max_per_provider", int, None, help="the first N matches per provider (stem order)"),
        Param("tracking_limit", int, None, help="per-match frame cap (dev-smoke only; None=full)"),
        Param("sa_iterations", int, None, help="override SAParams.num_iterations (dev speed)"),
    ),
    stages=(
        # The corpus xT fit (the shared count stage over the staged events corpus, `--probe-dataset`): the surface
        # depends on WHICH matches are counted, so the selection joins its token.
        xt_count_stage(),
        ItemStage(
            name="matches",
            refs=_selection,
            key=lambda ref: ref.key,
            load=_load,
            work=_work,
            counters=lambda _item, _frame: dict(_META),
            reduce=_reduce,
            # needs the fit stage: its token joins this stage's token, so a changed surface is a new generation.
            needs=("xt_counts",),
            params=("providers", "max_per_provider", "tracking_limit", "sa_iterations"),
            declare=lambda params: {
                "objective": "threat",
                "pitch_control_method": "spearman",
                "conceded_windows_s": list(_CONCEDED_WINDOWS_S),
                "schema": _SHARD_SCHEMA_VERSION,
            },
            uses_dataset=True,
        ),
        Stage(
            name="report",
            units=lambda ctx: ["only"],
            work=_report,
            needs=("matches",),
            params=("providers", "max_per_provider", "tracking_limit", "sa_iterations"),
            reduce=lambda r, ctx: r["only"],
        ),
    ),
    output="report",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
