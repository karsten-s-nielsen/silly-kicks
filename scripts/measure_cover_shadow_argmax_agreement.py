"""Measure cheap-path vs exact-path agreement for ``max_single_defender_player_id`` (TF-30).

The aggregator's default (``detailed=False``) names the top blocking defender from
``score_per_blocker`` -- accumulated lane reception deltas. The ``detailed=True`` path names it from
the full pitch-control Voronoi counterfactual. These are DIFFERENT quantities, so the cheap path's
identity is an approximation of the exact one, and the column ships only if that approximation is
usually right.

Three numbers, not one:

1. **Agreement rate with a Wilson interval.** A bare rate hides its own precision.
2. **The HARM at disagreements, in exact-path units.** Agreement rate alone is the wrong decision
   input: a disagreement between two near-tied defenders is harmless, while the same rate with large
   gaps means the cheap path is naming materially wrong players. Note the harm is NOT
   ``max_def_exact - max_def_cheap`` -- the two paths compute different quantities, so their maxima
   differ in magnitude whether or not the argmax agrees. The harm is the cheap path's nominee scored
   THROUGH THE EXACT PATH and differenced against the exact winner, so both terms share one scale.
3. **The full ``max_def`` distribution, INCLUDING rows the qualification filter excludes.** This is
   what sets ``TOL_ATTRIB``. Look for a gap between the zero cluster and the smallest genuinely
   non-zero values. If no such gap exists, that is itself the finding -- "no attribution" and "small
   attribution" are not separable, and the NA rule needs rethinking rather than a tighter constant.

Pre-registered decision rule (named BEFORE any number was seen; do not move it afterwards):

| Outcome                          | Action                                                    |
|----------------------------------|-----------------------------------------------------------|
| agreement >= 0.9 at n >= 100     | ship as specified; record the number + gap distribution   |
| below either                     | gate the column to ``detailed=True``, or drop it          |

0.9 is a STATED ENGINEERING THRESHOLD, not derived -- "a consumer reading ``..._player_id`` assumes
it is usually right".

An ADR-128 pipeline (refit 4.144.0, the HF move) over the staged tracking corpus: the shared xT count stage (one
surface fit on the corpus), one unit per match (its scored actions), and the report (``agreement.json`` and the
per-action ``records.csv``). Usage::

    python -m scripts.measure_cover_shadow_argmax_agreement --dataset tracking_corpus --max-matches 4 --run-all \
        --out docs/research/cover_shadow_identity
"""

from __future__ import annotations

import io
import json
import math

import numpy as np
import pandas as pd

from scripts._stages import FileSet, ItemStage, Param, Pipeline, Stage, main
from scripts._xt_corpus import xt_count_stage
from silly_kicks.tracking import link_actions_to_frames, resolve_defended_goals
from silly_kicks.tracking._action_orientation import (
    FIELD_LENGTH,
    FIELD_WIDTH,
    acting_team_attacks_rtl,
)
from silly_kicks.tracking._cover_shadows import (
    TOL_ATTRIB,
    _compute_cover_shadow_dict,
    compute_blocking_score,
)


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Chosen over the normal approximation because it stays inside [0, 1] and behaves at the extremes
    -- an agreement rate near 1.0 is exactly where the normal interval is worst, and near 1.0 is
    where this measurement is expected to land.
    """
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def _lane_blocker_count(frame_data, attacking_team_id, goal_map) -> int:
    """Number of lane blockers, mirroring ``_compute_cover_shadow_dict``'s own construction."""
    import silly_kicks.tracking._cover_shadows as cs
    from silly_kicks.id_compat import ids_match

    players = frame_data[~frame_data["is_ball"].astype(bool)]
    defenders_outfield = players[
        (~ids_match(players["team_id"], attacking_team_id)) & (~players["is_goalkeeper"].astype(bool))
    ]
    attackers = players[ids_match(players["team_id"], attacking_team_id)]
    # ADR-055: the DEFENDERS' own goal is the end the attacking team ATTACKS -- a real lookup
    # of the opponent's map entry, not `same_id(attacking_team_id, home_team_id)`.
    goal_x_own = goal_map.attacked_goal(
        frame_data["game_id"].iloc[0], frame_data["period_id"].iloc[0], attacking_team_id, allow_guess=True
    )
    if goal_x_own is None:
        return 0
    man_markers = cs._classify_man_markers(
        defenders_outfield, attackers, goal_x_own=goal_x_own, params=cs.CoverShadowParams()
    )
    return sum(1 for pid in defenders_outfield["player_id"] if pid not in man_markers)


def measure_match(actions, frames, home_team_id, xt, *, match_id: str) -> list[dict]:
    """One record per action that both paths could score.

    ``home_team_id`` is retained in the signature because callers pass it and it still
    identifies the match's home side; the GEOMETRY, however, now comes from the goal map
    derived from ``frames`` (ADR-055).
    """
    goal_map = resolve_defended_goals(frames)
    from silly_kicks.tracking._link_identity import linked_frame_rows

    pointers, _ = link_actions_to_frames(actions, frames)
    # each action reads its OWN game's frame BY POSITION (spec 2026-11-08 tracking-batch section 4.9 W9.4, R8)
    frames_of = linked_frame_rows(actions, frames, pointers)

    # ADR-028 (RC1). `start_x`/`start_y` are ACTION-LTR while every position they are compared
    # against inside `_compute_cover_shadow_dict` -- defenders, receivers, the ball -- is FRAME-LTR,
    # so an AWAY passer used to enter the geometry a 180-degree point reflection away, at the wrong
    # END of the pitch. 4.70.0/PR-S138 fixed the two `features.py` callers; this driver imports
    # `_compute_cover_shadow_dict` DIRECTLY (see the import block above), so it was never a
    # registered site and the defect stayed live on main. `_cover_shadows.py` itself contains no
    # `acting_team_attacks_rtl` at all -- the module never reprojects, its callers must.
    #
    # It does NOT cancel between the two arms this script compares: the CHEAP path consumes the
    # passer and the EXACT (pitch-control counterfactual) path does not, so the defect degraded
    # exactly the agreement being measured. `docs/research/cover_shadow_identity/`'s 0.1992 is
    # therefore a PRE-RC1 number and needs an owner re-run; the gating verdict itself survives by
    # arithmetic (0.157 x 970 = 152 agreements against a 0.90 floor needing 873 -- even if every
    # away row flipped to agreeing, the ceiling is 637/970 = 0.657 < 0.90).
    #
    # Reproject the PASSER into frame coords, not the frame into action-LTR: everything downstream
    # of this tuple is frame-convention, and the one place that steps out (the xT lookup at
    # `_cover_shadows.py:1164`) already reprojects itself. Computed ONCE per match.
    # ADR-051 D3 (4.80.0): the helper returns a NULLABLE boolean -- <NA> where the frames resolve
    # no direction -- so a consumer has to say what it wants rather than inherit a guess.
    #
    # `.fillna(False)` here, deliberately and with the reason WRITTEN, per the amendment's rule.
    # This is a measurement driver, not a serving path: on an unoriented frame set the honest
    # answer is "no reprojection was applied", which is exactly False, and the helper has already
    # emitted `OrientationUnresolvedWarning` so the condition is visible rather than silent.
    # Refusing the row instead would silently shrink the denominator of an AGREEMENT rate, which
    # is the ADR-042 failure mode (a coverage artefact reading as a measurement).
    flip = acting_team_attacks_rtl(actions, frames).fillna(False).to_numpy(dtype=bool)

    records: list[dict] = []
    for j, (_idx, row) in enumerate(actions.iterrows()):
        aid, tid = row["action_id"], row["team_id"]
        if pd.isna(tid):
            continue
        frame_data = frames_of[j]
        if frame_data.empty:
            continue

        passer_xy = (float(row["start_x"]), float(row["start_y"]))
        if flip[j]:
            passer_xy = (FIELD_LENGTH - passer_xy[0], FIELD_WIDTH - passer_xy[1])
        # `_ungated_cheap_identity=True` is REQUIRED: production gates the cheap identity to
        # None, so without it every row would compare None against a real id and this script
        # would report agreement 0.0 -- measuring the gate, not the cheap path.
        # Spelled out, not splatted: a `**common` dict widens to its value union and the checker
        # then tries to bind a GoalMap to `method` / `decision_rule` / `pitch_control_cache`.
        cheap = _compute_cover_shadow_dict(
            frame_data, passer_xy, tid, xt, goal_map=goal_map, detailed=False, _ungated_cheap_identity=True
        )
        exact = _compute_cover_shadow_dict(frame_data, passer_xy, tid, xt, goal_map=goal_map, detailed=True)
        if cheap is None or exact is None:
            continue

        # THE HARM, in EXACT-path units. `max_def_exact - max_def_cheap` is the WRONG quantity: the
        # two paths compute different things (PC Voronoi counterfactual vs accumulated lane
        # reception deltas), so their maxima differ in magnitude whether or not the argmax agrees.
        # The decision question is "when the cheap path names A and the exact path names B, how much
        # worse is A?" -- which is only answerable on ONE scale. So score the cheap path's nominee
        # through the EXACT path and difference it against the exact maximum. >= 0 by construction.
        pid_cheap = cheap["max_single_defender_player_id"]
        exact_of_cheap_pid = None
        if pid_cheap is not None:
            exact_of_cheap_pid = float(
                compute_blocking_score(
                    frame_data,
                    tid,
                    xt,
                    goal_map=goal_map,
                    defenders_to_remove=[pid_cheap],
                ).blocking_score
            )

        records.append(
            {
                "match_id": match_id,
                "action_id": str(aid),
                "n_lane_blockers": _lane_blocker_count(frame_data, tid, goal_map),
                "max_def_cheap": float(cheap["max_single_defender_blocking_score"]),
                "max_def_exact": float(exact["max_single_defender_blocking_score"]),
                "exact_score_of_cheap_pid": exact_of_cheap_pid,
                "pid_cheap": pid_cheap,
                "pid_exact": exact["max_single_defender_player_id"],
            }
        )
    return records


def summarize(df: pd.DataFrame) -> dict:
    """Compute the three reported quantities. Pure -- takes the records, returns the report."""
    # QUALIFICATION: >= 2 lane blockers (with one, both paths trivially agree and the measurement
    # would be inflated by cases that cannot disagree) and a real attribution on the exact path.
    qual = df[(df["n_lane_blockers"] >= 2) & (df["max_def_exact"] > TOL_ATTRIB)].copy()

    # String-compare identities: provider player ids are str on kloppy-family providers and numeric
    # on others, and `None` must compare equal to `None` without becoming NaN-unequal.
    def _key(v):
        return "<NA>" if v is None or (isinstance(v, float) and math.isnan(v)) else str(v)

    qual["agree"] = [_key(a) == _key(b) for a, b in zip(qual["pid_cheap"], qual["pid_exact"], strict=True)]
    n, k = len(qual), int(qual["agree"].sum())
    lo, hi = wilson_interval(k, n)

    disagree = qual[~qual["agree"]].copy()
    # Harm in EXACT-path units: how much blocking score the cheap path's nominee gives up against
    # the exact path's winner. Both terms are exact-path scores, so this is a like-for-like gap.
    harm = (disagree["max_def_exact"] - disagree["exact_score_of_cheap_pid"]).dropna()
    # As a FRACTION of the exact maximum -- an absolute gap of 0.9 means something very different
    # against a max of 1.0 than against a max of 90.
    denom = disagree.loc[harm.index, "max_def_exact"]
    harm_frac = (harm / denom.where(denom > 0)).dropna()

    all_max_def = df["max_def_exact"].to_numpy(dtype=float)
    nonzero = np.sort(all_max_def[all_max_def > 0.0])
    # The separability question: is there a gap between the zero cluster and the smallest real
    # values? Report the smallest non-zero magnitudes so TOL_ATTRIB is set from data, not asserted.
    smallest_nonzero = [float(v) for v in nonzero[:20]]

    return {
        "n_actions_scored": len(df),
        "n_qualifying": n,
        "agreement_rate": (k / n) if n else None,
        "agreement_wilson95": [lo, hi],
        "n_agree": k,
        "n_disagree": int(n - k),
        "disagreement_harm_exact_units": {
            "n": len(harm),
            "median": float(harm.median()) if len(harm) else None,
            "p90": float(harm.quantile(0.90)) if len(harm) else None,
            "max": float(harm.max()) if len(harm) else None,
        },
        "disagreement_harm_as_fraction_of_max": {
            "median": float(harm_frac.median()) if len(harm_frac) else None,
            "p90": float(harm_frac.quantile(0.90)) if len(harm_frac) else None,
        },
        "max_def_distribution": {
            "n_exactly_zero": int((all_max_def == 0.0).sum()),
            "n_nonzero": len(nonzero),
            "smallest_20_nonzero": smallest_nonzero,
            "percentiles": {str(p): float(np.percentile(all_max_def, p)) for p in (50, 75, 90, 99)}
            if len(all_max_def)
            else {},
        },
        "tol_attrib_in_effect": TOL_ATTRIB,
        "decision": _decide(n, (k / n) if n else 0.0),
    }


def _decide(n: int, rate: float) -> str:
    """Apply the PRE-REGISTERED rule. Thresholds are constants here so they cannot drift."""
    if n < 100:
        return f"INSUFFICIENT_N (n={n} < 100) -- do not ship on this evidence"
    if rate >= 0.9:
        return f"SHIP (agreement {rate:.4f} >= 0.90 at n={n})"
    return f"DO_NOT_SHIP_SILENTLY (agreement {rate:.4f} < 0.90) -- gate to detailed=True or drop"


# ---- the ADR-128 pipeline (refit 4.144.0, the HF move) -------------------------------------------------------------


def _selection(ctx):
    from scripts._driver_sources import staged_source

    return staged_source(
        ctx.data_root,
        ctx.params["dataset"],
        providers=[ctx.params["provider"]],
        max_per_provider=ctx.params["max_matches"],
    )[0]


def _fit_selection(ctx):
    """The same selection in the staged events corpus (the xT fit reads events only)."""
    from scripts._xt_corpus import staged_events_refs

    return staged_events_refs(ctx, providers=[ctx.params["provider"]], max_per_provider=ctx.params["max_matches"])


def _load(ref, ctx):
    from scripts._driver_sources import staged_load

    return staged_load(ctx.data_root, ctx.params["dataset"], ref, tracking_limit=ctx.params["tracking_limit"])


def _work(item, ctx) -> pd.DataFrame:
    # One xT surface for every match, so the identity comparison is not confounded by a per-match threat surface.
    from scripts._xt_corpus import xt_from_stage

    return pd.DataFrame.from_records(
        measure_match(item.actions, item.frames, item.home_team_id, xt_from_stage(ctx), match_id=item.match_id)
    )


def _reduce(results, ctx) -> pd.DataFrame:
    parts = [results[k] for k in sorted(results) if results[k] is not None and len(results[k])]  # sorted-key reduce
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _report(key, ctx) -> FileSet:
    df = ctx.upstream("matches")
    if df.empty:
        raise ValueError("no scoreable actions")
    fit = ctx.upstream("xt_counts")
    summary = ctx.summary("matches")
    report = summarize(df)
    report["run_commit"] = ctx.prov["commit"]
    report["run_tree_dirty"] = ctx.prov["dirty"]
    report["run_tree_state"] = ctx.prov.get("tree_state")
    # Fit and scored corpora can differ within an M-shape driver, so record BOTH sets plus the fit provenance
    # (spec section 8). The staged corpus was loaded with its tracking, so no admission artifact applies.
    report["corpus"] = {
        "provider": ctx.params["provider"],
        "n_requested": summary["n_units"],
        "requested_match_ids": [r.game for r in _selection(ctx)],
        "n_fit_matches": len(fit["fit_keys"]),
        "counts_digest": fit["counts_digest"],
        "admission_digest": None,
        "unmeasured_admitted": [],
        "n_scored_matches": summary["n_done"],
        "tracking_limit": ctx.params["tracking_limit"],
    }
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return FileSet(
        {"agreement.json": json.dumps(report, indent=2).encode("utf-8"), "records.csv": buf.getvalue().encode("utf-8")}
    )


PIPELINE = Pipeline(
    name="measure_cover_shadow_argmax_agreement",
    module="scripts.measure_cover_shadow_argmax_agreement",
    params=(
        Param("dataset", str, required=True, help="the staged tracking corpus (scripts/hf_jobs/datasets.toml)"),
        Param("probe_dataset", str, required=True, help="the staged events corpus (the xT fit reads events only)"),
        Param("provider", str, "gradientsports"),
        Param("max_matches", int, 4, help="the first N matches of the provider (stem order)"),
        Param("tracking_limit", int, None, help="per-match frame cap (dev-smoke only; None=full)"),
    ),
    stages=(
        # The corpus xT fit (the shared count stage over the staged events corpus, `--probe-dataset`) for the same
        # selection: the surface is an input to both scored paths, so its selection joins the token.
        xt_count_stage(refs=_fit_selection, params=("provider", "max_matches")),
        ItemStage(
            name="matches",
            refs=_selection,
            key=lambda ref: ref.key,
            load=_load,
            work=_work,
            reduce=_reduce,
            needs=("xt_counts",),
            # The selection and the frame cap join the token; the surface arrives as the upstream fit's token.
            # `passer_reprojected` is declared because ADR-028 RC1 changes the CHEAP path's nominee on away rows:
            # units written before that fix must not be reused after it.
            params=("provider", "max_matches", "tracking_limit"),
            declare=lambda params: {"tol_attrib": TOL_ATTRIB, "passer_reprojected": "adr028-rc1"},
            uses_dataset=True,
        ),
        Stage(
            name="report",
            units=lambda ctx: ["only"],
            work=_report,
            needs=("matches",),
            params=("provider", "max_matches", "tracking_limit"),
            reduce=lambda r, ctx: r["only"],
        ),
    ),
    output="report",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
