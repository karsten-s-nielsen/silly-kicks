"""Corpus-pass driver: shard the per-pass cover-shadow + pitch-control scores over GS WC2022.

The EXPENSIVE half of the cover-shadow RQ1 + pass-risk validation cycle: one shard per match, run
once; the two ``validate_*`` consumers read the persisted table and iterate the metrics cheaply.

An ADR-128 pipeline (refit 4.144.0, the HF move) over the staged tracking corpus: one unit per Gradient Sports match,
then ``pass_scores.parquet`` and ``manifest.json``. Usage, on HF or locally:
  python -m scripts.build_rq_pass_scores --dataset tracking_corpus [--receiver-model KEY] --run-all --out <DIR>

Spec: docs/superpowers/specs/2026-08-19-cover-shadow-rq1-and-pass-risk-calibration-design.md
"""

from __future__ import annotations

import functools
import io
import json

import numpy as np
import pandas as pd

from scripts import _rq_corpus as rqc
from scripts._stages import FileSet, ItemStage, Param, Pipeline, Stage, main
from silly_kicks.id_compat import canonical_id
from silly_kicks.tracking import (
    link_actions_to_frames,
    pitch_control_at_target,
    resolve_defended_goals,
)
from silly_kicks.tracking._cover_shadows import CoverShadowParams, lane_control
from silly_kicks.tracking._geometry import GEOMETRY_VERSION
from silly_kicks.tracking._link_identity import LinkedFrameRows

_SHARD_SCHEMA_VERSION = "rq-scores-2"  # +p_received_{center,left,right}, +n_blocked (margin-based score)
_EMITTED_SHARD_COLUMNS = [
    "game_id",
    "period_id",
    "action_id",
    "frame_id",
    "attacking_team_id",
    "passer_x",
    "passer_y",
    "target_x",
    "target_y",
    "target_source",
    "is_cross",
    "is_completed",
    "is_fail",
    "p_blocked_center",
    "p_blocked_mean",
    "p_blocked_max",
    "p_received_center",
    "p_received_left",
    "p_received_right",
    "n_blocked",
    "is_blocked_majority",
    "control",
]

# Floors relative to GS WC2022's known volume (64 matches x ~900 passes) so a half-empty run trips
# them; the CLI args (Task 4) let the main() unit test lower them to 1.
_MIN_PASSES = 20_000
_MIN_COMPLETED = 12_000


def _assert_emitted_schema(df: pd.DataFrame, declared: list[str]) -> None:
    """4.77.1: compare the keys the rows ACTUALLY carry to the declaration -- NEVER
    ``pd.DataFrame(rows, columns=declared)`` / ``df[declared]`` as the CHECK, which SELECTS to the
    declaration (a dropped key vanishes, a missing one arrives as NaN, an added one is invisible). Fails
    at the FIRST shard on any drift; ordering with ``df[declared]`` is fine AFTER this assertion."""
    got, want = set(df.columns), set(declared)
    if got != want:
        raise AssertionError(f"shard schema drift: missing {sorted(want - got)}, extra {sorted(got - want)}")


def score_match(actions: pd.DataFrame, frames: pd.DataFrame, *, receiver_model=None) -> pd.DataFrame:
    """One tidy shard per match: per played pass, the cover-shadow lane probs + pitch control.

    ``receiver_model`` (Task 8) DE-LEAKS the failed-pass target (intercepted -> the model's intended
    receiver); ``None`` keeps the 4.87.0 leaked ``end_xy`` behaviour, byte-identical.
    """
    links, _ = link_actions_to_frames(actions, frames)  # (pointers, LinkReport) -- ADR-004
    passes = rqc.extract_played_passes(actions, frames, links=links, model=receiver_model)
    if passes.empty:
        return pd.DataFrame(columns=_EMITTED_SHARD_COLUMNS)
    gm = resolve_defended_goals(frames)
    control = pitch_control_at_target(actions, frames, links=links, method="spearman")  # SHARED link
    # A pass is (game, action_id): action_id repeats across games (spec 2026-11-08 tracking-batch section 4.9,
    # R8). The frame is read on the pass's own (game, period, frame).
    ctrl_by_key = {
        (canonical_id(g), canonical_id(a)): v
        for g, a, v in zip(actions["game_id"], actions["action_id"], control.to_numpy(), strict=True)
    }
    frame_rows = LinkedFrameRows(passes, frames)  # index ONCE per match
    recs = []
    for i, (_, p) in enumerate(passes.iterrows()):
        fr = frame_rows.get(i, p["frame_id"])
        if fr.empty:  # symmetry with extract_played_passes
            continue
        r = lane_control(
            fr,
            (p["passer_x"], p["passer_y"]),
            (p["target_x"], p["target_y"]),
            goal_map=gm,
            attacking_team_id=p["attacking_team_id"],
        )
        lanes = (r.p_blocked_center, r.p_blocked_left, r.p_blocked_right)
        # n_blocked = the per-lane p_blocked > p_received count (the `blocked_flags` sum the
        # majority rule thresholds); the MARGIN it counts is the discriminating quantity, not
        # the absolute p_blocked intensity -- so the shard carries p_received per lane too.
        n_blocked = (
            int(r.p_blocked_center > r.p_received_center)
            + int(r.p_blocked_left > r.p_received_left)
            + int(r.p_blocked_right > r.p_received_right)
        )
        recs.append(
            {
                **p.to_dict(),
                "p_blocked_center": r.p_blocked_center,
                "p_blocked_mean": float(np.mean(lanes)),
                "p_blocked_max": float(np.max(lanes)),
                "p_received_center": r.p_received_center,
                "p_received_left": r.p_received_left,
                "p_received_right": r.p_received_right,
                "n_blocked": n_blocked,
                "is_blocked_majority": bool(r.is_blocked_majority),
                "control": float(ctrl_by_key.get((canonical_id(p["game_id"]), canonical_id(p["action_id"])), np.nan)),
            }
        )
    if not recs:  # passes non-empty but every frame missing -> an empty shard with the declared columns
        return pd.DataFrame(columns=_EMITTED_SHARD_COLUMNS)
    df = pd.DataFrame(recs)
    _assert_emitted_schema(df, _EMITTED_SHARD_COLUMNS)  # keys rows ACTUALLY carry vs the declaration
    return df[_EMITTED_SHARD_COLUMNS]  # deterministic column order, AFTER the schema assertion


@functools.cache
def _receiver(key: str | None):
    """The receiver model of a variant key (the de-leak of the failed target); None keeps the leaked target."""
    if not key:
        return None
    from silly_kicks.tracking._receiver import ReceiverModel

    return ReceiverModel.from_variant(key)


def _declare(params) -> dict[str, object]:
    """What determines a shard's CONTENT: the schema, the cover-shadow and pitch-control settings, the geometry
    version and the receiver model (the de-leak is a content input)."""
    cs = CoverShadowParams()
    return {
        "schema": _SHARD_SCHEMA_VERSION,
        "sigma": cs.sigma,
        "lambda_ctrl": cs.lambda_ctrl,
        "pc_method": "spearman",
        "geometry_version": GEOMETRY_VERSION,
        "receiver_model": params.get("receiver_model") or "none",
    }


def _refs(ctx):
    from scripts._driver_sources import staged_source

    return staged_source(ctx.data_root, ctx.params["dataset"], providers=["gradientsports"])[0]


def _load(ref, ctx):
    from scripts._driver_sources import staged_load

    return staged_load(ctx.data_root, ctx.params["dataset"], ref)


def _reduce(results, ctx) -> pd.DataFrame:
    parts = [results[k] for k in sorted(results) if len(results[k])]  # sorted-key reduce, the reconcile order
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _report(key, ctx) -> FileSet:
    combined = ctx.upstream("matches")
    n_passes = len(combined)
    n_completed = int(combined["is_completed"].sum()) if n_passes else 0
    if not (
        n_passes >= ctx.params["min_passes"]
        and bool(combined["is_fail"].any())
        and bool(combined["is_completed"].any())
    ):
        raise SystemExit(
            f"vacuous pass set: n_passes={n_passes} (need >= {ctx.params['min_passes']}, both classes present)"
        )
    if n_completed < ctx.params["min_completed"]:
        raise SystemExit(
            f"too few completed passes for the leakage-free headline: {n_completed} < {ctx.params['min_completed']}"
        )
    stage = ctx.summary("matches")
    manifest = {
        "schema": _SHARD_SCHEMA_VERSION,
        "n_matches": int(combined["game_id"].nunique()),
        "n_passes": n_passes,
        "n_completed": n_completed,
        "run_commit": ctx.prov["commit"],
        "run_tree_dirty": ctx.prov["dirty"],
        "generation": ctx.tokens["matches"],
        "n_attempted": stage["n_units"],
        "n_failed": stage["n_failed"],
        "n_counters_unrecorded": 0,  # a pipeline unit's result is stored with its checksum: nothing to replay
        "n_excluded": stage["n_excluded"],
    }
    buf = io.BytesIO()
    combined.to_parquet(buf)
    return FileSet(
        {
            "pass_scores.parquet": buf.getvalue(),
            "manifest.json": (json.dumps(manifest, indent=2) + "\n").encode("utf-8"),
        }
    )


PIPELINE = Pipeline(
    name="build_rq_pass_scores",
    module="scripts.build_rq_pass_scores",
    params=(
        Param("dataset", str, required=True, help="the staged tracking corpus (scripts/hf_jobs/datasets.toml)"),
        Param("receiver_model", str, None, help="receiver variant key -> DE-LEAK the failed target"),
        Param("min_passes", int, _MIN_PASSES, help="the floor on the pass count (a vacuous run refuses)"),
        Param("min_completed", int, _MIN_COMPLETED, help="the floor on the completed passes"),
    ),
    stages=(
        ItemStage(
            name="matches",
            refs=_refs,
            key=lambda ref: ref.game,  # the pre-migration key (the match id); _KEY_EXCEPTIONS
            load=_load,
            work=lambda item, ctx: score_match(
                item.actions, item.frames, receiver_model=_receiver(ctx.params["receiver_model"])
            ),
            reduce=_reduce,
            params=("receiver_model",),
            declare=_declare,
            uses_dataset=True,
        ),
        Stage(
            name="report",
            units=lambda ctx: ["only"],
            work=_report,
            needs=("matches",),
            params=("min_passes", "min_completed"),
            reduce=lambda r, ctx: r["only"],
        ),
    ),
    output="report",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
