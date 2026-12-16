"""Corpus-pass driver: shard the per-pass cover-shadow + pitch-control scores over GS WC2022.

The EXPENSIVE half of the cover-shadow RQ1 + pass-risk validation cycle: one shard per match, run
once; the two ``validate_*`` consumers read the persisted table and iterate the metrics cheaply.

Spec: docs/superpowers/specs/2026-08-19-cover-shadow-rq1-and-pass-risk-calibration-design.md
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import pandas as pd

from scripts import _rq_corpus as rqc
from scripts._driver import for_each, reconcile
from scripts._loader_pining import pining_source, resolve_cache_dir
from scripts._provenance import git_provenance, require_clean_tree
from silly_kicks.id_compat import canonical_id
from silly_kicks.tracking import (
    IncompleteFrameError,
    link_actions_to_frames,
    pitch_control_at_target,
    resolve_defended_goals,
)
from silly_kicks.tracking._cover_shadows import CoverShadowParams, lane_control
from silly_kicks.tracking._geometry import GEOMETRY_VERSION
from silly_kicks.tracking._link_identity import LinkedFrameRows

# 4: lane values missing on an incomplete frame; nullable n_blocked / majority. Not 3: the 2026-08-20 cover-shadow
# spec gave "rq-scores-3" to a schema with other columns that was never built, and one token has one meaning.
_SHARD_SCHEMA_VERSION = "rq-scores-4"
# 2: +p_received_{center,left,right}, +n_blocked (margin-based score)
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


# The lane values of a pass whose frame has an incomplete lane row (IncompleteFrameError): all missing.
_NO_LANE_RESULT = {
    "p_blocked_center": np.nan,
    "p_blocked_mean": np.nan,
    "p_blocked_max": np.nan,
    "p_received_center": np.nan,
    "p_received_left": np.nan,
    "p_received_right": np.nan,
    "n_blocked": pd.NA,
    "is_blocked_majority": pd.NA,
}


def _control(ctrl_by_key: dict, p: pd.Series) -> float:
    """The pass's pitch control at its target, read on the pass's own (game, action_id)."""
    return float(ctrl_by_key.get((canonical_id(p["game_id"]), canonical_id(p["action_id"])), np.nan))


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
        try:
            r = lane_control(
                fr,
                (p["passer_x"], p["passer_y"]),
                (p["target_x"], p["target_y"]),
                goal_map=gm,
                attacking_team_id=p["attacking_team_id"],
            )
        except IncompleteFrameError:
            # ADR-143 point 7: a lane row with no position or no velocity gives no lane result. The pass keeps its
            # row with every lane value missing. Only this error: a GoalEndUnresolvedError stops the match.
            recs.append({**p.to_dict(), **_NO_LANE_RESULT, "control": _control(ctrl_by_key, p)})
            continue
        lanes = (r.p_blocked_center, r.p_blocked_left, r.p_blocked_right)
        received = (r.p_received_center, r.p_received_left, r.p_received_right)
        # n_blocked = the per-lane p_blocked > p_received count (the `blocked_flags` sum the
        # majority rule thresholds); the MARGIN it counts is the discriminating quantity, not
        # the absolute p_blocked intensity -- so the shard carries p_received per lane too.
        # A NaN probability gives a missing count and a missing majority, never a False compare (ADR-143 point 7).
        complete = bool(np.isfinite(lanes).all() and np.isfinite(received).all())
        n_blocked = sum(int(b > q) for b, q in zip(lanes, received, strict=True)) if complete else pd.NA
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
                "is_blocked_majority": bool(r.is_blocked_majority) if complete else pd.NA,
                "control": _control(ctrl_by_key, p),
            }
        )
    if not recs:  # passes non-empty but every frame missing -> an empty shard with the declared columns
        return pd.DataFrame(columns=_EMITTED_SHARD_COLUMNS)
    df = pd.DataFrame(recs)
    _assert_emitted_schema(df, _EMITTED_SHARD_COLUMNS)  # keys rows ACTUALLY carry vs the declaration
    # nullable dtypes in every shard, so a missing count or majority stays missing in the concatenated table
    df["n_blocked"] = df["n_blocked"].astype("Int64")
    df["is_blocked_majority"] = df["is_blocked_majority"].astype("boolean")
    return df[_EMITTED_SHARD_COLUMNS]  # deterministic column order, AFTER the schema assertion


def main() -> None:
    ap = argparse.ArgumentParser(description="Shard per-pass cover-shadow + pitch-control scores over GS WC2022.")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--shard-root", type=pathlib.Path, required=True)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--receiver-model", default=None, help="receiver variant key -> DE-LEAK the failed target (Task 8)")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--min-passes", type=int, default=_MIN_PASSES)  # injectable floors
    ap.add_argument("--min-completed", type=int, default=_MIN_COMPLETED)
    args = ap.parse_args()

    prov = git_provenance()  # a DICT: prov["commit"], prov["dirty"]
    require_clean_tree(prov, allow_dirty=args.allow_dirty)  # BEFORE any corpus work

    receiver_model = None
    if args.receiver_model:
        from silly_kicks.tracking._receiver import ReceiverModel

        receiver_model = ReceiverModel.from_variant(args.receiver_model)

    refs, load = pining_source(["gradientsports"], cache_dir=resolve_cache_dir(args.cache_dir))
    cs = CoverShadowParams()
    token_inputs = {
        "schema": _SHARD_SCHEMA_VERSION,
        "sigma": cs.sigma,
        "lambda_ctrl": cs.lambda_ctrl,
        "pc_method": "spearman",
        "geometry_version": GEOMETRY_VERSION,
        "receiver_model": args.receiver_model or "none",  # de-leak is a content input -> new generation
        "frames_form": load.frames_form,
    }
    res = for_each(
        refs,
        key=lambda ref: ref.match_id,  # pre-migration key was t[1] (match_id); _KEY_EXCEPTIONS
        load=load,
        work=lambda t: score_match(t[2], t[3], receiver_model=receiver_model),
        shard_root=args.shard_root,
        token_inputs=token_inputs,
        label="match",
    )

    args.out.mkdir(parents=True, exist_ok=True)
    combined = reconcile(res.shard_dir, args.out / "pass_scores.parquet", tag="all")

    n_passes = len(combined)
    n_completed = int(combined["is_completed"].sum()) if n_passes else 0
    if not (n_passes >= args.min_passes and bool(combined["is_fail"].any()) and bool(combined["is_completed"].any())):
        raise SystemExit(f"vacuous pass set: n_passes={n_passes} (need >= {args.min_passes}, both classes present)")
    if n_completed < args.min_completed:
        raise SystemExit(
            f"too few completed passes for the leakage-free headline: {n_completed} < {args.min_completed}"
        )

    manifest = {
        "schema": _SHARD_SCHEMA_VERSION,
        "n_matches": int(combined["game_id"].nunique()),
        "n_passes": n_passes,
        "n_completed": n_completed,
        "run_commit": prov["commit"],
        "run_tree_dirty": prov["dirty"],
    }
    manifest.update(res.manifest())
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
