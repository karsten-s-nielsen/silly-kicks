"""Maintainer driver: persist per-frame GKDV arm values for the S6.1 ICC power leg.

TF-19 sign-off package. `scripts/run_signoff_power.py --arm-values <parquet>` consumes the table
this writes: one row per SCORED counterfactual frame, carrying the arm value, the keeper it belongs
to, and the match it occurred in -- exactly the (values, groups, blocks) `icc_power_curve` needs.

Split out as its OWN pass, and run ONCE, because this is the expensive leg: accessible-space plus
Spearman pitch control on every domain frame, twice (factual and ghost). The power simulator then
resamples the persisted table rather than recomputing surfaces per replicate.

TWO CORRECTNESS CONSTRAINTS, both load-bearing:

* **No `PitchControlCache`, ever.** It keys on frame IDENTITY (game/period/frame/team/method/
  params/ball/decompose) and excludes player positions, so a ghost frame -- which carries its twin's
  identity -- would be served the FACTUAL leg's surface and every delta would collapse to exactly
  zero, silently. The arms deliberately accept no cache; this note exists so nobody adds one.
* **Dropped frames are dropped, never zero.** `build_ghost_frames` drops-and-counts a frame whose
  ghost is missing/NaN; scoring those as delta =0 would read as "no deterrence" and bias every keeper
  aggregate toward the null. Only rows with `drop_reason` NaN are scored, and the conservation
  identity (scored + drops == in) is asserted per match.

An ADR-128 pipeline (refit 4.144.0, the HF move) over the staged tracking corpus: one unit per match (its scored
arm rows; its ghost-engine report as counters), then the report unit (the per-arm tables and the corpus manifest,
aggregated as the DGX worker manifests were). The executor shards and resumes the units, so the partition flags
(`--match-ids-json` slices, `--reduce-only`, `--list-matches`) are not carried. Usage:
  python -m scripts.build_gkdv_arm_values --dataset tracking_corpus [--providers gradientsports] \
      [--arm das|threat|both] [--max-per-provider N] [--tracking-limit N] --run-all --out <DIR>

The `threat` arm is REFUSED, not defaulted: it needs a fitted ExpectedThreat, and this driver
deliberately wires NO xT loader -- it exposes no xT input and never fits one in-process.
(`ExpectedThreat` gained JSON serialization in 4.121.0 / ADR-100, so a fitted model CAN now be
loaded in principle; choosing/loading one HERE is a leakage decision -- which corpus? disjoint
from what? -- that belongs in its own registered cycle, so the driver keeps the threat arm
unscoreable rather than hand it a model. `FrozenXt` wraps an already-fitted in-memory model.)
"""

from __future__ import annotations

import io
import json

import pandas as pd

from scripts._input_contract import declare_inputs
from scripts._stages import FileSet, ItemStage, Param, Pipeline, Stage, main


def input_contract() -> dict:
    """Declare WHICH SYMBOLS these numbers depend on (Cycle B).

    `GkdvParams` carries the arm configuration (`lambda_gk`, the domain radius, the pinned
    `method="spearman"`), so its field VALUES are what a rerun would have to match. The ghost model
    is declared by name rather than by weights: its own chirality and feature-contract stamps are
    what pin the artifact, per ADR-050.
    """
    from dataclasses import asdict

    from silly_kicks.gkdv import GkdvParams

    return declare_inputs(
        driver="build_gkdv_arm_values",
        params={"gkdv": asdict(GkdvParams())},
        extractors=("silly_kicks.gkdv._engine", "silly_kicks.gkdv._arms"),
        models=("silly_kicks.tracking._ghost_gk.GhostGkModel",),
    )


def _aggregate_manifests(dest) -> dict:
    """Corpus-wide totals, plus the conservation identity this pass is accountable for.

    The summing itself lives in :mod:`scripts._partition` and is shared with the Layer 2 spells
    producer -- the last-writer-wins defect it fixes must not be repairable in one producer while
    still live in the other. What stays HERE is the domain claim: every input frame is either
    scored or dropped for a named reason, and `drop_reasons` describes frames that produced no row
    at all, so it can never be recovered from the shard table.
    """
    from scripts._partition import aggregate_manifests

    return _with_conservation(aggregate_manifests(dest, defaults=("n_frames_in", "n_frames_scored", "n_matches")))


def _with_conservation(corpus: dict) -> dict:
    """``conservation_holds``: every input frame scored or dropped for a named reason, corpus-wide."""
    corpus.setdefault("drop_reasons", {})
    scored, dropped = corpus["n_frames_scored"], sum(corpus["drop_reasons"].values())
    # Conservation across the WHOLE corpus, not merely within one worker.
    corpus["conservation_holds"] = scored + dropped == corpus["n_frames_in"]
    return corpus


def _arm_tables(combined: pd.DataFrame) -> tuple[dict[str, bytes], dict]:
    """One ``arm_values_<arm>.parquet`` per arm present in ``combined`` (its bytes) and their descriptors."""
    files, written = {}, {}
    for arm in ("delta_das", "delta_threat"):
        df = combined[combined["arm"] == arm] if len(combined) else combined
        if not len(df):
            continue
        name = f"arm_values_{arm}.parquet"
        buf = io.BytesIO()
        df.to_parquet(buf)
        files[name] = buf.getvalue()
        # Reported so a structurally-degenerate ICC input is visible BEFORE the power run:
        # a keeper appearing in one match makes the block permutation a pure relabelling.
        spanning = df.groupby("keeper_key")["game_id"].nunique()
        written[arm] = {
            "path": name,
            "n_rows": len(df),
            "n_keepers": len(spanning),
            "n_single_match_keepers": int((spanning <= 1).sum()),
            "n_nonzero": int((df["arm_value"] != 0).sum()),
        }
    return files, written


def _frame_slice(frames, gid, per, fid):
    """One (game, period, frame) slice -- the unit both arms consume."""
    return frames[(frames["game_id"] == gid) & (frames["period_id"] == per) & (frames["frame_id"] == fid)]


def _attacking_team_id(frame_slice, defending_team_id):
    """The in-possession team: the non-ball team that is NOT defending (ADR-019 dtype-safe)."""
    from silly_kicks.id_compat import same_id

    teams = frame_slice.loc[~frame_slice["is_ball"].astype(bool), "team_id"].dropna().unique()
    other = [t for t in teams if not same_id(t, defending_team_id)]
    return other[0] if other else None


def _arms(params) -> list[str]:
    """The arms a run computes. Refuses ``--arm threat|both`` BEFORE any unit runs (the stage token reads it).

    The threat arm is REFUSED here as a DRIVER policy, and the reason is correctness, not taste.

    `compute_threat_pc` types `xt` as a required ExpectedThreat; before this cycle's guard it
    returned 0.0 for None, so a threat pass would have persisted structural zeros and the ICC
    computed on them would be degenerate while looking like a measurement.

    `ExpectedThreat` gained JSON serialization in 4.121.0 (ADR-100), so a fitted model CAN now be
    loaded in principle -- but this driver deliberately exposes no xT input and never fits one
    in-process: choosing a corpus to fit/load is a leakage decision (which matches? disjoint from
    what?) that belongs in its own registered cycle, not an inline default here. `FrozenXt` remains
    a provenance wrapper around an already-fitted in-memory model, not a loader for this path.
    """
    if params["arm"] in ("threat", "both"):
        raise SystemExit(
            "--arm threat|both is not runnable yet: it needs a fitted ExpectedThreat, and this "
            "driver wires no xT loader (no xT input, no in-process fit). Choosing/loading one is a "
            "registered leakage decision -- give the threat arm its own cycle. Use --arm das."
        )
    return ["delta_das"]


# ---- the ADR-128 pipeline (refit 4.144.0, the HF move) -------------------------------------------------------------

#: The ghost-engine report of the unit `_work` just ran, for `counters` of the SAME item: the executor calls
#: `work(item)` and then `counters(item, frame)` in that order, single-threaded per unit, so the stash is
#: well-defined. These counts come from `build_ghost_frames`'s REPORT -- frames seen, frames scored, per-reason
#: drops -- which the frame cannot carry.
_META: dict = {}

_ARM_COLUMNS = ["keeper_key", "game_id", "period_id", "frame_id", "arm", "arm_value"]


def _providers(ctx) -> list[str]:
    return [p for p in str(ctx.params["providers"]).split(",") if p]


def _refs(ctx):
    from scripts._driver_sources import staged_source

    return staged_source(
        ctx.data_root, ctx.params["dataset"], providers=_providers(ctx), max_per_provider=ctx.params["max_per_provider"]
    )[0]


def _load(ref, ctx):
    from scripts._driver_sources import staged_load

    return staged_load(ctx.data_root, ctx.params["dataset"], ref, tracking_limit=ctx.params["tracking_limit"])


def _work(item, ctx) -> pd.DataFrame:
    import numpy as np

    from silly_kicks.gkdv import build_ghost_frames, delta_das, delta_threat_suppression
    from silly_kicks.id_compat import canonical_id_series, ids_equal
    from silly_kicks.tracking import derive_team_in_possession, infer_ball_carrier, resolve_defended_goals

    arms = _arms(ctx.params)
    want_das, want_threat = "delta_das" in arms, "delta_threat" in arms
    xt_model = None  # unreachable-with-a-value today: the threat arm is refused by `_arms`
    match_id, home_team_id = item.match_id, item.home_team_id
    # The arms route through DAS, which REQUIRES `team_in_possession`; raw loader frames do
    # not carry it. Since ADR-043 removed the broad except that used to swallow this into an
    # all-NaN column, it now raises -- which is how this surfaced at all.
    #
    # The carrier is computed ONCE and shared by the possession derivation, the engine's
    # domain filter and its serving seam (the carrier is pinned once for exactly this
    # reason: two carrier definitions would make the domain and the substitution disagree).
    carrier = infer_ball_carrier(item.frames)
    frames = derive_team_in_possession(item.frames, carrier)
    cf, provenance, report = build_ghost_frames(
        frames,
        home_team_id=home_team_id,  # type: ignore[arg-type]
        carrier=carrier,
    )
    _META.clear()
    _META.update(
        {
            "n_frames_in": report.n_frames_in,
            "n_frames_scored": report.n_frames_scored,
            "drop_reasons": dict(report.drop_reasons),
            "n_matches": 1,
        }
    )

    # Conservation (the engine guarantees it): a silent shortfall means frames vanished.
    # A raise, not an assert: asserts vanish under -O, and a frame that is neither scored nor
    # counted as a drop is exactly the silent-null shape this package exists to refuse.
    if report.n_frames_scored + sum(report.drop_reasons.values()) != report.n_frames_in:
        raise RuntimeError(
            f"{match_id}: scored ({report.n_frames_scored}) + drops "
            f"({sum(report.drop_reasons.values())}) != in ({report.n_frames_in}) -- frames vanished"
        )

    match_rows: list[dict] = []
    # SELECT THE DEFENDING KEEPER. The serving seam writes a row for BOTH teams' keepers, and
    # `build_ghost_frames` substitutes only the DEFENDING one -- so a naive pass-through
    # attributes each frame's delta to two keepers, one of whom never moved. MEASURED on real
    # data before this filter: 4448 rows from 2224 scored frames, both rows per frame carrying
    # an IDENTICAL arm_value under different keeper_keys. That is keeper-INDEPENDENT noise, and
    # it compresses between-keeper variance toward zero -- the same mechanism that made the
    # xT-GK v2 metric read "keeper-flat" on fabricated origins (ADR-036/PR-S113).
    # `provenance_to_targets` applies this same rule but drops `player_id`, so the selection is
    # reproduced here rather than the adapter reused.
    # `.reset_index` before masking: `ids_equal` returns a Series indexed 0..n-1, while the
    # drop_reason filter leaves the ORIGINAL non-contiguous index -- pandas then refuses the
    # mask as unalignable. The local test missed this because its fixture filtered nothing, so
    # the index stayed contiguous; the real provenance always has gaps.
    scored = provenance[provenance["drop_reason"].isna()].reset_index(drop=True)
    keep = np.asarray(ids_equal(scored["gk_team_id"], scored["defending_team_id"]), dtype=bool)
    scored = scored[keep]
    # ONCE per match, from the FULL frames: the seam's quantity is the MEAN GK x per
    # (game, period, team), so a per-frame map would be a different estimator.
    goal_map = resolve_defended_goals(frames)

    for rec in scored.to_dict("records"):
        gid, per, fid = rec["game_id"], rec["period_id"], rec["frame_id"]
        actual = _frame_slice(frames, gid, per, fid)
        ghost = _frame_slice(cf, gid, per, fid)
        atk = _attacking_team_id(actual, rec["defending_team_id"])
        if atk is None:
            continue
        base = {"keeper_key": rec["player_id"], "game_id": gid, "period_id": per, "frame_id": fid}
        if want_das:
            match_rows.append(
                {**base, "arm": "delta_das", "arm_value": float(delta_das(actual, ghost, attacking_team_id=atk))}
            )
        if want_threat:
            match_rows.append(
                {
                    **base,
                    "arm": "delta_threat",
                    "arm_value": float(
                        delta_threat_suppression(actual, ghost, attacking_team_id=atk, xt=xt_model, goal_map=goal_map)
                    ),
                }
            )

    # An EMPTY frame is still a DONE unit: "ran, scored nothing", never recomputed on a resume.
    df = pd.DataFrame(match_rows, columns=_ARM_COLUMNS)
    # Canonical (string) provider-identity columns (ADR-019): game_id / keeper_key mix int (GS) /
    # str (SC/IDSSE) across providers, an unwritable mixed-dtype object column on the parquet combine.
    for _idc in ("game_id", "keeper_key"):
        df[_idc] = canonical_id_series(df[_idc])
    return df


def _reduce(results, ctx) -> pd.DataFrame:
    parts = [results[k] for k in sorted(results) if results[k] is not None and len(results[k])]  # sorted-key reduce
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=_ARM_COLUMNS)


def _report(key, ctx) -> FileSet:
    from scripts._partition import aggregate_pipeline_run

    # The arm-values table is what the S6.1 ICC number derives from, so the manifest beside it carries its own
    # provenance (the run's commit and tree state) -- a clean SHA on the power metrics would otherwise launder a
    # dirty input. `drop_reasons` cannot be recovered from the table (it holds only SCORED rows), so the corpus
    # totals come from the units' counters.
    corpus = aggregate_pipeline_run(
        ctx,
        "matches",
        _aggregate_manifests,
        defaults={"n_frames_in": 0, "n_frames_scored": 0, "drop_reasons": {}, "n_matches": 0},
        extra={"arm_requested": ctx.params["arm"]},
    )
    files, written = _arm_tables(ctx.upstream("matches"))
    # `input_contract` goes on the CORPUS manifest, after the aggregation: `aggregate_manifests` merges dicts as
    # COUNTER dicts (`int(vv)` per value), so a dict carrying strings must never reach it.
    corpus.update(arms_written=written, arm_requested=ctx.params["arm"], input_contract=input_contract())
    files["arm_values_manifest.json"] = json.dumps(corpus, indent=2, default=str).encode("utf-8")
    return FileSet(files)


PIPELINE = Pipeline(
    name="build_gkdv_arm_values",
    module="scripts.build_gkdv_arm_values",
    params=(
        Param("dataset", str, required=True, help="the staged tracking corpus (scripts/hf_jobs/datasets.toml)"),
        Param("providers", str, "gradientsports", help="comma-separated providers"),
        Param("arm", str, "das", choices=("das", "threat", "both"), help="the arm(s); threat|both are refused"),
        Param("max_per_provider", int, None, help="the first N matches per provider (stem order)"),
        Param("tracking_limit", int, None, help="per-match frame cap (dev-smoke only; None=full)"),
    ),
    stages=(
        ItemStage(
            name="matches",
            refs=_refs,
            key=lambda ref: ref.key,
            load=_load,
            work=_work,
            counters=lambda _item, _frame: dict(_META),
            reduce=_reduce,
            # What determines an arm VALUE: the ghost model that positions the counterfactual keeper,
            # the pitch-control method the arms integrate over, the arms, and the frame cap. The downstream
            # ICC/power analysis is NOT declared -- it re-reads these units, so it consumes the content rather
            # than determining it. `ghost_model` is the BUNDLED default: this driver exposes no ghost-variant
            # flag, so `build_ghost_frames` resolves it internally; if a variant flag is ever added, thread it
            # here. `--tracking-limit` TRUNCATES the frames every downstream computation sees, so a capped
            # smoke run and a full run are DIFFERENT corpora and never share a generation.
            # The selection joins the token too: the stage's reduce (the arm table) is reused whenever the token
            # matches, so a run over other matches must not share it.
            params=("providers", "max_per_provider", "arm", "tracking_limit"),
            declare=lambda params: {
                "ghost_model": "default",
                "pitch_control_method": "spearman",
                "arms": sorted(_arms(params)),
            },
            uses_dataset=True,
        ),
        Stage(
            name="report",
            units=lambda ctx: ["only"],
            work=_report,
            needs=("matches",),
            params=("providers", "max_per_provider", "arm", "tracking_limit"),
            reduce=lambda r, ctx: r["only"],
        ),
    ),
    output="report",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
