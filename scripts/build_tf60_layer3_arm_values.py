"""Maintainer driver: persist per-sample TF-60 Layer-3 deterrent arm values (outfield + keeper).

The construct-validity report (spec section 8, Phase B) consumes the table this writes: one row per
scored in-possession rest-defense sample, carrying both arms (rd_outfield_deter_*, rd_gk_deter_*), the
two Layer-1 anchor KPIs the pre-registered Spearman test correlates against (rd_num_superiority,
rd_compactness_x), and the resolved keeper the keeper arm belongs to (keeper_key) -- exactly what the
locked anchor needs (outfield arm vs superiority / -compactness; keeper arm named-set Mann-Whitney).

xT is fit ONCE on the corpus and injected, the ESTABLISHED convention for a reported-not-gated corpus
measurement driver that needs an ExpectedThreat. xT is EVENT-ONLY and its per-match zone counts are ADDITIVE
(ADR-102), so the fit is its own resumable stage: one unit per match counts its zones (`scripts/_xt_corpus`), and
the stage's reduce sums them and calls fit_from_counts (byte-identical to a pooled fit). The arm MEASUREMENT
(DAS-bound, ~minutes/match) is the expensive per-match step and runs as the second unit stage, each unit reading
the one fitted surface.

An ADR-128 pipeline (refit 4.144.0, the HF move) over the staged tracking corpus. The executor shards and resumes
both unit stages, so the DGX decoupling (`--xt-out` fit step, `--xt-in` arms workers, `--match-ids-json` slices,
`--list-matches`) is not carried: the fitted surface is a stage output every arms unit reads.

Two correctness constraints inherited from the arms (both load-bearing):
* No PitchControlCache: it keys on frame IDENTITY and excludes player positions, so a ghost frame --
  which carries its twin's identity -- would be served the factual leg's surface and every delta would
  collapse to zero, silently. The arms accept no cache.
* Dropped frames are dropped, never zero: build_restdefense_ghost_frames drops-and-counts a frame
  whose ghost is missing/NaN; scoring those as delta=0 would read as "no deterrence" and bias the
  keeper/possession aggregates toward the null. The RestDefenseGhostReport conservation is asserted.

Usage:
  python -m scripts.build_tf60_layer3_arm_values --dataset tracking_corpus [--providers gradientsports] \
      [--max-per-provider N] [--tracking-limit N] --run-all --out <DIR>

The keeper arm uses the SWEEPER ghost-GK variant (an advanced in-possession keeper can sit past the
frozen default model's 30 m label ceiling; parent spec section 9 / AGENTS.md), never the frozen default.
"""

from __future__ import annotations

import io
import json

import pandas as pd

from scripts._input_contract import declare_inputs
from scripts._research_models import models_params, models_token
from scripts._stages import FileSet, ItemStage, Param, Pipeline, Stage, main
from scripts._xt_corpus import xt_count_stage

#: The columns measure_match emits, pinned to the shard-generation token they travel with. These two
#: MUST move together: the for_each fingerprint digests token_inputs only, never the source, so a
#: column change with an un-bumped token resolves to the SAME generation directory, skips every
#: existing shard as already-done, and combines the OLD schema while reporting a clean pass (the
#: 4.77.1 stale-shard trap). tests/scripts/test_build_tf60_layer3_arm_values.py pins the pair.
_SHARD_SCHEMA_VERSION = "tf60-layer3-arms-1"
_EMITTED_SHARD_COLUMNS = (
    "game_id",
    "period_id",
    "team_id",
    "action_id",
    "keeper_key",
    "rd_num_superiority",
    "rd_compactness_x",
    "rd_outfield_deter_threat",
    "rd_outfield_deter_space",
    "rd_gk_deter_threat",
    "rd_gk_deter_space",
    "rd_outfield_source",
    "rd_gk_source",
)


#: The refit models a re-run reads: the manifest wheel artifacts of the two ghost arms.
_MODELS = ("outfield_default", "ghost_sweeper")


def _models(params) -> tuple:
    """``(ghost-outfield model, ghost-GK sweeper model, their folders)``: a re-run's declared refit models, else the
    bundled variants."""
    from scripts._research_models import load_model, model_dirs
    from silly_kicks.tracking import GhostGkModel, GhostOutfieldModel

    dirs = model_dirs(params, _MODELS)
    return (
        load_model(dirs, "outfield_default", GhostOutfieldModel, "default"),
        load_model(dirs, "ghost_sweeper", GhostGkModel, "sweeper"),
        dirs,
    )


def input_contract(dirs=None) -> dict:
    """Declare WHICH SYMBOLS these numbers depend on (ADR-056).

    The arm/counterfactual/compute extractor modules, the two arm-config param blocks (RestDefenseParams
    + GkdvParams field VALUES), and the two ghost models (declared by name -- their own chirality /
    feature-contract stamps pin the artifact, ADR-050). The xT surface is corpus-fit (declared as a
    covariate token), so a corpus change moves the digest via the manifest's loaded match ids. A re-run (``dirs``
    naming the refit models) declares each model FILE with its sha256 instead of the class names.
    """
    from dataclasses import asdict

    from scripts._research_models import model_provenance
    from silly_kicks.gkdv import GkdvParams
    from silly_kicks.restdefense import RestDefenseParams

    return declare_inputs(
        driver="build_tf60_layer3_arm_values",
        params={"restdefense": asdict(RestDefenseParams()), "gkdv": asdict(GkdvParams())},
        covariates={"xt_surface": ("corpus-fit",)},
        extractors=(
            "silly_kicks.restdefense._arms",
            "silly_kicks.restdefense._counterfactual",
            "silly_kicks.restdefense._compute",
        ),
        models=(
            model_provenance(dirs)
            if dirs is not None and any(d is not None for d in dirs.values())
            else (
                "silly_kicks.tracking._ghost_outfield.GhostOutfieldModel",
                "silly_kicks.tracking._ghost_gk.GhostGkModel",
            )
        ),
    )


def _keeper_for(keeper_map, game, period, team):
    """A's resolved keeper id for (game, period, team), or NA (ADR-078; dtype-safe keys).

    Returns the CANONICAL (string) id, never the raw ``gk_id``: raw ids are int for Gradient Sports
    and str for SkillCorner/IDSSE, so a mixed-provider ``keeper_key`` column is an unwritable
    mixed-dtype object (pyarrow ``ArrowInvalid`` on the parquet combine). ``canonical_id`` yields a
    consistent string ("12248" / "DFL-OBJ-...") -- the ADR-019 convention -- so the combine succeeds.
    """
    import pandas as pd

    from silly_kicks.id_compat import canonical_id

    ident = keeper_map.get((canonical_id(game), period, canonical_id(team)))
    return canonical_id(ident.gk_id) if ident is not None else pd.NA


def measure_match(
    match_id: str,
    actions,
    frames,
    *,
    home_team_id,
    xt,
    ghost_outfield_model,
    ghost_gk_model,
):
    """One per-match shard: both Layer-3 arms + the Layer-1 anchor KPIs, keyed per scored sample.

    Returns a tidy frame carrying EXACTLY :data:`_EMITTED_SHARD_COLUMNS`. An EMPTY result still carries
    the declared columns ("ran, produced nothing" stays distinct from "not yet run"; ADR-052).
    """
    import numpy as np
    import pandas as pd

    from silly_kicks.keeper_identity import resolve_keeper_identities
    from silly_kicks.restdefense import compute_rest_defense
    from silly_kicks.restdefense._arms import (
        merge_rest_defense,
        rest_defense_gk_deterrent,
        rest_defense_outfield_deterrent,
    )
    from silly_kicks.restdefense._columns import (
        RD_COMPACTNESS_X,
        RD_GK_DETER_SPACE,
        RD_GK_DETER_THREAT,
        RD_GK_SOURCE,
        RD_NUM_SUPERIORITY,
        RD_OUTFIELD_DETER_SPACE,
        RD_OUTFIELD_DETER_THREAT,
        RD_OUTFIELD_SOURCE,
    )
    from silly_kicks.tracking import resolve_defended_goals

    empty = pd.DataFrame(columns=list(_EMITTED_SHARD_COLUMNS))

    goal_map = resolve_defended_goals(frames)
    samples, _rep = compute_rest_defense(actions, frames, xt=xt, goal_map=goal_map)
    scored = samples[samples["gate_drop_reason"].isna()] if "gate_drop_reason" in samples.columns else samples
    if not len(scored):
        return empty

    of_arm, of_rep = rest_defense_outfield_deterrent(
        actions, frames, xt=xt, ghost_outfield_model=ghost_outfield_model, home_team_id=home_team_id, goal_map=goal_map
    )
    gk_arm, gk_rep = rest_defense_gk_deterrent(
        actions, frames, xt=xt, ghost_gk_model=ghost_gk_model, home_team_id=home_team_id, goal_map=goal_map
    )
    # Conservation (the engine guarantees it): a silent shortfall means frames vanished. A raise, not an
    # assert (asserts vanish under -O), and a frame that is neither scored nor counted as a drop is
    # exactly the silent-null shape this package refuses.
    for name, rep in (("outfield", of_rep), ("keeper", gk_rep)):
        if rep.n_frames_scored + sum(rep.drop_reasons.values()) != rep.n_frames_in:
            raise RuntimeError(
                f"{match_id}/{name}: scored ({rep.n_frames_scored}) + drops "
                f"({sum(rep.drop_reasons.values())}) != in ({rep.n_frames_in}) -- frames vanished"
            )

    merged = merge_rest_defense(scored, of_arm, gk_arm)

    # A's resolved keeper per (game, period, team) -- native path (velocity-bearing tracking corpus).
    keeper_map, _krep = resolve_keeper_identities(actions, frames, identity="native")
    merged["keeper_key"] = np.array(
        [
            _keeper_for(keeper_map, g, p, t)
            for g, p, t in zip(merged["game_id"], merged["period_id"], merged["team_id"], strict=True)
        ],
        dtype=object,
    )

    for col in (
        RD_NUM_SUPERIORITY,
        RD_COMPACTNESS_X,
        RD_OUTFIELD_DETER_THREAT,
        RD_OUTFIELD_DETER_SPACE,
        RD_GK_DETER_THREAT,
        RD_GK_DETER_SPACE,
        RD_OUTFIELD_SOURCE,
        RD_GK_SOURCE,
    ):
        if col not in merged.columns:
            merged[col] = pd.NA

    out = merged[list(_EMITTED_SHARD_COLUMNS)].copy()
    # CANONICAL (string) provider-identity columns: game_id / team_id / keeper_key are int for
    # Gradient Sports and str for SkillCorner/IDSSE, so a mixed-provider shard set is an unwritable
    # mixed-dtype object column (pyarrow ArrowInvalid on the combine, which also loses the run_commit
    # manifest). canonical_id_series yields a consistent string (ADR-019); the int-indexed columns
    # (period_id / action_id) stay numeric.
    from silly_kicks.id_compat import canonical_id_series

    for _idc in ("game_id", "team_id", "keeper_key"):
        out[_idc] = canonical_id_series(out[_idc])
    if len(out) and tuple(out.columns) != _EMITTED_SHARD_COLUMNS:
        raise AssertionError(
            f"shard columns drifted from _EMITTED_SHARD_COLUMNS; bump _SHARD_SCHEMA_VERSION "
            f"(currently {_SHARD_SCHEMA_VERSION!r}). emitted={tuple(out.columns)}"
        )
    return out.reset_index(drop=True)


def _aggregate_manifests(dest) -> dict:
    """Corpus-wide totals across per-worker manifests, with the conservation identity this pass owns."""
    from scripts._partition import aggregate_manifests

    corpus = aggregate_manifests(dest, defaults=("n_frames_in", "n_frames_scored", "n_matches"))
    corpus.setdefault("drop_reasons", {})
    scored, dropped = corpus["n_frames_scored"], sum(corpus["drop_reasons"].values())
    corpus["conservation_holds"] = scored + dropped == corpus["n_frames_in"]
    return corpus


# ---- the ADR-128 pipeline (refit 4.144.0, the HF move) -------------------------------------------------------------

#: The counts of the unit `_work` just measured, for `counters` of the SAME item (the executor calls `work(item)`
#: and then `counters(item, frame)` in that order, single-threaded per unit, so the stash is well-defined).
_META: dict = {}


def _providers(ctx_or_params) -> list[str]:
    params = getattr(ctx_or_params, "params", ctx_or_params)
    return [p for p in str(params["providers"]).split(",") if p]


def _selection(ctx):
    from scripts._driver_sources import staged_source

    return staged_source(
        ctx.data_root, ctx.params["dataset"], providers=_providers(ctx), max_per_provider=ctx.params["max_per_provider"]
    )[0]


def _load(ref, ctx):
    from scripts._driver_sources import staged_load

    return staged_load(ctx.data_root, ctx.params["dataset"], ref, tracking_limit=ctx.params["tracking_limit"])


def _work(item, ctx) -> pd.DataFrame:
    from scripts._xt_corpus import xt_from_stage

    ghost_outfield_model, ghost_gk_model, _dirs = _models(ctx.params)
    shard = measure_match(
        item.match_id,
        item.actions,
        item.frames,
        home_team_id=item.home_team_id,
        xt=xt_from_stage(ctx),
        ghost_outfield_model=ghost_outfield_model,
        ghost_gk_model=ghost_gk_model,
    )
    # Corpus counters from the outfield arm's report (both arms share the same domain; the outfield
    # arm is the scoreable one on velocity-less providers -- the DAS leg NaNs but the frame is still
    # scored). n_frames_in/scored describe the counterfactual domain, drop_reasons the counted drops.
    _META.clear()
    _META.update({"n_frames_scored": len(shard), "n_frames_in": len(shard), "n_matches": 1})
    return shard


def _reduce(results, ctx) -> pd.DataFrame:
    parts = [results[k] for k in sorted(results) if results[k] is not None and len(results[k])]  # sorted-key reduce
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=list(_EMITTED_SHARD_COLUMNS))


def _report(key, ctx) -> FileSet:
    from scripts._partition import aggregate_pipeline_run

    combined = ctx.upstream("matches")
    corpus = aggregate_pipeline_run(
        ctx, "matches", _aggregate_manifests, defaults={"n_frames_in": 0, "n_frames_scored": 0, "n_matches": 0}
    )
    files: dict[str, bytes] = {}
    written: dict = {}
    if len(combined):
        buf = io.BytesIO()
        combined.to_parquet(buf)
        files["layer3_arm_values.parquet"] = buf.getvalue()
        written = {
            "path": "layer3_arm_values.parquet",
            "n_rows": len(combined),
            "n_keepers": int(combined["keeper_key"].dropna().nunique()),
            "n_outfield_nonnull": int(combined["rd_outfield_deter_threat"].notna().sum()),
            "n_gk_nonnull": int(combined["rd_gk_deter_threat"].notna().sum()),
        }
    corpus.update(arm_values_written=written, input_contract=input_contract(_models(ctx.params)[2]))
    files["layer3_arm_values_manifest.json"] = json.dumps(corpus, indent=2, default=str).encode("utf-8")
    return FileSet(files)


def _declare_arms(params) -> dict:
    """What determines an arm row: the fitted surface (the upstream fit stage's token), the two ghost variants, the
    frame cap (a parameter), and the emitted schema -- which moves with `_EMITTED_SHARD_COLUMNS` (the 4.77.1
    stale-shard rule)."""
    return {
        "xt_surface": "corpus-fit",
        "ghost_outfield_variant": "default",
        "ghost_gk_variant": "sweeper",
        "schema": _SHARD_SCHEMA_VERSION,
        "models": models_token(params, _MODELS),  # a re-run's model files
    }


PIPELINE = Pipeline(
    name="build_tf60_layer3_arm_values",
    module="scripts.build_tf60_layer3_arm_values",
    params=(
        Param("dataset", str, required=True, help="the staged tracking corpus (scripts/hf_jobs/datasets.toml)"),
        Param("probe_dataset", str, required=True, help="the staged events corpus (the xT fit reads events only)"),
        Param("providers", str, "gradientsports", help="comma-separated providers"),
        Param("max_per_provider", int, None, help="the first N matches per provider (stem order)"),
        Param("tracking_limit", int, None, help="per-match frame cap (dev-smoke only; None=full)"),
        *models_params(),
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
            needs=("xt_counts",),
            params=("providers", "max_per_provider", "tracking_limit", "models", "models_from", "research_rerun"),
            declare=_declare_arms,
            uses_dataset=True,
        ),
        Stage(
            name="report",
            units=lambda ctx: ["only"],
            work=_report,
            needs=("matches",),
            params=("providers", "max_per_provider", "tracking_limit", "models", "models_from", "research_rerun"),
            reduce=lambda r, ctx: r["only"],
        ),
    ),
    output="report",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
