"""Maintainer driver: persist TF-19 Layer 2 spells for the sign-off ATT power leg.

`scripts/run_signoff_power.py --spells <parquet>` consumes the table this writes. Splitting the
corpus pass out of the power script is not a convenience -- it is the fix for a MEASURED failure:
the power script built spells inline, spent 8.7h walking 64 matches, then died in the cheap
analysis step that followed and lost every one of them, because nothing had been written to disk.

Two properties follow from that, and both are load-bearing:

* **Per-match shards, written on completion.** A crash resumes from the shard directory instead of
  restarting the corpus. An existing shard is skipped.
* **Partitionable.** `--match-ids-json` pins which matches THIS process handles, so N processes
  share one `--out` and the pass is wall-clock bounded by the slowest partition rather than the
  sum of all matches.

FIREWALL (spec S5.1): this driver builds the Layer 2 DESIGN and never estimates its ATT. The
persisted table carries `Z` and the outcome columns because power simulation needs the treatment
assignment and the base rate -- `att_power_curve` draws its own outcomes from an `InjectionSpec`
and cannot be handed an observed one. Do not add a "report the observed ATT" flag here either.

An ADR-128 pipeline (refit 4.144.0, the HF move) over the staged tracking corpus: one unit per match (its spells
and its counts), then ``layer2_spells.parquet`` and ``layer2_spells_manifest.json`` (the corpus counts aggregated
as before). The executor shards and resumes the units, so the DGX partition flags are not carried. Usage:
  python -m scripts.build_layer2_spells --dataset tracking_corpus [--providers gradientsports] \
      [--max-per-provider N] --run-all --out <DIR>
"""

from __future__ import annotations

import json

from scripts._stages import ItemStage, Param, Pipeline, Stage, main


def _aggregate_manifests(dest) -> dict:
    """Corpus-wide totals plus the two counts that decide whether the ATT design is estimable.

    `n_treated` is reported at corpus scope for a reason: a rare treatment is invisible per match
    (one match can legitimately contain zero) but decides the whole power curve, because a cluster
    resample drawn from a corpus with almost no treated units yields replicates that carry a single
    treatment class and cannot be estimated at all.
    """
    from scripts._partition import aggregate_manifests

    return _with_prevalence(aggregate_manifests(dest, defaults=("n_matches", "n_spells", "n_treated")))


def _with_prevalence(corpus: dict) -> dict:
    """``treated_prevalence`` from the corpus counts: ``None`` when no spell was built, never 0/0."""
    n, k = corpus["n_spells"], corpus["n_treated"]
    corpus["treated_prevalence"] = (k / n) if n else None
    return corpus


#: What determines a spell's CONTENT: the opportunity builder, its Layer-2 config, and the confounder join.
_TOKEN = {"layer2_config": "v1", "build_opportunities": "v1", "join_layer2_confounders": "v1"}


def _providers(ctx) -> list[str]:
    return [p for p in str(ctx.params["providers"]).split(",") if p]


def _refs(ctx):
    from scripts._driver_sources import staged_source

    return staged_source(
        ctx.data_root, ctx.params["dataset"], providers=_providers(ctx), max_per_provider=ctx.params["max_per_provider"]
    )[0]


def _load(ref, ctx):
    from scripts._driver_sources import staged_load

    return staged_load(ctx.data_root, ctx.params["dataset"], ref)


def _work(item, ctx):
    from silly_kicks.causal import build_opportunities, layer2_config
    from silly_kicks.causal._confounders import join_layer2_confounders

    sp = build_opportunities(
        item.frames, item.actions, home_team_id=item.home_team_id, model_metadata={}, config=layer2_config({})
    )
    if len(sp):
        sp = join_layer2_confounders(sp, frames=item.frames, actions=item.actions, home_team_id=item.home_team_id)
        sp = sp.copy()
        sp["provider"] = str(item.provider)
        sp["match_id"] = str(item.match_id)
    return sp


def _counters(_item, frame) -> dict:
    return {"n_matches": 1, "n_spells": len(frame), "n_treated": int(frame["Z"].sum()) if len(frame) else 0}


def _reduce(results, ctx):
    import pandas as pd

    parts = [results[k] for k in sorted(results) if results[k] is not None and len(results[k])]  # sorted-key reduce
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _report(key, ctx):
    import io

    from scripts._partition import aggregate_pipeline_run
    from scripts._stages import FileSet

    combined = ctx.upstream("matches")
    corpus = aggregate_pipeline_run(
        ctx, "matches", _aggregate_manifests, defaults={"n_matches": 0, "n_spells": 0, "n_treated": 0}
    )
    corpus["spells_path"] = "layer2_spells.parquet" if len(combined) else None
    corpus["n_rows_written"] = len(combined)
    files = {"layer2_spells_manifest.json": json.dumps(corpus, indent=2, default=str).encode("utf-8")}
    if len(combined):
        buf = io.BytesIO()
        combined.to_parquet(buf)
        files["layer2_spells.parquet"] = buf.getvalue()
    return FileSet(files)


PIPELINE = Pipeline(
    name="build_layer2_spells",
    module="scripts.build_layer2_spells",
    params=(
        Param("dataset", str, required=True, help="the staged tracking corpus (scripts/hf_jobs/datasets.toml)"),
        Param("providers", str, "gradientsports", help="comma-separated providers"),
        Param("max_per_provider", int, None, help="the first N matches per provider (stem order)"),
    ),
    stages=(
        ItemStage(
            name="matches",
            refs=_refs,
            key=lambda ref: ref.key,
            load=_load,
            work=_work,
            counters=_counters,
            reduce=_reduce,
            params=("providers", "max_per_provider"),
            declare=lambda params: dict(_TOKEN),
            uses_dataset=True,
        ),
        Stage(
            name="report",
            units=lambda ctx: ["only"],
            work=_report,
            needs=("matches",),
            params=("providers", "max_per_provider"),
            reduce=lambda r, ctx: r["only"],
        ),
    ),
    output="report",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
