"""Measure the real per-(match, team, period) shot distribution on owner-tier Gradient Sports.

Item 23 step 2a (Cycle B). The GS input-convention guard cannot see the case it governs: the
committed fixture `tests/datasets/gradientsports/synthetic_match.json` DEFERS, so
`detect_input_convention` never classifies and the declared-vs-detected disagreement never
surfaces in CI.

The binding constraint is NOT per-group shot count, which an earlier reading assumed. The fixture
has 10 shots in (team 100, period 1) -- AT `min_shots_per_group_high` -- and only ONE team has
shots at all, so it defers on the *fewer-than-two-reliable-groups* clause
(`silly_kicks/spadl/orientation.py`). Reshaping to raise per-group counts would not have made CI
see the case; giving a SECOND team or period a reliable group is what does.

This driver measures what real GS actually looks like, so the reshape targets a recorded
distribution instead of a guess. A fixture shaped to an unrecorded number rebuilds the exact
failure this cycle removes.

WHAT TRAVELS, AND WHAT DOES NOT
-------------------------------
Gradient Sports data is owner-tier. This driver emits COUNTS ONLY -- shots per (team, period),
how many groups clear each reliability threshold, and the detector's own verdict. No coordinates,
no player or team names, no event ids, nothing from which a position could be reconstructed. The
`team_id` values are replaced by a per-match dense rank, so even the identifier does not travel.

An ADR-128 pipeline (refit 4.144.0, the HF move) over the staged EVENTS corpus (events only, no frames): one unit
per match, then the report (``metrics.json`` and the combined ``shot_distribution.parquet``). Usage:

    python -m scripts.measure_gs_shot_distribution --dataset events_corpus [--providers gradientsports] --run-all \
        --out docs/research/gs_input_convention
"""

from __future__ import annotations

import io
import json

import pandas as pd

from scripts._input_contract import declare_inputs
from scripts._stages import FileSet, ItemStage, Param, Pipeline, Stage, main

#: The thresholds the detector itself uses. Read from the library rather than restated, so a change
#: to either default moves this measurement instead of silently invalidating it.
from silly_kicks.spadl.orientation import detect_input_convention

_DEFAULT_HIGH = 10
_DEFAULT_MEDIUM = 5

#: One row per (match, team, period) group: counts only, the team as a per-match dense rank.
_COLUMNS = ["provider", "match_id", "team_rank", "period_id", "n_shots", "reliable_high", "reliable_medium"]


def input_contract() -> dict:
    """Declare WHICH SYMBOLS this measurement depends on (Cycle B)."""
    import inspect

    sig = inspect.signature(detect_input_convention)
    return declare_inputs(
        driver="measure_gs_shot_distribution",
        detector={
            "min_shots_per_group_high": sig.parameters["min_shots_per_group_high"].default,
            "min_shots_per_group_medium": sig.parameters["min_shots_per_group_medium"].default,
        },
        extractors=("silly_kicks.spadl.orientation",),
    )


def measure_match(item) -> pd.DataFrame:
    """One match -> one tidy row per (team, period) group, counts only.

    An empty result still writes a shard: absent means "not yet run", present-and-empty means
    "ran, produced nothing", and conflating them recomputes every barren match forever (ADR-052).
    """
    provider, match_id, actions, _frames, _home, *_ = item
    import silly_kicks.spadl.config as spadlcfg

    shot_ids = {spadlcfg.actiontype_id[t] for t in ("shot", "shot_penalty", "shot_freekick")}
    shots = actions[actions["type_id"].isin(shot_ids)]
    if shots.empty:
        return pd.DataFrame(columns=_COLUMNS)

    # Dense-rank the team ids so no real identifier travels.
    ranks = {t: i for i, t in enumerate(sorted(shots["team_id"].dropna().unique()))}
    grouped = shots.groupby(["team_id", "period_id"]).size().reset_index(name="n_shots")
    grouped["provider"] = provider
    grouped["match_id"] = str(match_id)
    grouped["team_rank"] = grouped["team_id"].map(ranks)
    grouped["reliable_high"] = grouped["n_shots"] >= _DEFAULT_HIGH
    grouped["reliable_medium"] = grouped["n_shots"] >= _DEFAULT_MEDIUM
    return grouped.drop(columns=["team_id"])[_COLUMNS]


def summarise(table: pd.DataFrame) -> dict:
    """Corpus-level summary: the numbers the fixture reshape is shaped to."""
    if table.empty:
        return {"n_matches": 0, "note": "no shots in corpus"}
    per_match = table.groupby(["provider", "match_id"]).agg(
        n_groups=("n_shots", "size"),
        n_reliable_high=("reliable_high", "sum"),
        n_reliable_medium=("reliable_medium", "sum"),
        max_shots_in_a_group=("n_shots", "max"),
    )
    return {
        "n_matches": len(per_match),
        "n_groups_total": len(table),
        "shots_per_group": {
            "min": int(table["n_shots"].min()),
            "median": float(table["n_shots"].median()),
            "max": int(table["n_shots"].max()),
        },
        "reliable_groups_per_match_high": {
            "min": int(per_match["n_reliable_high"].min()),
            "median": float(per_match["n_reliable_high"].median()),
            "max": int(per_match["n_reliable_high"].max()),
        },
        "reliable_groups_per_match_medium": {
            "min": int(per_match["n_reliable_medium"].min()),
            "median": float(per_match["n_reliable_medium"].median()),
            "max": int(per_match["n_reliable_medium"].max()),
        },
        # THE number the fixture defect turns on: how often does a real match clear the
        # two-reliable-groups bar the committed fixture fails?
        "matches_with_ge2_reliable_high": int((per_match["n_reliable_high"] >= 2).sum()),
        "matches_with_ge2_reliable_medium": int((per_match["n_reliable_medium"] >= 2).sum()),
        "thresholds": {"high": _DEFAULT_HIGH, "medium": _DEFAULT_MEDIUM},
    }


# ---- the ADR-128 pipeline (refit 4.144.0, the HF move) -------------------------------------------------------------


def _providers(params) -> list[str]:
    return sorted(p for p in str(params["providers"]).split(",") if p)


def _refs(ctx):
    from scripts._driver_sources import staged_source

    # EVENTS-ONLY (spec section 3, S->E): the events corpus's shard IS the actions; no frame is ever read.
    return staged_source(
        ctx.data_root,
        ctx.params["dataset"],
        providers=_providers(ctx.params),
        max_per_provider=ctx.params["max_per_provider"],
        events_only=True,
    )[0]


def _load(ref, ctx):
    from scripts._driver_sources import staged_load

    return staged_load(ctx.data_root, ctx.params["dataset"], ref, events_only=True)


def _reduce(results, ctx) -> pd.DataFrame:
    parts = [results[k] for k in sorted(results) if results[k] is not None and len(results[k])]  # sorted-key reduce
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=_COLUMNS)


def _report(key, ctx) -> FileSet:
    from scripts._partition import pipeline_manifest_fields

    table = ctx.upstream("matches")
    metrics = {
        **summarise(table),
        # Record the SCOPE, not just the result. This pass is EVENTS-ONLY (no frames loaded). The staged corpus was
        # admitted when it was staged, so no admission artifact applies here.
        "scope": {
            "providers": _providers(ctx.params),
            "max_per_provider": ctx.params["max_per_provider"],
            "events_only": True,
            "admission_digest": None,
            "unmeasured_admitted": [],
        },
        "input_contract": input_contract(),
        "run_commit": ctx.prov["commit"],
        "run_tree_dirty": ctx.prov["dirty"],
        **pipeline_manifest_fields(ctx, "matches"),
    }
    buf = io.BytesIO()
    table.to_parquet(buf, index=False)
    return FileSet(
        {"metrics.json": json.dumps(metrics, indent=2).encode("utf-8"), "shot_distribution.parquet": buf.getvalue()}
    )


PIPELINE = Pipeline(
    name="measure_gs_shot_distribution",
    module="scripts.measure_gs_shot_distribution",
    params=(
        Param("dataset", str, required=True, help="the staged events corpus (scripts/hf_jobs/datasets.toml)"),
        Param("providers", str, "gradientsports", help="comma-separated providers"),
        Param("max_per_provider", int, None, help="the first N matches per provider (stem order)"),
    ),
    stages=(
        ItemStage(
            name="matches",
            refs=_refs,
            key=lambda ref: ref.key,
            load=_load,
            work=lambda item, ctx: measure_match(item),
            reduce=_reduce,
            # The selection joins the token: the stage's reduce (the combined table) is reused whenever it matches.
            params=("providers", "max_per_provider"),
            declare=lambda params: {"thresholds": [_DEFAULT_HIGH, _DEFAULT_MEDIUM], "schema": "gs-shot-distribution-1"},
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
