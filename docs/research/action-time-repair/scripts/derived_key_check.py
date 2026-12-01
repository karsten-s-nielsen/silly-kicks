"""The key of a derived SkillCorner row (spec r15 section 4.18), on a stage and the raw SkillCorner events.

(1) On the stage: the SkillCorner derived rows (``action_provenance != "native"``, with an ``original_event_id``) must
be unique on ``(game_id, original_event_id, type_id)``.
(2) On the raw events (a derived row keys on ``b``; a period-end "after" marker keys on ``a``): a gap ``(a, b)``
between two possessions holds at most one derived restart or penalty row per kind; counted too: the "before" markers
on the first possession of a period (no ``a``), and the period-end penalty markers that would share ``a``'s id with a
penalty row of the gap before ``a`` (a "before" penalty marker on ``a``, or an "after"-only one on ``a``'s predecessor).

Input: the stage (``--dataset``; the SkillCorner actions) and the ``raw_provider`` dataset (``--probe-dataset``; the
SkillCorner ``*_events.parquet``). Output: ``derived_key_check.out`` and ``derived_key_check.json``.

    python -m docs.research.action-time-repair.scripts.derived_key_check --dataset <stage> \\
        --probe-dataset raw_provider --run-all --out <dir>
"""

from __future__ import annotations

import dataclasses

import pandas as pd

from scripts._stages import ItemStage, Param, Pipeline, Stage, main

from ._common import concat_rows, dataset_path, possessions, raw_refs, report, sc_events, stage_refs

_KINDS = ("corner", "free_kick", "goal_kick", "throw_in", "penalty")
_COLUMNS = ("event_type", "frame_start", "period", "game_interruption_before", "game_interruption_after")


def _kind(value) -> str:
    s = str(value)
    return next((k for k in _KINDS if s in (k + "_for", k + "_against")), "")


def stage_counts(actions: pd.DataFrame) -> tuple[int, int] | None:
    """(derived rows with an id, duplicates on the key) of one SkillCorner stage unit; None for a stage without the
    columns (a stage made before the key existed)."""
    if "action_provenance" not in actions or "original_event_id" not in actions:
        return None
    x = actions[(actions["action_provenance"] != "native") & actions["original_event_id"].notna()]
    return len(x), int(x.duplicated(["game_id", "original_event_id", "type_id"]).sum())


def cache_counts(events: pd.DataFrame) -> dict[str, int]:
    """The gap counts of one match's raw events."""
    pp = possessions(events, require_frames=False)
    before = pp["game_interruption_before"].astype("string").fillna("").map(_kind).tolist()
    after = pp["game_interruption_after"].astype("string").fillna("").map(_kind).tolist()
    period = pp["period"].to_numpy()
    n = len(pp)
    no_a = sum(1 for i in range(n) if before[i] and (i == 0 or period[i] != period[i - 1]))
    dup = 0
    for i in range(n):
        rows = [after[i]] if after[i] else []
        if i + 1 < n and period[i + 1] == period[i] and before[i + 1] and before[i + 1] != after[i]:
            rows.append(before[i + 1])
        dup += len(rows) - len(set(rows))
    period_end = [i for i in range(n) if after[i] == "penalty" and (i + 1 >= n or period[i + 1] != period[i])]
    collide_before = sum(1 for i in period_end if before[i] == "penalty")
    collide_after = sum(
        1
        for i in period_end
        if i > 0 and period[i - 1] == period[i] and after[i - 1] == "penalty" and before[i] != "penalty"
    )
    return {
        "no_a_before": no_a,
        "dup_kind_in_gap": dup,
        "pe_collide": collide_before + collide_after,
        "pe_pen": len(period_end),
        "pe_cb": collide_before,
        "pe_ca": collide_after,
    }


def _stage_work(ref, ctx) -> pd.DataFrame | None:
    from scripts._driver_sources import read_dataset_parquet

    counts = stage_counts(read_dataset_parquet(dataset_path(ctx, ref.files[0], param="dataset")))
    return (
        None if counts is None else pd.DataFrame([{"match": ref.stem, "derived": counts[0], "duplicates": counts[1]}])
    )


def _cache_work(item, ctx) -> pd.DataFrame:
    events, game = item
    return pd.DataFrame([{"match": game, **cache_counts(events)}])


def summarize(stage: pd.DataFrame, cache: pd.DataFrame) -> tuple[list[str], dict]:
    def total(df: pd.DataFrame, col: str) -> int:
        return int(df[col].sum()) if len(df) else 0

    values = {
        "stage_derived_rows": total(stage, "derived"),
        "stage_duplicates": total(stage, "duplicates"),
        "cache_matches": len(cache),
        **{k: total(cache, k) for k in ("no_a_before", "dup_kind_in_gap", "pe_pen", "pe_collide", "pe_cb", "pe_ca")},
    }
    lines = [
        f"stage derived rows: {values['stage_derived_rows']} | duplicates on (game_id, original_event_id, type_id): "
        f"{values['stage_duplicates']}",
        f"cache matches: {len(cache)} | before markers on a period first possession: {values['no_a_before']} | gaps "
        f"with two derived rows of one kind: {values['dup_kind_in_gap']}",
        f"period-end penalty markers (keyed on a): {values['pe_pen']} | period-end penalty sharing a's id with a "
        f"penalty row of the gap before a (any class): {values['pe_collide']} (paired or before-only: "
        f"{values['pe_cb']} ; after-only: {values['pe_ca']} )",
        "DONE",
    ]
    return lines, values


def _report(key, ctx):
    lines, values = summarize(ctx.upstream("stage_keys"), ctx.upstream("cache"))
    return report("derived_key_check", lines, values)


PIPELINE = Pipeline(
    name="derived_key_check",
    module="docs.research.action-time-repair.scripts.derived_key_check",
    params=(
        Param("dataset", str, required=True, help="the stage (scripts/hf_jobs/datasets.toml)"),
        Param("probe_dataset", str, required=True, help="the raw_provider dataset (the SkillCorner events)"),
    ),
    stages=(
        ItemStage(
            name="stage_keys",
            refs=lambda ctx: [
                dataclasses.replace(r, files=(r.files[1],)) for r in stage_refs(ctx, providers=("skillcorner",))
            ],
            key=lambda ref: ref.key,
            load=lambda ref, ctx: ref,
            work=_stage_work,
            reduce=concat_rows,
            uses_dataset=True,
        ),
        ItemStage(
            name="cache",
            refs=lambda ctx: raw_refs(
                ctx,
                param="probe_dataset",
                provider="skillcorner",
                suffixes=("_events.parquet",),
                require="_events.parquet",
            ),
            key=lambda ref: ref.key,
            load=lambda ref, ctx: (sc_events(ctx, ref, _COLUMNS, param="probe_dataset"), ref.game),
            work=_cache_work,
            reduce=concat_rows,
            uses_dataset=True,
            dataset_param="probe_dataset",
        ),
        Stage(
            name="report",
            units=lambda ctx: ["only"],
            work=_report,
            needs=("stage_keys", "cache"),
            reduce=lambda r, ctx: r["only"],
        ),
    ),
    output="report",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
