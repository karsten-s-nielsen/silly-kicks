"""Acceptance: the zero counts of the key and the spans (spec r15 section 8), on a repaired stage.

The phase count (the order-only rows in `_ghost_gk._build_phase_lookup`) left with that filter at the merge of
main 4.150.0 (the owner dropped the filter; the re-stage and refit cycle inherits it). Its record of the earlier
run stays in this folder.

1. Key (section 4.18): duplicates of ``(game_id, original_event_id, action_provenance, restart_kind(type_id))``
   among the SkillCorner rows with an id (must be 0).
2. Spans (section 4.9): the kick mapping of each SkillCorner match (`skillcorner_kick_map`: the stepped stage
   actions, the pre-step events-only actions, the staged frames and the raw events); ``live`` frames in
   ``[k, end)`` of each "after" kick, ``end`` = the next kick or ``b.frame_start`` (must be 0); ``live`` frames from a
   "period_end" kick to the period's last frame (must be 0); kicks outside their gap (must be 0); gaps with two kicks.

The check reads the stage: no match is rebuilt from the raw provider cache.

Input: the repaired stage (``--dataset``), the ``events_corpus`` dataset (``--probe-dataset``; the pre-step actions
of the same matches) and the ``raw_provider`` dataset (``--pool-dataset``; the SkillCorner events). Output:
``acc_zero.out`` and ``acc_zero.json``.

    python -m docs.research.action-time-repair.scripts.acc_zero --dataset <stage> --probe-dataset events_corpus \\
        --pool-dataset raw_provider --run-all --out <dir>
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from scripts._stages import ItemStage, Param, Pipeline, Stage, main

from ._common import concat_rows, dataset_path, raw_index, report, sc_events_any, stage_refs, unit_index
from .elastic_check import load_stage_unit

_EVENT_COLUMNS = ("event_id", "event_type", "frame_start", "game_interruption_before")
_SPAN_COLUMNS = ("match", "kicks", "after_kicks", "after_live", "period_end_kicks", "pe_live", "outside", "two_kicks")


def key_counts(actions: pd.DataFrame) -> tuple[int, int]:
    """(rows with an id, duplicates on the derived-row key) of one SkillCorner match."""
    from silly_kicks.id_compat import canonical_id
    from silly_kicks.spadl import schema

    a = actions[actions["original_event_id"].notna()]
    k = pd.DataFrame(
        {
            "g": a["game_id"].astype(str).to_numpy(),
            "e": a["original_event_id"].map(canonical_id).to_numpy(),
            "p": a["action_provenance"].astype(str).to_numpy(),
            "k": [schema.restart_kind(t) for t in a["type_id"]],
        }
    )
    return len(k), int(k.duplicated().sum())


def span_counts(kicks: dict, outside: int, events: pd.DataFrame, staged: pd.DataFrame) -> tuple[int, ...]:
    """(kicks, after kicks, live frames in after spans, period-end kicks, live frames after them, kicks outside their
    gap, b ids with two kicks) of one match."""
    from silly_kicks.id_compat import canonical_id

    pp = events[events["event_type"] == "player_possession"] if "event_type" in events.columns else events
    fstart = dict(zip(pp["event_id"].map(canonical_id), pp["frame_start"].astype("int64"), strict=True))
    st = staged.drop_duplicates(["period_id", "frame_id"]).sort_values("frame_id")
    fid, live = st["frame_id"].to_numpy(np.int64), (st["stoppage_state"].astype(str) == "live").to_numpy()
    period_of = st.set_index("frame_id")["period_id"]
    last_of = st.groupby("period_id")["frame_id"].max()
    kframes = sorted(int(v[0]) for v in kicks.values())
    after_live = pe_live = n_after = n_pe = 0
    by_b: dict = {}
    for (eid, _kind), (k, side) in kicks.items():
        by_b.setdefault(eid, []).append(side)
        if side == "after":
            n_after += 1
            nxt = [f for f in kframes if f > k]
            end = min([fstart.get(eid, np.iinfo(np.int64).max), *nxt[:1]])
            after_live += int(live[(fid >= k) & (fid < end)].sum())
        elif side == "period_end":
            n_pe += 1
            end = int(last_of.get(period_of.get(k), k))
            pe_live += int(live[(fid >= k) & (fid <= end)].sum())
    two = sum(1 for s in by_b.values() if len(s) > 1)
    return len(kicks), n_after, after_live, n_pe, pe_live, int(outside), two


def _key_work(ref, ctx) -> pd.DataFrame:
    from scripts._driver_sources import read_dataset_parquet

    n, dup = key_counts(read_dataset_parquet(dataset_path(ctx, ref.files[0], param="dataset")))
    return pd.DataFrame([{"match": f"{ref.stem}.parquet", "rows": n, "duplicates": dup}])


def _span_work(item, ctx) -> pd.DataFrame:
    from scripts._driver_sources import read_dataset_parquet
    from silly_kicks.tracking._action_time import skillcorner_kick_map

    (frames, post), ref = item
    pre_ref = unit_index(ctx, param="probe_dataset").get(ref.key)
    raw = raw_index(ctx, param="pool_dataset", provider="skillcorner").get(ref.game)
    events = sc_events_any(ctx, raw, _EVENT_COLUMNS, param="pool_dataset") if raw is not None else None
    if pre_ref is None or events is None:
        raise ValueError(f"{ref.stem}: the events corpus or the raw events lack this staged match")
    pre = read_dataset_parquet(dataset_path(ctx, pre_ref.files[0], param="probe_dataset"))
    kicks, outside = skillcorner_kick_map(pre, post, frames, events)
    counts = span_counts(kicks, outside, events, frames)
    return pd.DataFrame([(f"{ref.stem}.parquet", *counts)], columns=list(_SPAN_COLUMNS))


def summarize(key: pd.DataFrame, spans: pd.DataFrame) -> tuple[list[str], dict]:
    def rows(df, cols):
        return [tuple(r) for r in df.sort_values("match")[list(cols)].itertuples(index=False)]

    lines = []
    lines += ["KEY " + " ".join(str(v) for v in r) for r in rows(key, ("match", "rows", "duplicates"))]
    dup = int(key["duplicates"].sum()) if len(key) else 0
    lines.append(f"KEY duplicates total (must 0): {dup}")
    lines.append(
        "SPANS match | kicks | after kicks | live in after spans (must 0) | period_end kicks | live after "
        "period_end kick (must 0) | outside gap (must 0) | b-ids with two kicks"
    )
    lines += ["SPANS " + " ".join(str(v) for v in r) for r in rows(spans, _SPAN_COLUMNS)]
    totals = {k: int(spans[c].sum()) if len(spans) else 0 for k, c in
              (("after_live", "after_live"), ("pe_live", "pe_live"), ("outside", "outside"))}  # fmt: skip
    lines.append(
        f"SPANS totals: after_live {totals['after_live']} pe_live {totals['pe_live']} outside {totals['outside']}"
    )
    values = {
        "key_duplicates_total": dup,
        "spans_totals": totals,
    }
    return lines, values


def _report(key, ctx):
    lines, values = summarize(ctx.upstream("key"), ctx.upstream("spans"))
    return report("acc_zero", lines, values)


def _sc_actions_refs(ctx) -> list:
    return [dataclasses.replace(r, files=(r.files[1],)) for r in stage_refs(ctx, providers=("skillcorner",))]


PIPELINE = Pipeline(
    name="acc_zero",
    module="docs.research.action-time-repair.scripts.acc_zero",
    params=(
        Param("dataset", str, required=True, help="the repaired stage (scripts/hf_jobs/datasets.toml)"),
        Param("probe_dataset", str, required=True, help="the events_corpus dataset (the pre-step actions)"),
        Param("pool_dataset", str, required=True, help="the raw_provider dataset (the SkillCorner events)"),
    ),
    stages=(
        ItemStage(
            name="key",
            refs=_sc_actions_refs,
            key=lambda ref: ref.key,
            load=lambda ref, ctx: ref,
            work=_key_work,
            reduce=concat_rows,
            uses_dataset=True,
        ),
        ItemStage(
            name="spans",
            refs=lambda ctx: stage_refs(ctx, providers=("skillcorner",)),
            key=lambda ref: ref.key,
            load=lambda ref, ctx: (load_stage_unit(ref, ctx), ref),
            work=_span_work,
            reduce=concat_rows,
            uses_dataset=True,
            extra_datasets=("probe_dataset", "pool_dataset"),
        ),
        Stage(
            name="report",
            units=lambda ctx: ["only"],
            work=_report,
            needs=("key", "spans"),
            reduce=lambda r, ctx: r["only"],
        ),
    ),
    output="report",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
