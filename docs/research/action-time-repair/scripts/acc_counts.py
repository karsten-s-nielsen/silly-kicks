"""Acceptance counts on a repaired stage (spec r15 section 8): the compares with the f5fc2e2b stage, the census of the
raw restart markers, the corner table and the kick shares, the counts of the SkillCorner restart rows, and the
section 4.9 live share.

- Equal to the old stage: Gradient Sports, each match's actions equal the f5fc2e2b stage's in ``action_id`` order,
  every column except ``time_source``; SkillCorner, the native rows joined on ``(game_id, original_event_id)``:
  ``time_seconds`` equal.
- Census: an independent census of the raw game-interruption markers by the count rule (one restart per marker; a
  same-kind "after" marker on ``a`` and "before" marker on ``b`` are one; an "after" marker with no possession after
  it in the period is not a restart, except a penalty, which is a period-end penalty). Each census restart is keyed
  (the id of ``b``, or of ``a`` for a period-end penalty; kind) and found among the staged derived rows of that kind
  (both directions). Plus: derived restart rows with a player (must be 0) and native rows of a restart type.
- Corner table: per match, the corner rows of the actions against `identify_corners(actions)`, and the SkillCorner
  corner rows against the census corners.
- Kick share: the share of derived restart rows with ``time_source == "kick"``, by kind and by census class.
- Section 8: the "after"-only corners that get a kick, by follower marker; the derived restart rows with a NaN start,
  by kind; the penalty rows by class, result and time source.
- Section 4.9: the SkillCorner frames inside ``b`` of a marked pair that are ``live``, by the marker kind of the pair,
  as a share of all staged SkillCorner frames; the frames ``unknown`` on the old stage and ``live`` on this one.

Input: the repaired stage (``--dataset``), the f5fc2e2b stage (``--probe-dataset``) and the ``raw_provider`` dataset
(``--pool-dataset``; the SkillCorner events, parquet or the open-data CSV). Output: ``acc_counts.json`` (the
summary), ``acc_counts.out`` (the same, printed) and ``acc_counts_census.parquet``.

    python -m docs.research.action-time-repair.scripts.acc_counts --dataset <repaired stage> \\
        --probe-dataset <f5fc2e2b stage> --pool-dataset raw_provider --run-all --out <dir>
"""

from __future__ import annotations

import io
import json
from collections import Counter

import numpy as np
import pandas as pd

from scripts._stages import FileSet, ItemStage, Param, Pipeline, Stage, main
from silly_kicks.spadl import config as spadlconfig

from ._common import dataset_path, raw_index, sc_events_any, stage_refs, unit_index

KIND_TYPES = {
    "corner": ("corner_crossed", "corner_short"),
    "free_kick": ("freekick_crossed", "freekick_short", "shot_freekick"),
    "goal_kick": ("goalkick",),
    "throw_in": ("throw_in",),
    "penalty": ("shot_penalty",),
}
TYPE_KIND = {spadlconfig.actiontype_id[t]: k for k, ts in KIND_TYPES.items() for t in ts}
RESTARTS = ("corner", "free_kick", "goal_kick", "throw_in")
CORNER_IDS = {spadlconfig.actiontype_id[t] for t in KIND_TYPES["corner"]}
SUCCESS = spadlconfig.result_id["success"]
_EVENT_COLUMNS = ("event_id", "event_type", "frame_start", "frame_end", "period", "game_interruption_before",
                  "game_interruption_after")  # fmt: skip


def _kind(marker: str, kinds) -> str | None:
    return next((k for k in kinds if marker in (f"{k}_for", f"{k}_against")), None)


def census(events: pd.DataFrame) -> tuple[dict, Counter, list]:
    """Every restart and penalty of one match by the count rule: ``{(key, kind): (class, follower marker)}``, the
    period-end markers that are not restarts (by kind), and the marked pairs ``(b.frame_start, b.frame_end, kind)``."""
    pp = events[events["event_type"] == "player_possession"].sort_values("frame_start", kind="mergesort")
    pp = pp.reset_index(drop=True)
    gib = pp["game_interruption_before"].astype("string").fillna("").tolist()
    gia = pp["game_interruption_after"].astype("string").fillna("").tolist()
    per = pp["period"].tolist()
    ids = pp["event_id"].astype(str).tolist()
    kinds = (*RESTARTS, "penalty")
    out, excluded, pairs = {}, Counter(), []
    n = len(pp)
    for i in range(n):
        a = i - 1 if i > 0 and per[i - 1] == per[i] else None
        kb = _kind(gib[i], kinds)
        ka = _kind(gia[a], kinds) if a is not None else None
        if kb is not None:
            out[(ids[i], kb)] = ("paired" if ka == kb else "before_only", "")
        if ka is not None and ka != kb:
            out[(ids[i], ka)] = ("after_only", gib[i])
        if a is not None and (gia[a] or gib[i]):  # a marked pair (any marker kind), for section 4.9
            kind = kb or ka or (gib[i] or gia[a]).rsplit("_", 1)[0]
            pairs.append((int(pp.at[i, "frame_start"]), int(pp.at[i, "frame_end"]), kind))
        last = i == n - 1 or per[i + 1] != per[i]
        ke = _kind(gia[i], kinds)
        if last and ke is not None:
            if ke == "penalty":
                out[(ids[i], "penalty")] = ("period_end", "")
            else:
                excluded[ke] += 1
    return out, excluded, pairs


def _vs_old_gradientsports(a: pd.DataFrame, old: pd.DataFrame | None) -> dict:
    if old is None:
        return {"vs_old_missing_old": 1}
    cols = [c for c in a.columns if c != "time_source" and c in old.columns]
    new_s = a.sort_values("action_id", kind="mergesort").reset_index(drop=True)[cols]
    old_s = old.sort_values("action_id", kind="mergesort").reset_index(drop=True)[cols]
    diff = []
    if len(new_s) == len(old_s):
        for c in cols:
            x, y = new_s[c], old_s[c]
            same_na = (x.isna().to_numpy() == y.isna().to_numpy()).all()
            if not same_na or not (x[x.notna()].astype(str).to_numpy() == y[y.notna()].astype(str).to_numpy()).all():
                diff.append(c)
    return {
        "vs_old_rows": len(new_s),
        "vs_old_len_equal": int(len(new_s) == len(old_s)),
        "vs_old_diff_cols": diff,
        "vs_old_cols_only_new": sorted(set(a.columns) - set(old.columns)),
        "vs_old_cols_only_old": sorted(set(old.columns) - set(a.columns)),
    }


def _section_4_9(frames: pd.DataFrame, old_frames: pd.DataFrame | None, pairs: list) -> dict:
    fr = frames.drop_duplicates("frame_id").set_index("frame_id")[["stoppage_state", "stoppage_source"]].astype(str)
    rec: dict = {"frames_total": len(fr)}
    old_state = (
        old_frames.drop_duplicates("frame_id").set_index("frame_id")["stoppage_state"].astype(str).reindex(fr.index)
        if old_frames is not None
        else None
    )
    fid = fr.index.to_numpy()
    live = fr["stoppage_state"].to_numpy() == "live"
    ball_out_unknown = (fr["stoppage_state"].to_numpy() == "unknown") & (fr["stoppage_source"].to_numpy() == "ball_out")
    became = (old_state.to_numpy() == "unknown") & live if old_state is not None else None
    by_live, by_became, by_bo = Counter(), Counter(), Counter()
    for s, e, k in pairs:
        sel = (fid >= s) & (fid <= e)
        by_live[k] += int((sel & live).sum())
        by_bo[k] += int((sel & ball_out_unknown).sum())
        if became is not None:
            by_became[k] += int((sel & became).sum())
    rec["b_live_frames"] = dict(by_live)
    rec["b_ball_out_unknown_frames"] = dict(by_bo)
    if became is not None:
        rec["b_became_live_frames"] = dict(by_became)
        rec["became_live_all_frames"] = int(became.sum())
        rec["transitions"] = {
            f"{o}->{n}": int(v) for (o, n), v in pd.crosstab(old_state, fr["stoppage_state"]).stack().items() if v
        }
    return rec


def match_record(stem: str, a: pd.DataFrame, old: pd.DataFrame | None, events, frames, old_frames) -> dict:
    """The record of one match (``events``, ``frames`` and ``old_frames`` are read for SkillCorner only)."""
    from silly_kicks.corners import identify_corners

    prov = stem.partition("__")[0]
    rec: dict = {"stem": stem, "provider": prov}
    rec["corner_rows"] = int(a["type_id"].isin(CORNER_IDS).sum())
    try:
        rec["corner_table"] = len(identify_corners(a, provider=prov))
    except Exception as exc:
        rec["corner_table_error"] = repr(exc)[:200]
        rec["corner_table"] = -1
    if prov == "gradientsports":
        rec.update(_vs_old_gradientsports(a, old))
    if prov != "skillcorner":
        return rec
    nat = a[a["action_provenance"] == "native"]
    rec["sc_native_rows"] = len(nat)
    rec["sc_native_key_dups"] = int(nat.duplicated(["game_id", "original_event_id"]).sum())
    if old is not None:
        old_nat = old[old["action_provenance"] == "native"] if "action_provenance" in old else old
        j = nat.merge(
            old_nat[["game_id", "original_event_id", "time_seconds", "type_id"]],
            on=["game_id", "original_event_id"],
            how="outer",
            suffixes=("", "_old"),
            indicator=True,
        )
        both = j[j["_merge"] == "both"]
        rec["vs_old_sc_joined"] = len(both)
        rec["vs_old_sc_only_new"] = int((j["_merge"] == "left_only").sum())
        rec["vs_old_sc_only_old"] = int((j["_merge"] == "right_only").sum())
        rec["vs_old_sc_time_unequal"] = int((both["time_seconds"] != both["time_seconds_old"]).sum())
        rec["vs_old_sc_type_changed"] = int((both["type_id"] != both["type_id_old"]).sum())
    cen, excluded, pairs = census(events)
    rec["census_period_end_excluded"] = dict(excluded)
    der = a[(a["action_provenance"] == "derived") & a["type_id"].isin(TYPE_KIND)].copy()
    der["kind"] = der["type_id"].map(TYPE_KIND)
    keys = {(str(r.original_event_id), r.kind): r for r in der.itertuples(index=False)}
    rec["derived_key_dups"] = len(der) - len(keys)
    rows = []
    for (key, kind), (cls, follower) in cen.items():
        r = keys.get((key, kind))
        rows.append({"kind": kind, "cls": cls, "follower": follower, "found": r is not None,
                     "time_source": None if r is None else str(r.time_source),
                     "nan_start": None if r is None else bool(pd.isna(r.start_x)),
                     "has_player": None if r is None else bool(pd.notna(r.player_id)),
                     "success": None if r is None else bool(r.result_id == SUCCESS)})  # fmt: skip
    rec["census"] = rows
    rec["staged_not_in_census"] = [list(k) for k in keys if k not in cen]
    rec["native_restart_type_rows"] = int(((a["action_provenance"] == "native") & a["type_id"].isin(TYPE_KIND)).sum())
    rec["derived_restart_with_player"] = int(der["player_id"].notna().sum())
    if frames is not None:
        rec.update(_section_4_9(frames, old_frames, pairs))
    return rec


def _sum_counters(sc: list[dict], field: str) -> Counter:
    return sum((Counter(r.get(field, {})) for r in sc), Counter())


def summarize(recs: list[dict], *, stage: str, old: str) -> tuple[dict, pd.DataFrame]:
    """The summary of every match record, and the census table."""
    summ: dict = {"stage": stage, "old": old, "matches": dict(Counter(r["provider"] for r in recs))}
    gs = [r for r in recs if r["provider"] == "gradientsports"]
    summ["gradientsports_equal_to_old_stage"] = {
        "matches": len(gs), "rows": sum(r.get("vs_old_rows", 0) for r in gs),
        "len_unequal": sum(1 - r.get("vs_old_len_equal", 1) for r in gs),
        "missing_old": sum(r.get("vs_old_missing_old", 0) for r in gs),
        "diff_cols": dict(Counter(c for r in gs for c in r.get("vs_old_diff_cols", []))),
        "cols_only_new": sorted({c for r in gs for c in r.get("vs_old_cols_only_new", [])}),
        "cols_only_old": sorted({c for r in gs for c in r.get("vs_old_cols_only_old", [])}),
    }  # fmt: skip
    sc = [r for r in recs if r["provider"] == "skillcorner"]
    summ["skillcorner_native_times_equal"] = {
        k: sum(r.get(k, 0) for r in sc)
        for k in ("sc_native_rows", "sc_native_key_dups", "vs_old_sc_joined", "vs_old_sc_only_new",
                  "vs_old_sc_only_old", "vs_old_sc_time_unequal", "vs_old_sc_type_changed")
    }  # fmt: skip
    cen = pd.DataFrame([dict(row, stem=r["stem"]) for r in sc for row in r["census"]],
                       columns=["kind", "cls", "follower", "found", "time_source", "nan_start", "has_player", "success",
                                "stem"])  # fmt: skip
    per_match = cen.groupby("stem")["found"].agg(["size", "sum"])
    summ["restart_census"] = {
        "census_restarts_and_penalties": len(cen),
        "found": int(cen["found"].sum()),
        "census_not_staged": int((~cen["found"].astype(bool)).sum()),
        "census_not_staged_by_kind": cen[~cen["found"].astype(bool)]["kind"].value_counts().to_dict(),
        "staged_not_in_census": sum(len(r["staged_not_in_census"]) for r in sc),
        "matches_with_a_count_difference": int((per_match["size"] != per_match["sum"]).sum())
        + sum(1 for r in sc if r["staged_not_in_census"]),
        "derived_key_dups": sum(r["derived_key_dups"] for r in sc),
        "derived_restart_with_player": sum(r["derived_restart_with_player"] for r in sc),
        "native_restart_type_rows": sum(r["native_restart_type_rows"] for r in sc),
        "period_end_excluded": dict(_sum_counters(sc, "census_period_end_excluded")),
        "by_kind_class": {f"{k}/{c}": int(v) for (k, c), v in cen.groupby(["kind", "cls"]).size().items()},
    }
    f = cen[cen["found"].astype(bool)]
    summ["kick_share_by_kind"] = {
        k: {"rows": len(g), "kick": int((g["time_source"] == "kick").sum()),
            "share": round(float((g["time_source"] == "kick").mean()), 4),
            "time_source": g["time_source"].value_counts().to_dict()}
        for k, g in f.groupby("kind")
    }  # fmt: skip
    summ["kick_share_by_kind_and_census_class"] = {
        f"{k}/{c}": round(float((g["time_source"] == "kick").mean()), 4) for (k, c), g in f.groupby(["kind", "cls"])
    }
    oc = f[(f["kind"] == "corner") & (f["cls"] == "after_only")]
    summ["order_only_corners_kick_by_follower"] = {
        fl or "(none)": {"n": len(g), "kick": int((g["time_source"] == "kick").sum())}
        for fl, g in oc.groupby(oc["follower"].str.rsplit("_", n=1).str[0])
    }
    summ["nan_start_by_kind"] = {k: int(g["nan_start"].astype(bool).sum()) for k, g in f.groupby("kind")}
    pen = f[f["kind"] == "penalty"]
    summ["penalty_rows"] = {
        "n": len(pen), "by_class": pen["cls"].value_counts().to_dict(),
        "success": int(pen["success"].astype(bool).sum()),
        "by_time_source": pen["time_source"].value_counts().to_dict(),
        "kick_share": round(float((pen["time_source"] == "kick").mean()), 4) if len(pen) else None,
    }  # fmt: skip
    summ["corner_table"] = {
        "matches": len(recs),
        "corner_rows": sum(r["corner_rows"] for r in recs),
        "corner_table": sum(r["corner_table"] for r in recs if r["corner_table"] >= 0),
        "matches_rows_ne_table": sorted(r["stem"] for r in recs if r["corner_rows"] != r["corner_table"]),
        "table_errors": {r["stem"]: r["corner_table_error"] for r in recs if "corner_table_error" in r},
        "skillcorner_corner_rows_vs_census_corners": [
            sum(r["corner_rows"] for r in sc),
            int((cen["kind"] == "corner").sum()),
        ],
    }
    tot = sum(r.get("frames_total", 0) for r in sc)
    became, live_b, bo_b = (_sum_counters(sc, k) for k in ("b_became_live_frames", "b_live_frames",
                                                          "b_ball_out_unknown_frames"))  # fmt: skip
    four = sum(v for k, v in became.items() if k in RESTARTS)
    summ["section_4_9_became_live"] = {
        "meaning": "SkillCorner frames inside b of a marked pair that are unknown on the f5fc2e2b stage and live on "
        "this stage, as a share of all staged SkillCorner frames (unique frame_id per match)",
        "sc_frames": tot,
        "total_share": round(sum(became.values()) / tot, 4) if tot else None,
        "four_restart_types_share": round(four / tot, 4) if tot else None,
        "by_kind": {k: round(v / tot, 5) for k, v in sorted(became.items(), key=lambda kv: -kv[1])} if tot else {},
        "all_frames_unknown_to_live": sum(r.get("became_live_all_frames", 0) for r in sc),
        "b_frames_live": sum(live_b.values()),
        "b_frames_kept_unknown_by_ball_out_rule": sum(bo_b.values()),
        "transitions_all_frames": dict(_sum_counters(sc, "transitions")),
    }
    return summ, cen


def _default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, tuple):
        return "/".join(map(str, o))
    return str(o)


def _load(ref, ctx):
    from scripts._driver_sources import read_dataset_parquet, read_dataset_table

    actions = read_dataset_parquet(dataset_path(ctx, ref.files[1], param="dataset"))
    old_ref = unit_index(ctx, param="probe_dataset").get(ref.key)
    old = read_dataset_parquet(dataset_path(ctx, old_ref.files[1], param="probe_dataset")) if old_ref else None
    events = frames = old_frames = None
    if ref.provider == "skillcorner":
        raw = raw_index(ctx, param="pool_dataset", provider="skillcorner").get(ref.game)
        events = sc_events_any(ctx, raw, _EVENT_COLUMNS, param="pool_dataset") if raw is not None else None
        if events is None:
            raise ValueError(f"{ref.stem}: the raw dataset has no SkillCorner events for this staged match")
        cols = ("frame_id", "stoppage_state", "stoppage_source")
        frames = read_dataset_table(dataset_path(ctx, ref.files[0], param="dataset"), columns=cols).to_pandas()
        if old_ref is not None:
            old_frames = read_dataset_table(
                dataset_path(ctx, old_ref.files[0], param="probe_dataset"), columns=cols[:2]
            ).to_pandas()
    return ref.stem, actions, old, events, frames, old_frames


def _work(item, ctx) -> pd.DataFrame:
    rec = match_record(*item)
    return pd.DataFrame([{"stem": rec["stem"], "record": json.dumps(rec, default=_default)}])


def _report(key, ctx) -> FileSet:
    rows = ctx.upstream("matches")
    recs = [json.loads(s) for s in rows.sort_values("stem")["record"]]
    summ, cen = summarize(recs, stage=str(ctx.params["dataset"]), old=str(ctx.params["probe_dataset"]))
    buf = io.BytesIO()
    cen.to_parquet(buf)
    return FileSet(
        {
            "acc_counts.json": json.dumps(summ, indent=1, default=_default).encode("utf-8"),
            "acc_counts.out": (json.dumps(summ, indent=1, default=str) + "\n").encode("utf-8"),
            "acc_counts_census.parquet": buf.getvalue(),
        }
    )


PIPELINE = Pipeline(
    name="acc_counts",
    module="docs.research.action-time-repair.scripts.acc_counts",
    params=(
        Param("dataset", str, required=True, help="the repaired stage (scripts/hf_jobs/datasets.toml)"),
        Param("probe_dataset", str, required=True, help="the f5fc2e2b stage (the stage before the repair)"),
        Param("pool_dataset", str, required=True, help="the raw_provider dataset (the SkillCorner events)"),
    ),
    stages=(
        ItemStage(
            name="matches",
            refs=lambda ctx: stage_refs(ctx),
            key=lambda ref: ref.key,
            load=_load,
            work=_work,
            reduce=lambda r, ctx: pd.concat([r[k] for k in sorted(r)], ignore_index=True) if r else pd.DataFrame(),
            uses_dataset=True,
            extra_datasets=("probe_dataset", "pool_dataset"),
        ),
        Stage(
            name="report", units=lambda ctx: ["only"], work=_report, needs=("matches",), reduce=lambda r, ctx: r["only"]
        ),
    ),
    output="report",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
