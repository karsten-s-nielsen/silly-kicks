"""The measures of points 1, 3, 6 and 8 of the review of the action-time spec (spec r15 sections 4.4, 4.6 and 4.9).

1. The restart count rule with the "after" markers, on the raw SkillCorner events: per kind, the paired markers (an
   "after" marker and the same kind's "before" marker on the next possession of the period), the "after"-only and the
   "before"-only ones, and the side agreement of the paired ones.
3. The kick rule and the engines against the Gradient Sports provider corner time (the corner_kick_check table).
6. The order inversions after the idsse retime (dribble pairs excluded), and which order the tracking supports: the
   ELASTIC time of an aligned row, else the release yardstick (the elastic_check table).
8. The size of the SkillCorner stoppage change: the frames of the first possessions of all restarts and the flight
   frames after a measured corner kick, against the frames each stage match has (the corner_kick_check table).

Input: the stage (``--dataset``), the ``raw_provider`` dataset (``--probe-dataset``; the SkillCorner events) and, for
points 3, 6 and 8, the ``corner_kick_check.parquet`` / ``elastic_check.parquet`` tables of those checks' runs,
declared by the job as campaign inputs. ``--points`` (default ``1,3,6,8``) selects the points. Output:
``spec_r2_checks.out`` and ``spec_r2_checks.json``.

    python -m docs.research.action-time-repair.scripts.spec_r2_checks --dataset <stage> \\
        --probe-dataset raw_provider --points 1,3,6,8 --run-all --out <dir>
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from scripts._stages import ItemStage, Param, Pipeline, Stage, main

from ._common import (
    RESTART_KINDS,
    campaign_table,
    concat_rows,
    dataset_path,
    raw_index,
    raw_refs,
    report,
    sc_events,
    stage_refs,
)
from .elastic_check import frame_times, load_stage_unit

_CORNER_TABLE, _ELASTIC_TABLE = "corner_kick_check.parquet", "elastic_check.parquet"
_P1_COLUMNS = ("event_type", "frame_start", "period", "team_id", "game_interruption_before", "game_interruption_after")
_P8_COLUMNS = (
    "event_type",
    "frame_start",
    "frame_end",
    "period",
    "game_interruption_before",
    "game_interruption_after",
)


def _points(ctx) -> set[str]:
    return {p.strip() for p in str(ctx.params["points"]).split(",") if p.strip()}


def split(marker) -> tuple[str | None, str | None]:
    if not isinstance(marker, str) or "_" not in marker:
        return None, None
    k, s = marker.rsplit("_", 1)
    return (k, s) if k in RESTART_KINDS and s in ("for", "against") else (None, None)


# ---- point 1 --------------------------------------------------------------------------------------------------------


def point1_rows(events: pd.DataFrame) -> pd.DataFrame:
    """Per kind: paired, after_only, before_only, side_agree, side_n of one match."""
    pp = events[events["event_type"] == "player_possession"].sort_values("frame_start", kind="mergesort")
    pp = pp.reset_index(drop=True)
    tot = {k: {"paired": 0, "after_only": 0, "before_only": 0, "side_agree": 0, "side_n": 0} for k in RESTART_KINDS}
    teams = list(pd.unique(pp["team_id"].dropna()))
    other = {t: next((u for u in teams if u != t), None) for t in teams}
    period, team = pp["period"].to_numpy(), pp["team_id"].to_numpy()
    after = pp["game_interruption_after"].astype(object).where(pp["game_interruption_after"].notna(), None).to_numpy()
    before = (
        pp["game_interruption_before"].astype(object).where(pp["game_interruption_before"].notna(), None).to_numpy()
    )
    for i in range(len(pp)):
        ka, sa = split(after[i])
        same_next = i + 1 < len(pp) and period[i + 1] == period[i]
        kb_next, sb_next = split(before[i + 1]) if same_next else (None, None)
        if ka is not None:
            if kb_next == ka:
                tot[ka]["paired"] += 1
                ta = team[i] if sa == "for" else other.get(team[i])
                tb = team[i + 1] if sb_next == "for" else other.get(team[i + 1])
                tot[ka]["side_n"] += 1
                tot[ka]["side_agree"] += int(ta == tb)
            else:
                tot[ka]["after_only"] += 1
        kb, _ = split(before[i])
        if kb is not None:
            prev = split(after[i - 1])[0] if i > 0 and period[i - 1] == period[i] else None
            if prev != kb:
                tot[kb]["before_only"] += 1
    return pd.DataFrame([{"kind": k, **v} for k, v in tot.items()])


def point1(rows: pd.DataFrame, n_matches: int) -> tuple[list[str], dict]:
    lines, kinds = [f"== 1. restart markers, {n_matches} matches"], {}
    for k in RESTART_KINDS:
        t = rows[rows["kind"] == k][["paired", "after_only", "before_only", "side_agree", "side_n"]].sum()
        t = {c: int(t[c]) for c in t.index} if len(t) else dict.fromkeys(("paired", "after_only", "before_only"), 0)
        agree = t.get("side_agree", 0) / max(1, t.get("side_n", 0))
        old, new = t["paired"] + t["before_only"], t["paired"] + t["before_only"] + t["after_only"]
        kinds[k] = {**t, "side_agreement": agree, "count_before_rule": old, "count_with_after_markers": new}
        lines.append(
            f"   {k:9s} paired {t['paired']:6d} | after only {t['after_only']:5d} | before only "
            f"{t['before_only']:5d} | "
            f"side agreement on paired {agree:.4f} | count: before-rule {old}, with after markers {new}"
        )
    return lines, {"n_matches": int(n_matches), "kinds": kinds}


# ---- point 3 --------------------------------------------------------------------------------------------------------


def point3(corner_rows: pd.DataFrame) -> tuple[list[str], dict]:
    d = corner_rows[corner_rows["match"].astype(str).str.startswith("gradientsports__")]
    d = d[d["bracket_state"] == "ok"]
    lines = [f"== 3. gradientsports corners {len(d)}: each source against the provider corner time t (reference)"]
    values: dict = {"n_corners": len(d)}
    for col in ("t_rest", "t_tf79", "t_tf79r", "t_elastic"):
        off = (d[col] - d["t"]).dropna()
        v = {
            "found": float(d[col].notna().mean()) if len(d) else float("nan"),
            "within": float((off.abs() <= 0.5).mean()) if len(off) else float("nan"),
            "off": float((off.abs() > 0.5).mean()) if len(off) else float("nan"),
            "median": float(off.median()) if len(off) else float("nan"),
        }
        values[col] = v
        lines.append(
            f"   {col:9s} found {v['found']:.3f} | within 0.5 s of t {v['within']:.3f} | more than 0.5 s off "
            f"{v['off']:.3f} | median {v['median']:+.2f} s"
        )
    both = d.dropna(subset=["t_rest"])
    for col in ("t_tf79", "t_tf79r", "t_elastic"):
        b = both.dropna(subset=[col])
        rule = float(((b["t_rest"] - b["t"]).abs() <= 0.5).mean()) if len(b) else float("nan")
        eng = float(((b[col] - b["t"]).abs() <= 0.5).mean()) if len(b) else float("nan")
        values[f"both_{col}"] = {"n": len(b), "rule": rule, "engine": eng}
        lines.append(
            f"   on the {len(b)} corners where the rule and {col} both find: rule within 0.5 s of t {rule:.3f}, "
            f"{col} {eng:.3f}"
        )
    return lines, values


# ---- point 6 --------------------------------------------------------------------------------------------------------

_P6_COLUMNS = ("match", "period", "type_a", "cls_a", "type_b", "cls_b", "inversion_s", "evidence_a", "evidence_b",
               "tracking_supports")  # fmt: skip


def inversions(actions: pd.DataFrame, new_t: dict, yard: dict, name: str) -> pd.DataFrame:
    """The order inversions of one idsse match after the retime: ``new_t`` holds the ELASTIC time of each aligned
    action (others keep their time); ``yard`` the release yardstick offset by ``(match, action_id)``."""
    from silly_kicks.spadl import config as spadlconfig

    names = list(spadlconfig.actiontypes)
    a = actions.sort_values("action_id").reset_index(drop=True)
    aligned = a["action_id"].isin(list(new_t))
    a["new_t"] = np.where(aligned, a["action_id"].map(new_t).astype(float), a["time_seconds"].astype(float))
    a["cls"] = np.where(aligned, "aligned", "kept")
    a.loc[a["type_id"] == spadlconfig.actiontype_id["dribble"], "cls"] = "dribble"

    def track_t(r) -> tuple[float, str]:
        if r.cls == "aligned":
            return r.new_t, "elastic"
        y = yard.get((name, int(r.action_id)), np.nan)
        return (r.time_seconds + y, "yardstick") if pd.notna(y) else (np.nan, "none")

    rows = []
    for per, g in a.groupby("period_id"):
        g = g.reset_index(drop=True)
        for i in np.flatnonzero(np.diff(g["new_t"].to_numpy(float)) < 0):
            p, q = g.iloc[i], g.iloc[i + 1]
            if "dribble" in (p.cls, q.cls):
                continue
            (tp, sp), (tq, sq) = track_t(p), track_t(q)
            verdict = "provider order" if tp < tq else ("time order" if tp > tq else "unknown")
            rows.append((name, int(per), names[int(p.type_id)], p.cls, names[int(q.type_id)], q.cls,
                         round(p.new_t - q.new_t, 2), sp, sq, verdict))  # fmt: skip
    return pd.DataFrame(rows, columns=list(_P6_COLUMNS))


def _p6_work(item, ctx) -> pd.DataFrame:
    from silly_kicks.tracking._elastic_sync import align_events_to_frames

    (frames, actions), stem = item
    name = f"{stem}.parquet"
    ft = frame_times(frames)
    al = align_events_to_frames(actions, frames).set_index("action_id")["elastic_frame_id"]
    period = actions.set_index("action_id")["period_id"]
    new_t = {aid: ft.get((int(period[aid]), int(fr)), np.nan) for aid, fr in al.items() if pd.notna(fr)}
    y = campaign_table(_ELASTIC_TABLE)
    y = y[y["match"] == name]
    yard = dict(zip(zip(y["match"], y["action_id"].astype(int), strict=True), y["yard_off"], strict=True))
    return inversions(actions, new_t, yard, name)


def point6(d: pd.DataFrame) -> tuple[list[str], dict]:
    counts = {str(k): int(v) for k, v in d["tracking_supports"].value_counts().items()}
    lines = [
        f"== 6. inversions (dribble pairs excluded): {len(d)}",
        d.to_string(index=False),
        f"   tracking supports: {counts}",
    ]
    return lines, {"n_inversions": len(d), "tracking_supports": counts}


# ---- point 8 --------------------------------------------------------------------------------------------------------


def point8_row(events: pd.DataFrame, frames: pd.DataFrame, corners: pd.DataFrame, mid: str) -> tuple:
    """(match, ball frames, live frames, first-possession frames of the restarts, corner flight frames)."""
    pp = events[(events["event_type"] == "player_possession") & events["frame_start"].notna()]
    pp = pp.sort_values("frame_start", kind="mergesort").reset_index(drop=True)
    fr = frames[frames["is_ball"].astype(bool)]
    marker = pp["game_interruption_before"].map(lambda m: split(m if isinstance(m, str) else None)[0])
    recv = 0
    for i in np.flatnonzero(marker.notna().to_numpy()):
        recv += int(pp["frame_end"].iloc[i] - pp["frame_start"].iloc[i] + 1)
    ok = corners[corners["bracket_state"] == "ok"] if "bracket_state" in corners else corners.iloc[0:0]
    flight = float(((ok["hi"] - ok["t_rest"]).dropna() * 10).sum()) if len(ok) else 0.0
    return (mid, int(fr["frame_id"].nunique()), int((fr["stoppage_state"] == "live").sum()), recv, flight)


def _p8_work(ref, ctx) -> pd.DataFrame | None:
    from scripts._driver_sources import read_dataset_table

    raw = raw_index(ctx, param="probe_dataset", provider="skillcorner").get(ref.game)
    if raw is None or not any(f.endswith("_events.parquet") for f in raw.files):
        return None
    events = sc_events(ctx, raw, _P8_COLUMNS, param="probe_dataset")
    frames = read_dataset_table(
        dataset_path(ctx, ref.files[0], param="dataset"), columns=("frame_id", "is_ball", "stoppage_state")
    ).to_pandas()
    ck = campaign_table(_CORNER_TABLE)
    row = point8_row(events, frames, ck[ck["match"] == f"{ref.stem}.parquet"], ref.game)
    return pd.DataFrame([row], columns=["match", "frames", "live", "first_possession_frames", "corner_flight_frames"])


def point8(d: pd.DataFrame) -> tuple[list[str], dict]:
    frames, live = int(d["frames"].sum()), int(d["live"].sum())
    recv, flight = int(d["first_possession_frames"].sum()), float(d["corner_flight_frames"].sum())
    share = lambda v: v / frames if frames else float("nan")  # noqa: E731
    lines = [
        f"== 8. SkillCorner stage matches {len(d)}: frames {frames}, live {live} ({share(live):.3f})",
        f"   first-possession frames of all restarts (unknown today): {recv} ({share(recv):.4f} of all frames)",
        f"   flight frames after a measured corner kick (dead today): {int(flight)} ({share(flight):.4f})",
    ]
    return lines, {"n_matches": len(d), "frames": frames, "live": live, "first_possession_frames": recv,
                   "corner_flight_frames": flight}  # fmt: skip


# ---- the pipeline ---------------------------------------------------------------------------------------------------


def _report(key, ctx):
    lines, values = [], {}
    for p in [p.strip() for p in str(ctx.params["points"]).split(",") if p.strip()]:
        if p == "1":
            part, v = point1(ctx.upstream("point1"), ctx.summary("point1")["n_units"])
        elif p == "3":
            part, v = point3(campaign_table(_CORNER_TABLE))
        elif p == "6":
            part, v = point6(ctx.upstream("point6"))
        elif p == "8":
            part, v = point8(ctx.upstream("point8"))
        else:
            raise ValueError(f"--points: unknown point {p!r} (1, 3, 6, 8)")
        lines += part
        values[f"point{p}"] = v
    lines.append("DONE")
    return report("spec_r2_checks", lines, values)


PIPELINE = Pipeline(
    name="spec_r2_checks",
    module="docs.research.action-time-repair.scripts.spec_r2_checks",
    params=(
        Param("dataset", str, required=True, help="the stage (scripts/hf_jobs/datasets.toml)"),
        Param("probe_dataset", str, required=True, help="the raw_provider dataset (the SkillCorner events)"),
        Param("points", str, "1,3,6,8", help="the points to measure, comma-separated (1, 3, 6, 8)"),
    ),
    stages=(
        ItemStage(
            name="point1",
            refs=lambda ctx: (
                raw_refs(
                    ctx,
                    param="probe_dataset",
                    provider="skillcorner",
                    suffixes=("_events.parquet",),
                    require="_events.parquet",
                )
                if "1" in _points(ctx)
                else []
            ),
            key=lambda ref: ref.key,
            load=lambda ref, ctx: sc_events(ctx, ref, _P1_COLUMNS, param="probe_dataset"),
            work=lambda events, ctx: point1_rows(events),
            reduce=concat_rows,
            params=("points",),
            uses_dataset=True,
            dataset_param="probe_dataset",
        ),
        ItemStage(
            name="point6",
            refs=lambda ctx: stage_refs(ctx, providers=("idsse",)) if "6" in _points(ctx) else [],
            key=lambda ref: ref.key,
            load=lambda ref, ctx: (load_stage_unit(ref, ctx), ref.stem),
            work=_p6_work,
            reduce=concat_rows,
            params=("points",),
            uses_dataset=True,
        ),
        ItemStage(
            name="point8",
            refs=lambda ctx: (
                [dataclasses.replace(r, files=(r.files[0],)) for r in stage_refs(ctx, providers=("skillcorner",))]
                if "8" in _points(ctx)
                else []
            ),
            key=lambda ref: ref.key,
            load=lambda ref, ctx: ref,
            work=_p8_work,
            reduce=concat_rows,
            params=("points",),
            uses_dataset=True,
            extra_datasets=("probe_dataset",),
        ),
        Stage(
            name="report",
            units=lambda ctx: ["only"],
            work=_report,
            needs=("point1", "point6", "point8"),
            params=("points",),
            reduce=lambda r, ctx: r["only"],
        ),
    ),
    output="report",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
