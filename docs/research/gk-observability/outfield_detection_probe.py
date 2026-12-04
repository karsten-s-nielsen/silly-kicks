"""Outfield per-player detection % on the PUBLIC SkillCorner corpus (A-League 2024/25, MIT).

Sizes TF-58's exposure: its collective variables (compute_team_shape / _defensive_line) consume
OUTFIELD positions and do NOT consult `visibility`. This measures how observed the outfield actually
is, so TF-58's per-player-observation policy is a measured decision, not an assumption.

Public tier only. Read-only; prints aggregates only. Public numbers = citable.

Refit 4.144.0 (owner ruling 27): an ADR-128 pipeline over the staged private snapshot of SkillCorner Open Data,
through the single-source loader `scripts._sc_open_data` (shared with gk_observability_multi), one unit per match;
the report stage writes what the main printed (``report.txt``) and its table. Run:
``python -m docs.research.gk-observability.outfield_detection_probe --run-all --out <dir>``.
"""

from __future__ import annotations

import collections
import contextlib
import io

import numpy as np
import pandas as pd
import pyarrow.compute as pc

from scripts._sc_open_data import dataset_root, load_snapshot_match, refs_work, unit_refs, unit_row, units_in_order
from scripts._stages import FileSet, ItemStage, Param, Pipeline, Stage, main


def process_match_outfield(mid, meta, ev, t, pf, per_match):
    """One match's outfield detection into the accumulators ``pf`` (scalar sums) and ``per_match`` (rows)."""
    home_id, away_id = int(meta["home_team"]["id"]), int(meta["away_team"]["id"])
    pid2team, gk_ids = {}, set()
    for p in meta.get("players", []):
        pid = p.get("id") if p.get("id") is not None else p.get("player_id")
        if pid is None:
            continue
        if p.get("team_id") is not None:
            pid2team[int(pid)] = int(p["team_id"])
        role = p.get("player_role") or {}
        if role.get("position_group") == "Goalkeeper" or role.get("acronym") == "GK":
            gk_ids.add(int(pid))
    for pid, tid in ev[["player_id", "team_id"]].dropna().drop_duplicates().itertuples(index=False):
        pid2team.setdefault(int(pid), int(tid))

    period = pc.fill_null(t.column("period").combine_chunks(), -1).to_numpy(zero_copy_only=False).astype(int)
    pdl = t.column("player_data").combine_chunks()
    flat = pc.list_flatten(pdl)
    parent = pc.list_parent_indices(pdl).to_numpy()
    L = pd.DataFrame(
        {
            "fi": parent,
            "pid": pc.struct_field(flat, "player_id").to_numpy(zero_copy_only=False),
            "det": pc.fill_null(pc.struct_field(flat, "is_detected"), False)
            .to_numpy(zero_copy_only=False)
            .astype(bool),
        }
    ).dropna(subset=["pid"])
    L["pid"] = L["pid"].astype(np.int64)
    L["team"] = L["pid"].map(pid2team)
    L["is_gk"] = L["pid"].isin(gk_ids)
    L["period"] = period[L["fi"].to_numpy()]

    # in-play only (period > 0), outfield only (not GK), with a resolved team
    O = L[(~L["is_gk"]) & (L["period"] > 0) & L["team"].notna()].copy()
    if len(O) < 1000:
        return
    # (a) per-player-frame detection rate
    rate = float(O["det"].mean())
    # (b) per-(frame, team) detected-outfielder count out of those present
    grp = O.groupby(["fi", "team"])["det"].agg(["sum", "count"])
    grp = grp[grp["count"] >= 1]
    det_per_frame = grp["sum"].to_numpy()
    present_per_frame = grp["count"].to_numpy()
    nfr = len(grp)
    # coverage thresholds on DETECTED outfielders (team has 10 outfielders nominal)
    ge = {k: float((det_per_frame >= k).mean()) for k in (10, 9, 8, 7, 5)}
    per_match.append(
        dict(
            match=mid,
            outfield_det_rate=rate,
            mean_present=float(present_per_frame.mean()),
            mean_detected=float(det_per_frame.mean()),
            frac_ge10=ge[10],
            frac_ge9=ge[9],
            frac_ge8=ge[8],
            frac_ge7=ge[7],
            frac_ge5=ge[5],
            n_team_frames=nfr,
        )
    )
    pf["player_frames"] += len(O)
    pf["player_frames_det"] += float(O["det"].sum())
    pf["team_frames"] += nfr
    pf["sum_detected"] += float(det_per_frame.sum())
    pf["sum_present"] += float(present_per_frame.sum())
    for k in (10, 9, 8, 7, 5):
        pf[f"tf_ge{k}"] += float((det_per_frame >= k).sum())


def match_contributions(root, ref) -> dict:
    """One match's share of the accumulators and the error of a match that failed."""
    pf, per_match, error = collections.defaultdict(float), [], None
    try:
        meta, ev, t = load_snapshot_match(root, ref)
        process_match_outfield(ref.match_id, meta, ev, t, pf, per_match)
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
    return {
        "match_id": ref.match_id,
        "index": ref.index,
        "error": error,
        "pf": {k: float(v) for k, v in pf.items()},
        "per_match": [{k: (v if isinstance(v, (int, str)) else float(v)) for k, v in r.items()} for r in per_match],
    }


def render(units: list[dict]) -> tuple[str, dict[str, str]]:
    """What the main printed and the table it wrote, from every match's share in listing order."""
    pf, per_match = collections.defaultdict(float), []
    files: dict[str, str] = {}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print(f"PUBLIC SkillCorner matches: {len(units)}")
        for i, u in enumerate(units):
            if u["error"] is None:
                print(f"[ok {u['match_id']}] ({i + 1}/{len(units)})")
            else:
                print(f"[ERR {u['match_id']}] {u['error']}")
            for k, v in u["pf"].items():
                pf[k] += v
            per_match.extend(u["per_match"])

        if not per_match:
            print("no matches processed")
            return buf.getvalue(), files
        df = pd.DataFrame(per_match)
        files["outfield_detection_public.csv"] = df.to_csv(index=False)
        print("\n==== OUTFIELD PER-PLAYER DETECTION (public, in-play frames, pooled over matches) ====")
        print(f"  outfield per-player-frame detection rate : {pf['player_frames_det'] / pf['player_frames']:.3f}  "
              f"(n={int(pf['player_frames']):,} player-frames)")
        print(f"  mean outfielders PRESENT per team-frame  : {pf['sum_present'] / pf['team_frames']:.2f}")
        print(f"  mean outfielders DETECTED per team-frame : {pf['sum_detected'] / pf['team_frames']:.2f}  (of 10 nominal)")
        print(f"  team-frames total                        : {int(pf['team_frames']):,}")
        for k in (10, 9, 8, 7, 5):
            print(f"  frac team-frames with >= {k:2d} detected     : {pf[f'tf_ge{k}'] / pf['team_frames']:.3f}")
        print("\n==== PER-MATCH (spread) ====")
        with pd.option_context("display.width", 200, "display.max_rows", 40):
            print(df.round(3).to_string(index=False))
        print("\nCSV:", "outfield_detection_public.csv")
    return buf.getvalue(), files


# ---- the ADR-128 pipeline -------------------------------------------------------------------------------------------


def _report(key, ctx) -> FileSet:
    text, files = render(ctx.upstream("matches"))
    print(text, end="")
    return FileSet({"report.txt": text.encode("utf-8"), **{n: s.encode("utf-8") for n, s in files.items()}})


PIPELINE = Pipeline(
    name="outfield_detection_probe",
    module="docs.research.gk-observability.outfield_detection_probe",
    params=(Param("dataset", str, "sc_open", help="the SkillCorner Open Data snapshot"),),
    stages=(
        Stage(
            name="refs",
            units=lambda ctx: ["only"],
            work=refs_work,
            reduce=lambda r, ctx: r["only"],
            uses_dataset=True,
            dataset_files=lambda ctx: ["matches.json"],
        ),
        ItemStage(
            name="matches",
            refs=unit_refs,
            key=lambda ref: ref.key,
            work=lambda ref, ctx: unit_row(match_contributions(dataset_root(ctx), ref)),
            needs=("refs",),
            reduce=lambda r, ctx: units_in_order(r),
            uses_dataset=True,
        ),
        Stage(name="report", units=lambda ctx: ["only"], work=_report, needs=("matches",), reduce=lambda r, ctx: r["only"]),
    ),
    output="report",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
