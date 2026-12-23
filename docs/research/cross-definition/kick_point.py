"""Where the ball leaves the foot on a SkillCorner delivery: the numbers of ``skillcorner_kick_point``.

Usage: python -I -B kick_point.py TREE STAGE RAW_FOLDER WORK_FOLDER OUT_FOLDER [--workers N] [MATCH ...]

TREE is the checkout whose library runs (its ELASTIC is the instrument). STAGE is the old ``flat_tc3`` stage, with the
SkillCorner rows at the reception: ``shards/<generation>/skillcorner__<match>.parquet`` and ``_actions/``. RAW_FOLDER
holds the raw files as the pining loader caches them, ``skillcorner/<match>/skillcorner_<match>_events.parquet``. The
rows of each match go to WORK_FOLDER; OUT_FOLDER gets ``kick_point.json``, which holds counts and quantiles alone. With
no MATCH, each SkillCorner match of the stage that has a raw events file runs.

Its source: the release rule of ``_release_times`` (``silly_kicks/tracking/_cross_delivery.py`` at ``4490016``), the
rows of ``align_tail_2.py`` and the distances of ``sc_kick_check.py``.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

L, W = 105.0, 68.0
CUT = 4.668672512780024  # the 4.67 m of the claim
GEO_LINE = 52.5  # the delivery rows: classify_deliveries at the most permissive line of the research
ZONE_X = 70.0  # the run's cross_start_x: an open-play row is a delivery from x >= 70 m, wide of the box
WINDOW_S = 3.0  # a row needs a ball frame within 3 s of its release
DELIVERY = ("pass", "cross", "corner_crossed", "corner_short", "freekick_crossed", "freekick_short")
OPEN_PLAY = ("pass", "cross")
SET_PIECE = ("corner_crossed", "corner_short", "freekick_crossed", "freekick_short")


def release_rows(actions: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
    """The actions of one match with ``release_t`` (the time of a confident ELASTIC frame, on a delivery row; else
    missing) and ``rtl`` (the direction of the acting team)."""
    from silly_kicks.spadl import config as spc
    from silly_kicks.spadl.base import _BOX_Y_HI, _BOX_Y_LO, classify_deliveries
    from silly_kicks.tracking._action_orientation import acting_team_attacks_rtl
    from silly_kicks.tracking._elastic_sync import ElasticSyncParams, align_events_to_frames

    a = actions.reset_index(drop=True)
    a = a[~((a["type_id"] == spc.actiontype_id["dribble"]) & a["original_event_id"].isna())].reset_index(drop=True)
    geo = classify_deliveries(a, cross_start_x=GEO_LINE)
    tid, sx, sy = geo["type_id"].to_numpy(), geo["start_x"].to_numpy(float), geo["start_y"].to_numpy(float)
    ids = {n: spc.actiontype_id[n] for n in DELIVERY}
    in_zone = ((sy < _BOX_Y_LO) | (sy > _BOX_Y_HI)) & (sx >= ZONE_X)
    keep = np.isin(tid, [ids[n] for n in OPEN_PLAY]) & in_zone | np.isin(tid, [ids[n] for n in SET_PIECE])

    aligned = align_events_to_frames(geo, frames).set_index("action_id").reindex(geo["action_id"].to_numpy())
    fid, conf = aligned["elastic_frame_id"].to_numpy(float), aligned["elastic_confidence"].to_numpy(float)
    keep &= np.isfinite(fid) & np.isfinite(conf) & (conf >= ElasticSyncParams().min_confidence)
    ball = frames.loc[frames["is_ball"].to_numpy(dtype=bool)]
    ftime = dict(zip(zip(ball["period_id"], ball["frame_id"], strict=True), ball["time_seconds"], strict=True))
    release_t = np.array(
        [
            ftime.get((p, int(f)), np.nan) if k else np.nan
            for p, f, k in zip(geo["period_id"], np.nan_to_num(fid), keep, strict=True)
        ]
    )
    rtl = acting_team_attacks_rtl(geo, frames).to_numpy(dtype=object)
    return geo.assign(release_t=np.where(keep, release_t, np.nan), rtl=rtl)


def _ltr(x, y, rtl: bool):
    return (L - x, W - y) if rtl else (x, y)


def kick_rows(rows: pd.DataFrame, frames: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """One row for each release row (``row``: its place in the actions): ``kick`` is True where it has a ball near the
    release, a direction and a raw end point, and then the release ball against the raw end point and the action start.
    The row ids stay in the work folder."""
    from silly_kicks.id_compat import canonical_id_series

    raw = raw.assign(event_id=canonical_id_series(raw["event_id"])).drop_duplicates("event_id").set_index("event_id")
    raw = raw.reindex(canonical_id_series(rows["original_event_id"]).to_numpy())
    ball = frames.loc[frames["is_ball"].to_numpy(dtype=bool), ["period_id", "frame_id", "time_seconds", "x", "y"]]
    at_frame = {int(f): (float(x), float(y)) for f, x, y in zip(ball["frame_id"], ball["x"], ball["y"], strict=True)}
    by_period = {p: g.sort_values("time_seconds") for p, g in ball.groupby("period_id")}
    # the converter's start transform, fitted per match: SPADL start = A @ [raw x_start, raw y_start, 1]
    ok = raw["x_start"].notna().to_numpy() & np.isfinite(rows["start_x"].to_numpy(float))
    design = np.c_[raw.loc[ok, "x_start"].to_numpy(float), raw.loc[ok, "y_start"].to_numpy(float), np.ones(ok.sum())]
    cx = np.linalg.lstsq(design, rows.loc[ok, "start_x"].to_numpy(float), rcond=None)[0]
    cy = np.linalg.lstsq(design, rows.loc[ok, "start_y"].to_numpy(float), rcond=None)[0]
    out = []
    for i, ((_, r), (_, e)) in enumerate(zip(rows.iterrows(), raw.iterrows(), strict=True)):
        if not np.isfinite(r["release_t"]):
            continue
        out.append({"row": i, "kick": False})
        g = by_period.get(r["period_id"])
        if g is None or pd.isna(r["rtl"]) or pd.isna(e["x_end"]):
            continue
        t, bx, by = g["time_seconds"].to_numpy(float), g["x"].to_numpy(float), g["y"].to_numpy(float)
        bx, by = _ltr(bx, by, bool(r["rtl"]))
        d = np.hypot(bx - r["start_x"], by - r["start_y"])
        if not ((np.abs(t - r["release_t"]) <= WINDOW_S) & np.isfinite(d)).any():
            continue  # the row of align_tail_2: a ball near the release
        rel_fid = int(g["frame_id"].iloc[int(np.argmin(np.abs(t - r["release_t"])))])
        kick = (float(cx @ [e["x_end"], e["y_end"], 1.0]), float(cy @ [e["x_end"], e["y_end"], 1.0]))
        rb = _ltr(*at_frame.get(rel_fid, (np.nan, np.nan)), bool(r["rtl"]))
        out[-1].update(
            kick=True,
            rel_to_start=float(np.hypot(rb[0] - r["start_x"], rb[1] - r["start_y"])),
            rel_to_kick=float(np.hypot(rb[0] - kick[0], rb[1] - kick[1])),
            rel_minus_end_frames=rel_fid - int(e["frame_end"]),
        )
    return pd.DataFrame(out, columns=["row", "kick", "rel_to_start", "rel_to_kick", "rel_minus_end_frames"])


def one_match(args: tuple[str, str, str, str]) -> str:
    """The rows of one match, written to the work folder; returns the match id."""
    stage, raw_folder, work, match = args
    shard = next((Path(stage) / "shards").glob(f"*/skillcorner__{match}.parquet"))
    frames = pd.read_parquet(shard)
    actions = pd.read_parquet(Path(stage) / "_actions" / f"skillcorner__{match}.parquet")
    raw = pd.read_parquet(Path(raw_folder) / "skillcorner" / match / f"skillcorner_{match}_events.parquet")
    kick_rows(release_rows(actions, frames), frames, raw).to_parquet(Path(work) / f"{match}.parquet", index=False)
    return match


def summary(rows: pd.DataFrame, n_matches: int) -> dict:
    """The numbers of the block (the three of the claim and the p95), and the numbers of its doubt rule, on the rows
    with ``kick``."""
    rows = rows[rows["kick"].astype(bool)]
    return {
        "matches": n_matches,
        "rows": len(rows),
        "release_to_kick_q50_m": round(float(rows["rel_to_kick"].median()), 2),
        "release_to_kick_p95_m": round(float(rows["rel_to_kick"].quantile(0.95)), 1),
        "within_4_67_m": round(float((rows["rel_to_kick"] <= CUT).mean()), 3),
        "elastic_minus_frame_end_frames_q50": float(rows["rel_minus_end_frames"].median()),
        "release_to_start_q50_m": round(float(rows["rel_to_start"].median()), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("tree", "stage", "raw", "work", "out"):
        ap.add_argument(name)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("matches", nargs="*")
    a = ap.parse_args()
    sys.path.insert(0, a.tree)
    matches = a.matches or sorted(
        p.stem.split("__")[1]
        for p in (Path(a.stage) / "shards").glob("*/skillcorner__*.parquet")
        if (
            Path(a.raw) / "skillcorner" / p.stem.split("__")[1] / f"skillcorner_{p.stem.split('__')[1]}_events.parquet"
        ).exists()
    )
    Path(a.work).mkdir(parents=True, exist_ok=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as ex:
        done = list(ex.map(one_match, [(a.stage, a.raw, a.work, m) for m in matches]))
    rows = pd.concat([pd.read_parquet(Path(a.work) / f"{m}.parquet") for m in done], ignore_index=True)
    (Path(a.out) / "kick_point.json").write_text(
        json.dumps(summary(rows, len(done)), indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary(rows, len(done))))


if __name__ == "__main__":
    main()
