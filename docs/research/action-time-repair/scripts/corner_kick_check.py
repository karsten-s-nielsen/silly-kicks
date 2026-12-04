"""The corner kick time from the library engines, checked against the ball-at-rest rule (spec r15 sections 4.4 to
4.6), on a stage and the raw SkillCorner events and tracking.

Bracket: SkillCorner = [``frame_end`` of the possession before the restart, ``frame_start`` of the first possession]
(the event frame ids are the tracking frame ids); Gradient Sports / idsse = [t - 2 s, t + 4 s] around the corner row
time t. Engines (each: the LAST candidate in the bracket whose ball position is within 3 m of a corner flag):

- ``t_tf79``: `detect_ball_contacts` (default parameters), any contact source;
- ``t_tf79r``: the same, resolved contacts only (with the attributed player: ``tf79r_team_ok``);
- ``t_elastic``: ELASTIC `_detect_candidate_frames` (default `ElasticSyncParams`), candidates with a feasible player.

The check (the ball-at-rest rule of section 4.4): the last run of at least 0.5 s of ball frames within 0.5 m of the
run's first point, that point within 2 m of a flag; release seen when within 1 s after the run a ball frame is more
than 2 m from the rest point; ``t_rest`` is the time of the run's last frame. SkillCorner: only raw-detected ball
frames count (``is_detected``).

Input: the stage (``--dataset``) and the ``raw_provider`` dataset (``--probe-dataset``; the SkillCorner events and
tracking of each staged SkillCorner match, read with the match as an extra dataset of its unit). Output: one
``<match>.parquet`` per match (one row per corner), ``corner_kick_check.out`` and ``corner_kick_check.json``.

    python -m docs.research.action-time-repair.scripts.corner_kick_check --dataset <stage> \\
        --probe-dataset raw_provider --run-all --out <dir>
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts._stages import ItemStage, Param, Pipeline, Stage, main

from ._common import concat_rows, raw_index, report, sc_events, sc_tracking, stage_refs
from .elastic_check import load_stage_unit

_FLAGS = np.array([[0.0, 0.0], [0.0, 68.0], [105.0, 0.0], [105.0, 68.0]])
_CORNER_IDS = (5, 6)
_EVENT_COLUMNS = ("event_type", "frame_start", "frame_end", "team_id", "game_interruption_before")
_ROW_COLUMNS = (
    "prov", "match", "side", "restart_team", "period_id", "lo", "hi", "bracket_state", "t", "action_id", "t_rest",
    "rest_at_corner", "t_tf79", "t_tf79r", "tf79r_team_ok", "t_elastic", "share_ball_detected",
)  # fmt: skip


def norm_id(v) -> str:
    """An id as a comparable string: 363, 363.0 and "363" are equal."""
    try:
        return str(int(float(v)))
    except (TypeError, ValueError):
        return str(v)


def to_flag(x, y) -> np.ndarray:
    x, y = np.asarray(x, float), np.asarray(y, float)
    return np.min(np.hypot(x[:, None] - _FLAGS[None, :, 0], y[:, None] - _FLAGS[None, :, 1]), axis=1)


def rest_release(bt, bx, by, bdet, lo: float, hi: float, fps: float) -> tuple[float, bool]:
    """The ball-at-rest-at-the-corner check: ``(t_rest or NaN, a rest was seen at a corner)``."""
    m = (bt >= lo) & (bt <= hi) & bdet
    t, x, y = bt[m], bx[m], by[m]
    run = max(2, round(0.5 * fps))
    if len(t) < run + 1:
        return np.nan, False
    best = None
    for s in range(len(t) - run + 1):
        if t[s + run - 1] - t[s] > 0.5 + 1.5 / fps:  # a gap inside the run
            continue
        if np.all(np.hypot(x[s : s + run] - x[s], y[s : s + run] - y[s]) < 0.5) and to_flag([x[s]], [y[s]])[0] <= 2.0:
            best = s
    if best is None:
        return np.nan, False
    e = best + run - 1
    after = (t > t[e]) & (t <= t[e] + 1.0)
    seen = bool(np.any(np.hypot(x[after] - x[best], y[after] - y[best]) > 2.0))
    return (float(t[e]) if seen else np.nan), True


def last_near_flag(times, xs, ys, lo: float, hi: float) -> tuple[float, int | None]:
    m = (times >= lo) & (times <= hi)
    if not m.any():
        return np.nan, None
    idx = np.flatnonzero(m)
    near = idx[to_flag(xs[idx], ys[idx]) <= 3.0]
    if not len(near):
        return np.nan, None
    j = near[np.argmax(times[near])]
    return float(times[j]), int(j)


def frame_index(frames: pd.DataFrame) -> dict[int, tuple[int, float]]:
    """``{frame_id: (period_id, time_seconds)}`` of a match's staged frames (first row of each frame id)."""
    u = frames[["frame_id", "period_id", "time_seconds"]].drop_duplicates("frame_id")
    return {int(f): (int(p), float(t)) for f, p, t in u.itertuples(index=False)}


def sc_brackets(events: pd.DataFrame, ftime: dict) -> pd.DataFrame:
    """The SkillCorner corners of a match (a ``corner_for`` / ``corner_against`` marker on a first possession) with
    their bracket on the staged clock; a bound without a staged frame, or across periods, is ``unmapped``."""
    pp = events[
        (events["event_type"] == "player_possession") & events["frame_start"].notna() & events["frame_end"].notna()
    ]
    pp = pp.sort_values("frame_start", kind="mergesort").reset_index(drop=True)
    marker = pp["game_interruption_before"].astype("string")
    teams = pd.unique(pp["team_id"].dropna())
    rows = []
    for i in np.flatnonzero(marker.isin(["corner_for", "corner_against"]).fillna(False).to_numpy()):
        side = str(marker.iloc[i]).rsplit("_", 1)[1]
        receiver = pp["team_id"].iloc[i]
        restart = receiver if side == "for" else next((t for t in teams if t != receiver), None)
        restart_team = norm_id(restart) if restart is not None else None
        lo = ftime.get(int(pp["frame_end"].iloc[i - 1])) if i > 0 else None
        hi = ftime.get(int(pp["frame_start"].iloc[i]))
        if lo is None or hi is None or lo[0] != hi[0]:
            rows.append((side, restart_team, np.nan, np.nan, np.nan, "unmapped"))
            continue
        rows.append((side, restart_team, hi[0], lo[1], hi[1], "ok"))
    return pd.DataFrame(rows, columns=["side", "restart_team", "period_id", "lo", "hi", "bracket_state"])


def sc_detected(track, frame_ids: np.ndarray) -> np.ndarray:
    """The raw ``is_detected`` flag of each staged ball frame (an unknown frame is not detected)."""
    import pyarrow.compute as pc

    ball = track["ball_data"].combine_chunks()
    det = np.asarray(pc.fill_null(ball.field("is_detected"), False).to_numpy(zero_copy_only=False), dtype=bool)
    flag = dict(zip(track["frame"].to_numpy().tolist(), det.tolist(), strict=True))
    return np.array([flag.get(int(f), False) for f in frame_ids], dtype=bool)


def _brackets(frames, actions, provider, ball, sc_raw) -> tuple[pd.DataFrame, np.ndarray, float]:
    if provider == "skillcorner":
        events, track = sc_raw
        det = sc_detected(track, ball["frame_id"].to_numpy())
        br = sc_brackets(events, frame_index(frames))
        br["t"], br["action_id"] = np.nan, pd.NA
        return br, det, float(det.mean())
    c = actions[actions["type_id"].isin(_CORNER_IDS)]
    br = pd.DataFrame(
        {
            "side": "row",
            "restart_team": [norm_id(v) for v in c["team_id"]],
            "period_id": c["period_id"].to_numpy(),
            "lo": (c["time_seconds"] - 2.0).to_numpy(),
            "hi": (c["time_seconds"] + 4.0).to_numpy(),
            "bracket_state": "ok",
            "t": c["time_seconds"].to_numpy(),
            "action_id": c["action_id"].to_numpy(),
        }
    )
    return br, np.ones(len(ball), dtype=bool), 1.0


def match_rows(frames: pd.DataFrame, actions: pd.DataFrame, name: str, sc_raw=None) -> pd.DataFrame:
    """One row per corner of a match (``name`` is its file name); a SkillCorner match without its raw events and
    tracking (``sc_raw`` None) is one ``no_cached_events`` row."""
    from silly_kicks.tracking._ball_contact import detect_ball_contacts
    from silly_kicks.tracking._elastic_sync import ElasticSyncParams, _detect_candidate_frames

    provider = name.split("__")[0]
    if provider == "skillcorner" and sc_raw is None:
        return _rows([{"prov": provider, "match": name, "bracket_state": "no_cached_events"}])
    ball = frames[frames["is_ball"].astype(bool)].sort_values(["period_id", "frame_id"])
    fps = float(frames["frame_rate"].dropna().iloc[0])
    con = detect_ball_contacts(frames)
    cands = _detect_candidate_frames(frames, params=ElasticSyncParams())
    ball_xy = ball.set_index(["period_id", "frame_id"])[["x", "y", "time_seconds"]]
    roster = frames.loc[~frames["is_ball"].astype(bool), ["player_id", "team_id"]].dropna().drop_duplicates("player_id")
    team_of = {norm_id(p): norm_id(t) for p, t in zip(roster["player_id"], roster["team_id"], strict=True)}
    br, det, share = _brackets(frames, actions, provider, ball, sc_raw)
    out = []
    for r in br.itertuples(index=False):
        rec = dict(r._asdict())
        rec.update(prov=provider, match=name, share_ball_detected=share)
        if r.bracket_state != "ok":
            out.append(rec)
            continue
        per = int(r.period_id)
        bm = (ball["period_id"] == per).to_numpy()
        bt = ball.loc[bm, "time_seconds"].to_numpy(float)
        bx, by = ball.loc[bm, "x"].to_numpy(float), ball.loc[bm, "y"].to_numpy(float)
        rec["t_rest"], rec["rest_at_corner"] = rest_release(bt, bx, by, det[bm], r.lo, r.hi, fps)
        cp = con[con["period_id"] == per]
        cx, cy = cp["contact_x"].to_numpy(float), cp["contact_y"].to_numpy(float)
        rec["t_tf79"], _ = last_near_flag(cp["time_seconds"].to_numpy(float), cx, cy, r.lo, r.hi)
        cr = cp[cp["player_id"].notna() & (cp["contact_source"].astype(object) != "unresolved")]
        rec["t_tf79r"], j = last_near_flag(
            cr["time_seconds"].to_numpy(float),
            cr["contact_x"].to_numpy(float),
            cr["contact_y"].to_numpy(float),
            r.lo,
            r.hi,
        )
        rec["tf79r_team_ok"] = None if j is None else team_of.get(norm_id(cr["player_id"].iloc[j])) == r.restart_team
        cl = [cd for (_g, p), lst in cands.items() if p == per for cd in lst if cd.players]
        rec["t_elastic"] = np.nan
        if cl:
            sub = ball_xy.reindex([(per, cd.frame_id) for cd in cl])
            rec["t_elastic"], _ = last_near_flag(
                sub["time_seconds"].to_numpy(float), sub["x"].to_numpy(float), sub["y"].to_numpy(float), r.lo, r.hi
            )
        out.append(rec)
    return _rows(out)


def _rows(records: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(records, columns=list(_ROW_COLUMNS))
    for c in ("prov", "match", "side", "restart_team", "bracket_state"):
        df[c] = df[c].astype("string")
    for c in ("rest_at_corner", "tf79r_team_ok"):
        df[c] = df[c].astype("boolean")
    df["period_id"] = df["period_id"].astype("Float64").astype("Int64")
    df["action_id"] = pd.array(df["action_id"], dtype="Int64")
    return df.astype(
        {c: float for c in ("lo", "hi", "t", "t_rest", "t_tf79", "t_tf79r", "t_elastic", "share_ball_detected")}
    )


def _load(ref, ctx):
    frames, actions = load_stage_unit(ref, ctx)
    sc_raw = None
    if ref.provider == "skillcorner":
        raw = raw_index(ctx, param="probe_dataset", provider="skillcorner").get(ref.game)
        names = raw.files if raw is not None else ()
        if any(f.endswith("_events.parquet") for f in names) and any(f.endswith("_tracking.parquet") for f in names):
            sc_raw = (
                sc_events(ctx, raw, _EVENT_COLUMNS, param="probe_dataset"),
                sc_tracking(ctx, raw, ("frame", "ball_data"), param="probe_dataset"),
            )
    return frames, actions, f"{ref.stem}.parquet", sc_raw


def summarize(rows: pd.DataFrame) -> tuple[list[str], dict, dict[str, pd.DataFrame]]:
    lines, counts, tables = [], {}, {}
    for name, g in rows.groupby("match", sort=True):
        n = len(g)
        lines.append(f"{name} {n}")
        counts[str(name)] = n
        tables[str(name)] = g.reset_index(drop=True)
    lines.append("DONE")
    tables["corner_kick_check.parquet"] = rows.reset_index(drop=True)  # every match: a later check's input
    return lines, {"corners_by_match": counts}, tables


def _report(key, ctx):
    lines, values, tables = summarize(ctx.upstream("matches"))
    return report("corner_kick_check", lines, values, tables=tables)


PIPELINE = Pipeline(
    name="corner_kick_check",
    module="docs.research.action-time-repair.scripts.corner_kick_check",
    params=(
        Param("dataset", str, required=True, help="the stage (scripts/hf_jobs/datasets.toml)"),
        Param("probe_dataset", str, required=True, help="the raw_provider dataset (the SkillCorner events, tracking)"),
    ),
    stages=(
        ItemStage(
            name="matches",
            refs=lambda ctx: stage_refs(ctx, providers=("skillcorner", "gradientsports", "idsse")),
            key=lambda ref: ref.key,
            load=_load,
            work=lambda item, ctx: match_rows(item[0], item[1], item[2], item[3]),
            reduce=concat_rows,
            uses_dataset=True,
            extra_datasets=("probe_dataset",),
        ),
        Stage(
            name="report", units=lambda ctx: ["only"], work=_report, needs=("matches",), reduce=lambda r, ctx: r["only"]
        ),
    ),
    output="report",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
