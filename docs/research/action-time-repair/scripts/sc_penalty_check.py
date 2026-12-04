"""What the SkillCorner data gives for a derived penalty row (spec r15 section 4.17), on the raw SkillCorner events,
metadata and tracking.

For each penalty marker (``penalty_for`` / ``penalty_against`` in ``game_interruption_after`` of a possession, or in
``game_interruption_before`` of the next one when the possession before carries none):

- the outcome from the provider's running score, and the kind of the possession that follows;
- the team: the marker side against the team whose score rises, and against the end the ball rests at;
- the kick from the tracking: the last run of at least 0.5 s of detected ball frames within 0.5 m of its first point,
  that point within 1.5 m of a penalty mark, then a detected frame more than 2 m away within 1 s;
- at the kick: the nearest player (the taker), the defending goalkeeper, and where the ball goes.

Input: the ``raw_provider`` dataset (``--dataset``; the SkillCorner ``*_events.parquet``, ``*_metadata.json`` and, when
the match has one, ``*_tracking.parquet``). Output: ``sc_penalty_check.out``, ``sc_penalty_check.json`` and
``sc_penalty_check.parquet`` (one row per penalty; ``penalty_wait_check`` reads it).

    python -m docs.research.action-time-repair.scripts.sc_penalty_check --dataset raw_provider --run-all --out <dir>
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts._stages import ItemStage, Param, Pipeline, Stage, main

from ._common import (
    SC_FPS,
    ball_arrays,
    concat_rows,
    possessions,
    raw_refs,
    report,
    sc_events,
    sc_metadata,
    sc_tracking,
)

_R_MARK, _R_REST, _N_REST, _R_RELEASE, _N_RELEASE = 1.5, 0.5, 5, 2.0, 10
_COLUMNS = (
    "event_type", "team_id", "player_id", "period", "frame_start", "frame_end", "end_type", "start_type",
    "game_interruption_before", "game_interruption_after", "team_score", "opponent_team_score",
)  # fmt: skip
_BOOL = (
    "has_a", "has_b", "scored", "score_team_is_h1", "b_team_is_h1", "has_tracking", "found", "mark_is_attacked_end",
    "toward_goal", "ball_in_goal", "taker_detected", "taker_team_is_h1", "taker_is_gk", "b_player_is_taker",
    "gk_in_data", "gk_detected",
)  # fmt: skip
_FLOAT = (
    "bracket_s", "ball_det_share", "rest_s", "d_mark", "wait_s", "to_b_s", "taker_dist", "second_dist", "gk_to_line",
    "gk_abs_y",
)  # fmt: skip
_ROW_COLUMNS = (
    "match", "cls", "side", "period", "has_a", "has_b", "scored", "score_team_is_h1", "follower", "b_end_type",
    "b_team_is_h1", "has_tracking", "found", "bracket_s", "ball_det_share", "rest_s", "d_mark", "mark_is_attacked_end",
    "wait_s", "to_b_s", "toward_goal", "ball_in_goal", "taker_dist", "taker_detected", "taker_team_is_h1",
    "taker_is_gk", "second_dist", "b_player_is_taker", "gk_in_data", "gk_detected", "gk_to_line", "gk_abs_y",
)  # fmt: skip


def marker(value) -> tuple[str | None, str]:
    """``(kind, side)`` of a marker; a missing marker is ``(None, "")`` and a side-less one ``(value, "")``."""
    if value is None or value is pd.NA or (isinstance(value, float) and np.isnan(value)):
        return (None, "")
    kind, _, side = str(value).rpartition("_")
    return (kind, side) if side in ("for", "against") else (str(value), "")


def find_kick(bx, by, seen, marks) -> tuple[int, int, float, float] | None:
    """The LAST rest-then-release run at a penalty mark: (index of its last rest frame, rest length in frames,
    distance of its first point to the mark, the x sign of that mark), or None."""
    n = len(bx)
    best = None
    i = 0
    while i < n:
        if not seen[i]:
            i += 1
            continue
        dm = np.hypot(marks[:, 0] - bx[i], marks[:, 1] - by[i])
        if dm.min() > _R_MARK:
            i += 1
            continue
        e = i
        while e + 1 < n and seen[e + 1] and np.hypot(bx[e + 1] - bx[i], by[e + 1] - by[i]) <= _R_REST:
            e += 1
        if e - i + 1 >= _N_REST:
            nxt = slice(e + 1, min(n, e + 1 + _N_RELEASE))
            d = np.hypot(bx[nxt] - bx[i], by[nxt] - by[i])
            if (seen[nxt] & (d > _R_RELEASE)).any():
                best = (e, e - i + 1, float(dm.min()), float(np.sign(marks[int(dm.argmin()), 0])))
        i = e + 1
    return best


def _instances(after: list, before: list, period: np.ndarray) -> list[tuple]:
    """(a, b, class, side) per penalty by the count rule."""
    n = len(after)
    out = []
    for i in range(n):
        if after[i][0] == "penalty":
            out.append((i, i + 1 if i + 1 < n and period[i + 1] == period[i] else None, "after", after[i][1]))
        if before[i][0] == "penalty" and not (i > 0 and period[i - 1] == period[i] and after[i - 1][0] == "penalty"):
            out.append((i - 1 if i > 0 and period[i - 1] == period[i] else None, i, "before_only", before[i][1]))
    return out


def _at_kick(row, g, track, team_h1, def_team, role, pid_b, sgn, half_length):
    _frame, bx, by, seen, players = track
    x0 = bx[g]
    aft = slice(g + 1, min(len(bx), g + 16))
    dd = seen[aft]
    row["toward_goal"] = bool((dd & ((bx[aft] - x0) * sgn > 2.0)).any())
    row["ball_in_goal"] = bool((dd & (bx[aft] * sgn >= half_length - 0.5) & (np.abs(by[aft]) <= 4.5)).any())
    pl = players[g].as_py() or []
    if not pl:
        return
    px = np.array([p["x"] for p in pl], dtype=float)
    py = np.array([p["y"] for p in pl], dtype=float)
    ids = [p["player_id"] for p in pl]
    detected = np.array([bool(p["is_detected"]) for p in pl])
    d = np.hypot(px - bx[g], py - by[g])
    j = int(np.nanargmin(d))
    who = role.get(ids[j], (None, None))
    row.update(
        taker_dist=float(d[j]),
        taker_detected=bool(detected[j]),
        taker_team_is_h1=who[1] == team_h1,
        taker_is_gk=who[0] == "GK",
        second_dist=float(np.sort(d)[1]) if len(d) > 1 else np.nan,
        b_player_is_taker=(pid_b == ids[j]) if pid_b is not None else None,
    )
    keepers = [k for k, q in enumerate(ids) if role.get(q, (None, None)) == ("GK", def_team)]
    row["gk_in_data"] = bool(keepers)
    if keepers:
        k = keepers[0]
        row.update(
            gk_detected=bool(detected[k]), gk_to_line=float(abs(px[k] - sgn * half_length)), gk_abs_y=float(abs(py[k]))
        )


def match_rows(events: pd.DataFrame, meta: dict, track_table, match: str) -> pd.DataFrame:
    """One row per penalty of a match by the count rule."""
    pp = possessions(events)
    rows: list[dict] = []
    if len(pp):
        after = [marker(v) for v in pp["game_interruption_after"].astype("string")]
        before = [marker(v) for v in pp["game_interruption_before"].astype("string")]
        period = pp["period"].to_numpy()
        instances = _instances(after, before, period)
        if instances:
            rows = _rows(pp, after, before, period, instances, meta, track_table, match)
    df = pd.DataFrame(rows, columns=list(_ROW_COLUMNS))
    for c in _BOOL:
        df[c] = df[c].astype("boolean")
    df = df.astype({c: float for c in _FLOAT})
    df["period"] = df["period"].astype("Int64")
    for c in ("match", "cls", "side", "follower", "b_end_type"):
        df[c] = df[c].astype("string")
    return df


def _rows(pp, after, before, period, instances, meta, track_table, match) -> list[dict]:
    half_length = float(meta.get("pitch_length") or 105) / 2
    home, away = meta["home_team"]["id"], meta["away_team"]["id"]
    sides = meta.get("home_team_side") or []
    role = {p["id"]: ((p.get("player_role") or {}).get("acronym"), p.get("team_id")) for p in meta.get("players") or []}
    tid = pp["team_id"].to_numpy()
    total = (pp["team_score"].fillna(0) + pp["opponent_team_score"].fillna(0)).to_numpy()
    home_score = np.where(tid == home, pp["team_score"], pp["opponent_team_score"]).astype(float)
    fs = pp["frame_start"].to_numpy(dtype="int64")
    fe = pp["frame_end"].to_numpy(dtype="int64")
    end_type = pp["end_type"].astype("string").fillna("").to_numpy()
    pid = pp["player_id"].to_numpy()
    track = None
    if track_table is not None:
        frame, bx, by, seen = ball_arrays(track_table)
        track = (frame, bx, by, seen, track_table["player_data"])
    marks = np.array([[half_length - 11.0, 0.0], [-(half_length - 11.0), 0.0]])
    out = []
    for a, b, cls, side in instances:
        ref = a if cls == "after" else b
        team_h1 = tid[ref] if side == "for" else (away if tid[ref] == home else home)
        p = int(period[ref])
        att = None
        if 1 <= p <= len(sides):
            home_sign = 1.0 if sides[p - 1] == "left_to_right" else -1.0
            att = home_sign if team_h1 == home else -home_sign
        scored, score_team = None, None
        if a is not None and b is not None:
            scored = bool(total[b] > total[a])
            if scored:
                score_team = home if home_score[b] > home_score[a] else away
        row = {
            "match": match, "cls": cls, "side": side, "period": p, "has_a": a is not None, "has_b": b is not None,
            "scored": scored, "score_team_is_h1": (score_team == team_h1) if score_team is not None else None,
            "follower": (before[b][0] or "none") if b is not None else "period end",
            "b_end_type": end_type[b] if b is not None else "",
            "b_team_is_h1": (tid[b] == team_h1) if b is not None else None,
            "has_tracking": track is not None, "found": False,
        }  # fmt: skip
        if track is not None and a is not None:
            frame, bx, by, seen, _players = track
            f0 = int(fe[a])
            f1 = int(fs[b]) if b is not None else f0 + 1500
            lo, hi = int(np.searchsorted(frame, f0)), int(np.searchsorted(frame, f1))
            row["bracket_s"] = (f1 - f0) / SC_FPS
            row["ball_det_share"] = float(seen[lo:hi].mean()) if hi > lo else np.nan
            kick = find_kick(bx[lo:hi], by[lo:hi], seen[lo:hi], marks) if hi - lo > _N_REST else None
            if kick is not None:
                e, n_rest, d_mark, sgn = kick
                g = lo + e
                row.update(
                    found=True,
                    rest_s=n_rest / SC_FPS,
                    d_mark=d_mark,
                    mark_is_attacked_end=(sgn == att) if att is not None else None,
                    wait_s=(int(frame[g]) - f0) / SC_FPS,
                    to_b_s=(f1 - int(frame[g])) / SC_FPS if b is not None else np.nan,
                )
                def_team = away if team_h1 == home else home
                _at_kick(row, g, track, team_h1, def_team, role, pid[b] if b is not None else None, sgn, half_length)
        out.append(row)
    return out


def _q3(s: pd.Series, fmt: str = ".2f") -> str:
    return " / ".join(format(float(v), fmt) for v in (s.quantile(0.1), s.median(), s.quantile(0.9)))


def _share(num: int, den: int) -> float:
    return num / den if den else float("nan")


def summarize(d: pd.DataFrame, *, n_matches: int) -> tuple[list[str], dict]:
    def counts(s: pd.Series) -> dict:
        return {str(k): int(v) for k, v in s.value_counts().sort_index().items()}

    scored_bool = d["scored"].fillna(False).astype(bool)
    s = d[d["scored"].notna()]
    sc = d[scored_bool]
    team_ok = sc["score_team_is_h1"].fillna(False).astype(bool)
    t = d[d["has_tracking"].fillna(False).astype(bool) & d["has_a"].fillna(False).astype(bool)]
    found = t["found"].fillna(False).astype(bool)
    f, nf = t[found], t[~found]
    k = f[f["taker_dist"].notna()]
    good = k[(k["taker_dist"] <= 2) & k["taker_detected"].fillna(False) & k["taker_team_is_h1"].fillna(False)]
    g = k[k["gk_in_data"].fillna(False).astype(bool)]
    me = f[f["mark_is_attacked_end"].notna()]
    pr = d[d["follower"] == "penalty"]
    prf = pr[pr["found"].fillna(False).astype(bool)]
    f_scored = f["scored"].fillna(False).astype(bool)
    outcome = s["scored"].astype(object).fillna("n/a") if len(s) else s["scored"]
    follows = pd.crosstab(d["follower"], d["scored"].astype(object).fillna("n/a")) if len(d) else pd.DataFrame()
    values = {
        "matches": int(n_matches),
        "penalties": len(d),
        "matches_with_one": int(d["match"].nunique()),
        "by_class": counts(d["cls"]),
        "by_side": counts(d["side"]),
        "by_period": counts(d["period"]),
        "n_with_outcome": len(s),
        "n_scored": int(scored_bool.sum()),
        "team_ok": int(team_ok.sum()),
        "n_with_tracking": len(t),
        "n_kick_found": len(f),
        "n_mark_at_attacked_end": int(me["mark_is_attacked_end"].astype(bool).sum()),
        "n_mark_known": len(me),
        "n_taker_named": len(good),
        "n_kicks_with_taker": len(k),
        "n_gk_in_data": len(g),
        "n_penalty_followed_by_penalty": len(pr),
    }
    lines = [
        f"matches {n_matches} | penalties {len(d)} | matches with one {values['matches_with_one']}",
        f"by class: {d['cls'].value_counts().to_dict()} | marker side: {d['side'].value_counts().to_dict()} | "
        f"period: {d['period'].value_counts().sort_index().to_dict()}",
        f"== outcome (the running score): scored {int(outcome.eq(True).sum())} of {len(s)} "
        f"({_share(int(outcome.eq(True).sum()), len(s)):.3f})",
        "   what follows, by scored:",
        follows.to_string(),
        f"== team: the scoring team is the team that the marker rule names: {int(team_ok.sum())} of {len(sc)}",
        f"   by marker side: {team_ok.groupby(sc['side']).agg(['sum', 'count']).to_dict('index')}",
        f"== kick from the tracking: with tracking {len(t)} | kick found {len(f)} ({_share(len(f), len(t)):.3f}) | "
        f"by scored: {found.groupby(t['scored'].astype(object).fillna('n/a')).agg(['sum', 'count']).to_dict('index')}",
        f"   not found: ball detected share in the bracket q25 {nf['ball_det_share'].quantile(0.25):.2f} q50 "
        f"{nf['ball_det_share'].median():.2f} q75 {nf['ball_det_share'].quantile(0.75):.2f} | found: "
        f"{f['ball_det_share'].quantile(0.25):.2f} {f['ball_det_share'].median():.2f} "
        f"{f['ball_det_share'].quantile(0.75):.2f}",
        f"   found: rest length s (q10/q50/q90) {_q3(f['rest_s'])} | distance to the mark m {_q3(f['d_mark'])} | wait "
        f"after the previous possession s {_q3(f['wait_s'])} | to the next possession s {_q3(f['to_b_s'])}",
        f"   the mark is at the end that the marker's `_for` team attacks: {values['n_mark_at_attacked_end']} of "
        f"{len(me)} ({_share(values['n_mark_at_attacked_end'], len(me)):.3f})",
        f"   after the release: ball moves toward the goal {f['toward_goal'].astype(float).mean():.3f} | scored and "
        f"ball seen in the goal {int(f.loc[f_scored, 'ball_in_goal'].fillna(False).sum())} of {int(f_scored.sum())}",
        f"== at the kick ({len(k)}): nearest player to the ball m (q10/q50/q90) {_q3(k['taker_dist'])} | within 2 m "
        f"{(k['taker_dist'] <= 2).mean():.3f} | that player is detected {k['taker_detected'].astype(float).mean():.3f}"
        f" | of the `_for` team {k['taker_team_is_h1'].astype(float).mean():.3f} | a goalkeeper "
        f"{k['taker_is_gk'].astype(float).mean():.3f} | second nearest m q10 {k['second_dist'].quantile(0.1):.1f} q50 "
        f"{k['second_dist'].median():.1f}",
        f"   taker named with all three (within 2 m, detected, `_for` team): {len(good)} of {len(k)} kicks "
        f"({_share(len(good), len(k)):.3f}) = {_share(len(good), len(d)):.3f} of all penalties",
        f"   defending goalkeeper: in the frame data {len(g)} of {len(k)} | detected "
        f"{g['gk_detected'].astype(float).mean():.3f} | distance to the goal line m (q10/q50/q90) "
        f"{_q3(g['gk_to_line'])} | within 1.5 m of the line and |y| < 4 "
        f"{((g['gk_to_line'] <= 1.5) & (g['gk_abs_y'] <= 4)).mean():.3f}",
        f"== a possession follows the penalty with a penalty marker ({len(pr)}): end_type "
        f"{pr['b_end_type'].value_counts().to_dict()} | it is of the `_for` team "
        f"{pr['b_team_is_h1'].value_counts().to_dict()} | scored {pr['scored'].value_counts().to_dict()}",
        f"   with a kick found {len(prf)}: its player is the nearest player at the kick "
        f"{prf['b_player_is_taker'].value_counts().to_dict()} | kick to its start s q10 "
        f"{prf['to_b_s'].quantile(0.1):.1f} q50 {prf['to_b_s'].median():.1f} q90 {prf['to_b_s'].quantile(0.9):.1f}",
        "DONE",
    ]
    return lines, values


def _report(key, ctx):
    rows = ctx.upstream("matches")
    lines, values = summarize(rows, n_matches=ctx.summary("matches")["n_units"])
    return report("sc_penalty_check", lines, values, tables={"sc_penalty_check.parquet": rows})


def _load(ref, ctx):
    events = sc_events(ctx, ref, _COLUMNS, param="dataset")
    meta = sc_metadata(ctx, ref, param="dataset")
    if events is None or meta is None:
        return None
    return events, meta, sc_tracking(ctx, ref, ("frame", "ball_data", "player_data"), param="dataset"), ref.game


PIPELINE = Pipeline(
    name="sc_penalty_check",
    module="docs.research.action-time-repair.scripts.sc_penalty_check",
    params=(Param("dataset", str, required=True, help="the raw_provider dataset (scripts/hf_jobs/datasets.toml)"),),
    stages=(
        ItemStage(
            name="matches",
            refs=lambda ctx: raw_refs(
                ctx,
                param="dataset",
                provider="skillcorner",
                suffixes=("_events.parquet", "_metadata.json", "_tracking.parquet"),
            ),
            key=lambda ref: ref.key,
            load=_load,
            work=lambda item, ctx: None if item is None else match_rows(*item),
            reduce=concat_rows,
            uses_dataset=True,
        ),
        Stage(
            name="report", units=lambda ctx: ["only"], work=_report, needs=("matches",), reduce=lambda r, ctx: r["only"]
        ),
    ),
    output="report",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
