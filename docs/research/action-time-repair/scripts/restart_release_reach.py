"""How often the SkillCorner ball track shows the kick of a restart (spec r15 section 4.4): all four restart kinds,
both sides, on the raw SkillCorner events and tracking.

For each first possession after a restart (``game_interruption_before`` of ``<kind>_for`` / ``<kind>_against``), in
the 15 s before its ``frame_start`` (not earlier than the end of the possession before it):

- rest: the last run of 5 detected ball frames (0.5 s) that stay within 0.5 m of the run's first point;
- release seen: the frame after that run is detected, and within 1 s a detected frame is more than 2 m from the rest
  point. The release frame is the last frame of the rest run.

A reach measure: it has no check against a true kick time.

Input: the ``raw_provider`` dataset (``--dataset``; the SkillCorner ``*_events.parquet`` and ``*_tracking.parquet``).
Output: ``restart_release_reach.out`` and ``restart_release_reach.json``.

    python -m docs.research.action-time-repair.scripts.restart_release_reach --dataset raw_provider \\
        --run-all --out <dir>
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts._stages import ItemStage, Param, Pipeline, Stage, main

from ._common import (
    RESTART_KINDS,
    SC_FPS,
    ball_arrays,
    concat_rows,
    gi_kind,
    possessions,
    raw_refs,
    report,
    sc_events,
    sc_tracking,
)

_LOOK_FRAMES, _RUN = 150, 5
_REST_M, _RELEASE_M, _RELEASE_FRAMES = 0.5, 2.0, 10
_COLUMNS = ("event_type", "frame_start", "frame_end", "game_interruption_before")
_ROW_COLUMNS = ("match", "kind", "side", "rest", "seen", "gap_s", "share_det")


def _on_frame_grid(frame, x, y, seen) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = int(frame.max()) + 2
    gx, gy, gd = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, dtype=bool)
    gx[frame], gy[frame], gd[frame] = x, y, seen
    return gx, gy, gd


def _rest_release(x: np.ndarray, y: np.ndarray, d: np.ndarray) -> tuple[bool, bool, int]:
    """(rest, release seen, window index of the release frame) of one look-back window."""
    n = len(x)
    detected_run = np.convolve(d.astype(int), np.ones(_RUN, dtype=int), "valid") == _RUN
    still = np.ones(n - _RUN + 1, dtype=bool)
    m = n - _RUN + 1
    for k in range(1, _RUN):
        still &= np.hypot(x[k : m + k] - x[:m], y[k : m + k] - y[:m]) < _REST_M
    cand = np.flatnonzero(detected_run & still)
    if not len(cand):
        return False, False, -1
    s = int(cand[-1])
    e = s + _RUN - 1
    if e + 1 < n and d[e + 1]:
        nxt = slice(e + 1, min(n, e + 1 + _RELEASE_FRAMES))
        far = d[nxt] & (np.hypot(x[nxt] - x[s], y[nxt] - y[s]) > _RELEASE_M)
        return True, bool(far.any()), e
    return True, False, e


def match_rows(events: pd.DataFrame, track, match: str) -> pd.DataFrame:
    """One row per restart-marked first possession of a match."""
    pp = possessions(events)
    gx, gy, gd = _on_frame_grid(*ball_arrays(track))
    n = len(gx)
    start = pp["frame_start"].to_numpy(dtype="int64")
    end = pp["frame_end"].to_numpy(dtype="int64")
    marker = pp["game_interruption_before"].astype("string")
    rows = []
    for i in np.flatnonzero(marker.notna().to_numpy()):
        kind, side = gi_kind(marker.iloc[i])
        if kind not in RESTART_KINDS:
            continue
        fs = int(start[i])
        if fs >= n:
            continue
        lo = max(0, fs - _LOOK_FRAMES, int(end[i - 1]) if i > 0 else 0)
        if fs - lo < _RUN + 1:
            rows.append((match, kind, side, False, False, np.nan, 0.0))
            continue
        x, y, d = gx[lo:fs], gy[lo:fs], gd[lo:fs]
        rest, seen, e = _rest_release(x, y, d)
        gap = (fs - (lo + e)) / SC_FPS if seen else np.nan
        rows.append((match, kind, side, rest, seen, gap, float(d.mean())))
    df = pd.DataFrame(rows, columns=list(_ROW_COLUMNS))
    return df.astype({"match": "string", "kind": "string", "side": "string", "rest": bool, "seen": bool,
                      "gap_s": float, "share_det": float})  # fmt: skip


def summarize(rows: pd.DataFrame, *, n_matches: int) -> tuple[list[str], dict]:
    by_kind = {}
    lines = [f"matches read {n_matches} | restarts {len(rows)}"]
    for kind in RESTART_KINDS:
        s = rows[rows["kind"] == kind]
        g = s["gap_s"].dropna()
        k = {
            "n": len(s),
            "n_for": int((s["side"] == "for").sum()),
            "n_against": int((s["side"] == "against").sum()),
            "share_det_mean": float(s["share_det"].mean()) if len(s) else float("nan"),
            "rest_seen": float(s["rest"].mean()) if len(s) else float("nan"),
            "release_seen": float(s["seen"].mean()) if len(s) else float("nan"),
            "gap_q25_q50_q75": [float(g.quantile(v)) if len(g) else float("nan") for v in (0.25, 0.5, 0.75)],
            "release_seen_by_side": {},
        }
        q25, q50, q75 = k["gap_q25_q50_q75"]
        lines.append(
            f"{kind:<9} n {k['n']:6d} (for {k['n_for']}, against {k['n_against']}) | ball detected in the window, "
            f"mean share {k['share_det_mean']:.2f} | rest seen {k['rest_seen']:.3f} | release seen "
            f"{k['release_seen']:.3f} | release to first possession: q25 {q25:.1f}, q50 {q50:.1f}, q75 {q75:.1f} s"
        )
        for side in ("for", "against"):
            qs = s[s["side"] == side]
            share = float(qs["seen"].mean()) if len(qs) else float("nan")
            k["release_seen_by_side"][side] = share
            lines.append(f"      {side:<7} n {len(qs):6d} | release seen {share:.3f}")
        by_kind[kind] = k
    lines.append("DONE")
    return lines, {"matches_read": int(n_matches), "restarts": len(rows), "by_kind": by_kind}


def _report(key, ctx):
    lines, values = summarize(ctx.upstream("matches"), n_matches=ctx.summary("matches")["n_units"])
    return report("restart_release_reach", lines, values)


_FILES = ("_events.parquet", "_tracking.parquet")

PIPELINE = Pipeline(
    name="restart_release_reach",
    module="docs.research.action-time-repair.scripts.restart_release_reach",
    params=(Param("dataset", str, required=True, help="the raw_provider dataset (scripts/hf_jobs/datasets.toml)"),),
    stages=(
        ItemStage(
            name="matches",
            refs=lambda ctx: raw_refs(ctx, param="dataset", provider="skillcorner", suffixes=_FILES, require=_FILES),
            key=lambda ref: ref.key,
            load=lambda ref, ctx: (
                sc_events(ctx, ref, _COLUMNS, param="dataset"),
                sc_tracking(ctx, ref, ("frame", "ball_data"), param="dataset"),
                ref.game,
            ),
            work=lambda item, ctx: match_rows(*item),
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
