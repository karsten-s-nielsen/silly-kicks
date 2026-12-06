"""The rest runs in the gaps of the "after"-only SkillCorner corners (spec r15 section 4.4), on the raw SkillCorner
events and tracking.

The gap of an order-only corner runs from ``frame_end`` of possession ``a`` (its ``game_interruption_after`` is a corner
marker) to ``frame_start`` of the next possession ``b`` of the same period (whose ``before`` marker is not a corner).
In it: every rest-and-release run (at least 0.5 s of detected ball frames within 0.5 m of the run's first point, then a
detected frame more than 2 m away within 1 s), with its distance to the nearest corner flag. Per corner: the follower
kind (``b``'s ``before`` marker kind, ``goal``, ``penalty`` or ``none``), the number of flag runs (first point within
2 m of a flag), and whether a run of any place starts after the first flag run's release.

Input: the ``raw_provider`` dataset (``--dataset``; the SkillCorner ``*_events.parquet`` and ``*_tracking.parquet``).
Output: ``order_only_corner_check.out``, ``order_only_corner_check.json`` and ``order_only_corner_check.parquet``.

    python -m docs.research.action-time-repair.scripts.order_only_corner_check --dataset raw_provider \\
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
    possessions,
    raw_refs,
    report,
    sc_events,
    sc_tracking,
)

#: The four corner flags on the 105 x 68 m pitch whose origin is a corner (the centred SkillCorner frame + offset).
_FLAGS = np.array([[0.0, 0.0], [0.0, 68.0], [105.0, 0.0], [105.0, 68.0]])
_CENTRE = (52.5, 34.0)
_FLAG_M = 2.0
_COLUMNS = ("event_type", "frame_start", "frame_end", "period", "game_interruption_before", "game_interruption_after")
_ROW_COLUMNS = ("match", "follower", "gap_s", "n_runs", "n_flag", "later_run", "first_flag_is_first_run")


def follower_kind(value) -> str:
    """The kind of a marker as the follower of an order-only corner."""
    s = str(value)
    for k in RESTART_KINDS:
        if s.startswith(k + "_") and s.rsplit("_", 1)[1] in ("for", "against"):
            return k
    if s.startswith("goal_"):
        return "goal"
    if s.startswith("penalty"):
        return "penalty"
    return "none" if s in ("", "<NA>", "None", "nan") else "other:" + s


def rest_runs(t: np.ndarray, x: np.ndarray, y: np.ndarray, fps: float = SC_FPS) -> list[tuple[float, float, float]]:
    """Every maximal rest run followed by a release, in time order and non-overlapping: ``(t_start, t_end, distance
    of the run's first point to the nearest flag)``."""
    n_min = max(2, round(0.5 * fps))
    out = []
    s = 0
    while s <= len(t) - n_min:
        span = t[s + n_min - 1] - t[s]
        if span > 0.5 + 1.5 / fps or not np.all(np.hypot(x[s : s + n_min] - x[s], y[s : s + n_min] - y[s]) < 0.5):
            s += 1
            continue
        e = s + n_min - 1
        while e + 1 < len(t) and np.hypot(x[e + 1] - x[s], y[e + 1] - y[s]) < 0.5 and t[e + 1] - t[e] < 1.5 / fps + 0.1:
            e += 1
        after = (t > t[e]) & (t <= t[e] + 1.0)
        if np.any(np.hypot(x[after] - x[s], y[after] - y[s]) > 2.0):
            out.append((float(t[s]), float(t[e]), float(np.min(np.hypot(_FLAGS[:, 0] - x[s], _FLAGS[:, 1] - y[s])))))
        s = e + 1
    return out


def match_rows(events: pd.DataFrame, track, match: str) -> pd.DataFrame:
    """One row per order-only corner of a match."""
    pp = possessions(events)
    after = pp["game_interruption_after"].astype("string").fillna("").map(follower_kind).to_numpy()
    before = pp["game_interruption_before"].astype("string").fillna("").map(follower_kind).to_numpy()
    period = pp["period"].to_numpy()
    idx = [
        i
        for i in range(len(pp) - 1)
        if after[i] == "corner" and period[i + 1] == period[i] and before[i + 1] != "corner"
    ]
    rows = []
    if idx:
        frame, x, y, seen = ball_arrays(track, offset=_CENTRE)
        for i in idx:
            lo, hi = int(pp["frame_end"].iloc[i]), int(pp["frame_start"].iloc[i + 1])
            mask = (frame >= lo) & (frame <= hi) & seen & np.isfinite(x)
            runs = rest_runs(frame[mask] / SC_FPS, x[mask], y[mask])
            flag = [r for r in runs if r[2] <= _FLAG_M]
            rows.append(
                {
                    "match": match,
                    "follower": before[i + 1],
                    "gap_s": (hi - lo) / SC_FPS,
                    "n_runs": len(runs),
                    "n_flag": len(flag),
                    "later_run": bool(flag) and any(r[0] > flag[0][1] for r in runs),
                    "first_flag_is_first_run": bool(flag) and runs[0] == flag[0],
                }
            )
    df = pd.DataFrame(rows, columns=list(_ROW_COLUMNS))
    return df.astype({"match": "string", "follower": "string", "gap_s": float, "n_runs": "int64", "n_flag": "int64",
                      "later_run": bool, "first_flag_is_first_run": bool})  # fmt: skip


def summarize(rows: pd.DataFrame) -> tuple[list[str], dict]:
    d = rows.copy()
    d["flag_class"] = np.select([d["n_flag"] == 0, d["n_flag"] == 1, d["n_flag"] >= 2], ["0", "1", "2+"], default="?")
    f = d[d["n_flag"] >= 1]
    by_flag = pd.crosstab(d["follower"], d["flag_class"], margins=True) if len(d) else pd.DataFrame()
    by_later = pd.crosstab(f["follower"], f["later_run"], margins=True) if len(f) else pd.DataFrame()
    gap_q = d["gap_s"].quantile([0.1, 0.5, 0.9]).round(1).tolist() if len(d) else []
    values = {
        "n_corners": len(d),
        "by_follower_and_flag_class": {str(i): {str(c): int(v) for c, v in r.items()} for i, r in by_flag.iterrows()},
        "with_flag_run_by_later_run": {str(i): {str(c): int(v) for c, v in r.items()} for i, r in by_later.iterrows()},
        "n_with_flag_run": len(f),
        "n_first_flag_run_is_first_run": int(f["first_flag_is_first_run"].sum()),
        "gap_s_q10_q50_q90": gap_q,
    }
    lines = [
        f"order-only corners with tracking: {len(d)}",
        str(by_flag),
        "with a flag run: later run after the first flag run:",
        str(by_later),
        f"with a flag run: the first flag run is the first run of the bracket: "
        f"{values['n_first_flag_run_is_first_run']} of {len(f)}",
        f"gap (s) quantiles: {gap_q}",
        "DONE",
    ]
    return lines, values


def _report(key, ctx):
    rows = ctx.upstream("matches")
    lines, values = summarize(rows)
    return report("order_only_corner_check", lines, values, tables={"order_only_corner_check.parquet": rows})


_FILES = ("_events.parquet", "_tracking.parquet")

PIPELINE = Pipeline(
    name="order_only_corner_check",
    module="docs.research.action-time-repair.scripts.order_only_corner_check",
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
