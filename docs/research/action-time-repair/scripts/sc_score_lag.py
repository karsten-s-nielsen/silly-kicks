"""The lag of the SkillCorner running-score rule (spec r15 section 4.15), on the raw SkillCorner events.

The rule: the new score takes effect at the row time (``frame_end``) of the possession AFTER the first possession whose
running score (``team_score + opponent_team_score``, side-free) is higher. For each goal with a goal marker on the
scoring possession ``s`` (``game_interruption_after`` of ``goal_for`` / ``goal_against``), the kick-off possession is
``K = s + 1``. Reported: the effect time ``E`` minus ``frame_end(s)`` (the goal proxy; below 0 would put a score before
its goal, and the count of those must be 0), and the live lag ``E - frame_start(K)``. Same period only. A match whose
running score ever falls is reported and read no further.

Input: the ``raw_provider`` dataset (``--dataset``; the SkillCorner ``*_events.parquet`` of every staged match).
Output: ``sc_score_lag.out`` and ``sc_score_lag.json``.

    python -m docs.research.action-time-repair.scripts.sc_score_lag --dataset raw_provider --run-all --out <dir>
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts._stages import ItemStage, Param, Pipeline, Stage, main

from ._common import SC_FPS, concat_rows, possessions, q, raw_refs, report, sc_events

_COLUMNS = (
    "event_type",
    "frame_start",
    "frame_end",
    "period",
    "team_score",
    "opponent_team_score",
    "game_interruption_after",
)
_ROW_COLUMNS = ("match", "decreasing", "found", "rise_at", "after_goal_s", "live_lag_s")


def _rows(records: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(records, columns=list(_ROW_COLUMNS))
    df["match"] = df["match"].astype("string")
    for c in ("decreasing", "found"):
        df[c] = df[c].astype("boolean")
    df["rise_at"] = df["rise_at"].astype("Int64")
    return df.astype({"after_goal_s": float, "live_lag_s": float})


def match_rows(events: pd.DataFrame, match: str) -> pd.DataFrame:
    """One row per goal-marked possession of a match (or one ``decreasing`` row for a match whose score falls)."""
    pp = possessions(events)
    total = (pp["team_score"].astype(float) + pp["opponent_team_score"].astype(float)).to_numpy()
    known = total[~np.isnan(total)]
    if np.any(np.diff(known) < 0):
        return _rows([{"match": match, "decreasing": True}])
    period = pp["period"].to_numpy()
    start = pp["frame_start"].to_numpy(dtype=float) / SC_FPS
    end = pp["frame_end"].to_numpy(dtype=float) / SC_FPS
    after = pp["game_interruption_after"].astype("string").fillna("")
    n = len(pp)
    records = []
    for s in np.flatnonzero(after.isin(["goal_for", "goal_against"]).to_numpy()):
        if s + 1 >= n or period[s + 1] != period[s]:
            continue
        window = np.arange(max(s - 2, 1), min(s + 6, n))
        rises = window[total[window] > total[window - 1]]
        if not len(rises):
            records.append({"match": match, "decreasing": False, "found": False})
            continue
        i = int(rises[0])
        if i + 1 >= n or period[i + 1] != period[s]:
            continue
        effect = end[i + 1]
        records.append(
            {
                "match": match,
                "decreasing": False,
                "found": True,
                "rise_at": i - int(s),
                "after_goal_s": effect - end[s],
                "live_lag_s": effect - start[s + 1],
            }
        )
    return _rows(records)


def summarize(rows: pd.DataFrame) -> tuple[list[str], dict]:
    """The printed lines and their values."""
    decreasing = int(rows["decreasing"].fillna(False).sum()) if len(rows) else 0
    found = rows[rows["found"].fillna(False).astype(bool)] if len(rows) else rows
    no_rise = int((rows["found"] == False).fillna(False).sum()) if len(rows) else 0  # noqa: E712
    rise_at = {str(k): int(v) for k, v in found["rise_at"].value_counts().sort_index().items()} if len(found) else {}
    before = int((found["after_goal_s"] < 0).sum()) if len(found) else 0
    after_q = q(found["after_goal_s"] if len(found) else [], (0.1, 0.5, 0.9))
    lag_q = q(found["live_lag_s"] if len(found) else [], (0.1, 0.5, 0.9))
    values = {
        "decreasing_matches": decreasing,
        "n_goals_with_rise": len(found),
        "n_no_rise": no_rise,
        "rise_at": rise_at,
        "n_effect_before_goal": before,
        "after_goal_s_q10_q50_q90": after_q,
        "live_lag_s_q10_q50_q90": lag_q,
    }
    lines = [
        f"decreasing matches: {decreasing}",
        f"goals with a marker and a score rise near it: {len(found)} ; no rise found: {no_rise}",
        f"rise at s+k: { {int(k): v for k, v in rise_at.items()} }",
        f"effect before the goal proxy (E < frame_end(s)): {before}",
        f"E - frame_end(s) quantiles 0.1/0.5/0.9: {after_q}",
        f"live lag E - frame_start(K) quantiles 0.1/0.5/0.9: {lag_q}",
        "DONE",
    ]
    return lines, values


def _report(key, ctx):
    lines, values = summarize(ctx.upstream("matches"))
    return report("sc_score_lag", lines, values)


PIPELINE = Pipeline(
    name="sc_score_lag",
    module="docs.research.action-time-repair.scripts.sc_score_lag",
    params=(Param("dataset", str, required=True, help="the raw_provider dataset (scripts/hf_jobs/datasets.toml)"),),
    stages=(
        ItemStage(
            name="matches",
            refs=lambda ctx: raw_refs(ctx, param="dataset", provider="skillcorner", suffixes=("_events.parquet",)),
            key=lambda ref: ref.key,
            load=lambda ref, ctx: (sc_events(ctx, ref, _COLUMNS, param="dataset"), ref.game),
            work=lambda item, ctx: None if item[0] is None else match_rows(*item),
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
