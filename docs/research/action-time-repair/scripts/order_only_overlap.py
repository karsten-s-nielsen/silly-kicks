"""The order-only SkillCorner restart rows and the phase windows (spec r15 section 5.2), on the raw SkillCorner events.

An "after"-only restart row B (a ``<kind>_for/_against`` marker in ``game_interruption_after`` of possession ``i`` whose
next possession, in the same period, has no same-kind ``game_interruption_before`` marker) has an order-only time:
``frame_start(i + 1) / 10 - 0.03`` s. An opener is a restart row with a first possession (a ``before`` marker; time
``frame_start / 10 - 0.02`` s). Only corners, free kicks and goal kicks open a 10 s phase window, ended early by the
next opener of the period. Reported, per period: whether an earlier non-order-only opener's window reaches past B's
time when the phase reader skips B (option i), and the seconds the order-only windows would label if they opened.

Input: the ``raw_provider`` dataset (``--dataset``; the SkillCorner ``*_events.parquet``). Output:
``order_only_overlap.out`` and ``order_only_overlap.json``.

    python -m docs.research.action-time-repair.scripts.order_only_overlap --dataset raw_provider --run-all --out <dir>
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts._stages import ItemStage, Param, Pipeline, Stage, main

from ._common import RESTART_KINDS, SC_FPS, concat_rows, gi_kind, possessions, raw_refs, report, sc_events

_OPENERS = ("corner", "free_kick", "goal_kick")
_WINDOW_S = 10.0
_COLUMNS = ("event_type", "frame_start", "period", "game_interruption_before", "game_interruption_after")
_ROW_COLUMNS = ("match", "period", "t", "kind", "is_opener_kind", "gap_s", "reach", "reach_s", "own_s")


def _kinds(series: pd.Series) -> list[str]:
    return [k if k in RESTART_KINDS else "" for k, _ in map(gi_kind, series.astype("string").fillna(""))]


def _restart_rows(pp: pd.DataFrame) -> pd.DataFrame:
    """The restart rows of a match: openers (a ``before`` marker) and order-only rows ("after"-only)."""
    before, after = _kinds(pp["game_interruption_before"]), _kinds(pp["game_interruption_after"])
    period = pp["period"].to_numpy()
    t = pp["frame_start"].to_numpy(dtype=float) / SC_FPS
    n = len(pp)
    rows = []
    for i in range(n):
        if before[i]:
            rows.append((period[i], t[i] - 0.02, before[i], False))
        if after[i] and i + 1 < n and period[i + 1] == period[i] and before[i + 1] != after[i]:
            rows.append((period[i], t[i + 1] - 0.03, after[i], True))
    return pd.DataFrame(rows, columns=["period", "t", "kind", "order_only"])


def match_rows(events: pd.DataFrame, match: str) -> pd.DataFrame:
    """One row per order-only restart row of a match: its gap from the previous opener, whether that opener's window
    reaches past it (option i), and the seconds its own window would label if it opened (``own_s``)."""
    restarts = _restart_rows(possessions(events, require_frames=False))
    out = []
    for period, g in restarts.groupby("period", sort=True):
        g = g.sort_values("t", kind="mergesort")
        openers = g[g["kind"].isin(_OPENERS)]
        skip_t = openers.loc[~openers["order_only"], "t"].to_numpy()  # option i: order-only rows open nothing
        all_t, all_oo = openers["t"].to_numpy(), openers["order_only"].to_numpy()
        own = {}
        for k in np.flatnonzero(all_oo):
            end = all_t[k] + _WINDOW_S
            if k + 1 < len(all_t):
                end = min(end, all_t[k + 1])
            own[openers.index[k]] = end - all_t[k]
        for idx, b in zip(g.index[g["order_only"].to_numpy()], g[g["order_only"]].itertuples(index=False), strict=True):
            row = {"match": match, "period": int(period), "t": b.t, "kind": b.kind}
            row["is_opener_kind"] = b.kind in _OPENERS
            row["own_s"] = own.get(idx, 0.0)
            j = int(np.searchsorted(skip_t, b.t, side="right")) - 1
            if j >= 0:
                end = skip_t[j] + _WINDOW_S
                if j + 1 < len(skip_t):
                    end = min(end, skip_t[j + 1])
                row.update(gap_s=b.t - skip_t[j], reach=bool(end > b.t), reach_s=max(end - b.t, 0.0))
            out.append(row)
    df = pd.DataFrame(out, columns=list(_ROW_COLUMNS))
    df["match"] = df["match"].astype("string")
    df["kind"] = df["kind"].astype("string")
    df["is_opener_kind"] = df["is_opener_kind"].astype(bool)
    df["reach"] = df["reach"].astype("boolean").fillna(False).astype(bool)
    return df.astype({"period": "int64", "t": float, "gap_s": float, "reach_s": float, "own_s": float})


def summarize(rows: pd.DataFrame, *, n_matches: int) -> tuple[list[str], dict]:
    gaps = rows["gap_s"].dropna().to_numpy(dtype=float)
    values = {
        "matches": int(n_matches),
        "oo_all": len(rows),
        "oo_sp": int(rows["is_opener_kind"].sum()),
        "own_s": float(rows["own_s"].sum()),
        "reach": int(rows["reach"].sum()),
        "reach_s": float(rows["reach_s"].fillna(0.0).sum()),
        "gap_n": len(gaps),
        "gap_min": float(gaps.min()) if len(gaps) else None,
        "gap_q01": float(np.quantile(gaps, 0.01)) if len(gaps) else None,
        "gap_median": float(np.median(gaps)) if len(gaps) else None,
        "gap_share_below_10s": float((gaps < _WINDOW_S).mean()) if len(gaps) else None,
    }
    lines = [
        "gap from the previous opener to the order-only time: n {gap_n} min {gap_min} q01 {gap_q01} median "
        "{gap_median} share < 10 s {gap_share_below_10s}".format(**values),
        f"matches {values['matches']}",
        f"order-only rows: all kinds {values['oo_all']}, of which corner/free kick/goal kick {values['oo_sp']}",
        f"seconds labelled by order-only windows if they open (no skip): {values['own_s']:.1f}",
        f"option i (skip): order-only rows inside an earlier opener's open window {values['reach']}; window seconds "
        f"past the order-only time {values['reach_s']:.1f}",
        "DONE",
    ]
    return lines, values


def _report(key, ctx):
    lines, values = summarize(ctx.upstream("matches"), n_matches=ctx.summary("matches")["n_units"])
    return report("order_only_overlap", lines, values)


PIPELINE = Pipeline(
    name="order_only_overlap",
    module="docs.research.action-time-repair.scripts.order_only_overlap",
    params=(Param("dataset", str, required=True, help="the raw_provider dataset (scripts/hf_jobs/datasets.toml)"),),
    stages=(
        ItemStage(
            name="matches",
            refs=lambda ctx: raw_refs(
                ctx, param="dataset", provider="skillcorner", suffixes=("_events.parquet",), require="_events.parquet"
            ),
            key=lambda ref: ref.key,
            load=lambda ref, ctx: (sc_events(ctx, ref, _COLUMNS, param="dataset"), ref.game),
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
