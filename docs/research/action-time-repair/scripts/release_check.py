"""The ball's release after an on-ball action (spec r15 sections 4.4 and 4.6), on a stage.

Per on-ball action (the families of `_common.FAM`):

- ``yard_off`` / ``yard_state``: the release yardstick (`_common.release_yardstick`): a frame with the ball within 2 m
  of the actor, then more than 3 m away inside the next second; the release nearest to t in [t - 4, t + 4];
- ``tf79_off``: `detect_ball_contacts` (default parameters) on the match frames: the RESOLVED contact attributed to the
  actor nearest to t in [t - 4, t + 4];
- ``tf79_any_off``: the same, any resolved player (an attribution check).

Input: the stage (``--dataset``) and ``--providers`` (comma-separated). Output: one ``<match>.parquet`` per match,
``release_check.out`` (per match: its row count and its resolved-contact count) and ``release_check.json``.

    python -m docs.research.action-time-repair.scripts.release_check --dataset <stage> \\
        --providers skillcorner,gradientsports,idsse --run-all --out <dir>
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts._stages import ItemStage, Param, Pipeline, Stage, main

from ._common import FAM, concat_rows, id_key, nearest, release_yardstick, report, stage_refs
from .elastic_check import load_stage_unit

_FRAME_COLUMNS = [
    "period_id",
    "frame_id",
    "time_seconds",
    "frame_rate",
    "is_ball",
    "player_id",
    "x",
    "y",
    "z",
    "z_source",
]
_ROW_COLUMNS = ("prov", "match", "period", "fam", "t", "yard_off", "yard_state", "tf79_off", "tf79_any_off")


def match_rows(actions: pd.DataFrame, frames: pd.DataFrame, name: str) -> pd.DataFrame:
    """One row per on-ball action of a match (``name`` is its file name), in period order, with the resolved-contact
    count of the match (``n_contacts``)."""
    from silly_kicks.tracking._ball_contact import detect_ball_contacts

    a = actions[actions["type_id"].isin(list(FAM))].copy()
    a["fam"] = a["type_id"].map(FAM)
    a["pid_key"] = id_key(a["player_id"])
    fr = frames[_FRAME_COLUMNS]
    con = detect_ball_contacts(fr)
    con = con[(con["contact_source"].astype(object) != "unresolved") & con["player_id"].notna()].copy()
    con["pid_key"] = id_key(con["player_id"])
    yard = release_yardstick(a, fr)
    by = a.set_index("action_id")
    rows = []
    for period, g in yard.groupby("period_id", sort=False):
        cper = con[con["period_id"] == period]
        c_all = np.sort(cper["time_seconds"].to_numpy(dtype=float))
        c_by = {k: np.sort(v["time_seconds"].to_numpy(dtype=float)) for k, v in cper.groupby("pid_key")}
        for r in g.itertuples(index=False):
            if r.yard_state == "no_ball_period" or np.isnan(r.t):
                tf = tfa = np.nan
            else:
                tf = nearest(c_by.get(by.loc[r.action_id, "pid_key"], np.array([])), r.t)
                tfa = nearest(c_all, r.t)
            fam = by.loc[r.action_id, "fam"]
            rows.append((name.split("__")[0], name, int(period), fam, r.t, r.yard_off, r.yard_state, tf, tfa))
    out = pd.DataFrame(rows, columns=list(_ROW_COLUMNS))
    out["n_contacts"] = len(con)
    return out.astype({"prov": "string", "match": "string", "fam": "string", "yard_state": "string"})


def summarize(rows: pd.DataFrame, n_matches: int) -> tuple[list[str], dict, dict[str, pd.DataFrame]]:
    lines, counts, tables = [f"matches {n_matches} todo {n_matches}"], {}, {}
    for name, g in rows.groupby("match", sort=True):
        lines.append(f"{name} {len(g)} {int(g['n_contacts'].iloc[0])}")
        counts[str(name)] = len(g)
        tables[str(name)] = g[list(_ROW_COLUMNS)].reset_index(drop=True)
    lines.append("DONE")
    return lines, {"matches": int(n_matches), "rows_by_match": counts}, tables


def _report(key, ctx):
    lines, values, tables = summarize(ctx.upstream("matches"), ctx.summary("matches")["n_units"])
    return report("release_check", lines, values, tables=tables)


def _providers(ctx) -> list[str]:
    return [p.strip() for p in str(ctx.params["providers"]).split(",") if p.strip()]


PIPELINE = Pipeline(
    name="release_check",
    module="docs.research.action-time-repair.scripts.release_check",
    params=(
        Param("dataset", str, required=True, help="the stage (scripts/hf_jobs/datasets.toml)"),
        Param("providers", str, required=True, help="comma-separated providers, e.g. skillcorner,idsse"),
    ),
    stages=(
        ItemStage(
            name="matches",
            refs=lambda ctx: stage_refs(ctx, providers=_providers(ctx)),
            key=lambda ref: ref.key,
            load=lambda ref, ctx: (load_stage_unit(ref, ctx), ref.stem),
            work=lambda item, ctx: match_rows(item[0][1], item[0][0], f"{item[1]}.parquet"),
            reduce=concat_rows,
            params=("providers",),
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
