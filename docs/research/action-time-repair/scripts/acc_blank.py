"""Acceptance: the blank frame features (spec r15 section 8), on a stage.

Runs `run_tracking_features` with its default families on each match of the stage that has an unmeasured row
(``time_source`` ``placeholder`` or ``order_only``); a match with none is listed with the count 0 and the producer is
not run on it (its frames are not read). Per added column, the unmeasured rows whose value is not missing are counted
(0 for every family column). The pointer columns are checked by value (``frame_id`` ``<NA>``, ``n_candidate_frames``
0, the others missing); the two keeper-identity columns keep their value (reported, not counted). Each column's dtype
is listed. The xT model is fitted once on every match's actions; ``xg_column`` is a stand-in on shots (the check is
the blanking, not the value).

Input: the stage (``--dataset``: actions, frames, ``home_teams.json``). Output: ``acc_blank.out`` and
``acc_blank.json``.

    python -m docs.research.action-time-repair.scripts.acc_blank --dataset <stage> --run-all --out <dir>
"""

from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pandas as pd

from scripts._stages import ItemStage, Param, Pipeline, Stage, main

from ._common import dataset_path, report, stage_refs

_IDENTITY = ("defending_gk_player_id", "defending_gk_team_id")


def _shots() -> list[int]:
    from silly_kicks.spadl import config as spadlconfig

    return [spadlconfig.actiontype_id[t] for t in ("shot", "shot_freekick", "shot_penalty")]


def fit_xt(actions: list[pd.DataFrame]):
    from silly_kicks.xthreat import ExpectedThreat

    return ExpectedThreat().fit(pd.concat(actions, ignore_index=True))


def match_result(actions: pd.DataFrame, frames: pd.DataFrame | None, name: str, *, home, xt) -> dict:
    """The blank counts of one match (``frames`` is read only when the match has an unmeasured row)."""
    from silly_kicks.spadl.schema import is_time_unmeasured
    from silly_kicks.tracking import derive_team_in_possession, infer_ball_carrier, run_tracking_features

    if not np.asarray(is_time_unmeasured(actions), dtype=bool).any():
        return {"match": name, "n_unmeasured": 0, "families_run": [], "skipped": "producer not run: no unmeasured row",
                "cols": {}}  # fmt: skip
    a = actions.copy()
    a["xg_trial"] = np.where(a["type_id"].isin(_shots()), 0.1, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fr = derive_team_in_possession(frames, infer_ball_carrier(frames))  # add_das needs team_in_possession
        out, rep = run_tracking_features(a, fr, home_team_id=home, xt=xt, xg_column="xg_trial")
    um = pd.Series(is_time_unmeasured(out), index=out.index).to_numpy(bool)
    cols = {}
    for c in [c for c in out.columns if c not in a.columns]:
        col = out.loc[um, c]
        if c == "n_candidate_frames":
            bad = int((col.fillna(-1) != 0).sum())
        elif c in _IDENTITY:
            bad = 0  # keeps its value; reported, not counted
        else:
            bad = int(col.notna().sum())
        cols[c] = (str(out[c].dtype), bad)
    return {
        "match": name,
        "n_unmeasured": int(um.sum()),
        "families_run": sorted(f for f, s in rep.family_status.items() if s == "ran"),
        "skipped": {f: s for f, s in rep.family_status.items() if s != "ran"},
        "cols": cols,
    }


def _xt_work(key, ctx):
    from scripts._driver_sources import read_dataset_parquet

    acts = [read_dataset_parquet(dataset_path(ctx, r.files[1], param="dataset")) for r in stage_refs(ctx)]
    return fit_xt(acts).to_dict()


def _xt_files(ctx) -> list[str]:
    return [r.files[1] for r in stage_refs(ctx)]


def _match_work(ref, ctx) -> pd.DataFrame:
    import json

    from scripts._driver_sources import home_teams, read_dataset_parquet
    from silly_kicks.spadl.schema import is_time_unmeasured
    from silly_kicks.xthreat import ExpectedThreat

    actions = read_dataset_parquet(dataset_path(ctx, ref.files[1], param="dataset"))
    frames = None
    home = None
    xt = None
    if np.asarray(is_time_unmeasured(actions), dtype=bool).any():
        frames = read_dataset_parquet(dataset_path(ctx, ref.files[0], param="dataset"))
        homes = home_teams(ctx.data_root, ctx.params["dataset"])
        game = str(actions["game_id"].iloc[0])
        home = homes.get(game, homes.get(ref.game.removeprefix("DFL-MAT-")))
        xt = ExpectedThreat.from_dict(ctx.upstream("xt"))
    r = match_result(actions, frames, f"{ref.stem}.parquet", home=home, xt=xt)
    return pd.DataFrame([{"match": r["match"], "result": json.dumps(r, sort_keys=True)}])


def summarize(rows: pd.DataFrame) -> tuple[list[str], dict]:
    import json

    lines, total, dtypes, per_match = [], 0, {}, {}
    for r in (json.loads(s) for s in rows.sort_values("match")["result"]):
        bad = {c: v[1] for c, v in r["cols"].items() if v[1]}
        total += sum(bad.values())
        for c, (dt, _b) in r["cols"].items():
            dtypes.setdefault(c, set()).add(dt)
        per_match[r["match"]] = r
        lines.append(
            f"BLANK {r['match']} unmeasured rows {r['n_unmeasured']} added cols {len(r['cols'])} families ran "
            f"{len(r['families_run'])} skipped {r['skipped']} non-missing on unmeasured rows: {bad or 0}"
        )
    lines.append(f"BLANK total non-missing family/pointer values on unmeasured rows (must 0): {total}")
    lines += [f"DTYPE {c} {sorted(dtypes[c])}" for c in sorted(dtypes)]
    return lines, {"total": total, "matches": per_match, "dtypes": {c: sorted(v) for c, v in sorted(dtypes.items())}}


def _report(key, ctx):
    lines, values = summarize(ctx.upstream("matches"))
    return report("acc_blank", lines, values)


PIPELINE = Pipeline(
    name="acc_blank",
    module="docs.research.action-time-repair.scripts.acc_blank",
    params=(Param("dataset", str, required=True, help="the stage (scripts/hf_jobs/datasets.toml)"),),
    stages=(
        Stage(
            name="xt",
            units=lambda ctx: ["only"],
            work=_xt_work,
            reduce=lambda r, ctx: r["only"],
            uses_dataset=True,
            dataset_files=_xt_files,
        ),
        ItemStage(
            name="matches",
            refs=lambda ctx: [dataclasses.replace(r, files=(*r.files, "home_teams.json")) for r in stage_refs(ctx)],
            key=lambda ref: ref.key,
            load=lambda ref, ctx: ref,
            work=_match_work,
            needs=("xt",),
            reduce=lambda r, ctx: pd.concat([r[k] for k in sorted(r)], ignore_index=True) if r else pd.DataFrame(),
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
