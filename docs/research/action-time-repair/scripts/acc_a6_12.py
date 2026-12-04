"""Acceptance: the idsse action times of a repaired stage (spec r15 sections 4.3 and 8), the idsse matches.

Reuses the measures of `elastic_check` (the release yardstick and the DFL CalculatedFrame map):

- Shots: of the shots with a CalculatedFrame, the share whose repaired ``time_seconds`` is within 0.5 s of it (limit
  0.93, on the 155 shots of the record).
- Families: per family, the share of rows with ``time_source == "elastic"`` (limit: the investigation's share less
  0.02) and, of the elastic rows with a release, the share within 0.5 s of it (limit: the investigation's share less
  0.02). The yardstick is centred on the PROVIDER time, which the stage before the repair holds (keyed on
  ``original_event_id``; idsse ids are unique).

Input: the repaired stage (``--dataset``), the stage before the repair (``--probe-dataset``; its actions only) and
the ``raw_provider`` dataset (``--pool-dataset``; the idsse events and metadata XML). Output: ``acc_a6_12.out`` and
``acc_a6_12.json``.

    python -m docs.research.action-time-repair.scripts.acc_a6_12 --dataset <repaired stage> \\
        --probe-dataset <stage before the repair> --pool-dataset raw_provider --run-all --out <dir>
"""

from __future__ import annotations

import dataclasses

import pandas as pd

from scripts._stages import ItemStage, Param, Pipeline, Stage, main

from ._common import FAM, concat_rows, dataset_path, id_key, report, stage_refs
from .elastic_check import calculated_stage, frame_times, load_stage_unit, offsets_to, yardstick

#: The investigation on the f5fc2e2b stage (the elastic_check rows): (elastic share, release agreement) per family.
BASE = {
    "shot": (0.988, 0.938), "pass": (0.995, 0.961), "cross": (0.991, 0.991), "corner": (0.860, 1.000),
    "freekick": (0.924, 0.987), "throw_in": (0.951, 0.941), "goalkick": (0.896, 0.975), "clearance": (0.994, 0.972),
}  # fmt: skip
_N_SHOTS, _SHOT_LIMIT = 155, 0.93


def match_rows(actions: pd.DataFrame, frames: pd.DataFrame, provider_time: dict, calc: dict, name: str) -> pd.DataFrame:
    """The on-ball rows of one match with their release offset (from the provider time) and CalculatedFrame offset."""
    a = actions[actions["type_id"].isin(list(FAM))].copy()
    a["fam"] = a["type_id"].map(FAM)
    a["pid_key"] = id_key(a["player_id"])
    t_old = a["original_event_id"].astype(str).map(provider_time).astype(float)
    yard = yardstick(a.assign(time_seconds=t_old.to_numpy(dtype=float)), frames)
    a["yard_off"] = t_old + a["action_id"].map(yard).astype(float) - a["time_seconds"]
    a["cf_off"] = offsets_to(calc, frame_times(frames), a)
    a["has_cf"] = [str(e) in calc for e in a["original_event_id"]]
    a["match"] = name
    out = a[["match", "action_id", "fam", "time_source", "yard_off", "cf_off", "has_cf"]].copy()
    out["time_source"] = out["time_source"].astype("string")
    return out


def summarize(d: pd.DataFrame, *, n_matches: int) -> tuple[list[str], dict]:
    shots = d[(d["fam"] == "shot") & d["has_cf"]]
    within = float((shots["cf_off"].abs() <= 0.5).mean()) if len(shots) else float("nan")
    shot_ok = len(shots) == _N_SHOTS and within >= _SHOT_LIMIT
    ts = {str(k): int(v) for k, v in d["time_source"].value_counts().items()}
    lines = [
        f"idsse matches {n_matches}, on-ball rows {len(d)}, time_source {ts}",
        f"shots with CalculatedFrame: n {len(shots)}; within 0.5 s {within:.3f} (limit {_SHOT_LIMIT}) "
        f"{'PASS' if shot_ok else 'STOP'}",
    ]
    families, ok_all = {}, True
    for fam, (found0, yard0) in BASE.items():
        g = d[d["fam"] == fam]
        el = g[g["time_source"] == "elastic"]
        share = len(el) / len(g) if len(g) else float("nan")
        y = el[el["yard_off"].notna()]
        agree = float((y["yard_off"].abs() <= 0.5).mean()) if len(y) else float("nan")
        ok = bool(share >= found0 - 0.02 and agree >= yard0 - 0.02)
        ok_all &= ok
        families[fam] = {
            "n": len(g),
            "elastic": share,
            "yard_n": len(y),
            "agree": agree,
            "verdict": "PASS" if ok else "STOP",
        }
        lines.append(
            f"elastic share {fam:10s} n {len(g):5d} elastic {share:.3f} (limit {found0 - 0.02:.3f}) | "
            f"yard n {len(y):5d} agree {agree:.3f} (limit {yard0 - 0.02:.3f}) {'PASS' if ok else 'STOP'}"
        )
    lines.append(f"elastic share and release agreement, all families {'PASS' if ok_all else 'STOP'}")
    values = {
        "idsse_matches": int(n_matches),
        "on_ball_rows": len(d),
        "time_source": ts,
        "shots_with_cf": len(shots),
        "shots_within_0_5s": within,
        "shot_verdict": "PASS" if shot_ok else "STOP",
        "families": families,
        "all_families": "PASS" if ok_all else "STOP",
    }
    return lines, values


def _old_refs(ctx) -> list:
    """The pre-repair stage's idsse units, reading their actions file only."""
    return [
        dataclasses.replace(r, files=(r.files[1],))
        for r in stage_refs(ctx, param="probe_dataset", providers=("idsse",))
    ]


def _old_work(item, ctx) -> pd.DataFrame:
    from scripts._driver_sources import read_dataset_parquet

    ref = item
    old = read_dataset_parquet(dataset_path(ctx, ref.files[0], param="probe_dataset"))
    return pd.DataFrame(
        {
            "match": f"{ref.stem}.parquet",
            "original_event_id": old["original_event_id"].astype(str).to_numpy(),
            "time_seconds": old["time_seconds"].astype(float).to_numpy(),
        }
    )


def _match_work(item, ctx) -> pd.DataFrame:
    (frames, actions), stem = item
    name = f"{stem}.parquet"
    calc, old = ctx.upstream("calculated"), ctx.upstream("old_times")
    mine_c = calc[calc["match"] == name] if len(calc) else calc
    mine_o = old[old["match"] == name] if len(old) else old
    return match_rows(
        actions,
        frames,
        dict(zip(mine_o.get("original_event_id", []), mine_o.get("time_seconds", []), strict=True)),
        dict(zip(mine_c.get("event_id", []), mine_c.get("calculated_frame", []), strict=True)),
        name,
    )


def _report(key, ctx):
    lines, values = summarize(ctx.upstream("matches"), n_matches=ctx.summary("matches")["n_units"])
    return report("acc_a6_12", lines, values)


PIPELINE = Pipeline(
    name="acc_a6_12",
    module="docs.research.action-time-repair.scripts.acc_a6_12",
    params=(
        Param("dataset", str, required=True, help="the repaired stage (scripts/hf_jobs/datasets.toml)"),
        Param("probe_dataset", str, required=True, help="the stage before the repair (its provider times)"),
        Param("pool_dataset", str, required=True, help="the raw_provider dataset (the idsse events and metadata)"),
    ),
    stages=(
        calculated_stage("calculated", "pool_dataset"),
        ItemStage(
            name="old_times",
            refs=_old_refs,
            key=lambda ref: ref.key,
            load=lambda ref, ctx: ref,
            work=_old_work,
            reduce=concat_rows,
            uses_dataset=True,
            dataset_param="probe_dataset",
        ),
        ItemStage(
            name="matches",
            refs=lambda ctx: stage_refs(ctx, providers=("idsse",)),
            key=lambda ref: ref.key,
            load=lambda ref, ctx: (load_stage_unit(ref, ctx), ref.stem),
            work=_match_work,
            needs=("calculated", "old_times"),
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
