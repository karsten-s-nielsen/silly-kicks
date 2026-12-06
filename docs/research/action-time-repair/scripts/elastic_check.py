"""The ELASTIC alignment of the event times (spec r15 section 4.3), on a stage and the raw idsse events.

Matches: every idsse match of the stage and its first 6 Gradient Sports matches (sorted). Per on-ball action (the
families of `FAM`), each offset is (that measure's time - the action time ``t``):

- ``el_off``: `align_events_to_frames` (default parameters): the time of ``elastic_frame_id``; with
  ``elastic_confidence`` and ``elastic_error_seconds``;
- ``tf79_off``: `detect_ball_contacts` (default parameters): the actor's resolved contact nearest to ``t`` in
  ``[t - 4, t + 4]``;
- ``yard_off``: the release yardstick (`yardstick`, the rule of `release_check`);
- ``cf_off`` (idsse only): the time of the DFL CalculatedFrame of the action's event.

Input: the stage (``--dataset``; frames and actions) and the ``raw_provider`` dataset (``--probe-dataset``; the idsse
events and metadata XML). Output: one ``<match>.parquet`` per match (the columns of `KEEP`), ``elastic_check.out``
(per match: the action count, the aligned count, and the two run times) and ``elastic_check.json``.

    python -m docs.research.action-time-repair.scripts.elastic_check --dataset xshot187 \\
        --probe-dataset raw_provider --run-all --out <dir>
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from scripts._stages import ItemStage, Param, Pipeline, Stage, main

from ._common import FAM, concat_rows, id_key, nearest, raw_file, raw_refs, release_yardstick, report, stage_refs

#: The columns of each per-match output file.
KEEP = ("prov", "match", "action_id", "period_id", "fam", "time_seconds", "elastic_confidence", "elastic_error_seconds",
        "el_off", "tf79_off", "yard_off", "cf_off")  # fmt: skip
_N_GRADIENTSPORTS = 6


def yardstick(actions: pd.DataFrame, frames: pd.DataFrame) -> dict:
    """``{action_id: offset}`` of the actions with a release (`_common.release_yardstick`, state ``ok``)."""
    y = release_yardstick(actions, frames)
    ok = y[y["yard_state"] == "ok"]
    return dict(zip(ok["action_id"], ok["yard_off"], strict=True))


def calculated_frames(events_xml: str, info_xml: str, game: str) -> pd.DataFrame:
    """``(event_id, calculated_frame)`` of every DFL event that carries a CalculatedFrame."""
    from silly_kicks.providers.sportec import parse_dfl_events, parse_dfl_match_info, shape_events_to_native

    info = parse_dfl_match_info(info_xml)
    ev = shape_events_to_native(parse_dfl_events(events_xml, match_info=info, match_id=game.removeprefix("DFL-MAT-")))
    ev = ev[ev["calculated_frame"].notna()]
    return pd.DataFrame(
        {"event_id": ev["event_id"].astype(str).to_numpy(), "calculated_frame": ev["calculated_frame"].astype("int64")}
    )


def frame_times(frames: pd.DataFrame) -> dict:
    """``{(period_id, frame_id): time_seconds}`` of a match's frames."""
    ft = frames[["period_id", "frame_id", "time_seconds"]].drop_duplicates(["period_id", "frame_id"])
    keys = zip(ft["period_id"].astype(int), ft["frame_id"].astype(int), strict=True)
    return dict(zip(keys, ft["time_seconds"].astype(float), strict=True))


def offsets_to(frame_of: dict, ftime: dict, actions: pd.DataFrame) -> np.ndarray:
    """The time of each action's mapped frame (``{event id: frame}``) minus its time; NaN without a mapping."""
    t = [
        ftime.get((int(p), int(frame_of[str(e)])), np.nan) if str(e) in frame_of else np.nan
        for p, e in zip(actions["period_id"], actions["original_event_id"], strict=True)
    ]
    return np.asarray(t, dtype=float) - actions["time_seconds"].to_numpy(dtype=float)


def match_rows(actions: pd.DataFrame, frames: pd.DataFrame, calc: pd.DataFrame | None, name: str) -> pd.DataFrame:
    """The check's rows of one match (``name`` is the match's file name), with its four diagnostics."""
    from silly_kicks.tracking._ball_contact import detect_ball_contacts
    from silly_kicks.tracking._elastic_sync import align_events_to_frames

    provider = name.split("__")[0]
    ftime = frame_times(frames)
    t0 = time.perf_counter()
    aligned = align_events_to_frames(actions, frames)
    t_el = time.perf_counter() - t0
    t0 = time.perf_counter()
    con = detect_ball_contacts(frames)
    t_tf = time.perf_counter() - t0
    con = con[(con["contact_source"].astype(object) != "unresolved") & con["player_id"].notna()].copy()
    con["pid_key"] = id_key(con["player_id"])
    a = actions[actions["type_id"].isin(list(FAM))].copy()
    a["fam"] = a["type_id"].map(FAM)
    a["pid_key"] = id_key(a["player_id"])
    yard = yardstick(a, frames)
    a = a.merge(
        aligned[["action_id", "elastic_frame_id", "elastic_confidence", "elastic_error_seconds"]],
        on="action_id",
        how="left",
    )
    el_t = [
        ftime.get((int(p), int(fr)), np.nan) if pd.notna(fr) else np.nan
        for p, fr in zip(a["period_id"], a["elastic_frame_id"], strict=True)
    ]
    a["el_off"] = np.asarray(el_t, dtype=float) - a["time_seconds"].to_numpy(dtype=float)
    by_actor = {
        (int(p), k): np.sort(g["time_seconds"].to_numpy(dtype=float))
        for (p, k), g in con.groupby(["period_id", "pid_key"])
    }
    a["tf79_off"] = [
        nearest(by_actor.get((int(p), k), np.array([])), float(t)) if pd.notna(t) else np.nan
        for p, k, t in zip(a["period_id"], a["pid_key"], a["time_seconds"], strict=True)
    ]
    a["yard_off"] = a["action_id"].map(yard).astype(float)
    a["cf_off"] = np.nan
    if provider == "idsse" and calc is not None:
        a["cf_off"] = offsets_to(dict(zip(calc["event_id"], calc["calculated_frame"], strict=True)), ftime, a)
    a["prov"], a["match"] = provider, name
    out = a[list(KEEP)].copy()
    out["n_match_actions"], out["n_aligned"], out["elastic_s"], out["tf79_s"] = len(actions), len(aligned), t_el, t_tf
    return out


def _calc_work(item, ctx) -> pd.DataFrame:
    events_xml, info_xml, game = item
    out = calculated_frames(events_xml, info_xml, game)
    out.insert(0, "match", f"idsse__{game}.parquet")
    return out


def calculated_stage(name: str, param: str) -> ItemStage:
    """The CalculatedFrame map of every idsse match of the raw dataset named by ``param`` (shared with `acc_a6_12`)."""
    suffixes = ("_events.xml", "_metadata.xml")
    return ItemStage(
        name=name,
        refs=lambda ctx: raw_refs(ctx, param=param, provider="idsse", suffixes=suffixes, require=suffixes),
        key=lambda ref: ref.key,
        load=lambda ref, ctx: _calc_load_from(ref, ctx, param),
        work=_calc_work,
        reduce=concat_rows,
        uses_dataset=True,
        dataset_param=param,
    )


def _calc_load_from(ref, ctx, param: str):
    from scripts._driver_sources import local_dataset_copy

    return (
        str(local_dataset_copy(raw_file(ctx, ref, "_events.xml", param=param))),
        str(local_dataset_copy(raw_file(ctx, ref, "_metadata.xml", param=param))),
        ref.game,
    )


def load_stage_unit(ref, ctx, param: str = "dataset") -> tuple[pd.DataFrame, pd.DataFrame]:
    """(frames, actions) of one stage unit, each read whole under the read gate."""
    from scripts._driver_sources import dataset_dir, read_dataset_parquet

    root = dataset_dir(ctx.data_root, ctx.params[param])
    frames_file, actions_file = ref.files[:2]
    return read_dataset_parquet(root / frames_file), read_dataset_parquet(root / actions_file)


def _refs(ctx) -> list:
    refs = stage_refs(ctx, providers=("idsse", "gradientsports"))
    return [r for r in refs if r.provider == "idsse"] + [r for r in refs if r.provider == "gradientsports"][
        :_N_GRADIENTSPORTS
    ]


def _match_work(item, ctx) -> pd.DataFrame:
    (frames, actions), stem = item
    calc = ctx.upstream("calculated")
    name = f"{stem}.parquet"
    mine = calc[calc["match"] == name] if len(calc) else None
    return match_rows(actions, frames, mine, name)


def summarize(rows: pd.DataFrame) -> tuple[list[str], dict, dict[str, pd.DataFrame]]:
    lines, per_match, tables = [], {}, {}
    for name, g in rows.groupby("match", sort=True):
        d = g.iloc[0]
        lines.append(
            f"match {name} actions {int(d['n_match_actions'])} aligned {int(d['n_aligned'])} elastic_s "
            f"{d['elastic_s']:.1f} tf79_s {d['tf79_s']:.1f}"
        )
        per_match[str(name)] = {"actions": int(d["n_match_actions"]), "aligned": int(d["n_aligned"]), "rows": len(g)}
        tables[str(name)] = g[list(KEEP)].reset_index(drop=True)
    lines.append("DONE")
    tables["elastic_check.parquet"] = rows[list(KEEP)].reset_index(drop=True)  # every match: a later check's input
    return lines, {"matches": per_match}, tables


def _report(key, ctx):
    lines, values, tables = summarize(ctx.upstream("matches"))
    return report("elastic_check", lines, values, tables=tables)


PIPELINE = Pipeline(
    name="elastic_check",
    module="docs.research.action-time-repair.scripts.elastic_check",
    params=(
        Param("dataset", str, required=True, help="the stage (scripts/hf_jobs/datasets.toml)"),
        Param("probe_dataset", str, required=True, help="the raw_provider dataset (the idsse events and metadata)"),
    ),
    stages=(
        calculated_stage("calculated", "probe_dataset"),
        ItemStage(
            name="matches",
            refs=_refs,
            key=lambda ref: ref.key,
            load=lambda ref, ctx: (load_stage_unit(ref, ctx), ref.stem),
            work=_match_work,
            needs=("calculated",),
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
