"""`acc_a6_12` (spec r15 sections 4.3 and 8): the idsse action times of a repaired stage against the DFL
CalculatedFrame and the release yardstick.

Shots: of the shots with a CalculatedFrame, the share whose repaired time is within 0.5 s of it (limit 0.93, on 155
shots). Families: per family, the share of rows with ``time_source == "elastic"`` and, of those with a release, the
share within 0.5 s of it; each against the investigation's value less 0.02. The yardstick is centred on the provider
time of the stage before the repair (keyed on ``original_event_id``)."""

from __future__ import annotations

import json

import numpy as np

from tests.research._atr_fixtures import atr, elastic_slice_stage, idsse_raw, run, write_raw, write_stage

M = atr("acc_a6_12")
STEM = "idsse__DFL-MAT-J03WMX"
_SHOT_EVENT = "18226500000006"


def _stages():
    frames, repaired = elastic_slice_stage()
    shot = repaired.index[repaired["type_id"] == 11][0]
    repaired.loc[shot, "original_event_id"] = _SHOT_EVENT
    first_pass = repaired.index[repaired["type_id"] == 0][0]
    repaired["time_source"] = repaired["time_source"].astype(object)
    repaired.loc[first_pass, "time_source"] = "event"
    repaired["time_source"] = repaired["time_source"].astype("string")
    old = repaired[["original_event_id", "time_seconds"]].assign(time_seconds=repaired["time_seconds"] + 0.2)
    shot_t = float(repaired["time_seconds"].to_numpy(dtype=float)[repaired.index == shot][0])
    near = int(np.nanargmin(np.abs(frames["time_seconds"].to_numpy(dtype=float) - (shot_t + 0.1))))
    return frames, repaired, old, int(frames["frame_id"].to_numpy()[near])


def test_the_shot_and_family_measures():
    frames, repaired, old, shot_frame = _stages()
    provider_time = dict(zip(old["original_event_id"], old["time_seconds"], strict=True))
    rows = M.match_rows(repaired, frames, provider_time, {_SHOT_EVENT: shot_frame}, f"{STEM}.parquet")
    shots = rows[(rows["fam"] == "shot") & rows["has_cf"]]
    assert len(shots) == 1 and abs(float(shots["cf_off"].iloc[0]) - 0.1) < 0.05
    lines, values = M.summarize(rows, n_matches=1)
    passes = values["families"]["pass"]
    assert passes["n"] == int((repaired["type_id"] == 0).sum()) and passes["elastic"] < 1.0
    assert values["shots_with_cf"] == 1 and values["shot_verdict"] == "STOP"  # 1 shot, not the 155 of the record
    assert lines[1].startswith("shots with CalculatedFrame: n 1; within 0.5 s 1.000 (limit 0.93) STOP")


def test_the_pipeline_reads_the_three_datasets(tmp_path):
    frames, repaired, old, shot_frame = _stages()
    data = tmp_path / "data"
    write_stage(data / "new", {STEM: (frames, repaired)})
    write_stage(data / "old", {STEM: (frames, repaired.assign(time_seconds=old["time_seconds"]))})
    write_raw(data / "raw", {("idsse", "DFL-MAT-J03WMX"): idsse_raw({_SHOT_EVENT: shot_frame})})
    out = run("acc_a6_12", tmp_path, data, ["--dataset", "new", "--probe-dataset", "old", "--pool-dataset", "raw"])
    values = json.loads((out / "acc_a6_12.json").read_text(encoding="utf-8"))
    assert values["idsse_matches"] == 1 and values["shots_with_cf"] == 1
    n_on_ball = int(repaired["type_id"].isin(list(M.FAM)).sum())  # the counts are of the on-ball rows
    assert values["time_source"] == {"elastic": n_on_ball - 1, "event": 1}
    text = (out / "acc_a6_12.out").read_text(encoding="utf-8")
    assert text.startswith("idsse matches 1, on-ball rows ") and "all families" in text
