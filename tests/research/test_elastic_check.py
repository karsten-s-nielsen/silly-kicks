"""`elastic_check` (spec r15 section 4.3): the ELASTIC alignment of the event times, against the contact detector,
the release yardstick and (idsse) the DFL CalculatedFrame of each event.

Per on-ball action, each offset is (that measure's time - the action time): ``el_off`` (the ELASTIC frame),
``tf79_off`` (the actor's resolved contact nearest within 4 s), ``yard_off`` (the release yardstick) and ``cf_off``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.research._atr_fixtures import atr, elastic_slice_stage, idsse_raw, run, write_raw, write_stage

M = atr("elastic_check")
STEM = "idsse__DFL-MAT-J03WMX"


def test_calculated_frames_are_read_from_the_raw_events_xml(tmp_path):
    raw = idsse_raw({"18226500000006": 12345})
    (tmp_path / "e.xml").write_bytes(raw["_events.xml"])
    (tmp_path / "m.xml").write_bytes(raw["_metadata.xml"])
    cf = M.calculated_frames(str(tmp_path / "e.xml"), str(tmp_path / "m.xml"), "DFL-MAT-J03WMX")
    assert dict(zip(cf["event_id"], cf["calculated_frame"], strict=True)) == {"18226500000006": 12345}


def test_the_yardstick_is_the_release_nearest_the_action_time():
    t = np.round(np.arange(0, 10, 0.1), 2)
    ball_x = np.where(t <= 4.9, 0.5, 3.5 + 4.0 * (t - 5.0))  # at the player's feet until 4.9 s, then away fast
    ball = pd.DataFrame({"period_id": 1, "time_seconds": t, "x": ball_x, "y": 0.0, "is_ball": True, "player_id": None})
    player = pd.DataFrame({"period_id": 1, "time_seconds": t, "x": 0.0, "y": 0.0, "is_ball": False, "player_id": 7})
    frames = pd.concat([ball, player], ignore_index=True)
    actions = pd.DataFrame({"action_id": [1], "period_id": [1], "time_seconds": [5.2], "player_id": [7]})
    actions["pid_key"] = M.id_key(actions["player_id"])
    assert M.yardstick(actions, frames) == {1: pytest.approx(4.9 - 5.2)}


def test_the_pipeline_on_the_elastic_slice(tmp_path):
    data = tmp_path / "data"
    write_stage(data / "stage", {STEM: elastic_slice_stage()})
    write_raw(data / "raw", {("idsse", "DFL-MAT-J03WMX"): idsse_raw()})
    out = run("elastic_check", tmp_path, data, ["--dataset", "stage", "--probe-dataset", "raw"])
    rows = pd.read_parquet(out / f"{STEM}.parquet")
    assert list(rows.columns) == list(M.KEEP)
    actions = elastic_slice_stage()[1]
    assert len(rows) == int(actions["type_id"].isin(list(M.FAM)).sum())
    assert rows["el_off"].notna().mean() > 0.9  # ELASTIC aligns the oracle slice
    text = (out / "elastic_check.out").read_text(encoding="utf-8")
    assert text.startswith(f"match {STEM}.parquet actions {len(actions)} aligned ") and text.rstrip().endswith("DONE")
    combined = pd.read_parquet(
        out / "elastic_check.parquet"
    )  # one table of every match: a later check's campaign input
    assert len(combined) == sum(len(pd.read_parquet(f)) for f in out.glob("*__*.parquet"))
