"""`release_check` (spec r15 sections 4.4 and 4.6): the ball's release after an on-ball action, on a stage.

Per on-ball action: ``yard_off``, the release yardstick (the ball within 2 m of the actor, then more than 3 m away
inside the next second; the release nearest to t in [t - 4, t + 4]) with its state; ``tf79_off``, the actor's
resolved contact nearest to t; ``tf79_any_off``, any resolved contact."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from tests.research._atr_fixtures import atr, frames, run, write_stage

M = atr("release_check")


def _match(n: int = 100):
    f = np.arange(n)
    t = f / 10.0
    ball_x = np.where(t <= 4.9, 0.5, 3.5 + 4.0 * (t - 5.0))
    fr = frames(f, ball_x, np.zeros(n), {7: (1, np.zeros(n), np.zeros(n))})
    actions = pd.DataFrame(
        {
            "action_id": [0, 1, 2],
            "period_id": [1, 1, 1],
            "type_id": [0, 0, 7],  # two passes and a non-family action (a tackle)
            "time_seconds": [5.2, 9.0, 3.0],
            "player_id": [7, 99, 7],  # player 99 has no track
        }
    )
    return fr, actions


def test_the_yardstick_states():
    fr, actions = _match()
    rows = M.match_rows(actions, fr, "skillcorner__1.parquet")
    assert rows["yard_state"].tolist() == ["ok", "no_player"]
    assert rows["yard_off"].iloc[0] == pytest.approx(4.9 - 5.2)
    few = M.match_rows(actions, _match(40)[0], "skillcorner__1.parquet")  # fewer than 50 ball frames in the period
    assert set(few["yard_state"]) == {"no_ball_period"} and few["tf79_off"].isna().all()


def test_the_pipeline_reads_only_the_named_providers(tmp_path):
    fr, actions = _match()
    data = tmp_path / "data"
    write_stage(data / "stage", {"skillcorner__1": (fr, actions), "idsse__X": (fr, actions)})
    out = run("release_check", tmp_path, data, ["--dataset", "stage", "--providers", "skillcorner"])
    assert pd.read_parquet(out / "skillcorner__1.parquet")["yard_state"].tolist() == ["ok", "no_player"]
    assert not (out / "idsse__X.parquet").exists()
    values = json.loads((out / "release_check.json").read_text(encoding="utf-8"))
    assert values["matches"] == 1 and values["rows_by_match"] == {"skillcorner__1.parquet": 2}
