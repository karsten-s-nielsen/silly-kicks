"""`kick_rule_compare` (spec r15 section 4.4): the library kick rule against the measured rule, on the Gradient
Sports corners of a stage, each in the bracket [t - 2 s, t + 4 s] around the provider corner time t."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from tests.research._atr_fixtures import atr, frames, run, write_stage

M = atr("kick_rule_compare")


def _match():
    f = np.arange(0, 200)
    t = f / 10.0
    x = np.where(t < 5.0, 50.0, np.where(t < 6.0, 0.5, 0.5 + 3.0 * (f - 59)))  # at rest at a flag 5.0-5.9 s, kicked
    y = np.where(t < 5.0, 30.0, 0.5)
    fr = frames(f, x, y, {7: (1, np.full(len(f), 1.0), np.full(len(f), 1.0))}, provider="gradientsports")
    actions = pd.DataFrame(
        {"game_id": 1, "action_id": [0, 1], "period_id": 1, "type_id": [5, 0], "time_seconds": [6.0, 9.0], "team_id": 1}
    )
    return fr, actions


def test_both_rules_find_the_kick_of_a_corner_at_rest():
    fr, actions = _match()
    (r,) = M.match_rows(actions, fr, "gradientsports__1.parquet").to_dict("records")
    assert r["t"] == 6.0 and r["t_script"] == pytest.approx(5.9)
    assert np.isfinite(r["t_lib"]) and abs(r["t_lib"] - r["t_script"]) <= 0.5


def test_the_pipeline_reads_the_gradientsports_corners(tmp_path):
    data = tmp_path / "data"
    fr, actions = _match()
    write_stage(data / "stage", {"gradientsports__1": (fr, actions), "idsse__X": (fr, actions)})
    out = run("kick_rule_compare", tmp_path, data, ["--dataset", "stage"])
    values = json.loads((out / "kick_rule_compare.json").read_text(encoding="utf-8"))
    assert (values["gs_matches"], values["corners"], values["found_script"]) == (1, 1, 1)
    assert (out / "kick_rule_compare.out").read_text(encoding="utf-8").startswith("GS matches 1, corners 1")
