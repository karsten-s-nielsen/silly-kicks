"""ADR-128 W1N1-vs-W2N2 parity for `validate_xg`: the xG trainer's toy (four open-data releases and the staged tracking
corpus) and two declared toy train_xg runs (the fit and its re-fit).

Non-vacuity: the held-out units ran in two jobs (`fanned_jobs`), and the report scores the held-out open data and the
tracking shots of both variants."""

from __future__ import annotations

import json
import os

import pytest

pytest.importorskip("statsbombpy")

from scripts._toy_corpora import TOY_PARAMS, toy_session
from tests.scripts._parity import artifact, fanned_jobs, outputs, plan, run_fanned, run_serial

MODULE = "scripts.validate_xg"


@pytest.mark.slow  # slow: four held-out open-data matches and the tracking units, both variants, run twice (ADR-023)
def test_w1n1_equals_w2n2(tmp_path):
    args = list(TOY_PARAMS[MODULE])
    with toy_session(MODULE, tmp_path / "data") as (data, extra):
        env = {**os.environ, **extra}
        run_serial(MODULE, tmp_path / "s1", data, args, tmp_path / "o1", env=env)
        run_fanned(MODULE, tmp_path / "s2", data, args, tmp_path / "o2", env=env)
        gens = {s["name"]: s["generation"] for s in plan(MODULE, tmp_path / "s2", data, args, env=env)["stages"]}
    assert outputs(tmp_path / "s1") == outputs(tmp_path / "s2")
    assert artifact(tmp_path / "o1") == artifact(tmp_path / "o2") != {}
    metrics = json.loads((tmp_path / "o1" / "metrics.json").read_text(encoding="utf-8"))
    assert set(metrics["gates"]) == {"geometric", "shot_context"} and metrics["reproduction"]["passes"]
    groups = metrics["open_data"]["p_geometric"]
    assert {"men_recent", "women"} <= set(groups) and groups["men_recent"]["n"] > 0
    assert metrics["providers"]["geometric"]["gradientsports"]["all"]["n"] > 0
    assert [(d["match_id"], d["match_date"], [u["stem"] for u in d["units"]]) for d in metrics["same_date"]] == [
        ("910014", "2021-01-23", ["gradientsports__9002"])  # printed with the date and both sides' names
    ]
    assert set(metrics["flag_coverage"]) >= {"gradientsports", "statsbomb_heldout"} and metrics["frame_gap"]
    gs_cov, gs_all = (
        metrics["flag_coverage"]["gradientsports"],
        metrics["providers"]["geometric"]["gradientsports"]["all"],
    )
    assert gs_cov["n_penalty"] > 0 and gs_all["n"] + gs_all["n_unscored"] == gs_cov["n_shots"] - gs_cov["n_penalty"]
    assert metrics["units_without_meta"] == []  # printed even when empty
    assert fanned_jobs(tmp_path / "s2", gens["heldout"]) == 2
