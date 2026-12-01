"""ADR-128 W1N1-vs-W2N2 parity for `build_xtgk_cohort`: the staged toy tracking corpus and the declared toy train_xg
run (its geometric model and its tracking listing).

Non-vacuity: the cohort units ran in two jobs (`fanned_jobs`), and the cohort holds every toy unit's rows with an xG on
its shots."""

from __future__ import annotations

import io
import json
import os

import pandas as pd

from scripts._toy_corpora import TOY_PARAMS, toy_session
from tests.scripts._parity import artifact, fanned_jobs, outputs, plan, run_fanned, run_serial

MODULE = "scripts.build_xtgk_cohort"


def test_w1n1_equals_w2n2(tmp_path):
    args = list(TOY_PARAMS[MODULE])
    with toy_session(MODULE, tmp_path / "data") as (data, extra):
        env = {**os.environ, **extra}
        run_serial(MODULE, tmp_path / "s1", data, args, tmp_path / "o1", env=env)
        run_fanned(MODULE, tmp_path / "s2", data, args, tmp_path / "o2", env=env)
        gens = {s["name"]: s["generation"] for s in plan(MODULE, tmp_path / "s2", data, args, env=env)["stages"]}
    assert outputs(tmp_path / "s1") == outputs(tmp_path / "s2")
    assert artifact(tmp_path / "o1") == artifact(tmp_path / "o2")
    assert set(artifact(tmp_path / "o1")) == {"cohort.parquet", "manifest.json"}
    assert fanned_jobs(tmp_path / "s2", gens["cohort"]) == 2
    cohort = pd.read_parquet(io.BytesIO((tmp_path / "o1" / "cohort.parquet").read_bytes()))
    manifest = json.loads((tmp_path / "o1" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["n_matches"] == 2 and manifest["xg_model"]["run_key"] == "toy-train-xg"
    assert manifest["shots"]["n_shots"] > 0 and manifest["shots"]["n_shots_without_xg"] == 0
    assert len(cohort) == manifest["n_rows"]
