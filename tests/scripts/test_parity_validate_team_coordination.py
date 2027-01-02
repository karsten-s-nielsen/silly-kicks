"""ADR-128 W1N1-vs-W2N2 parity for ``scripts.validate_team_coordination`` (toy = two short synthetic matches)."""

from __future__ import annotations

import json

import pytest

from scripts._coordination_params_codegen import render_generated_params
from scripts._parquet_bytes import read_parquet_file
from scripts._toy_corpora import TOY_BUILDERS, TOY_PARAMS
from scripts.hf_jobs.registry import DRIVERS
from tests.scripts._parity import artifact, fanned_jobs, outputs, plan, run_fanned, run_serial

MODULE = "scripts.validate_team_coordination"


@pytest.mark.slow  # slow: two full runs of the pipeline as subprocesses (ADR-023)
def test_w1n1_equals_w2n2(tmp_path):
    data, args = TOY_BUILDERS[MODULE](tmp_path / "data"), list(TOY_PARAMS[MODULE])
    empty = {p.stem: int(read_parquet_file(p)["x"].isna().sum()) for p in data.glob("toycoord/shards/*/*.parquet")}
    assert empty == {"idsse__100": 1, "skillcorner__100": 0}  # a player on the pitch with no position (ADR-148)
    run_serial(MODULE, tmp_path / "s1", data, args, tmp_path / "o1")
    run_fanned(MODULE, tmp_path / "s2", data, args, tmp_path / "o2")
    assert outputs(tmp_path / "s1") == outputs(tmp_path / "s2")
    assert artifact(tmp_path / "o1") == artifact(tmp_path / "o2")
    assert set(artifact(tmp_path / "o1")) == set(DRIVERS["validate_team_coordination"].outputs)
    gens = {s["name"]: s["generation"] for s in plan(MODULE, tmp_path / "s2", data, args)["stages"]}
    assert all(fanned_jobs(tmp_path / "s2", gens[name]) == 2 for name in ("cutoffs", "signals", "metrics", "numerics"))
    report = json.loads((tmp_path / "o1" / "numerics_noflip.json").read_text(encoding="utf-8"))
    assert report["no_flip"] is True and report["n_matches"] == 2, report
    percentiles = [row for row in report["by_column"] if row["column"].endswith("_percentile")]
    assert sum(row["n_compared"] for row in percentiles) > 0  # non-vacuity: surrogate percentiles were compared
    assert report["input_contract"]["n_surrogates"] == 19
    assert report["population"]["metrics"] == {"idsse": 1, "skillcorner": 1}
    derivation, module = json.loads((tmp_path / "o1" / "derivation.json").read_text(encoding="utf-8")), {}
    exec(render_generated_params(derivation), module)  # noqa: S102 -- the parameter module that this run gives
    assert module["BASE_COORDINATION_PARAMS"] == derivation["pooled"]
    assert module["PROVIDER_COORDINATION_PARAMS"] == derivation["providers"]
