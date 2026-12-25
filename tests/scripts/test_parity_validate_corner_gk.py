"""ADR-128 W1N1-vs-W2N2 parity for ``scripts.validate_corner_gk`` (toy = the corner toy with its extra inputs)."""

from __future__ import annotations

import json

import pytest

from scripts._stages import main as stages_main
from scripts._toy_corpora import TOY_BUILDERS, TOY_PARAMS
from scripts.validate_corner_gk import PIPELINE
from tests.scripts._parity import artifact, fanned_jobs, outputs, plan, run_fanned, run_serial

MODULE = "scripts.validate_corner_gk"


@pytest.mark.slow  # slow: measured 278 s on a Windows PC with two threads (ADR-023)
def test_w1n1_equals_w2n2(tmp_path):
    data, args = TOY_BUILDERS[MODULE](tmp_path / "data"), list(TOY_PARAMS[MODULE])
    run_serial(MODULE, tmp_path / "s1", data, args, tmp_path / "o1")
    run_fanned(MODULE, tmp_path / "s2", data, args, tmp_path / "o2")
    assert outputs(tmp_path / "s1") == outputs(tmp_path / "s2")
    assert artifact(tmp_path / "o1") == artifact(tmp_path / "o2")
    assert set(artifact(tmp_path / "o1")) == {"metrics.json"}
    gens = {s["name"]: s["generation"] for s in plan(MODULE, tmp_path / "s2", data, args)["stages"]}
    assert fanned_jobs(tmp_path / "s2", gens["match"]) == 2
    # non-vacuity: the extra inputs give SkillCorner its first touch, and StatsBomb its keepers
    verdicts = json.loads((tmp_path / "o1" / "metrics.json").read_text(encoding="utf-8"))["verdicts"]
    assert verdicts["skillcorner"]["all_readings"]["gk_change_depth_m"]["n_readings"] > 0
    assert verdicts["statsbomb"]["n_corners_with_no_keeper"] == 0
    assert verdicts["gradientsports"]["n_matches"] == 1  # from the second dataset


def test_a_run_with_no_second_dataset_is_refused(tmp_path, capsys):
    with pytest.raises(SystemExit):
        stages_main(PIPELINE, ["--plan", "--store", str(tmp_path), "--dataset", "corners"])
    assert "--pool-dataset" in capsys.readouterr().err
