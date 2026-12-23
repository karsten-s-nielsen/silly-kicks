"""ADR-128 W1N1-vs-W2N2 parity for `train_xcross_attempt`, both arm shapes.

``single`` = one ``sc_extended`` arm, as the campaign job has it (one 4-trial study); ``paired`` = the two-arm
payload. Every stage output (incl. the held-out probe cohort and the comparison cohort) and the bundle are
byte-identical.
Non-vacuity: the extract stage completes out of key order inside a job (the heavy first game), and inside a
study unit the InnerPool completes a trial's folds out of key order.
"""

from __future__ import annotations

import pytest

from scripts._toy_corpora import build_xcross_corpus, build_xcross_probe_corpus, xshot_arms
from tests.scripts._parity import (
    artifact,
    completion_out_of_order,
    inner_out_of_order,
    outputs,
    plan,
    run_fanned,
    run_serial,
)
from tests.scripts._refit_way import assert_adoptable

pytest.importorskip("xgboost")
pytest.importorskip("ruthless")

MODULE = "scripts.train_xcross_attempt"


@pytest.mark.slow  # slow: measured 365 s (single) + 416 s (paired) on the Windows dev box (ADR-023)
@pytest.mark.parametrize("paired", [False, True], ids=["single", "paired"])
def test_w1n1_equals_w2n2(tmp_path, paired):
    data = tmp_path / "data"
    # Heavier than the default: this match must end last, also when a busy machine starts the second worker late.
    # Not each weight works: at 360 both Gradient Sports matches share one fold, and the trainer's gate refuses the toy.
    build_xcross_corpus(data / "toyxc", heavy_episodes=400)
    build_xcross_probe_corpus(data / "toyxcprobe")
    arms = xshot_arms(data / "toyxc", paired=paired)
    args = [
        "--dataset",
        "toyxc",
        "--probe-dataset",
        "toyxcprobe",
        "--arms-json",
        arms if paired else arms.replace("public", "sc_extended"),
        "--n-trials",
        "4",
    ]
    run_serial(MODULE, tmp_path / "s1", data, args, tmp_path / "o1")
    run_fanned(MODULE, tmp_path / "s2", data, args, tmp_path / "o2")
    assert outputs(tmp_path / "s1") == outputs(tmp_path / "s2")
    assert artifact(tmp_path / "o1") == artifact(tmp_path / "o2")
    assert set(artifact(tmp_path / "o1")) == {"model.json", "metadata.json", "SHA256SUMS", "metrics.json"}
    gens = {s["name"]: s["generation"] for s in plan(MODULE, tmp_path / "s2", data, args)["stages"]}
    assert completion_out_of_order(tmp_path / "s2", gens["extract"])
    assert inner_out_of_order(tmp_path / "s2", gens["study"])
    if paired:  # no campaign job trains both arms, so no result of this shape goes to `adopt`
        return
    assert_adoptable(MODULE, tmp_path / "o1", tmp_path)
