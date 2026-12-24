"""ADR-128 W1N1-vs-W2N2 parity for `train_pass_completion` (public source, per-match fan-out; HFU spec 15.5a)."""

from __future__ import annotations

import os

import pytest

pytest.importorskip("statsbombpy")

from scripts._toy_corpora import build_open_data
from tests.scripts._open_data_server import serve_open_data
from tests.scripts._parity import artifact, completion_out_of_order, outputs, plan, run_fanned, run_serial
from tests.scripts._refit_way import assert_adoptable

MODULE = "scripts.train_pass_completion"
ARGS = ["--competition-id", "43", "--season-id", "106"]


@pytest.mark.slow  # slow: the toy open-data corpus of the win_probability parity test (ADR-023)
def test_w1n1_equals_w2n2(tmp_path):
    root = build_open_data(tmp_path / "od")
    with serve_open_data(root) as url:
        env = {**os.environ, "SILLY_KICKS_OPEN_DATA_BASE": url}
        run_serial(MODULE, tmp_path / "s1", tmp_path / "data", ARGS, tmp_path / "o1", env=env)
        run_fanned(MODULE, tmp_path / "s2", tmp_path / "data", ARGS, tmp_path / "o2", env=env)
        gens = {
            s["name"]: s["generation"]
            for s in plan(MODULE, tmp_path / "s2", tmp_path / "data", ARGS, env=env)["stages"]
        }
    assert outputs(tmp_path / "s1") == outputs(tmp_path / "s2")
    assert artifact(tmp_path / "o1") == artifact(tmp_path / "o2")
    assert_adoptable(MODULE, tmp_path / "o1", tmp_path)
    assert {"model.json", "SHA256SUMS", "metrics.json", "MODEL_CARD.md"} <= set(artifact(tmp_path / "o1"))
    assert completion_out_of_order(tmp_path / "s2", gens["extract"])
