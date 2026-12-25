"""ADR-128 W1N1-vs-W2N2 parity for `train_xg` (public source, per-match fan-out)."""

from __future__ import annotations

import json
import os

import pytest

pytest.importorskip("statsbombpy")

from scripts._toy_corpora import build_open_data
from silly_kicks.xg import XG_FEATURES, XGModel
from tests.scripts._open_data_server import serve_open_data
from tests.scripts._parity import completion_out_of_order, outputs, plan, run_fanned, run_serial

MODULE = "scripts.train_xg"
ARGS = ["--competition-id", "43", "--season-id", "106"]


def _files(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.mark.slow  # slow: the toy open-data corpus of the win_probability parity test (ADR-023)
def test_w1n1_equals_w2n2(tmp_path):
    with serve_open_data(build_open_data(tmp_path / "od")) as url:
        env = {**os.environ, "SILLY_KICKS_OPEN_DATA_BASE": url}
        run_serial(MODULE, tmp_path / "s1", tmp_path / "data", ARGS, tmp_path / "o1", env=env)
        run_fanned(MODULE, tmp_path / "s2", tmp_path / "data", ARGS, tmp_path / "o2", env=env)
        stages = plan(MODULE, tmp_path / "s2", tmp_path / "data", ARGS, env=env)["stages"]
    assert outputs(tmp_path / "s1") == outputs(tmp_path / "s2")
    assert _files(tmp_path / "o1") == _files(tmp_path / "o2")
    assert completion_out_of_order(tmp_path / "s2", {s["name"]: s["generation"] for s in stages}["shots"])
    for variant in XG_FEATURES:
        assert XGModel.load(tmp_path / "o1" / variant).variant == variant
        assert json.loads((tmp_path / "o1" / variant / "metrics.json").read_text())["n_shots"] > 100
