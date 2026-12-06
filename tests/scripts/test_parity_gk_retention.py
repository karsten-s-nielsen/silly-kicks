"""ADR-128 W1N1-vs-W2N2 parity for `train_gk_retention` on a toy cohort (cycle 3a: gk_retention on the stage contract).

The trainer reads its cohort as a staged dataset (``--dataset``; its real source moves in cycle 3b). Every stage
output and the bundle are byte-identical between a serial run and a fanned run.
"""

from __future__ import annotations

import pytest

from scripts._toy_corpora import build_toy_for
from tests.scripts._parity import artifact, outputs, run_fanned, run_serial

MODULE = "scripts.train_gk_retention"


@pytest.mark.slow  # slow: a serial and a fanned toy run of a full pipeline (ADR-023)
def test_w1n1_equals_w2n2(tmp_path):
    # the toy cohort (10 games x 60 episodes) passes the calibration gate (on 4.152.0's trainer: ECE 0.029, slope 0.834)
    data = build_toy_for(MODULE, tmp_path / "data")
    args = ["--dataset", "toygkret", "--provider", "synthetic", "--variant", "default"]
    run_serial(MODULE, tmp_path / "s1", data, args, tmp_path / "o1")
    run_fanned(MODULE, tmp_path / "s2", data, args, tmp_path / "o2")
    assert outputs(tmp_path / "s1") == outputs(tmp_path / "s2")
    assert artifact(tmp_path / "o1") == artifact(tmp_path / "o2")
    assert set(artifact(tmp_path / "o1")) == {"model.json", "metrics.json", "SHA256SUMS", "MODEL_CARD.md"}
