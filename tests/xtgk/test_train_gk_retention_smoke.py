import numpy as np
import pytest

pytestmark = pytest.mark.slow


def test_prepare_retention_training_data_builds_labels_and_features():
    from scripts.train_gk_retention import prepare_retention_training_data
    from tests.xtgk.conftest import three_band_cohort

    actions = three_band_cohort()  # no is_gk_distribution column -> goalkick-only domain fallback
    X, y, groups = prepare_retention_training_data(actions)
    assert len(X) == len(y) == len(groups)
    assert set(np.unique(y)) <= {0, 1}


def test_calibration_gate_passes_on_calibrated_predictions():
    from scripts.train_gk_retention import calibration_gate

    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 4000)
    y = (rng.uniform(0, 1, 4000) < p).astype(int)
    ok, metrics = calibration_gate(y, p)
    assert ok is True
    assert metrics["ece"] <= 0.10


@pytest.mark.repo_guard
def test_a_failed_calibration_gate_refuses_the_fit_unit_and_writes_no_bundle(tmp_path, monkeypatch):
    """A failed gate raises ``CalibrationGateFailedError`` in the ``fit`` unit: the unit records the failure, writes
    no output (so no bundle exists to export), and the stage does not reduce. The CLI maps that to exit code 3 for
    every stage-contract trainer (``scripts/_stages.py`` ``main``; ``tests/scripts/hf_jobs/test_executor.py``
    ``test_run_all_over_tolerance_fails_with_counts``). The run is in-process (``_stage_harness``), because the
    CLI's units run in spawned workers that a monkeypatch does not reach."""
    import scripts.train_gk_retention as trg
    from scripts._stages import StageIncompleteError
    from scripts._toy_corpora import build_toy_for
    from tests.scripts._stage_harness import run_in_process

    data = build_toy_for("scripts.train_gk_retention", tmp_path / "data")
    # The toy cohort passes the real gate (test_parity_gk_retention.py), so this test sets the gate's verdict to FAIL.
    monkeypatch.setattr(trg, "calibration_gate", lambda y, oof: (False, {"ece": 0.5, "reliability_slope": 0.1}))
    args = ["--dataset", "toygkret", "--provider", "synthetic", "--variant", "default"]
    with pytest.raises(StageIncompleteError, match="fit"):
        run_in_process(trg.PIPELINE, args, store=tmp_path / "s", data_root=data)
    fit = tmp_path / "s" / "gk_retention" / "fit"
    assert not list(fit.glob("*/only.files")) and not list(fit.glob("*/_output*")), "the fit stage wrote an output"
    failed = list(fit.glob("*/only.failed.json"))
    assert len(failed) == 1 and "CalibrationGateFailedError" in failed[0].read_text(encoding="utf-8")
