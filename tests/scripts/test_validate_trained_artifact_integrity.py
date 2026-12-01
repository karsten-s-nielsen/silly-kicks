"""CI-safe unit slice for the trained-artifact integrity gate (ADR-126).

The real-corpus audit (re-extract + re-fit per family) is the opt-in/e2e Task-6 run; these units
give the gate its teeth in the fast suite: the reproduction tripwire and the verdict composition.
Numbers follow the skillcorner-1925299 scale (8394 rows, 21 shots, 10fps) so the physically-derived
band inputs are consistent with the n_rows used by the reproduction check.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from scripts import validate_trained_artifact_integrity as V


def _skill(by_provider=None, **bootstrap_overrides):
    """A passing ADR-131 ``skill`` dict (all skill gates True, incl. the ADR-132 per-provider pair), with optional
    bootstrap and ``by_provider`` overrides."""
    bootstrap = {"brier_gain_lb": 0.0004, "log_loss_gain_lb": 0.01, "pr_auc_lift_lb": 0.05, **bootstrap_overrides}
    if by_provider is None:
        by_provider = {
            "idsse": {"brier_skill": 0.03, "log_loss_skill": 0.12},
            "skillcorner": {"brier_skill": 0.05, "log_loss_skill": 0.18},
        }
    return {
        "brier_skill": 0.04,
        "log_loss_skill": 0.16,
        "pr_auc_lift": 0.07,
        "bootstrap": bootstrap,
        "by_provider": by_provider,
    }


def _shipped():
    return {
        "n_rows": 8394,
        "n_positive": 129,  # 0.0154 * 8394
        "candidates": {
            "public": {
                "metrics": {
                    "pr_auc": 0.0820,
                    "positive_rate": 0.0154,
                    "brier": 0.0140,
                    "base_rate_brier": 0.0152,
                    "n_usable_folds": 5,
                    "skill": _skill(),
                }
            }
        },
    }


def _fresh_with(skill) -> dict[str, Any]:
    fresh: dict[str, Any] = dict(_shipped(), n_events=21, fps=10.0, horizon_s=1.0)
    fresh["candidates"] = {"public": {"metrics": dict(_shipped()["candidates"]["public"]["metrics"], skill=skill)}}
    return fresh


def test_verdict_maps_skill_gates():
    """ADR-131: lift_ok = the PR-AUC point gate and its bound; calibration_ok = the Brier and log-loss point gates and
    their bounds (the same rule as the trainers' acceptance)."""
    v = V.verdict("xshot_occurrence", _shipped(), _fresh_with(_skill()), rel_tol=0.05)
    assert v["lift_ok"] and v["calibration_ok"]
    v = V.verdict("xshot_occurrence", _shipped(), _fresh_with(_skill(brier_gain_lb=-1e-6)), rel_tol=0.05)
    assert v["lift_ok"] and not v["calibration_ok"]
    v = V.verdict("xshot_occurrence", _shipped(), _fresh_with(_skill(log_loss_gain_lb=-1e-6)), rel_tol=0.05)
    assert v["lift_ok"] and not v["calibration_ok"]
    v = V.verdict("xshot_occurrence", _shipped(), _fresh_with(_skill(pr_auc_lift_lb=-1e-6)), rel_tol=0.05)
    assert not v["lift_ok"] and v["calibration_ok"]


def test_validator_calibration_fails_on_provider_gate():
    """ADR-132 (spec 5.7): the per-provider gates fold into calibration_ok, so a provider without skill makes the
    verdict NO-GO; a missing ``by_provider`` fails the same way (every run before ADR-132)."""
    unskilled = {
        "idsse": {"brier_skill": -0.01, "log_loss_skill": 0.12},
        "skillcorner": {"brier_skill": 0.05, "log_loss_skill": 0.18},
    }
    v = V.verdict("xshot_occurrence", _shipped(), _fresh_with(_skill(by_provider=unskilled)), rel_tol=0.05)
    assert v["lift_ok"] and not v["calibration_ok"] and V.is_go(v) is False
    no_ll = {"idsse": {"brier_skill": 0.03, "log_loss_skill": 0.0}}
    v = V.verdict("xshot_occurrence", _shipped(), _fresh_with(_skill(by_provider=no_ll)), rel_tol=0.05)
    assert not v["calibration_ok"]
    v = V.verdict("xshot_occurrence", _shipped(), _fresh_with(_skill(by_provider={})), rel_tol=0.05)
    assert not v["calibration_ok"] and V.is_go(v) is False
    v = V.verdict("xshot_occurrence", _shipped(), _fresh_with(_skill()), rel_tol=0.05)
    assert v["calibration_ok"]


def test_verdict_fails_closed_without_skill():
    """An old-shape metrics dict passes the old bars (brier < base_rate_brier, pr_auc > positive_rate) but has no
    ``skill``: both keys are False and the verdict is NO-GO."""
    fresh = _fresh_with(None)
    del fresh["candidates"]["public"]["metrics"]["skill"]
    v = V.verdict("xshot_occurrence", _shipped(), fresh, rel_tol=0.05)
    assert not v["lift_ok"] and not v["calibration_ok"]
    assert V.is_go(v) is False


def test_reproduces_passes_on_match_fails_on_perturbation():
    shipped = _shipped()
    fresh_ok = {
        "n_rows": 8394,
        "n_positive": 129,
        "candidates": {"public": {"metrics": {"pr_auc": 0.0831, "positive_rate": 0.0154}}},
    }
    fresh_bad = {
        "n_rows": 8394,
        "n_positive": 1864,  # 0.2220 * 8394 -> the committed defect
        "candidates": {"public": {"metrics": {"pr_auc": 0.3418, "positive_rate": 0.2220}}},
    }
    assert V.reproduces(shipped, fresh_ok, rel_tol=0.05) is True
    assert V.reproduces(shipped, fresh_bad, rel_tol=0.05) is False  # committed defect vs correct re-fit


def test_verdict_passes_corrected_fails_defect():
    shipped = _shipped()
    # a faithful corrected re-fit: reproduces + plausible base rate + lift + calibration + folds
    fresh_ok = dict(_shipped(), n_events=21, fps=10.0, horizon_s=1.0)
    v_ok = V.verdict("xshot_occurrence", shipped, fresh_ok, rel_tol=0.05)
    assert v_ok["reproduced"] and v_ok["base_rate_ok"] and v_ok["lift_ok"]
    assert v_ok["calibration_ok"] and v_ok["enough_folds"]
    assert V.is_go(v_ok) is True

    # the committed defect: 22% base rate -> base_rate_ok False, reproduced False -> NO-GO
    defect = {
        "n_rows": 8394,
        "n_positive": 1864,
        "n_events": 21,
        "fps": 10.0,
        "horizon_s": 1.0,
        "candidates": {
            "public": {
                "metrics": {
                    "pr_auc": 0.3418,
                    "positive_rate": 0.2220,
                    "brier": 0.17,
                    "base_rate_brier": 0.1727,
                    "n_usable_folds": 5,
                }
            }
        },
    }
    v_bad = V.verdict("xshot_occurrence", shipped, defect, rel_tol=0.05)
    assert v_bad["base_rate_ok"] is False
    assert v_bad["reproduced"] is False
    assert V.is_go(v_bad) is False


def _run(tmp_path, monkeypatch, shipped: dict, fresh: dict):
    """The pipeline on a fresh metrics.json declared as the one campaign input, against ``shipped`` on disk."""
    import hashlib

    from scripts import _driver_sources as dsrc
    from tests.scripts._stage_harness import export, run_in_process

    run = tmp_path / "campaign" / "rk1" / "assemble" / "g1" / "_output.files"
    run.mkdir(parents=True)
    data = json.dumps(fresh).encode("utf-8")
    (run / "metrics.json").write_bytes(data)
    decl = [
        {
            "root": str(tmp_path / "campaign"),
            "run_key": "rk1",
            "path": "assemble/g1/_output.files/metrics.json",
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    ]
    monkeypatch.setenv(dsrc.CAMPAIGN_INPUTS_ENV, json.dumps(decl))
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))
    sp = tmp_path / "shipped.json"
    sp.write_text(json.dumps(shipped), encoding="utf-8")
    argv = ["--family", "xshot_occurrence", "--shipped", str(sp), "--n-events", "21", "--fps", "10.0"]
    ctx = run_in_process(V.PIPELINE, argv, store=tmp_path / "store", data_root=tmp_path)
    return json.loads((export(ctx, tmp_path / "out") / "metrics.json").read_text(encoding="utf-8"))


def test_the_pipeline_stamps_canonical_run_provenance(tmp_path, monkeypatch):
    """The verdict carries the ADR-037 canonical top-level provenance, not raw git_provenance keys.

    The research-artifact gate (``test_artifact_provenance_output.test_research_artifacts_carry_run_provenance``)
    reads ``run_commit`` / ``run_tree_dirty`` top-level. A verdict stamped with the raw ``commit`` /
    ``dirty`` keys loads fine but trips the gate -- the defect this test pins so ``**prov`` can never come back.
    """
    data = _run(tmp_path, monkeypatch, _shipped(), dict(_shipped()))
    assert data.get("run_commit"), "verdict carries no top-level run_commit (ADR-037 canonical)"
    assert "run_tree_dirty" in data, "verdict carries no top-level run_tree_dirty"
    assert "commit" not in data and "dirty" not in data, (
        "raw git_provenance keys leaked into the verdict -- map them to run_commit/run_tree_dirty"
    )
    assert data["verdict"]["reproduced"] is True and data["input_contract"]["driver"] == (
        "validate_trained_artifact_integrity"
    )


def test_a_fresh_fit_with_another_population_does_not_reproduce(tmp_path, monkeypatch):
    fresh = dict(_shipped(), n_rows=_shipped()["n_rows"] + 1)
    data = _run(tmp_path, monkeypatch, _shipped(), fresh)
    assert data["verdict"]["reproduced"] is False and data["go"] is False


def test_the_job_refuses_without_exactly_one_fresh_metrics(tmp_path, monkeypatch):
    from scripts import _driver_sources as dsrc
    from tests.scripts._stage_harness import StageIncompleteError, run_in_process

    monkeypatch.setenv(dsrc.CAMPAIGN_INPUTS_ENV, "[]")
    sp = tmp_path / "shipped.json"
    sp.write_text(json.dumps(_shipped()), encoding="utf-8")
    argv = ["--family", "xshot_occurrence", "--shipped", str(sp), "--n-events", "21", "--fps", "10.0"]
    with pytest.raises(StageIncompleteError):
        run_in_process(V.PIPELINE, argv, store=tmp_path / "store", data_root=tmp_path)
