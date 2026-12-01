"""Task 6: pass-risk calibration consumer (`scripts/validate_pass_risk_calibration.py`)."""

from __future__ import annotations

import json

import pandas as pd
import pytest


def test_headline_is_completed_only_false_alarm_rate():
    from scripts.validate_pass_risk_calibration import compute_pass_risk_metrics

    df = pd.DataFrame({"control": [0.05, 0.15, 0.5, 0.05], "is_completed": [True, True, True, False]})
    m = compute_pass_risk_metrics(df)
    # P(control < 0.1 | completed): completed = idx 0,1,2 -> control<0.1 at idx0 -> 1/3
    assert abs(m["headline_false_alarm_rate"]["0.1"] - 1 / 3) < 1e-9
    assert m["low_control_completion_band"]["contaminated"] is True
    assert "OVER-PREDICTION" in m["scope_note"]


# ---- the ADR-128 pipeline (refit 4.144.0: the HF move) -------------------------------------------------

MODULE = "scripts.validate_pass_risk_calibration"


def _toy(tmp_path, monkeypatch, *, manifest: dict | None = None):
    from scripts._driver_sources import CAMPAIGN_INPUTS_ENV
    from scripts._toy_corpora import TOY_CAMPAIGN_INPUTS, build_toy_for

    data = build_toy_for(MODULE, tmp_path / "data")
    if manifest is not None:
        path = data / "_campaign" / "rqps" / "manifest.json"
        path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), **manifest}), encoding="utf-8")
    monkeypatch.setenv(CAMPAIGN_INPUTS_ENV, json.dumps(TOY_CAMPAIGN_INPUTS[MODULE](data)))
    return data


def _run(tmp_path, data, *args):
    from scripts import validate_pass_risk_calibration as V
    from tests.scripts._stage_harness import export, run_in_process

    ctx = run_in_process(V.PIPELINE, ["--corpus-visibility", "public", *args], store=tmp_path / "store", data_root=data)
    return export(ctx, tmp_path / "out")


def test_the_pipeline_writes_the_metrics_and_the_readme(tmp_path, monkeypatch):
    out = _run(tmp_path, _toy(tmp_path, monkeypatch))
    assert sorted(f.name for f in out.iterdir()) == ["README.md", "metrics.json"]
    m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert m["corpus_visibility"] == "public"
    assert m["n_passes"] == 360 and 0 < m["n_completed"] < m["n_passes"]
    rates = m["headline_false_alarm_rate"]
    assert 0.0 < rates["0.3"] < 1.0 and rates["0.1"] <= rates["0.2"] <= rates["0.3"]
    assert 0.5 < m["optimistic"]["auc"] < 1.0
    assert "Corpus: **public**" in (out / "README.md").read_text(encoding="utf-8")


def test_a_dirty_upstream_is_refused(tmp_path, monkeypatch):
    """The refusal is the cover-shadow consumer's (one implementation, ADR-037)."""
    from tests.scripts._stage_harness import StageIncompleteError

    data = _toy(tmp_path, monkeypatch, manifest={"run_tree_dirty": True})
    with pytest.raises(StageIncompleteError):
        _run(tmp_path, data)
    (failed,) = (tmp_path / "store").rglob("only.failed.json")
    assert "DIRTY tree" in json.loads(failed.read_text(encoding="utf-8"))["error"]
