"""Task 5: cover-shadow RQ1 consumer (`scripts/validate_cover_shadow_rq1.py`)."""

from __future__ import annotations

import json
import pathlib

import pandas as pd
import pytest


def test_headline_fp_rate_is_pass_only_completed():
    from scripts.validate_cover_shadow_rq1 import compute_cover_shadow_metrics

    df = pd.DataFrame(
        {
            "is_blocked_majority": [True, True, True, False, True],
            "is_completed": [True, True, False, True, True],
            "is_fail": [False, False, True, False, False],
            "is_cross": [False, False, False, False, True],  # idx4 CROSS -> excluded from headline
            "p_blocked_center": [0.9, 0.8, 0.7, 0.1, 0.9],
            "p_blocked_mean": [0.8, 0.7, 0.6, 0.1, 0.9],
            "p_blocked_max": [0.95, 0.9, 0.8, 0.2, 0.95],
            "p_received_center": [0.3, 0.3, 0.4, 0.6, 0.3],
            "p_received_left": [0.3, 0.3, 0.4, 0.6, 0.3],
            "p_received_right": [0.3, 0.3, 0.4, 0.6, 0.3],
            "n_blocked": [3, 3, 2, 0, 3],
        }
    )
    m = compute_cover_shadow_metrics(df)
    # PASS-ONLY completed = idx 0,1,3 (cross idx4 dropped) -> blocked-majority at 0,1 -> 2/3
    assert abs(m["headline_fp_rate"]["majority"] - 2 / 3) < 1e-9
    assert "pass_plus_cross_secondary" in m  # paper-comparable cut retains the cross
    assert m["paper_reconciliation"]["required_sentence"]  # Q1
    assert "OVER-PREDICTION" in m["scope_note"]
    # optimistic AUC leads with the discriminating margin score, keeps absolute p_blocked alongside
    assert set(m["optimistic"]["auc"]) == {"n_blocked", "margin_mean", "abs_p_blocked"}


def test_margin_score_discriminates_where_absolute_p_blocked_does_not():
    """The enhancement: the discriminating continuous score is `n_blocked` / the margin the majority
    rule counts, NOT the absolute `p_blocked` magnitude. Here `n_blocked` perfectly separates fail
    from complete while `p_blocked_mean` is constant (AUC 0.5) -- the real-run finding, in miniature."""
    from scripts.validate_cover_shadow_rq1 import compute_cover_shadow_metrics

    n = 6
    df = pd.DataFrame(
        {
            "is_blocked_majority": [True, True, True, False, False, False],
            "is_completed": [False, False, False, True, True, True],
            "is_fail": [True, True, True, False, False, False],
            "is_cross": [False] * n,
            "p_blocked_center": [0.5] * n,
            "p_blocked_mean": [0.5] * n,  # constant magnitude -> AUC 0.5
            "p_blocked_max": [0.5] * n,
            "p_received_center": [0.1, 0.1, 0.1, 0.9, 0.9, 0.9],  # margin +0.4 (fail) vs -0.4 (complete)
            "p_received_left": [0.1, 0.1, 0.1, 0.9, 0.9, 0.9],
            "p_received_right": [0.1, 0.1, 0.1, 0.9, 0.9, 0.9],
            "n_blocked": [3, 3, 3, 0, 0, 0],  # perfectly separates
        }
    )
    auc = compute_cover_shadow_metrics(df)["optimistic"]["auc"]
    assert auc["n_blocked"] == 1.0  # the count the majority rule thresholds discriminates perfectly
    assert auc["margin_mean"] == 1.0  # p_blocked - p_received: +0.4 vs -0.4
    assert abs(auc["abs_p_blocked"]["mean"] - 0.5) < 1e-9  # the magnitude alone does NOT (the ~0.5 finding)


# ---- the ADR-128 pipeline (refit 4.144.0: the HF move) -------------------------------------------------

MODULE = "scripts.validate_cover_shadow_rq1"


def _toy(tmp_path, monkeypatch, *, manifest: dict | None = None, inputs=None) -> pathlib.Path:
    """The toy upstream run, with ``manifest`` merged into its manifest, declared as the job's campaign inputs
    (``inputs`` edits the declarations)."""
    from scripts._driver_sources import CAMPAIGN_INPUTS_ENV
    from scripts._toy_corpora import TOY_CAMPAIGN_INPUTS, build_toy_for

    data = build_toy_for(MODULE, tmp_path / "data")
    if manifest is not None:
        path = data / "_campaign" / "rqps" / "manifest.json"
        path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), **manifest}), encoding="utf-8")
    declared = TOY_CAMPAIGN_INPUTS[MODULE](data)
    monkeypatch.setenv(CAMPAIGN_INPUTS_ENV, json.dumps(declared if inputs is None else inputs(declared)))
    return data


def _run(tmp_path, data, *args):
    from scripts import validate_cover_shadow_rq1 as V
    from tests.scripts._stage_harness import export, run_in_process

    ctx = run_in_process(V.PIPELINE, ["--corpus-visibility", "public", *args], store=tmp_path / "store", data_root=data)
    return export(ctx, tmp_path / "out")


def _refusal(tmp_path, data, *args) -> str:
    from tests.scripts._stage_harness import StageIncompleteError

    with pytest.raises(StageIncompleteError):
        _run(tmp_path, data, *args)
    (failed,) = (tmp_path / "store").rglob("only.failed.json")
    return json.loads(failed.read_text(encoding="utf-8"))["error"]


def test_the_pipeline_writes_the_metrics_and_the_readme(tmp_path, monkeypatch):
    """The pass scores come from the upstream run's two declared files; the label is the job's parameter."""
    out = _run(tmp_path, _toy(tmp_path, monkeypatch))
    assert sorted(f.name for f in out.iterdir()) == ["README.md", "metrics.json"]
    m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert m["corpus_visibility"] == "public"
    assert m["n_passes"] == 360 and 0 < m["n_completed"] < m["n_passes"]  # both classes: the AUC legs are defined
    assert 0.0 < m["headline_fp_rate"]["majority"] < 1.0
    assert 0.5 < m["optimistic"]["auc"]["n_blocked"] < 1.0
    assert m["deleaked_recall"]["is_deleaked"] is True
    assert "Corpus: **public**" in (out / "README.md").read_text(encoding="utf-8")


def test_a_dirty_upstream_is_refused(tmp_path, monkeypatch):
    """ADR-037: the artifact derives from the pass-scores run; a run on a dirty tree is refused."""
    data = _toy(tmp_path, monkeypatch, manifest={"run_tree_dirty": True})
    assert "DIRTY tree" in _refusal(tmp_path, data)


def test_an_upstream_without_its_tree_state_is_refused(tmp_path, monkeypatch):
    """A manifest that does not record the tree state counts as dirty."""
    from scripts._driver_sources import CAMPAIGN_INPUTS_ENV
    from scripts._toy_corpora import TOY_CAMPAIGN_INPUTS, build_toy_for

    data = build_toy_for(MODULE, tmp_path / "data")
    path = data / "_campaign" / "rqps" / "manifest.json"
    man = json.loads(path.read_text(encoding="utf-8"))
    del man["run_tree_dirty"]
    path.write_text(json.dumps(man), encoding="utf-8")
    monkeypatch.setenv(CAMPAIGN_INPUTS_ENV, json.dumps(TOY_CAMPAIGN_INPUTS[MODULE](data)))
    assert "DIRTY tree" in _refusal(tmp_path, data)


def test_an_upstream_of_another_commit_is_refused(tmp_path, monkeypatch):
    data = _toy(tmp_path, monkeypatch)
    assert "!= expected 'f00d'" in _refusal(tmp_path, data, "--expect-commit", "f00d")


def test_the_expected_commit_passes_when_it_is_the_upstream_commit(tmp_path, monkeypatch):
    data = _toy(tmp_path, monkeypatch)
    commit = json.loads((data / "_campaign" / "rqps" / "manifest.json").read_text(encoding="utf-8"))["run_commit"]
    assert (_run(tmp_path, data, "--expect-commit", commit) / "metrics.json").exists()


@pytest.mark.parametrize(
    "inputs",
    [
        lambda d: d[:1],  # the pass scores without their manifest (unprovenanced counts as dirty)
        lambda d: [d[0], {**d[1], "run_key": "another_run"}],  # the two files of two runs
        lambda d: [d[0], {**d[1], "path": "other.json"}],  # not the manifest
    ],
)
def test_the_job_must_declare_the_two_files_of_one_run(tmp_path, monkeypatch, inputs):
    data = _toy(tmp_path, monkeypatch, inputs=inputs)
    assert "pass_scores.parquet and manifest.json of ONE build_rq_pass_scores run" in _refusal(tmp_path, data)


def test_the_label_has_no_default(tmp_path, monkeypatch):
    """The corpus label is a claim about the upstream corpus: the launcher gives it, the job never guesses it."""
    from scripts import validate_cover_shadow_rq1 as V
    from tests.scripts._stage_harness import run_in_process

    data = _toy(tmp_path, monkeypatch)
    with pytest.raises((SystemExit, ValueError)):
        run_in_process(V.PIPELINE, [], store=tmp_path / "store", data_root=data)


def test_the_registered_label_is_the_label_of_the_upstream_corpus():
    """Both consumers run with the label the registry gives (`base_args`). It must be the label of the corpus the
    upstream pass-scores run reads: every match of that run's roster is publicly obtainable (ADR-132)."""
    from scripts import _corpus
    from scripts.hf_jobs.registry import DRIVERS
    from scripts.hf_jobs.rosters import CURRENT_CORPUS

    upstream = CURRENT_CORPUS[("tracking_corpus", "build_rq_pass_scores")]
    all_obtainable = all(n == len(_corpus.PUBLICLY_OBTAINABLE.get(p, ())) for p, n in upstream.items())
    label = _corpus.artifact_label(all_obtainable=all_obtainable)
    for name in ("validate_cover_shadow_rq1", "validate_pass_risk_calibration"):
        assert DRIVERS[name].base_args == ("--corpus-visibility", label), name
