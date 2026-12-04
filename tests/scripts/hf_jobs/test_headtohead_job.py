"""The head-to-head as an HF job after the trainer (refit 4.144.0, owner ruling 24).

`scripts/hf_jobs/headtohead.py` is an ADR-128 pipeline: its campaign inputs are the trainer run's files (the fresh
bundle under ``_output.files/``; for a staged-corpus trainer, its extract rows and their ``_inputs.json``); the
committed bundle is the job's checkout (the manifest's wheel entry); ``headtohead.json`` holds the paired metrics,
the platform stamp, and the sha256 of each fresh file it scored, by which `adopt` binds it to the fit it certifies.
The toy: an xShot run whose fresh bundle is a copy of the committed one, so both score the same."""

from __future__ import annotations

import hashlib
import json

import pytest

from scripts._toy_corpora import H2H_TOY_RUN, TOY_PARAMS, toy_session

MODULE = "scripts.hf_jobs.headtohead"


def _run(tmp_path, monkeypatch, edit=None):
    """Run the pipeline on the toy; ``edit(run_dir)`` changes the trainer run's files before they are declared."""
    from scripts import _driver_sources as D
    from scripts._toy_corpora import _headtohead_campaign_inputs
    from scripts.hf_jobs import headtohead as H
    from tests.scripts._stage_harness import export, run_in_process

    with toy_session(MODULE, tmp_path / "data") as (data, _env):
        if edit is not None:
            edit(data / "_campaign" / H2H_TOY_RUN)
        monkeypatch.setenv(D.CAMPAIGN_INPUTS_ENV, json.dumps(_headtohead_campaign_inputs(data), sort_keys=True))
        monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))
        ctx = run_in_process(H.PIPELINE, list(TOY_PARAMS[MODULE]), store=tmp_path / "store", data_root=data)
        out = export(ctx, tmp_path / "out")
    return json.loads((out / "headtohead.json").read_text(encoding="utf-8")), data


def _errors(tmp_path) -> list[str]:
    return [json.loads(f.read_text(encoding="utf-8"))["error"] for f in (tmp_path / "store").rglob("*.failed.json")]


def test_the_job_scores_the_declared_fresh_bundle_against_the_checkout(tmp_path, monkeypatch):
    h2h, data = _run(tmp_path, monkeypatch)
    assert h2h["committed_pr_auc"] == h2h["fresh_pr_auc"]  # the fresh bundle IS the committed one
    assert 0.0 < h2h["fresh_pr_auc"] <= 1.0
    bundle = data / "_campaign" / H2H_TOY_RUN / "assemble" / "g1" / "_output.files"
    assert h2h["fresh"] == {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in bundle.iterdir()}
    assert (h2h["trainer"], h2h["variant"]) == ("xshot_occurrence", "default")
    assert h2h["training_platform"] and h2h["python_version"]  # the platform stamp


def test_a_fresh_bundle_read_with_another_set_is_refused(tmp_path, monkeypatch):
    """The recorded set in the job: the rows carry main's set; a fresh bundle that records another set is never
    scored."""
    from tests.scripts._stage_harness import StageIncompleteError

    def other_set(run):
        meta = run / "assemble" / "g1" / "_output.files" / "metadata.json"
        meta.write_text(json.dumps({**json.loads(meta.read_text("utf-8")), "detection_off": []}), encoding="utf-8")

    with pytest.raises(StageIncompleteError):
        _run(tmp_path, monkeypatch, edit=other_set)
    assert any("detection_off" in e for e in _errors(tmp_path))


def test_a_declared_file_of_no_known_role_is_refused(tmp_path, monkeypatch):
    from tests.scripts._stage_harness import StageIncompleteError

    with pytest.raises(StageIncompleteError):
        _run(tmp_path, monkeypatch, edit=lambda run: (run / "notes.json").write_text("{}", encoding="utf-8"))
    assert any("role" in e for e in _errors(tmp_path))


def test_without_a_fresh_bundle_the_job_refuses(tmp_path, monkeypatch):
    import shutil

    from tests.scripts._stage_harness import StageIncompleteError

    with pytest.raises(StageIncompleteError):
        _run(tmp_path, monkeypatch, edit=lambda run: shutil.rmtree(run / "assemble"))
    assert any("fresh bundle" in e for e in _errors(tmp_path))


def test_the_committed_bundle_is_the_manifest_wheel_entry():
    from scripts.hf_jobs import headtohead as H
    from scripts.hf_jobs import manifest as mf

    want = next(a for a in mf.load().artifacts.values() if a.id == "xshot_position_only")
    assert H.committed_bundle("xshot_occurrence", "position_only") == H.REPO_ROOT / want.path
    with pytest.raises(ValueError, match="no committed wheel bundle"):
        H.committed_bundle("xshot_occurrence", "no_such_variant")
