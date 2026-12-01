"""The research re-run drivers take the refit models as a declared input (refit 4.144.0; spec 12 step 8).

`scripts._research_models`: a re-run reads the models of the release campaign -- a local folder (``--models``, one
subfolder per model) or, on HF, the campaign inputs the job declares (``--models-from``, a model name to a declared
path prefix) -- never the bundled ones; each model file's sha256 keys the token and is written into the output's
provenance. `scripts.hf_jobs.check_research_models` then proves the adopted tree holds those exact files."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts import _research_models as rm


def _model_dir(root: Path, name: str, files: dict[str, bytes]) -> Path:
    d = root / name
    d.mkdir(parents=True)
    for f, data in files.items():
        (d / f).write_bytes(data)
    return d


def _params(**over):
    return {"models": None, "models_from": None, "research_rerun": False, **over}


def test_a_rerun_without_models_refuses(tmp_path):
    with pytest.raises(SystemExit, match="re-run"):
        rm.model_dirs(_params(research_rerun=True), ("ghost_default",))


def test_without_the_rerun_flag_no_models_means_the_bundled_ones(tmp_path):
    assert rm.model_dirs(_params(), ("ghost_default",)) == {"ghost_default": None}


def test_a_models_folder_is_read_and_each_file_hashed(tmp_path):
    _model_dir(tmp_path, "ghost_default", {"metadata.json": b'{"marked": 1}', "SHA256SUMS": b"x"})
    dirs = rm.model_dirs(_params(models=str(tmp_path), research_rerun=True), ("ghost_default",))
    assert dirs == {"ghost_default": tmp_path / "ghost_default"}
    prov = rm.model_provenance(dirs)
    assert prov == [
        {
            "model": "ghost_default",
            "file": "SHA256SUMS",
            "sha256": hashlib.sha256(b"x").hexdigest(),
            "adopted_path": "silly_kicks/tracking/_ghost_gk_weights/default/SHA256SUMS",
        },
        {
            "model": "ghost_default",
            "file": "metadata.json",
            "sha256": hashlib.sha256(b'{"marked": 1}').hexdigest(),
            "adopted_path": "silly_kicks/tracking/_ghost_gk_weights/default/metadata.json",
        },
    ]


def test_a_missing_model_folder_refuses(tmp_path):
    with pytest.raises(SystemExit, match="xshot"):
        rm.model_dirs(_params(models=str(tmp_path), research_rerun=True), ("xshot",))


def test_declared_models_are_read_through_the_campaign_seam(tmp_path, monkeypatch):
    """On HF the model files are the job's declared campaign inputs under each model's prefix, each read whole with
    its sha256 checked (`read_campaign_artifact`)."""
    from scripts._driver_sources import CAMPAIGN_INPUTS_ENV

    run = tmp_path / "bucket" / "tf46-abc1234-train_ghost_gk-owner" / "train_ghost_gk" / "assemble" / "tok"
    (run / "_output.files").mkdir(parents=True)
    (run / "_output.files" / "metadata.json").write_bytes(b"m")
    prefix = "train_ghost_gk/assemble/tok/_output.files"
    decl = [
        {
            "root": str(tmp_path / "bucket"),
            "run_key": "tf46-abc1234-train_ghost_gk-owner",
            "path": f"{prefix}/metadata.json",
            "sha256": hashlib.sha256(b"m").hexdigest(),
        }
    ]
    monkeypatch.setenv(CAMPAIGN_INPUTS_ENV, json.dumps(decl))
    monkeypatch.setattr(rm, "_LOCAL_ROOT", tmp_path / "local")
    models_from = json.dumps({"ghost_default": f"tf46-abc1234-train_ghost_gk-owner/{prefix}"})
    dirs = rm.model_dirs(_params(models_from=models_from, research_rerun=True), ("ghost_default",))
    folder = dirs["ghost_default"]
    assert folder is not None and (folder / "metadata.json").read_bytes() == b"m"
    with pytest.raises(SystemExit, match="xshot"):  # a model with no declared files under its prefix
        rm.model_dirs(_params(models_from=models_from, research_rerun=True), ("ghost_default", "xshot"))


def test_models_change_the_token(tmp_path):
    d = _model_dir(tmp_path, "ghost_default", {"metadata.json": b"a"})
    params = _params(models=str(tmp_path), research_rerun=True)
    before = rm.models_token(params, ("ghost_default",))
    (d / "metadata.json").write_bytes(b"b")
    assert rm.models_token(params, ("ghost_default",)) != before
    assert rm.models_token(_params(), ("ghost_default",)) == {"ghost_default": "bundled"}


def test_provenance_records_model_sha256(tmp_path):
    from scripts._input_contract import declare_inputs

    _model_dir(tmp_path, "ghost_default", {"metadata.json": b"a"})
    dirs = rm.model_dirs(_params(models=str(tmp_path), research_rerun=True), ("ghost_default",))
    contract = declare_inputs(driver="x", models=rm.model_provenance(dirs))
    assert contract["models"] == [
        {
            "model": "ghost_default",
            "file": "metadata.json",
            "sha256": hashlib.sha256(b"a").hexdigest(),
            "adopted_path": "silly_kicks/tracking/_ghost_gk_weights/default/metadata.json",
        }
    ]
    other = declare_inputs(driver="x", models=[{"model": "ghost_default", "file": "metadata.json", "sha256": "0" * 64}])
    assert contract["digest"] != other["digest"]


# --------------------------------------------------------------------------- check_research_models
def _research_output(root: Path, models: list[dict] | list[str]) -> Path:
    out = root / "research" / "study"
    out.mkdir(parents=True)
    (out / "metrics.json").write_text(json.dumps({"input_contract": {"models": models}}), encoding="utf-8")
    return root / "research"


def test_check_research_models_passes_on_equal_files(tmp_path):
    from scripts.hf_jobs import check_research_models as crm

    adopted = tmp_path / "adopted"
    _model_dir(adopted / "silly_kicks/tracking/_ghost_gk_weights", "default", {"metadata.json": b"a"})
    models = [{"model": "ghost_default", "file": "metadata.json", "sha256": hashlib.sha256(b"a").hexdigest(),
               "adopted_path": "silly_kicks/tracking/_ghost_gk_weights/default/metadata.json"}]  # fmt: skip
    assert crm.check(_research_output(tmp_path, models), adopted) == []


def test_check_flags_a_changed_model_file(tmp_path):
    from scripts.hf_jobs import check_research_models as crm

    adopted = tmp_path / "adopted"
    _model_dir(adopted / "silly_kicks/tracking/_ghost_gk_weights", "default", {"metadata.json": b"CHANGED"})
    models = [{"model": "ghost_default", "file": "metadata.json", "sha256": hashlib.sha256(b"a").hexdigest(),
               "adopted_path": "silly_kicks/tracking/_ghost_gk_weights/default/metadata.json"}]  # fmt: skip
    mismatches = crm.check(_research_output(tmp_path, models), adopted)
    assert [m.adopted_path for m in mismatches] == ["silly_kicks/tracking/_ghost_gk_weights/default/metadata.json"]


def test_check_ignores_only_adopt_written_metrics_fields(tmp_path):
    """`adopt` rewrites a bundle's metrics.json in exactly these fields (`_finalize`: the canonical probe ids;
    `_bundle`: a public bundle's corpus ids); any other field must be equal."""
    from scripts.hf_jobs import check_research_models as crm

    fresh = {"auc": 0.8, "probe_sample_matches": [["skillcorner", "1"]], "training_commit": "abc"}
    adopted_doc = {**fresh, "probe_sample_matches": [["skillcorner", "0001"]], "corpus_match_ids": [["idsse", "x"]]}
    assert crm.metrics_equal_but_adopt_fields(fresh, adopted_doc)
    assert not crm.metrics_equal_but_adopt_fields(fresh, {**adopted_doc, "auc": 0.7})
    assert set(crm.ADOPT_WRITTEN_METRICS) == {
        "corpus_match_ids",
        "probe_sample_matches",
        "probe_sample_in_training_folds",
    }


def test_model_names_are_manifest_wheel_artifacts_and_provenance_names_the_adopted_file(tmp_path):
    """One source for where a model lives: the manifest. An unknown name refuses; each provenance record carries the
    file's adopted path (what `check_research_models` compares)."""
    _model_dir(tmp_path, "xshot_default", {"model.json": b"x"})
    dirs = rm.model_dirs(_params(models=str(tmp_path), research_rerun=True), ("xshot_default",))
    assert rm.model_provenance(dirs)[0]["adopted_path"] == "silly_kicks/tracking/_xshot_weights/default/model.json"
    with pytest.raises(SystemExit, match="manifest"):
        rm.model_dirs(_params(models=str(tmp_path), research_rerun=True), ("not_a_model",))


def test_check_skips_a_name_only_model_entry(tmp_path):
    """An output that declares its models by name (no re-run) has nothing to compare."""
    from scripts.hf_jobs import check_research_models as crm

    research = _research_output(tmp_path, ["silly_kicks.tracking._ghost_gk.GhostGkModel"])
    assert crm.check(research, tmp_path / "adopted") == []


def test_a_layout_names_each_models_subfolder(tmp_path):
    """A driver whose ``--models`` is a job's output folder maps each model name to its subfolder there."""
    root = tmp_path / "fit"
    _model_dir(root, "run_zone", {"metadata.json": b"z"})
    _model_dir(root, "routine", {"metadata.json": b"r"})
    layout = {"corners_run_zone": "run_zone", "corners_routine": "routine"}
    params = _params(models=str(root), research_rerun=True)
    dirs = rm.model_dirs(params, tuple(layout), layout=layout)
    assert dirs == {"corners_run_zone": root / "run_zone", "corners_routine": root / "routine"}
    token = rm.models_token(params, tuple(layout), layout=layout)
    assert set(token) == set(layout) and "bundled" not in token.values()
    with pytest.raises(SystemExit, match="no subfolder"):
        rm.model_dirs(params, tuple(layout), layout={**layout, "corners_routine": "absent"})
