"""The TF-60 Layer-3 construct-validity anchor as an ADR-128 pipeline (refit 4.144.0: the HF move).

Its input is ONE `build_tf60_layer3_arm_values` run, declared as two campaign inputs (the arm-values table and its
manifest); the LOCKED named keepers come from the committed pin beside the harness."""

from __future__ import annotations

import importlib
import json

import pytest

MODULE = "docs.research.tf60_layer3_construct_validity.harness.construct_validity_anchor"


def _mod():
    return importlib.import_module(MODULE)


def test_the_named_keepers_are_the_locked_pair():
    """The pin maps the two LOCKED names (owner-ratified 2026-09-06) to their keeper keys; nothing else."""
    A = _mod()
    assert A.named_keepers() == {"32": "Alisson", "4602": "Neuer"}
    assert set(A.named_keepers().values()) == set(A.NAMED_KEEPERS)


def _toy(tmp_path, monkeypatch, *, inputs=None):
    from scripts._driver_sources import CAMPAIGN_INPUTS_ENV
    from scripts._toy_corpora import TOY_CAMPAIGN_INPUTS, build_toy_for

    data = build_toy_for(MODULE, tmp_path / "data")
    declared = TOY_CAMPAIGN_INPUTS[MODULE](data)
    monkeypatch.setenv(CAMPAIGN_INPUTS_ENV, json.dumps(declared if inputs is None else inputs(declared)))
    return data


def _run(tmp_path, data) -> dict:
    from tests.scripts._stage_harness import export, run_in_process

    ctx = run_in_process(_mod().PIPELINE, [], store=tmp_path / "store", data_root=data)
    out = export(ctx, tmp_path / "out")
    assert [f.name for f in out.iterdir()] == ["construct_findings.json"]
    return json.loads((out / "construct_findings.json").read_text(encoding="utf-8"))


def test_the_pipeline_runs_the_anchor_on_the_declared_table(tmp_path, monkeypatch):
    result = _run(tmp_path, _toy(tmp_path, monkeypatch))
    assert result["n_rows"] == 300 and result["n_keepers"] == 10
    outfield = result["outfield"]["threat_vs_num_superiority"]
    assert outfield["rho"] < -0.10 and outfield["criterion_rho<0_p<0.05_|rho|>=0.10"] is True
    keeper = result["keeper"]
    assert keeper["runnable"] is True
    assert sorted(k["name"] for k in keeper["named_found"]) == ["Alisson", "Neuer"]
    assert keeper["n_named"] == 2 and keeper["n_rest"] == 8
    assert 0.0 < keeper["p_one_sided_less"] < 0.05  # the toy's named keepers sit below the rest
    names = [row["name"] for row in result["keeper_table_top"]]
    # only the pinned pair carries a name (pandas writes a missing name as NaN or as null, by its version)
    assert sorted(n for n in names if isinstance(n, str)) == ["Alisson", "Neuer"] and len(names) == 10


def test_the_pipeline_stamps_its_run_and_the_upstream_run(tmp_path, monkeypatch):
    """The committed findings carry the run's commit and the arm-values run's provenance: the keys stay."""
    result = _run(tmp_path, _toy(tmp_path, monkeypatch))
    assert list(result)[:3] == ["run_commit", "run_tree_dirty", "provenance"]
    assert result["provenance"] == {
        "arm_values_run_commit": "0" * 40,
        "arm_values_run_tree_dirty": False,
        "arm_values_n_manifests": 1,
    }


@pytest.mark.parametrize(
    "inputs",
    [
        lambda d: d[:1],  # the table without its manifest
        lambda d: [d[0], {**d[1], "run_key": "another_run"}],  # the two files of two runs
    ],
)
def test_the_job_must_declare_the_table_and_its_manifest_of_one_run(tmp_path, monkeypatch, inputs):
    from tests.scripts._stage_harness import StageIncompleteError, run_in_process

    data = _toy(tmp_path, monkeypatch, inputs=inputs)
    with pytest.raises(StageIncompleteError):
        run_in_process(_mod().PIPELINE, [], store=tmp_path / "store", data_root=data)
    (failed,) = (tmp_path / "store").rglob("only.failed.json")
    error = json.loads(failed.read_text(encoding="utf-8"))["error"]
    assert "layer3_arm_values.parquet and layer3_arm_values_manifest.json of ONE" in error
