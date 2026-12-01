"""`scripts/measure_covariate_invariance.py` (ADR-051 PR 5): the reusable two-tree covariate instrument.

Refit 4.144.0: the committed SkillCorner slim comes through the kloppy gateway and carries no detection
flag, which the detection-aware extractors refuse. The instrument measures GEOMETRY, so it holds detection fixed
across its arms: every provider is read as observed (main's rule), where the extractor takes the recipe."""

from __future__ import annotations

import importlib

import pytest


@pytest.mark.slow  # the arm extracts every slim frame at both goal ends (~50 s)
def test_current_arm_runs_on_the_committed_slims():
    mod = importlib.import_module("scripts.measure_covariate_invariance")
    arm = mod._extract_arm(old_grid=False)
    ends = {k: v for k, v in arm.items() if not k.startswith("_")}  # `_geometry_version` is a stamp
    assert ends, "the current arm extracted no goal end"
    for key, cols in ends.items():
        assert cols, f"{key}: no covariate columns"
        assert all(len(v) > 0 for v in cols.values()), f"{key}: an empty covariate column"


# ---- the ADR-128 pipeline (refit 4.144.0, the HF move) ---------------------------------------------------------------

_PR5_PARENT = "ebc5dabec26a6e7c2bdbd39de0cc860524b90d9b"  # 6e3a132~1, the commit before ADR-051 PR 5's geometry


def test_the_baseline_tree_is_the_named_commit(tmp_path):
    """The baseline arm reads a checkout of ``--baseline-commit`` (git archive), never the current tree."""
    import subprocess

    mod = importlib.import_module("scripts.measure_covariate_invariance")
    tree = mod.baseline_tree(_PR5_PARENT, tmp_path / "baseline")
    want = subprocess.run(  # noqa: S603 -- git on a fixed commit of this repository
        ["git", "show", f"{_PR5_PARENT}:silly_kicks/tracking/_geometry.py"],  # noqa: S607
        capture_output=True,
        check=True,
    ).stdout
    assert (tree / "silly_kicks" / "tracking" / "_geometry.py").read_bytes().replace(b"\r\n", b"\n") == want.replace(
        b"\r\n", b"\n"
    )


@pytest.mark.parametrize("bad", ["ebc5dab", "HEAD~1", "6e3a132~1", "x" * 40])
def test_a_baseline_that_is_not_a_full_commit_sha_is_refused(tmp_path, bad):
    mod = importlib.import_module("scripts.measure_covariate_invariance")
    with pytest.raises(ValueError, match="40-hex"):
        mod.baseline_tree(bad, tmp_path / "baseline")


@pytest.mark.slow  # three arms over every slim frame (~3 min)
def test_the_pipeline_writes_the_table_and_its_status(tmp_path):
    import json

    from scripts._toy_corpora import TOY_PARAMS, build_toy_for
    from tests.scripts._stage_harness import export, run_in_process

    mod = importlib.import_module("scripts.measure_covariate_invariance")
    data = build_toy_for(mod.PIPELINE.module, tmp_path / "data")
    ctx = run_in_process(mod.PIPELINE, list(TOY_PARAMS[mod.PIPELINE.module]), store=tmp_path / "store", data_root=data)
    out = export(ctx, tmp_path / "out")
    assert sorted(f.name for f in out.iterdir()) == ["metrics.json", "report.md"]
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["status"] == "ok", metrics["breaches"]
    assert metrics["baseline_geometry_version"] != metrics["current_geometry_version"]
    assert metrics["baseline_commit"] == _PR5_PARENT and metrics["run_commit"]
