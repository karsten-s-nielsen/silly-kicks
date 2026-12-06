"""`scripts/make_xshot_directional_fixture.py` as an ADR-128 pipeline (refit 4.144.0: the HF move).

The generator's stored output is the COMMITTED fixture (`tests/datasets/tracking/xshot_directional/
frozen_rows.parquet`), which the liveness tripwire reads. The pipeline must give that table back, value for value
(ADR-056: a fixture generator reproduces its committed fixture). The bytes of the file depend on the parquet
writer's version, so the compare is by frame: every column exactly, a float column within the CPU last-bit bar
(owner ruling 2026-11-23: the table built on aarch64 differs from the committed one, made on x86, by one last bit
in distance and angle columns; the same libraries give the committed values exactly on x86)."""

from __future__ import annotations

import pandas as pd
import pytest

import scripts.make_xshot_directional_fixture as M


@pytest.fixture(scope="module")
def run(tmp_path_factory) -> dict:
    """ONE pipeline run for the module (the extraction walks every frame of three slim fixtures): its table, and
    the committed file's bytes before and after it."""
    from tests.scripts._stage_harness import export, run_in_process

    tmp = tmp_path_factory.mktemp("xsdir")
    before = M.OUT.read_bytes()
    ctx = run_in_process(M.PIPELINE, [], store=tmp / "store", data_root=tmp)
    out = export(ctx, tmp / "out")
    return {
        "files": sorted(f.name for f in out.iterdir()),
        "rows": pd.read_parquet(out / "frozen_rows.parquet"),
        "before": before,
        "after": M.OUT.read_bytes(),
    }


def test_the_pipeline_reproduces_the_committed_fixture(run):
    assert run["files"] == ["frozen_rows.parquet"]
    from tests.scripts._moved_harness import assert_frames_match

    assert_frames_match(pd.read_parquet(M.OUT), run["rows"])


def test_the_run_does_not_write_into_the_repository(run):
    """The generator wrote the committed file in place; the pipeline's output is the run's output, and adopting it
    is a separate step."""
    assert run["after"] == run["before"]


def test_both_classes_are_inside_the_trained_domain(run):
    """Non-vacuity: a near class and a far class, both within the attacking third the model was trained on."""
    from silly_kicks.tracking import _xshot_occurrence as xs

    rows = run["rows"]
    assert set(rows["label"]) == {0, 1} and len(rows) >= 40
    assert rows.loc[rows["label"] == 1, "r"].max() <= rows.loc[rows["label"] == 0, "r"].min()
    assert rows["r"].max() <= xs._ATTACKING_THIRD_M
