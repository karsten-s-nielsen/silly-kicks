"""The five Stage-B ghost-GK prod probes as ADR-128 pipelines (refit 4.144.0, owner ruling 25).

Each probe reads the full ghost-GK artifact from the private dataset ``ghost_gk_full`` (here the toy: a small model
fit on closed-form features, saved, with the three per-sample training arrays written into its npz as the legacy
artifact holds them) and prints what its DGX run printed. These tests pin the lines that do not measure the machine:
the shapes, the collisions, the spreads; the timing and memory lines are only required to be present."""

from __future__ import annotations

import importlib
import re
import sys

import pytest

_HARNESS = "docs.research.ghost_gk_spread_aggregates.harness"
#: The probes read ``resource`` and probe 4 forks: POSIX only, as on the DGX and HF (the source test runs anywhere).
posix_only = pytest.mark.skipif(sys.platform == "win32", reason="the probes read resource and fork (POSIX only)")


def _out(tmp_path, n: int) -> list[str]:
    from scripts._toy_corpora import TOY_PARAMS, build_toy_for
    from tests.scripts._stage_harness import export, run_in_process

    module = f"{_HARNESS}.12_prod_probe{n}"
    data = build_toy_for(module, tmp_path / "data")
    probe = importlib.import_module(module)
    ctx = run_in_process(probe.PIPELINE, list(TOY_PARAMS[module]), store=tmp_path / "store", data_root=data)
    return (export(ctx, tmp_path / "out") / "probe.out").read_text(encoding="utf-8").splitlines()


def _one(lines: list[str], pattern: str) -> re.Match:
    hits = [m for m in (re.fullmatch(pattern, ln) for ln in lines) if m]
    assert len(hits) == 1, (pattern, lines)
    return hits[0]


def test_the_toy_is_a_full_artifact_the_library_loads(tmp_path):
    from scripts._toy_corpora import GHOST_FULL_TOY_ROWS, build_toy_for
    from silly_kicks.tracking._ghost_gk import GhostGkModel

    data = build_toy_for(f"{_HARNESS}.12_prod_probe1", tmp_path / "data")
    m = GhostGkModel.load(data / "toyghost")
    assert m._training_leaves is not None and m._training_leaves.shape[0] == GHOST_FULL_TOY_ROWS
    assert m._training_gk_x is not None and len(m._training_gk_x) == GHOST_FULL_TOY_ROWS


@posix_only
def test_probe1_prints_the_leaves_and_the_nonzero_rows_per_block(tmp_path):
    from scripts._toy_corpora import GHOST_FULL_TOY_ROWS

    lines = _out(tmp_path, 1)
    m = _one(lines, r"training_leaves \((\d+), (\d+)\) \w+ bytes GB [\d.]+")
    assert int(m.group(1)) == GHOST_FULL_TOY_ROWS
    nonzero = [ln for ln in lines if ln.startswith("   nonzero rows q0:")]
    assert len(nonzero) == 3 and len({ln for ln in nonzero}) == 1  # the same first query in every block
    assert sum(ln.startswith("leaf_match_weights q=") for ln in lines) == 3


@posix_only
def test_probe2_finds_every_cached_query_among_the_training_rows(tmp_path):
    lines = _out(tmp_path, 2)
    _one(lines, r"COLLISION: 8/8 query leaf-vectors exactly match a training row")  # the cache IS the training set
    m = _one(lines, r"spread\[0\] (\S+) mean (\S+) (\S+)")
    assert float(m.group(1)) > 0.0
    assert sum(ln.startswith("predict_density batch=4 rep") for ln in lines) == 2


@posix_only
def test_probe3_reports_the_absent_control_and_the_leave_self_out_spreads(tmp_path):
    lines = _out(tmp_path, 3)
    _one(lines, r"\[A\] 36k artifact not present.*")
    rows = [ln for ln in lines if ln.startswith("[B] row ")]
    assert len(rows) == 3
    for ln in rows:
        m = re.fullmatch(
            r"\[B\] row \d+: n_twins=(\d+) spread_seen=(\S+) spread_leave_self_out=(\S+) rel_delta=\S+", ln
        )
        assert m and int(m.group(1)) >= 1  # a cached query is its own training twin


@posix_only
def test_probe4_runs_the_worker_pools_and_samples_the_spreads(tmp_path):
    lines = _out(tmp_path, 4)
    assert [int(re.findall(r"workers=(\d+)", ln)[0]) for ln in lines if ln.startswith("[P] workers=")] == [
        4,
        8,
        16,
    ]
    m = _one(lines, r"\[P\] sample spreads \[(.*)\]")
    assert len(m.group(1).split(",")) == 5


@posix_only
def test_probe5_prints_the_stock_block_size(tmp_path):
    from scripts._toy_corpora import GHOST_FULL_TOY_ROWS, GHOST_FULL_TOY_TREES

    lines = _out(tmp_path, 5)
    want = f"{64 * GHOST_FULL_TOY_ROWS * GHOST_FULL_TOY_TREES / 1e9:.1f}"
    _one(lines, rf"eq block bytes at stock query_block=64: {re.escape(want)} GB")
    assert sum(ln.startswith("STOCK _leaf_match_weights 64 queries:") for ln in lines) == 1


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_each_probe_reads_only_the_dataset(n):
    """No probe reads a home folder or an absolute path any more: its only input is the dataset."""
    import pathlib

    src = pathlib.Path(f"docs/research/ghost_gk_spread_aggregates/harness/12_prod_probe{n}.py").read_text("utf-8")
    assert "home()" not in src and "sk_stageB_448" not in src
