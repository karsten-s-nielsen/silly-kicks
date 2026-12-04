"""Tests for the SB360 licensed-corpus validation driver (an ADR-128 pipeline since refit 4.144.0).

Runs against the committed open-360 golden slice, staged as a one-match SB360 corpus (no network). The licensed
30-match run is owner-run. The load-bearing guard is leak safety: a licensed per-match unit must never reach the
output -- only the reconciled aggregate and its manifest do.
"""

from __future__ import annotations

import json

import scripts.validate_sb360_licensed_corpus as drv


def _fixture_item():
    """The committed open-360 slice's match as `measure_match` consumes it (the loader's own StatsBomb builder)."""
    from scripts._loader_pining import build_statsbomb_match
    from scripts._toy_corpora import _SB360_SLICE

    paths = {"events": _SB360_SLICE / "events.json", "freeze_frames": _SB360_SLICE / "frames.json"}
    actions, frames, home, visible_area, _report = build_statsbomb_match(paths, 3893795)
    return (3893795, actions, frames, visible_area, home)


def _run(tmp_path, prov=None, args=()):
    from scripts._toy_corpora import _sb360_fixture_toy
    from tests.scripts._stage_harness import export, run_in_process

    _sb360_fixture_toy(tmp_path / "data")
    ctx = run_in_process(drv.PIPELINE, ["--dataset", "toysb", *args], store=tmp_path / "store",
                         data_root=tmp_path / "data", prov=prov)  # fmt: skip
    return export(ctx, tmp_path / "out")


def test_only_the_aggregate_and_its_manifest_leave_the_job(tmp_path):
    """The per-match unit (the licensed rows) stays in the job's store; the output is the reconciled aggregate and the
    manifest, nothing per match."""
    out = _run(tmp_path)
    assert sorted(f.name for f in out.iterdir()) == ["coverage.parquet", "manifest_all.json"]


def test_a_slice_that_measures_nothing_writes_no_table(tmp_path):
    """As before the move: only a corpus that measured something writes ``coverage.parquet``; the manifest of the
    run is always written."""
    pin = tmp_path / "pin.json"
    pin.write_text(json.dumps(["999"]), encoding="utf-8")  # no staged match has this id
    out = _run(tmp_path, args=("--match-ids-json", str(pin), "--tag", "w0"))
    assert sorted(f.name for f in out.iterdir()) == ["manifest_w0.json"]
    assert json.loads((out / "manifest_w0.json").read_text(encoding="utf-8"))["n_attempted"] == 0


def test_manifest_carries_provenance(tmp_path):
    """A DIRTY provenance is recorded, never laundered (`--allow-dirty` records the fact) -- tested
    deterministically, independent of the ambient checkout."""
    from tests.scripts._stage_harness import PROV

    prov = {**PROV, "commit": "deadbeefcafe", "dirty": True, "tree_state": "dirty"}
    manifest = json.loads((_run(tmp_path, prov=prov) / "manifest_all.json").read_text(encoding="utf-8"))
    # Canonical research-artifact provenance (ADR-037/ADR-056): run_commit + run_tree_dirty by name.
    assert manifest.get("run_commit") == "deadbeefcafe"
    assert manifest.get("run_tree_dirty") is True


def test_measure_match_tidy_schema_and_kinds():
    item = _fixture_item()
    frame = drv.measure_match(item)
    assert set(frame.columns) == set(drv._EMITTED_SHARD_COLUMNS)
    assert list(frame.columns) == list(drv._EMITTED_SHARD_COLUMNS)  # order is the shard schema
    kinds = set(frame["kind"])
    assert {
        "battery_column",
        "companion_source",
        "companion_fraction",
        "pitch_coverage",
        "frame_coverage",
        "roster",
    } <= kinds


def test_honest_degradation_vocabulary_is_exercised_on_real_data():
    """On the real WWC2023 slice the companions must genuinely degrade, not classify everything
    ``observed`` -- otherwise the whole coverage feature is a rubber stamp."""
    item = _fixture_item()
    frame = drv.measure_match(item)
    src = frame[frame["kind"] == "companion_source"]
    exercised = {s.split(".")[-1] for s, v in zip(src["subject"], src["value"], strict=False) if v and v > 0}
    assert {"no_polygon", "unlinked"} & exercised, f"no degradation tokens on real data: {exercised}"


def test_help_parses_and_exits_zero():
    """The parserless-scripts trap: the entry is the uniform pipeline CLI, so `--help` parses and exits 0."""
    import pytest

    from scripts._stages import main

    with pytest.raises(SystemExit) as exc:
        main(drv.PIPELINE, ["--help"])
    assert exc.value.code == 0
