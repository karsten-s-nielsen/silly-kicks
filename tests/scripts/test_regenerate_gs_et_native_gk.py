"""`scripts/regenerate_gs_et_native_gk.py` as an ADR-128 pipeline over the staged raw provider files (refit 4.144.0,
the HF move): what the conversion must keep beyond the golden -- the round trip to the committed fixture and each
fail-loud tripwire (another match, a missing match, a missing raw file, the wrong home team, no native goalkeeper).
"""

from __future__ import annotations

import json
import pathlib

import pandas as pd
import pytest

import scripts.regenerate_gs_et_native_gk as R
from scripts._toy_corpora import _gs_et_raw_files, _gs_et_raw_toy
from tests.scripts._stage_harness import StageIncompleteError, export, run_in_process

FIXTURE = pathlib.Path(__file__).resolve().parents[1] / "regressions" / "extratime" / "gs_et"


def _run(tmp_path, *args: str) -> pathlib.Path:
    _gs_et_raw_toy(tmp_path / "data")
    ctx = run_in_process(
        R.PIPELINE, ["--dataset", "toygsraw", *args], store=tmp_path / "store", data_root=tmp_path / "data"
    )
    return export(ctx, tmp_path / "out")


def test_the_pipeline_regenerates_the_committed_fixture(tmp_path):
    """The toy is the committed fixture turned back into the raw files it came from, so the pipeline gives the
    committed ``frames.parquet`` and ``meta.parquet`` back, value for value."""
    out = _run(tmp_path)
    assert sorted(f.name for f in out.iterdir()) == ["frames.parquet", "meta.parquet"]
    for name in ("frames.parquet", "meta.parquet"):
        pd.testing.assert_frame_equal(pd.read_parquet(out / name), pd.read_parquet(FIXTURE / name), check_exact=True)


def test_max_frames_keeps_the_first_distinct_frame_ids(tmp_path):
    frames = pd.read_parquet(_run(tmp_path, "--max-frames", "7") / "frames.parquet")
    want = sorted(pd.read_parquet(FIXTURE / "frames.parquet")["frame_id"].unique())[:7]
    assert sorted(frames["frame_id"].unique()) == want


def test_another_match_is_refused_at_planning_before_any_read(tmp_path, monkeypatch):
    """The committed fixture's identity is referenced by the README and the round-trip test: another match is refused
    when the run is planned, before a raw file is read."""
    import scripts._driver_sources as S

    def _no_read(path):
        raise AssertionError(f"read {path} before the refusal")

    monkeypatch.setattr(S, "read_dataset_bytes", _no_read)
    with pytest.raises(SystemExit, match=r"refusing to regenerate gs_et from match 1\b"):
        _run(tmp_path, "--match-id", "1")


def test_a_dataset_without_the_match_fails_loud(tmp_path):
    from scripts._toy_corpora import stage_raw_match

    stage_raw_match(tmp_path / "data" / "empty", "gradientsports", "999", {"gradientsports_999_metadata.json": b"{}"})
    with pytest.raises(SystemExit, match="match 10517 not found in the staged raw files"):
        run_in_process(R.PIPELINE, ["--dataset", "empty"], store=tmp_path / "store", data_root=tmp_path / "data")


def _raw(**changes) -> dict[str, bytes]:
    return {**_gs_et_raw_files(), **changes}


def test_a_missing_raw_file_is_named():
    raw = _raw()
    del raw["roster"]
    with pytest.raises(FileNotFoundError, match=r"missing staged GS raw files \['roster'\]"):
        R.regenerate_frames(raw, 10517, 500)


def test_the_wrong_home_team_aborts():
    meta = json.loads(_gs_et_raw_files()["metadata"])
    meta["homeTeam"], meta["awayTeam"] = meta["awayTeam"], meta["homeTeam"]
    with pytest.raises(ValueError, match="home_team_id=363 != documented 364"):
        R.regenerate_frames(_raw(metadata=json.dumps(meta).encode()), 10517, 500)


def test_a_slice_without_a_native_home_goalkeeper_aborts():
    roster = json.loads(_gs_et_raw_files()["roster"])
    for row in roster:
        if row["team"]["id"] == 364:
            row["positionGroupType"] = "OUTFIELD"
    with pytest.raises(ValueError, match="no native home goalkeeper"):
        R.regenerate_frames(_raw(roster=json.dumps(roster).encode()), 10517, 500)


def test_a_failing_tripwire_fails_the_unit_and_writes_no_fixture(tmp_path):
    """In the pipeline a tripwire is a failed unit: the run stops and no output exists."""
    _gs_et_raw_toy(tmp_path / "data")
    folder = tmp_path / "data" / "toygsraw" / "gradientsports" / "10517"
    meta_path = folder / "gradientsports_10517_metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["homeTeam"], meta["awayTeam"] = meta["awayTeam"], meta["homeTeam"]
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(StageIncompleteError):
        run_in_process(R.PIPELINE, ["--dataset", "toygsraw"], store=tmp_path / "store", data_root=tmp_path / "data")
    (failed,) = (tmp_path / "store").rglob("gradientsports__10517.failed.json")  # the frames unit; meta never ran
    assert "home_team_id=363 != documented 364" in json.loads(failed.read_text(encoding="utf-8"))["error"]
    assert not list((tmp_path / "store").rglob("*.fileset.json"))
