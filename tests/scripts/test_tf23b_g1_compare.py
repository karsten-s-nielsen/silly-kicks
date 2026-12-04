"""`scripts/_tf23b_g1_compare.py` as an ADR-128 pipeline (refit 4.144.0): the per-match compare, the
printed result, and the two dump runs read through their declared indexes."""

from __future__ import annotations

import json

import pandas as pd
import pytest

import scripts._tf23b_g1_compare as C
from scripts._toy_corpora import _g1_frames

MODULE = "scripts._tf23b_g1_compare"


def test_identical_frames_are_a_no_op():
    r = C.compare_match("m.parquet", _g1_frames(1, (1, 2)), _g1_frames(1, (1, 2)))
    assert r == {"match": "m.parquet", "period5": False, "identical": True}


def test_a_dtype_change_alone_is_a_change():
    """Strict dtypes: the same values as another dtype are NOT a no-op."""
    base = _g1_frames(1, (1, 2))
    r = C.compare_match("m.parquet", base, base.astype({"frame_id": "int32"}))
    assert r["identical"] is False and r["detail"]["diff_periods"] == []


def test_a_value_change_names_its_periods_and_its_size():
    r = C.compare_match("m.parquet", _g1_frames(1, (1, 2, 3)), _g1_frames(1, (1, 2, 3), shift=0.25))
    assert r["identical"] is False
    assert r["detail"] == {
        "match": "m.parquet",
        "shape_base": [18, 5],
        "shape_tree": [18, 5],
        "diff_periods": [3],
        "max_abs_dx": 0.25,
        "max_abs_dy": 0.125,
    }


def test_a_shape_change_is_reported_by_its_shapes_only():
    r = C.compare_match("m.parquet", _g1_frames(1, (1, 2)), _g1_frames(1, (1, 2), rows=7))
    assert r["detail"] == {"match": "m.parquet", "shape_base": [12, 5], "shape_tree": [14, 5]}


def test_period_five_is_flagged_from_the_base_frames():
    assert C.compare_match("m.parquet", _g1_frames(1, (1, 5)), _g1_frames(1, (1, 5)))["period5"] is True


def test_the_printed_result_keeps_its_form():
    records = [
        {"match": "a.parquet", "period5": False, "identical": True},
        {
            "match": "b.parquet",
            "period5": True,
            "identical": False,
            "detail": {"match": "b.parquet", "shape_base": [2, 5], "shape_tree": [3, 5]},
        },
    ]
    assert C.result_lines(records, ["c.parquet"], []) == [
        "WARNING: file-set mismatch — only_base=['c.parquet'] only_tree=[]",
        "=== G1 RESULT: 2 matches compared ===",
        "NO-OP (byte-identical, strict dtype): 1",
        "CHANGED (retrain scope): 1",
        "  - {'match': 'b.parquet', 'shape_base': (2, 5), 'shape_tree': (3, 5)}",
        "PERIOD-5 (PSO) matches: 1 -> ['b.parquet']",
        "CHANGED_MATCH_IDS=b.parquet",
        "PERIOD5_MATCH_IDS=b.parquet",
    ]
    assert C.result_lines(records[:1], [], [])[0] == "=== G1 RESULT: 1 matches compared ==="  # no warning line


def _run_toy(tmp_path, monkeypatch):
    from scripts._toy_corpora import toy_session
    from tests.scripts._stage_harness import export, run_in_process

    with toy_session(MODULE, tmp_path / "data") as (data, env):
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        ctx = run_in_process(C.PIPELINE, [], store=tmp_path / "store", data_root=data)
        return export(ctx, tmp_path / "out")


def test_the_pipeline_compares_the_matches_of_both_dumps(tmp_path, monkeypatch):
    """Each frames file is read from its dump run by the path and sha256 that the run's declared index gives."""
    out = _run_toy(tmp_path, monkeypatch)
    assert sorted(f.name for f in out.iterdir()) == ["compare.json", "compare.out"]
    result = json.loads((out / "compare.json").read_text(encoding="utf-8"))
    assert [(r["match"], r["identical"], r["period5"]) for r in result["matches"]] == [
        ("gradientsports_10501.parquet", True, False),
        ("gradientsports_10502.parquet", False, False),
        ("gradientsports_10503.parquet", False, False),
        ("gradientsports_10504.parquet", True, True),
    ]
    assert result["only_base"] == ["idsse_DFL-MAT-0001.parquet"]
    assert result["only_tree"] == ["idsse_DFL-MAT-0002.parquet"]
    lines = (out / "compare.out").read_text(encoding="utf-8").splitlines()
    assert lines[1:4] == [
        "=== G1 RESULT: 4 matches compared ===",
        "NO-OP (byte-identical, strict dtype): 2",
        "CHANGED (retrain scope): 2",
    ]


def test_a_frames_file_that_is_not_the_indexed_bytes_is_refused(tmp_path, monkeypatch):
    """The index pins each frames file: other bytes under the same name fail the unit, never compare."""
    from scripts._toy_corpora import toy_session
    from tests.scripts._stage_harness import StageIncompleteError, run_in_process

    with toy_session(MODULE, tmp_path / "data") as (data, env):
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        frames = data / "_campaign" / "g1tree" / "dump" / "frames" / "gradientsports_10501.parquet"
        pd.read_parquet(frames).assign(x=0.0).to_parquet(frames, index=False)
        with pytest.raises(StageIncompleteError, match="matches"):
            run_in_process(C.PIPELINE, [], store=tmp_path / "store", data_root=data)
    (failed,) = (tmp_path / "store").rglob("gradientsports_10501.failed.json")
    assert "sha256" in json.loads(failed.read_text(encoding="utf-8"))["error"]


def test_the_job_must_declare_the_two_dump_indexes(tmp_path, monkeypatch):
    from scripts._driver_sources import CAMPAIGN_INPUTS_ENV
    from tests.scripts._stage_harness import StageIncompleteError, run_in_process

    monkeypatch.delenv(CAMPAIGN_INPUTS_ENV, raising=False)
    with pytest.raises(StageIncompleteError):
        run_in_process(C.PIPELINE, [], store=tmp_path / "store", data_root=tmp_path)
    (failed,) = (tmp_path / "store").rglob("only.failed.json")
    assert "exactly TWO campaign inputs" in json.loads(failed.read_text(encoding="utf-8"))["error"]
