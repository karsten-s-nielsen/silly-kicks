"""`scripts/probe_tracking_baselines.py`: the per-provider tracking statistics behind the realistic synthetic fixtures.

Refit 4.144.0 (owner ruling 13): an ADR-128 pipeline. Gradient Sports, IDSSE (``sportec``) and
SkillCorner come from the staged tracking corpus, Metrica from the committed test dataset
(``tests/datasets/tracking/metrica/lakehouse_derived.parquet``). Every provider's rates are measured against its own
pitch frame; the pooled percentiles come from per-match histograms (exact to 0.01)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from scripts import probe_tracking_baselines as P


def _rows(**cols) -> pd.DataFrame:
    n = len(next(iter(cols.values())))
    base = {
        "period": [1] * n,
        "frame_rate": [25.0] * n,
        "x": [10.0] * n,
        "y": [10.0] * n,
        "speed": [1.0] * n,
        "ball_x": [10.0] * n,
        "ball_y": [10.0] * n,
        "speed_native": [True] * n,
    }
    base.update(cols)
    return pd.DataFrame(base)


def test_rates_are_measured_against_the_providers_own_pitch():
    rows = _rows(x=[-1.0, 50.0, 110.0, np.nan], y=[34.0, 70.0, 34.0, 34.0])
    spadl = P.provider_stats(P.row_counts(rows, provider="p", units="spadl_105x68"))
    assert spadl["off_pitch_x_rate"] == 0.5  # -1 and 110 of four rows (NaN x is in the denominator only)
    assert spadl["off_pitch_y_rate"] == 0.25
    assert spadl["nan_rate_x"] == 0.25
    sb = P.provider_stats(P.row_counts(rows, provider="p", units="statsbomb_120x80"))
    assert sb["off_pitch_x_rate"] == 0.25 and sb["off_pitch_y_rate"] == 0.0  # 110 and 70 lie inside 120 x 80
    assert spadl["units"] == "spadl_105x68" and sb["units"] == "statsbomb_120x80"


def test_percentiles_pool_the_histograms_of_every_match():
    a = P.row_counts(_rows(speed=[1.0, 2.0, 3.0]), provider="p", units="spadl_105x68")
    b = P.row_counts(_rows(speed=[4.0, 5.0]), provider="p", units="spadl_105x68")
    s = P.provider_stats(P.pool([a, b]))
    assert s["speed_ms_p50"] == pytest.approx(3.0) and s["speed_ms_p99"] == pytest.approx(5.0)
    assert (s["n_matches"], s["n_rows"]) == (2, 5)


def test_distance_to_ball_and_ball_rates_are_per_player_row():
    rows = _rows(x=[0.0, 3.0, 0.0], y=[0.0, 4.0, 0.0], ball_x=[0.0, 0.0, np.nan], ball_y=[0.0, 0.0, np.nan])
    s = P.provider_stats(P.row_counts(rows, provider="p", units="spadl_105x68"))
    assert s["nan_rate_ball_x"] == pytest.approx(1 / 3)
    assert s["distance_to_ball_p95"] == pytest.approx(5.0)  # the 3-4-5 row; the NaN-ball row has no distance


def test_frame_rows_put_each_frames_ball_on_its_player_rows():
    frames = pd.DataFrame(
        {
            "period_id": [1, 1, 1, 1, 1],
            "frame_id": [0, 0, 0, 1, 1],
            "frame_rate": [25.0] * 5,
            "is_ball": [False, False, True, False, False],  # frame 1 has no ball row
            "x": np.array([1.0, 2.0, 50.0, 3.0, 4.0], dtype="float32"),
            "y": np.array([1.0, 2.0, 30.0, 3.0, 4.0], dtype="float32"),
            "speed": [1.0, 2.0, np.nan, 3.0, 4.0],
            "speed_source": ["native", "derived", "unavailable", "native", "native"],
        }
    )
    rows = P.frame_rows(frames)
    assert len(rows) == 4 and rows["x"].dtype == "float64"
    assert rows["ball_x"].tolist()[:2] == [50.0, 50.0] and rows["ball_x"].iloc[2:].isna().all()
    assert rows["speed_native"].tolist() == [True, False, True, True]


def test_metrica_comes_from_the_committed_test_dataset():
    s = P.provider_stats(P.metrica_counts())
    assert s["units"] == "statsbomb_120x80" and s["n_matches"] == 1 and s["n_rows"] > 0
    assert s["frame_rate_p50"] == 25.0


def test_the_pipeline_writes_every_provider(tmp_path):
    from scripts._toy_corpora import TOY_PARAMS, toy_session
    from tests.scripts._stage_harness import export, run_in_process

    with toy_session(P.PIPELINE.module, tmp_path / "data") as (data, _env):
        ctx = run_in_process(P.PIPELINE, list(TOY_PARAMS[P.PIPELINE.module]), store=tmp_path / "s", data_root=data)
        out = export(ctx, tmp_path / "out")
    assert [f.name for f in out.iterdir()] == ["empirical_probe_baselines.json"]
    doc = json.loads((out / "empirical_probe_baselines.json").read_text(encoding="utf-8"))
    assert set(doc["providers"]) == {"metrica", "sportec", "skillcorner", "gradientsports"}
    assert doc["providers"]["sportec"]["units"] == "spadl_105x68"
    assert doc["providers"]["metrica"]["source"] == "tests/datasets/tracking/metrica/lakehouse_derived.parquet"
    assert doc["providers"]["metrica"]["speed_native_supplied"] is False  # not measurable there: the declared default
    assert doc["run_commit"]


def test_a_provider_without_matches_is_refused():
    with pytest.raises(ValueError, match="no measured rows"):
        P.baselines_document(P.metrica_counts(), dataset="toy", prov={"commit": "c", "dirty": False})
