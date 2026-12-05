"""An empty frame returns an empty frame with the columns each preprocess function adds, as ``resample_frames`` and
``interpolate_frames`` already do: the same columns and dtypes as the function's output on a non-empty frame. A
non-empty frame whose ``frame_rate`` is all missing is refused by name (owner ruling 2026-12-04); an absent column
reads 25.0 Hz."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.tracking.preprocess import PreprocessConfig, derive_velocities, smooth_frames


def _frames(n: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "game_id": "g1",
            "period_id": 1,
            "frame_id": np.arange(n),
            "time_seconds": np.arange(n) / 25.0,
            "frame_rate": 25.0,
            "player_id": "p1",
            "is_ball": False,
            "x": np.linspace(40.0, 60.0, n).astype(np.float32),
            "y": np.linspace(30.0, 34.0, n).astype(np.float32),
        }
    )


def _smooth(frames: pd.DataFrame) -> pd.DataFrame:
    return smooth_frames(frames, config=PreprocessConfig.default())


def _velocities(frames: pd.DataFrame) -> pd.DataFrame:
    cfg = PreprocessConfig.default()
    return derive_velocities(smooth_frames(frames, config=cfg), config=cfg)


@pytest.mark.parametrize("run", [_smooth, _velocities], ids=["smooth_frames", "derive_velocities"])
def test_an_empty_frame_returns_an_empty_frame_with_the_columns_added(run) -> None:
    full = run(_frames(40))
    empty = run(_frames(40).iloc[:0])
    assert len(empty) == 0
    assert list(empty.columns) == list(full.columns)
    assert empty.dtypes.astype(str).to_dict() == full.dtypes.astype(str).to_dict()


def test_smooth_frames_refuses_an_all_missing_frame_rate() -> None:
    frames = _frames(40).assign(frame_rate=np.nan)
    with pytest.raises(ValueError, match="smooth_frames: frame_rate is all missing"):
        smooth_frames(frames, config=PreprocessConfig.default())


def test_derive_velocities_refuses_an_all_missing_frame_rate() -> None:
    cfg = PreprocessConfig.default()
    smoothed = smooth_frames(_frames(40), config=cfg).assign(frame_rate=np.nan)
    with pytest.raises(ValueError, match="derive_velocities: frame_rate is all missing"):
        derive_velocities(smoothed, config=cfg)


@pytest.mark.parametrize("run", [_smooth, _velocities], ids=["smooth_frames", "derive_velocities"])
def test_an_absent_frame_rate_reads_25_hz(run) -> None:
    # a curved path: a smoother returns a straight line unchanged at any rate and could not tell the rates apart
    frames = _frames(40).assign(
        x=lambda f: (f["x"] + 0.5 * np.sin(f["time_seconds"] * 2.0)).astype(np.float32),
        y=lambda f: (f["y"] + 0.5 * np.cos(f["time_seconds"] * 2.0)).astype(np.float32),
    )
    absent = run(frames.drop(columns="frame_rate"))
    at_25_hz = run(frames).drop(columns="frame_rate")
    at_30_hz = run(frames.assign(frame_rate=30.0)).drop(columns="frame_rate")
    assert not at_30_hz.equals(at_25_hz)  # the path tells the rates apart
    pd.testing.assert_frame_equal(absent, at_25_hz, check_exact=True)  # 25 and 30 Hz differ by < 1e-5
