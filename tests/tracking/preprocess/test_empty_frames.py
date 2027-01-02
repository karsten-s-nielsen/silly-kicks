"""An empty frame returns an empty frame with the columns each preprocess function adds, as ``resample_frames`` and
``interpolate_frames`` already do: the same columns and dtypes as the function's output on a non-empty frame."""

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
