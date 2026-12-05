"""The preprocess functions key an entity (game, period, ball, player) on ``is_ball`` read through the seam.

A column that spells the flag two ways (``True`` and ``"True"``) keys one ball, so the output equals the bool-flag
output; a flag the seam cannot read is refused by name (owner ruling 2026-12-04).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.tracking.preprocess import (
    PreprocessConfig,
    derive_velocities,
    interpolate_frames,
    resample_frames,
    smooth_frames,
)

FLAGS = ["is_ball", "is_goalkeeper"]


def _frames(n: int = 60, hz: float = 25.0) -> pd.DataFrame:
    """One player and the ball over ``n`` frames, on a curved path (so a split entity changes every function)."""
    rng = np.random.default_rng(7)
    t = np.arange(n) / hz
    rows = []
    for pid, is_ball, seed in (("p1", False, 0.0), (None, True, 1.0)):
        rows.append(
            pd.DataFrame(
                {
                    "game_id": "g1",
                    "period_id": 1,
                    "frame_id": np.arange(n),
                    "time_seconds": t,
                    "frame_rate": hz,
                    "player_id": pid,
                    "is_ball": is_ball,
                    "is_goalkeeper": False,
                    "x": 50.0 + 5.0 * np.sin(t + seed) + np.cumsum(rng.normal(0, 0.2, n)),
                    "y": 30.0 + 3.0 * np.cos(t + seed) + np.cumsum(rng.normal(0, 0.2, n)),
                }
            )
        )
    out = pd.concat(rows, ignore_index=True)
    out.loc[out["is_ball"] & out["frame_id"].isin([20, 21]), ["x", "y"]] = np.nan  # a gap in the ball's path
    return out


def _two_spellings(frames: pd.DataFrame) -> pd.DataFrame:
    """Every second ball row's flag as the text ``"True"`` (an object column)."""
    col = frames["is_ball"].astype(object)
    ball = np.flatnonzero(frames["is_ball"].to_numpy(dtype=bool))
    col.iloc[ball[1::2]] = "True"
    return frames.assign(is_ball=col)


def _run(name: str, frames: pd.DataFrame) -> pd.DataFrame:
    cfg = PreprocessConfig.default()
    if name == "interpolate_frames":
        return interpolate_frames(frames, config=cfg)
    if name == "smooth_frames":
        return smooth_frames(frames, config=cfg)
    if name == "derive_velocities":
        return derive_velocities(smooth_frames(frames, config=cfg), config=cfg)
    return resample_frames(frames, target_hz=10.0)


NAMES = ["interpolate_frames", "smooth_frames", "derive_velocities", "resample_frames"]


@pytest.mark.parametrize("name", NAMES)
def test_two_spellings_of_the_ball_flag_key_one_ball(name: str) -> None:
    frames = _frames()
    mixed = _two_spellings(frames)
    assert (mixed["is_ball"] == "True").sum() >= 2  # non-vacuous: the ball holds both spellings
    want = _run(name, frames).drop(columns=FLAGS).reset_index(drop=True)
    got = _run(name, mixed).drop(columns=FLAGS).reset_index(drop=True)
    pd.testing.assert_frame_equal(got, want)


@pytest.mark.parametrize("name", NAMES)
def test_a_ball_flag_the_seam_cannot_read_is_refused_by_name(name: str) -> None:
    frames = _frames()
    frames = frames.assign(is_ball=frames["is_ball"].astype(object).where(~frames["is_ball"], "Y"))
    with pytest.raises(ValueError, match="flag text 'Y'"):
        _run(name, frames)


@pytest.mark.parametrize("dtype", ["category", "bool[pyarrow]"])
@pytest.mark.parametrize("name", NAMES)
def test_other_flag_dtypes_key_one_ball(name: str, dtype: str) -> None:
    # the rows interleaved by frame, so the entity sort moves them (a reading out of step with the rows splits the ball)
    frames = _frames().sort_values(["frame_id", "is_ball"], kind="mergesort").reset_index(drop=True)
    want = _run(name, frames).drop(columns=FLAGS).reset_index(drop=True)
    other = frames.assign(is_ball=frames["is_ball"].astype(pd.api.types.pandas_dtype(dtype)))
    got = _run(name, other).drop(columns=FLAGS).reset_index(drop=True)
    pd.testing.assert_frame_equal(got, want)
