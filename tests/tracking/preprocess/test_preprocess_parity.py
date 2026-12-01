"""W7: ``smooth_frames`` / ``derive_velocities`` speed-up (spec 2026-11-08 tracking-batch section 4.7; plan Task 13).

The bit identity to the pre-change code was proven against a frozen oracle (``preprocess_v4139``) and on the whole
gradientsports 10517 in the C1 record (``docs/research/tracking-compute-perf/``); the oracle ended with ruling C5
(spec section 7). The other tests in this folder pin the behaviour of each method; none pins the output bits.
The tracking-batch covariance memo (and its reuse guard) left with the merge of the refit 4.144.0 (owner ruling 69): the
batched Kalman stack (``kalman_ca_many``) is the one implementation; its oracle is the one-series pass.
"""

from __future__ import annotations

import pandas as pd

from scripts._bitwise import assert_bits_equal
from silly_kicks.tracking.preprocess import PreprocessConfig, derive_velocities, smooth_frames
from tests._prod_fixtures import make_two_game_inputs

_KINEMATICS = ["vx", "vy", "speed", "accel_x", "accel_y", "accel", "pos_var", "vel_var", "accel_var"]


def test_two_games_per_game_results():
    # TF-65 section 4.1a: a game is its own series; two games in one call equal two one-game calls
    _actions, frames = make_two_game_inputs()
    games = [g for _gid, g in frames.groupby("game_id", sort=True)]
    assert len(games) == 2
    cfg = PreprocessConfig.default()
    whole = derive_velocities(smooth_frames(frames, config=cfg), config=cfg)
    parts = pd.concat([derive_velocities(smooth_frames(g, config=cfg), config=cfg) for g in games])
    key = ["game_id", "period_id", "frame_id", "is_ball", "player_id"]
    cols = ["x_smoothed", "y_smoothed", *_KINEMATICS]
    a = whole.sort_values(key, kind="mergesort").reset_index(drop=True)[cols]
    b = parts.sort_values(key, kind="mergesort").reset_index(drop=True)[cols]
    assert_bits_equal(a, b)
