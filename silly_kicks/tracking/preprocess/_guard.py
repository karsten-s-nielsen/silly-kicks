"""Soft physical-plausibility guard for derived kinematics (TF-65 §4.3).

NaNs implausible velocity/acceleration, counts them, and emits a dedicated ``PlausibilityWarning``.
NOT a hard raise: out-of-pitch ball frames legitimately exceed the speed bound (~6 % of GS ball rows),
so a raise would fire every match. The guard is the in-cycle safety net that neutralises the
downstream symptom from both the gap bug (fixed at source by the dense-grid reindex) and the
separately-tracked out-of-pitch ball source.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from silly_kicks._flags import _flag

from ..schema import KINEMATICS_REMOVED_VALUES
from ._config_dataclass import PreprocessConfig


class PlausibilityWarning(UserWarning):
    """A built kinematic exceeded a physical-plausibility bound and was set to NaN.

    Its own category (never an umbrella / never subclassing another sk warning) so consumers can
    filter it independently.
    """


def apply_plausibility_guard(frames: pd.DataFrame, config: PreprocessConfig | None = None) -> pd.DataFrame:
    """NaN ``vx``/``vy``/``speed`` where ``speed > max_plausible_speed``, and ``accel_x``/``accel_y``/``accel`` of a
    player where ``accel > max_plausible_accel``. ``kinematics_removed`` names what went at each row; count + warn.
    Returns a copy, and an implausible value never raises. The frames need these six columns and ``is_ball``."""
    cfg = config or PreprocessConfig.default()
    out = frames.copy()
    fast = out["speed"].to_numpy(dtype=float) > cfg.max_plausible_speed  # NaN compares False -> untouched
    sharp = (out["accel"].to_numpy(dtype=float) > cfg.max_plausible_accel) & ~_flag(out["is_ball"]).to_numpy()
    out.loc[fast, ["vx", "vy", "speed"]] = np.nan
    out.loc[sharp, ["accel_x", "accel_y", "accel"]] = np.nan
    words = np.array([None, *KINEMATICS_REMOVED_VALUES], dtype=object)
    out["kinematics_removed"] = pd.Categorical(words[fast + 2 * sharp], categories=KINEMATICS_REMOVED_VALUES)
    if fast.any() or sharp.any():
        warnings.warn(
            f"Plausibility guard: NaN'd {fast.sum()} frame(s) with speed > {cfg.max_plausible_speed} m/s "
            f"and {sharp.sum()} player frame(s) with |accel| > {cfg.max_plausible_accel} m/s^2.",
            PlausibilityWarning,
            stacklevel=2,
        )
    return out
