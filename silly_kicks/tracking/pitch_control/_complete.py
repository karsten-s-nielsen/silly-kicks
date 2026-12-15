"""The surface of an incomplete pitch-control frame (ADR-143 point 7).

The rule of when a frame is complete is :func:`silly_kicks._missing.frame_is_incomplete` (its per-frame form; the
Spearman batch reads its batch form in ``_index.py``). An incomplete frame gets a surface of NaN (:func:`as_missing`),
never the uniform 0.5: that value stays only for a complete frame with no player row at all.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from ._surface import PitchControlSurface


def as_missing(surface: PitchControlSurface) -> PitchControlSurface:
    """``surface`` with NaN in every cell, and in every per-player cell when it is decomposed: the surface of an
    incomplete frame, so every value read from it is NaN. The grid, method, team and player ids stay."""
    per_player = surface.per_player_influence
    return dataclasses.replace(
        surface,
        surface=np.full(surface.surface.shape, np.nan),
        per_player_influence=None if per_player is None else np.full(per_player.shape, np.nan),
    )
