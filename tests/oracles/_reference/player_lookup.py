"""Oracle reference (refit spec 5.8b, the id compares inside the family loops): ``PitchControlSurface.player_share``
and ``player_surface`` as they stood before that change (one ``ids_match`` per call). Source:
silly_kicks/tracking/pitch_control/_surface.py at main 6eee84ce, copied verbatim as module functions of ``self``.
Test-only: tests/oracles/test_player_lookup_oracle.py.
"""

# ruff: noqa
# fmt: off
from __future__ import annotations

import numpy as np

from silly_kicks.id_compat import ids_match


def player_share_reference(self, player_id: int | str) -> float:
    """Fraction of player's team influence attributable to player_id.

    Denominator is the sum over teammates (same team), not all players.
    Requires decompose=True. Returns value in [0, 1].

    Examples
    --------
    Read the goalkeeper's share of their team's influence::

        surface.player_share(gk_player_id)  # -> 0.18
    """
    if self.per_player_influence is None or self.player_ids is None:
        raise ValueError("player_share() requires decompose=True when computing the pitch control surface.")
    # ADR-019: caller-supplied id scalar vs the player_ids array is a cross-source compare
    # (Int64 frame ids vs a str/int query silently match nothing under a raw ==), so route
    # it through ids_match. Byte-identical on matched dtypes.
    idx = np.where(ids_match(self.player_ids, player_id).to_numpy())[0]
    if len(idx) == 0:
        raise ValueError(f"player_id={player_id!r} not found in player_ids {self.player_ids.tolist()}")
    player_total = float(self.per_player_influence[idx[0]].sum())
    # Denominator: sum over teammates only (same team_id). team_id is drawn from
    # player_team_ids itself -- a same-source compare, so a raw == is correct here (ADR-019
    # governs cross-source id comparisons; this one cannot mismatch by construction).
    if self.player_team_ids is not None:
        team_id = self.player_team_ids[idx[0]]
        team_mask = self.player_team_ids == team_id
        team_total = float(self.per_player_influence[team_mask].sum())
    else:
        # Fallback: all players (backwards compat if team_ids unavailable)
        team_total = float(self.per_player_influence.sum())
    if team_total < 1e-10:
        return 0.0
    return player_total / team_total

def player_surface_reference(self, player_id: int | str) -> np.ndarray:
    """Per-cell influence for a single player. Shape (ny, nx).

    Examples
    --------
    Extract one player's per-cell influence field::

        ps = surface.player_surface(gk_player_id)
        ps.shape  # -> (32, 50)
    """
    if self.per_player_influence is None or self.player_ids is None:
        raise ValueError("player_surface() requires decompose=True when computing the pitch control surface.")
    # ADR-019: cross-source id compare -- see player_share() above. Byte-identical on
    # matched dtypes; resolves a value-equal id of a different dtype instead of raising.
    idx = np.where(ids_match(self.player_ids, player_id).to_numpy())[0]
    if len(idx) == 0:
        raise ValueError(f"player_id={player_id!r} not found in player_ids {self.player_ids.tolist()}")
    return np.array(self.per_player_influence[idx[0]])
