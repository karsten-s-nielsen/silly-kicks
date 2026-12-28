"""Tracking-aware feature framework primitives.

Public surface:
- ActionFrameContext: linked-context structure consumed by per-feature kernels.
- lift_to_states: lift (actions, frames) -> Series helper to FrameAwareTransformer.
- Frames: re-export from silly_kicks.vaep.feature_framework for consumer convenience.

See ADR-005 for the integration contract; spec
docs/superpowers/specs/2026-04-30-action-context-pr1-design.md for full design.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable

import numpy as np
import pandas as pd

from silly_kicks.vaep.feature_framework import (
    FrameAwareTransformer,
    Frames,
    frame_aware,
    is_frame_aware,
)

__all__ = [
    "ActionFrameContext",
    "FrameAwareTransformer",
    "Frames",
    "frame_aware",
    "is_frame_aware",
    "lift_to_states",
]


@dataclasses.dataclass(frozen=True)
class ActionFrameContext:
    """Linkage + actor / opposite-team / defending-GK frame slices, computed once per call.

    Attributes
    ----------
    actions : pd.DataFrame
        Subset of input actions (index aligned with the per-feature output Series).
    pointers : pd.DataFrame
        link_actions_to_frames output: action_id, frame_id, time_offset_seconds,
        n_candidate_frames, link_quality_score, action_row, action_fingerprint.
    actor_rows : pd.DataFrame
        One row per linked action: the actor's frame row (player_id == action.player_id).
        Rows for unlinked actions or missing-actor cases have NaN x/y/speed.
        Keyed on ``action_row``, the position of the action in ``actions``.
    opposite_rows_per_action : pd.DataFrame
        Long-form: (action_row, opposite-team frame row) pairs. Used by geometric
        feature kernels via groupby('action_row').
    defending_gk_rows : pd.DataFrame
        Long-form: one row per (linked action, frame row) where
        ``frame.player_id == action.defending_gk_player_id`` AND ``not is_ball``.
        Empty DataFrame when ``defending_gk_player_id`` column is absent from
        ``actions``, when the ID is NaN, when the action is unlinked, or when
        the GK player is absent from the linked frame (substitution case), or when
        that frame flags another keeper of the team.
        ``reads_estimate`` is true on the row of a keeper whom no camera saw; a seen row stands first.
        Consumed by ``silly_kicks.tracking._kernels._pre_shot_gk_position``.
    flip_by_action : pd.Series
        Indexed by ``action_row``, True where the acting team attacks right-to-left and the
        sampled frame geometry must be point-reflected into action-LTR (ADR-028). Computed
        once here so every consumer re-projects on the SAME decision (ADR-045).

    Every per-action frame keys on ``action_row`` (the 0-based position of the action in
    ``actions``), never on ``action_id``: ``action_id`` repeats across games and in VAEP
    gamestate slots (spec 2026-11-08 tracking-batch section 4.9 W9.4).

    Direct construction of ``ActionFrameContext`` is not part of the public API;
    always build via ``silly_kicks.tracking.utils._resolve_action_frame_context``.

    Examples
    --------
    Build the context once and pass to multiple feature kernels::

        from silly_kicks.tracking.utils import _resolve_action_frame_context
        ctx = _resolve_action_frame_context(actions, frames)
        # ctx.actor_rows / ctx.opposite_rows_per_action / ctx.defending_gk_rows
        # consumed by per-feature kernels.
    """

    actions: pd.DataFrame
    pointers: pd.DataFrame
    actor_rows: pd.DataFrame
    opposite_rows_per_action: pd.DataFrame
    # REQUIRED -- no default. An empty flip_by_action means "reflect nothing":
    # rows["action_row"].map(empty) is all-NaN, .fillna(False) makes it all-False, and the
    # ball is silently never re-projected -- D2 restored, with no error (ADR-045). Declared
    # before the defaulted defending_gk_rows so it stays positional-required.
    flip_by_action: pd.Series
    defending_gk_rows: pd.DataFrame = dataclasses.field(default_factory=pd.DataFrame)

    @functools.cached_property
    def linked_rows(self) -> np.ndarray:
        """Boolean array, one value per ``actions`` row: True where the action has a linked frame.

        The pointers are read by position (``pointers_by_action_row``), so they are verified against
        ``actions`` and an ``action_id`` that repeats cannot mark another action as linked.

        Examples
        --------
        Count the actions that link to a frame::

            from silly_kicks.tracking.utils import _resolve_action_frame_context
            ctx = _resolve_action_frame_context(actions, frames)
            n_linked = int(ctx.linked_rows.sum())  # one boolean per row of ctx.actions
        """
        from ._link_identity import pointers_by_action_row

        return pointers_by_action_row(self.actions, self.pointers)["frame_id"].notna().to_numpy()


def lift_to_states(
    helper: Callable[[pd.DataFrame, pd.DataFrame], pd.Series],
    nb_states: int = 3,
) -> FrameAwareTransformer:
    """Lift a (actions, frames) -> Series helper to a (states, frames) -> Features transformer.

    The returned transformer is marked ``_frame_aware = True`` so
    ``VAEP.compute_features`` dispatches frames to it.

    Output columns: ``f"{helper.__name__}_a0"`` ... ``f"..._a{nb_states-1}"``. A nullable boolean, such as a mark,
    goes in as a number: 1.0, 0.0 or missing.

    Examples
    --------
    Compose a tracking-aware feature into HybridVAEP::

        from silly_kicks.vaep.hybrid import HybridVAEP, hybrid_xfns_default
        from silly_kicks.tracking.feature_framework import lift_to_states
        from silly_kicks.tracking.features import nearest_defender_distance

        v = HybridVAEP(xfns=hybrid_xfns_default + [lift_to_states(nearest_defender_distance)])
    """
    name = helper.__name__

    def transformer(states, frames):
        out = pd.DataFrame(index=states[0].index)
        for i, slot in enumerate(states[:nb_states]):
            value = helper(slot, frames)
            out[f"{name}_a{i}"] = (value.astype("float64") if value.dtype == "boolean" else value).to_numpy()
        return out

    transformer._frame_aware = True  # type: ignore[attr-defined]
    transformer.__name__ = f"lifted_{name}"
    return transformer
