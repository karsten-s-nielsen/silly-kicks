"""Oracle reference (refit spec 5.8b, the OBSO family's pass-window precompute): ``_precompute_obso_lookup`` as it
stood before that change (one ``groupby.get_group`` per window frame). Source: silly_kicks/tracking/features.py at main
6eee84ce, copied verbatim; only the name differs and its function-local relative imports are absolute. Test-only: tests/oracles/test_obso_lookup_oracle.py.
"""

# ruff: noqa
# fmt: off
from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from silly_kicks.tracking import _kernels
from silly_kicks.tracking.features import (
    _PASS_TYPE_IDS,
    FIELD_LENGTH,
    FIELD_WIDTH,
    acting_team_attacks_rtl,
)
from silly_kicks.tracking.pitch_control import PitchControlCache


def precompute_obso_lookup_reference(
    actions: pd.DataFrame,
    frames: pd.DataFrame,
    *,
    links: pd.DataFrame | None = None,
    transition_grid: np.ndarray | None = None,
    epv_grid: np.ndarray | None = None,
    pitch_control_method: Literal["spearman", "fernandez_bornn", "voronoi"] = "spearman",
    pre_seconds: float = 3.0,
    post_seconds: float = 1.0,
    pitch_control_cache: PitchControlCache | None = None,
) -> dict[int, dict[str, float]]:
    """Run OBSO computation for all pass actions, return row-index lookup.

    Returns dict mapping row position (0-based) to OBSO triplet dict.
    """
    from silly_kicks.tracking._obso import _get_default_grids, compute_pass_obso
    from silly_kicks.tracking._velocity_availability import zero_velocity_if_unavailable
    from silly_kicks.tracking.pitch_control import PitchControlCache as _PitchControlCache

    # One cache across all passes so overlapping pass windows reuse surfaces
    # (TF-7 shared surface). A caller-supplied cache extends reuse across
    # feature families in a single enrichment pass.
    cache = pitch_control_cache if pitch_control_cache is not None else _PitchControlCache()

    # ADR-063: the SINGLE obso velocity seam. Shared by add_obso, the per-Series obso_actual/peak/
    # optimal (obso_xfns), and add_pausa -> add_obso -> pausa_xfns. A declared-velocity-less frame
    # set (SB360) gets the zero-velocity model (already the pre-existing behaviour, now principled);
    # a forgotten derive_velocities() RAISES here, before any per-pass work -- UNIFORMLY across every
    # obso/pausa public entry -- rather than the old unconditional zero-fill silently accepting it.
    # REPLACES that loose block. compute_pass_obso's per-window `_ensure_velocity_columns` is then a
    # no-op on this path (windows are sliced from the already-prepared frames).
    frames = zero_velocity_if_unavailable(frames, method=pitch_control_method)

    # Dup-action_id-safe frame-id resolution by position (ADR: frame-aware xfns resolve
    # frame_id by position, never .at on a non-unique action_id). Here it gates "is this
    # action linked"; the OBSO window is time-based below.
    fid_by_pos = _kernels.resolve_frame_ids_by_position(actions, frames, links=links)

    # --- ADR-028 per-action orientation (ADR-041 amendment; DEFECT A) -------------------
    # Frames are home-attacks-right; actions are acting-team-LTR. For an RTL-acting team
    # BOTH of these are needed, and they are jointly invariant at the target itself
    # (epv_rtl[col(105-x)] == epv[col(x)]) -- what actually moves is WHICH frame location's
    # pitch control is sampled, plus the orientation of the surface-wide peak/optimal scan:
    #   (a) the action-LTR target must be point-reflected into frame coordinates, and
    #   (b) the attack-LTR EPV grid must be POINT-reflected into frame orientation.
    # transition_grid is orientation-neutral (ball-anchored) and is NOT flipped.
    #
    # NOTE (4.71.0) -- `compute_space_created` reads this SAME public parameter the OTHER way: it
    # treats transition_grid as attack-LTR and point-reflects it. That divergence pre-dates RC3 (its
    # opponent branch has always flipped it), and RC3 made that module internally consistent rather
    # than introducing the split. Latent on the default grid, which is symmetric to 4.44e-16, but a
    # caller injecting an ASYMMETRIC transition_grid into both aggregators will see them disagree.
    # Reconciling them is a deliberate follow-up, not a silent tidy-up: either direction changes
    # shipped values for one of the two.
    #
    # BOTH axes, not just x (ADR-041 second pass): ADR-028's relation is x->105-x AND
    # y->68-y, so the grid transform is [::-1, ::-1]. An x-only flip is exact only for a
    # y-symmetric grid -- which the synthetic ramp default is, and a fitted xT surface
    # nearly is, so the error hid behind both. Pinned by
    # tests/tracking/test_obso_orientation.py::TestEpvIsReflectedOnBothAxes.
    # Nullable: <NA> marks an action whose direction the frames do not resolve. The EPV grid is
    # built in attack-LTR and reflected per action, so a guessed direction selects the wrong grid
    # -- the row would carry a real OBSO value read off a mirrored surface.
    flip_rtl = acting_team_attacks_rtl(actions, frames)
    transition_grid, epv_grid = _get_default_grids(transition_grid, epv_grid)
    epv_grid_rtl = np.ascontiguousarray(np.asarray(epv_grid)[::-1, ::-1])

    # Group frames for windowing
    frame_groups = frames.groupby(["period_id", "frame_id"])

    # Identify pass actions
    pass_mask = actions["type_id"].isin(_PASS_TYPE_IDS)

    # Loop-invariant hoist: precompute one sorted (frame_id, time_seconds) table
    # per period once, instead of rebuilding it for every pass action (was
    # O(passes x frames)). Identical output.
    period_frame_times: dict = {
        pid: grp.drop_duplicates("frame_id")[["frame_id", "time_seconds"]].sort_values("time_seconds")
        for pid, grp in frames.groupby("period_id")
    }

    lookup: dict[int, dict[str, float]] = {}

    for i, (_idx, action_row) in enumerate(actions.iterrows()):
        if not pass_mask.iloc[i]:
            continue

        if np.isnan(fid_by_pos[i]):
            continue

        period_id = int(action_row["period_id"])
        action_time = action_row["time_seconds"]
        team_id = action_row["team_id"]
        target_x = action_row["end_x"]
        target_y = action_row["end_y"]

        if pd.isna(target_x) or pd.isna(target_y) or pd.isna(team_id):
            continue

        # Per-action orientation (see the block above the loop). NaN targets are skipped
        # first, so the reflection only ever runs on real coordinates.
        if pd.isna(flip_rtl.iloc[i]):
            continue  # unresolved direction -> NaN row, like the NaN-target skip just above
        if flip_rtl.iloc[i]:
            target_x = FIELD_LENGTH - float(target_x)
            target_y = FIELD_WIDTH - float(target_y)
            epv_for_action = epv_grid_rtl
        else:
            epv_for_action = epv_grid

        # Build frame window around the pass (per-period table precomputed above)
        unique_frame_times = period_frame_times.get(period_id)
        if unique_frame_times is None:
            continue
        t_min = action_time - pre_seconds
        t_max = action_time + post_seconds
        window_fids = unique_frame_times[
            (unique_frame_times["time_seconds"] >= t_min) & (unique_frame_times["time_seconds"] <= t_max)
        ]["frame_id"].values

        if len(window_fids) == 0:
            continue

        # Build list of single-frame DataFrames for the window
        window_frames: list[pd.DataFrame] = []
        event_idx = 0
        closest_dist = float("inf")
        for w_idx, wfid in enumerate(window_fids):
            try:
                wf = frame_groups.get_group((period_id, int(wfid)))
                window_frames.append(wf)
            except KeyError:
                window_frames.append(pd.DataFrame())
                continue

            # Find closest frame to action time
            wf_time = wf["time_seconds"].iloc[0] if len(wf) > 0 else float("inf")
            dist = abs(wf_time - action_time)
            if dist < closest_dist:
                closest_dist = dist
                event_idx = w_idx

        # Filter out empty frames
        valid_window = [wf for wf in window_frames if len(wf) > 0]
        if not valid_window:
            continue

        # Recompute event_idx after filtering
        event_idx_adjusted = min(event_idx, len(valid_window) - 1)

        try:
            result = compute_pass_obso(
                valid_window,
                event_frame_idx=event_idx_adjusted,
                target_position=(float(target_x), float(target_y)),
                attacking_team_id=team_id,
                transition_grid=transition_grid,
                epv_grid=epv_for_action,
                pitch_control_method=pitch_control_method,
                pitch_control_cache=cache,
            )
            lookup[i] = result
        except (ValueError, KeyError, IndexError):
            # Frame-level failures (degenerate geometry, missing frame) are
            # non-fatal and skipped; unexpected errors now propagate so real
            # bugs surface rather than being masked as NaN. (ADR-002
            # no-silent-swallow; luxury-lakehouse is currently the only
            # downstream consumer, so narrowing the catch surprises no
            # third party.)
            continue

    return lookup
