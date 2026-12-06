"""Oracle reference (refit spec 5.3, the vectorized ghost-GK feature build): the per-frame feature build as it
stood before that change. Source: silly_kicks/tracking/_ghost_gk.py at main 6eee84ce with this release's action-time
change to the score and phase callbacks (the three-argument lookups), copied verbatim; only the two function names
differ. Test-only: tests/oracles/test_ghost_gk_features_oracle.py compares it with the live build, bit for bit.
"""

# ruff: noqa
# fmt: off
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, QhullError

from silly_kicks.id_compat import ids_match, same_id
from silly_kicks.tracking import _geometry as _geo
from silly_kicks.tracking._ghost_gk import (
    _FIELD_LENGTH,
    _GOAL_Y,
    _VELOCITY_WINDOW_S,
    GHOST_GK_FEATURE_NAMES,
    GHOST_GK_FEATURE_NAMES_POSITION_ONLY,
    GhostFeatureSet,
    _to_gr_vx,
    _to_gr_vy,
    _to_gr_x,
    _to_gr_y,
    resolve_defended_goals,
)


def extract_ghost_gk_features_reference(
    frame_data: pd.DataFrame,
    *,
    gk_team_id: float | int | str,
    goal_x: float = 0.0,
    score_diff: float = 0.0,
    phase: int = 0,
    ball_carrier_team_id: float | int | str | None = None,
    prev_defensive_line_x: float | None = None,
    prev_defending_centroid_x: float | None = None,
    dt: float = _VELOCITY_WINDOW_S,
    feature_set: GhostFeatureSet = "faithful",
) -> pd.DataFrame:
    """Extract 26 ghost-GK features from frame data in goal-relative coords.

    Accepts a single frame (one game_id/period_id/frame_id group) and
    returns a single-row DataFrame. Called in a vectorized batch by
    compute_ghost_gk.

    Input frames MUST be in LTR-normalized convention (home attacks right
    in all periods). The goal_x parameter specifies which end the GK
    defends: 0.0 for the home GK, 105.0 for the away GK.

    Parameters
    ----------
    frame_data : pd.DataFrame
        All rows for one frame — players + ball.
    gk_team_id : float | int | str
        Team ID of the GK whose ghost position we predict. ``float`` is admitted
        deliberately, not as a convenience: a float-backed team id is what a merge or an
        NaN-carrying column leaves behind (``infer_ball_carrier`` emits boxed floats, and
        the zero-row serve path types ``gk_team_id`` float64), and ``ids_match`` resolves
        it via ``canonical_id`` -- ``canonical_id(366.0) == canonical_id("366")``. Typing
        it away would have made the ONE dtype this function must survive unrepresentable.
    goal_x : float
        x-coordinate of the defending goal (0.0 or 105.0).
    score_diff : float
        GK's team score minus opponent.
    phase : int
        0 = open_play, 1 = set_piece, 2 = goal_kick.
    ball_carrier_team_id : float | int | str | None
        Team currently in possession. Same id-dtype latitude as ``gk_team_id`` above --
        this is precisely the column ``infer_ball_carrier`` hands over as boxed floats.
    prev_defensive_line_x : float | None
        Previous frame's defensive line x (for velocity).
    prev_defending_centroid_x : float | None
        Previous frame's defending centroid x.
    dt : float
        Time delta for velocity computation.

    Returns
    -------
    pd.DataFrame
        Single-row DataFrame with 26 columns (GHOST_GK_FEATURE_NAMES).

    Examples
    --------
    Extract the 26-column feature row for a single frame::

        features = extract_ghost_gk_features(frame, gk_team_id=1, goal_x=0.0)
        features.shape  # (1, 26)
    """
    # --- Coordinate transform (ADR-089 both-axes; helpers are module-level, shared with serve) ---
    flip = goal_x > 50.0

    # --- Ball ---
    ball = frame_data[frame_data["is_ball"].astype(bool)]
    if len(ball) > 0:
        bx_raw = float(ball["x"].iloc[0])
        by_raw = float(ball["y"].iloc[0])
        bvx_raw = float(ball["vx"].iloc[0]) if "vx" in ball.columns else np.nan
        bvy_raw = float(ball["vy"].iloc[0]) if "vy" in ball.columns else np.nan
    else:
        bx_raw = by_raw = bvx_raw = bvy_raw = np.nan

    ball_x = _to_gr_x(bx_raw, flip)
    ball_y = _to_gr_y(by_raw, flip)
    ball_vx = _to_gr_vx(bvx_raw, flip)
    ball_vy = _to_gr_vy(bvy_raw, flip)
    ball_speed = float(np.sqrt(bvx_raw**2 + bvy_raw**2)) if not np.isnan(bvx_raw) else np.nan
    ball_dist = float(np.sqrt(ball_x**2 + (ball_y - _GOAL_Y) ** 2)) if not np.isnan(ball_x) else np.nan

    # --- Player splits ---
    players = frame_data[~frame_data["is_ball"].astype(bool)]
    # ADR-019: gk_team_id is a caller-supplied scalar and need NOT share the frames'
    # team_id dtype (GS emits nullable Int64; sportec/kloppy carry object strings). A raw
    # compare is silently all-False across dtypes -> an EMPTY defending split and a corrupt
    # feature row rather than an error.
    #
    # The attacking split is `~ids_match`, NOT `ids_differ`: ids_differ requires BOTH sides
    # present, so it would move an NA-team player out of `attacking` (where the original
    # `!=` put it) into neither split. `~ids_match` reproduces the original NA semantics
    # exactly -- for an NA player team_id AND for an NA gk_team_id.
    _is_gk_team = ids_match(players["team_id"], gk_team_id)
    _is_gk_flag = players["is_goalkeeper"].astype(bool)
    defending = players[_is_gk_team & ~_is_gk_flag]
    attacking = players[~_is_gk_team & ~_is_gk_flag]
    gk_rows = players[_is_gk_team & _is_gk_flag]

    # --- Defensive line ---
    if len(defending) > 0:
        def_xs = np.asarray(defending["x"].apply(lambda v: _to_gr_x(v, flip)).values)
        sorted_xs = np.sort(def_xs)
        n_back = min(4, len(sorted_xs))
        defensive_line_x = float(np.median(sorted_xs[:n_back]))
        deepest_defender_x = float(sorted_xs[0])
        defensive_line_width = float(defending["y"].max() - defending["y"].min())
    else:
        defensive_line_x = deepest_defender_x = defensive_line_width = np.nan

    if len(gk_rows) > 0 and not np.isnan(defensive_line_x):
        gk_x_gr = _to_gr_x(float(gk_rows["x"].iloc[0]), flip)
        defensive_line_depth = abs(defensive_line_x - gk_x_gr)
    else:
        defensive_line_depth = np.nan

    # --- Attacking players ---
    if len(attacking) > 0:
        atk_xs = np.asarray(attacking["x"].apply(lambda v: _to_gr_x(v, flip)).values)
        atk_ys = np.asarray(attacking["y"].apply(lambda v: _to_gr_y(v, flip)).values)
        nearest_atk_x = float(np.min(atk_xs))
        atk_cx = float(np.mean(atk_xs))
        atk_cy = float(np.mean(atk_ys))
        # atk_xs/atk_ys are goal-relative (both axes, ADR-089), which is what the helper expects.
        in_box = _geo.in_penalty_area_goal_relative_array(atk_xs, atk_ys)
        attackers_in_box = int(np.sum(in_box))
    else:
        nearest_atk_x = atk_cx = atk_cy = np.nan
        attackers_in_box = 0

    # --- Defenders behind ball ---
    if len(defending) > 0 and not np.isnan(ball_x):
        def_xs_arr = np.asarray(defending["x"].apply(lambda v: _to_gr_x(v, flip)).values)
        defenders_behind_ball = int(np.sum(def_xs_arr < ball_x))
    else:
        defenders_behind_ball = 0

    # --- Spatial geometry ---
    ball_to_goal_angle = float(np.arctan2(ball_y - _GOAL_Y, ball_x)) if not np.isnan(ball_x) else np.nan

    if len(attacking) > 0 and not np.isnan(ball_x):
        atk_xs_rel = np.asarray(attacking["x"].apply(lambda v: _to_gr_x(v, flip)).values)
        atk_ys_rel = np.asarray(attacking["y"].apply(lambda v: _to_gr_y(v, flip)).values)
        dists = np.sqrt((atk_xs_rel - ball_x) ** 2 + (atk_ys_rel - ball_y) ** 2)
        ball_to_nearest_atk = float(np.min(dists))
    else:
        ball_to_nearest_atk = np.nan

    if len(defending) >= 3:
        coords = np.column_stack(
            [
                np.asarray(defending["x"].apply(lambda v: _to_gr_x(v, flip)).values),
                np.asarray(defending["y"].apply(lambda v: _to_gr_y(v, flip)).values),
            ]
        )
        try:
            hull = ConvexHull(coords)
            compactness = float(hull.volume)
        except QhullError:
            compactness = np.nan
    else:
        compactness = np.nan

    ball_in_own_half = 1.0 if (not np.isnan(ball_x) and ball_x < _FIELD_LENGTH / 2) else 0.0
    # ADR-019 scalar-vs-scalar seam. `ball_carrier_team_id` may reach here from the public
    # `carrier=` cache kwarg with a dtype the frames do not share, in which case a raw
    # compare pins team_in_possession to 0 for every row. `same_id` also subsumes the
    # try/except this replaced: it returns False for None/pd.NA/NaN on either side rather
    # than raising (the fence's stated reason -- "pd.NA comparison raises TypeError" -- is
    # handled inside `_canonical`), so the None/NA/NaN behaviour is unchanged.
    team_in_poss = 1.0 if same_id(ball_carrier_team_id, gk_team_id) else 0.0
    period_clamped = min(int(frame_data["period_id"].iloc[0]), 2)
    time_s = float(frame_data["time_seconds"].iloc[0]) if "time_seconds" in frame_data.columns else 0.0

    # --- Velocity (actual dt from consecutive frames) ---
    if prev_defensive_line_x is not None and not np.isnan(defensive_line_x):
        def_line_speed = (defensive_line_x - prev_defensive_line_x) / dt
    else:
        def_line_speed = np.nan

    if prev_defending_centroid_x is not None and len(defending) > 0:
        def_cx = float(np.mean(np.asarray(defending["x"].apply(lambda v: _to_gr_x(v, flip)).values)))
        def_centroid_vx = (def_cx - prev_defending_centroid_x) / dt
    else:
        def_centroid_vx = np.nan

    row = [
        ball_x,
        ball_y,
        ball_vx,
        ball_vy,
        ball_dist,
        defensive_line_x,
        defensive_line_depth,
        defensive_line_width,
        attackers_in_box,
        nearest_atk_x,
        atk_cx,
        atk_cy,
        defenders_behind_ball,
        deepest_defender_x,
        phase,
        team_in_poss,
        score_diff,
        time_s,
        period_clamped,
        ball_to_goal_angle,
        ball_to_nearest_atk,
        compactness,
        ball_in_own_half,
        ball_speed,
        def_line_speed,
        def_centroid_vx,
    ]
    # Feature-set-driven final assembly of ONE computation (DRY): position_only selects the same
    # values minus the 5 velocity features. On a lone freeze frame the dropped velocity features would
    # be NaN (no vx/vy, no predecessor for the cross-frame derivatives) -- but they are not selected,
    # so the 21-vector is finite (the single-frame obligation).
    _values = dict(zip(GHOST_GK_FEATURE_NAMES, row, strict=True))
    _names = GHOST_GK_FEATURE_NAMES_POSITION_ONLY if feature_set == "position_only" else GHOST_GK_FEATURE_NAMES
    return pd.DataFrame([[_values[c] for c in _names]], columns=_names)


def extract_all_ghost_gk_features_reference(
    frames: pd.DataFrame,
    *,
    home_team_id: str | int,
    carrier: pd.DataFrame | None = None,
    score_at_time: Callable[[Any, int, float], float] | None = None,
    phase_at_time: Callable[[Any, int, float], int] | None = None,
    subsample_fps: float | None = None,
    link_frame_ids: set[int] | None = None,
    feature_set: GhostFeatureSet = "faithful",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Shared batch helper: iterate frames, extract features for every GK.

    Both compute_ghost_gk (inference) and prepare_ghost_gk_training_data
    (training) call this function. Single source of truth for the
    frame-iteration + velocity-tracking + feature-extraction loop.

    Parameters
    ----------
    frames : pd.DataFrame
        TRACKING_FRAMES_COLUMNS, LTR-normalized, vx/vy present.
    home_team_id : str | int
        Home team (used as fallback; defending goal is inferred per-period
        from mean GK x position to handle LTR data with period flips).
    carrier : pd.DataFrame | None
        Per-frame ball_carrier_team_id (from derive_team_in_possession).
    score_at_time : callable | None
        (game_id, period_id, time_seconds) -> score_diff (home perspective).
    phase_at_time : callable | None
        (game_id, period_id, time_seconds) -> int (0=open, 1=set_piece, 2=goal_kick).
    subsample_fps : float | None
        Thin frames to target fps before extraction.
    link_frame_ids : set[int] | None, default None
        When provided, build a feature row ONLY for frames in this set, but still
        walk every frame to maintain the cross-period one-step velocity state, so
        each linked frame sees its true predecessor (byte-identical velocity to the
        unrestricted pass). The per-period defending-goal mean-x is computed over
        the full frames either way. When None, every frame is extracted. PR-S66 §5.

    Returns
    -------
    features : pd.DataFrame
        (n_samples, len(GHOST_GK_FEATURE_NAMES)).
    meta : pd.DataFrame
        (n_samples, 8): game_id, period_id, frame_id, gk_team_id,
        gk_x_gr, gk_y_gr, gk_player_id, gk_visibility. The last two carry
        the keeper's identity and per-frame detection flag off the SAME
        frames row the label came from (spec 4.3: keeper-grouped CV +
        detected-only targets).

    Examples
    --------
    Batch-extract features and metadata across all frames of a match::

        features, meta = _extract_all_ghost_gk_features(frames, home_team_id=1)
        features.shape[1]  # 26
    """
    # --- Team ID normalization (§7) ---
    frame_team_dtype = frames["team_id"].dtype
    if frame_team_dtype is object:
        home_team_id = str(home_team_id)
    else:
        try:
            home_team_id = type(frames["team_id"].dropna().iloc[0])(home_team_id)
        except (ValueError, TypeError) as exc:
            raise TypeError(
                f"home_team_id={home_team_id!r} cannot be coerced to frames['team_id'] dtype {frame_team_dtype}"
            ) from exc

    # --- Pre-index carrier for O(1) lookup ---
    carrier_idx: pd.Series | None = None
    if carrier is not None and "ball_carrier_team_id" in carrier.columns:
        carrier_idx = carrier.set_index(["game_id", "period_id", "frame_id"])["ball_carrier_team_id"]

    # --- Subsample ---
    work = frames
    if subsample_fps is not None and "frame_rate" in frames.columns:
        fr = frames["frame_rate"].iloc[0]
        if fr > 0 and subsample_fps > 0:
            step = max(1, round(fr / subsample_fps))
            # Keep every step-th unique frame_id per (game_id, period_id)
            unique_frames = (
                frames[["game_id", "period_id", "frame_id"]]
                .drop_duplicates()
                .sort_values(["game_id", "period_id", "frame_id"])
            )
            keep_mask = unique_frames.groupby(["game_id", "period_id"]).cumcount() % step == 0
            keep_keys = unique_frames[keep_mask.values]
            work = frames.merge(keep_keys, on=["game_id", "period_id", "frame_id"])

    # --- Defending goal per (game_id, period_id, team_id), from the pinned seam ---
    # The end comes from the FRAMES, never from team identity: identity-keying is correct
    # only while frames are home-attacks-right, which is a property of the caller's pipeline
    # rather than of this function's inputs. Built from `work` -- the post-subsample /
    # post-link-filter set -- because passing `frames` would change the map whenever
    # `subsample_fps` is set.
    _goal_map = resolve_defended_goals(work)

    # --- Group and iterate ---
    group_keys = ["game_id", "period_id", "frame_id"]
    grouped = list(work.groupby(group_keys, sort=True))

    feature_rows: list[pd.DataFrame] = []
    meta_rows: list[dict] = []
    prev_state: dict[tuple, tuple[float, float]] = {}
    prev_timestamps: dict[tuple, float] = {}

    for (gid, pid, fid), frame_data in grouped:
        gk_rows = frame_data[frame_data["is_goalkeeper"].astype(bool) & ~frame_data["is_ball"].astype(bool)]
        time_s = float(frame_data["time_seconds"].iloc[0]) if "time_seconds" in frame_data.columns else 0.0

        # PR-S66 §5: when link_frame_ids is set, build a feature row only for
        # linked frames, but ALWAYS walk every frame below to update the velocity
        # state so a linked frame's predecessor is its true (cross-period) neighbour
        # rather than the previous *linked* frame.
        # fid is the groupby key (int/np.int); membership in the int set matches
        # by value regardless of numpy-vs-python int, so no explicit cast needed.
        fid_linked = link_frame_ids is None or fid in link_frame_ids

        for _, gk_row in gk_rows.iterrows():
            gk_team = gk_row["team_id"]
            goal_x = _goal_map.get(gid, pid, gk_team, allow_guess=True)
            if goal_x is None:
                # No usable end -> no ghost. The former fallback was
                # `0.0 if same_id(gk_team, home_team_id) else 105.0`, a CONSTANT 105.0 for any
                # NA-team keeper -- wrong for half the possible cases, and silently, because the
                # feature vector is then computed in the mirrored goal-relative frame.
                continue
            flip = goal_x > 50.0

            # Cheap defensive-line-x + centroid in goal-relative coords, computed
            # for EVERY frame to drive the velocity state. These mirror exactly
            # extract_ghost_gk_features' defensive_line_x and the stored centroid
            # (median of the back-4 goal-relative x; mean goal-relative x) — see
            # TestExtractionRestriction golden which guards bit-identical velocity.
            # ADR-019: must use the SAME id-identity rule as extract_ghost_gk_features'
            # defending split -- the TestExtractionRestriction golden guards that the
            # velocity state computed here is bit-identical to the extractor's.
            defending = frame_data[
                ids_match(frame_data["team_id"], gk_team)
                & ~frame_data["is_goalkeeper"].astype(bool)
                & ~frame_data["is_ball"].astype(bool)
            ]
            if len(defending) > 0:
                _dxs = defending["x"].to_numpy(dtype="float64")
                _gr = (_FIELD_LENGTH - _dxs) if flip else _dxs
                _sorted_xs = np.sort(_gr)
                _n_back = min(4, len(_sorted_xs))
                dl_x = float(np.median(_sorted_xs[:_n_back]))
                def_cx = float(np.mean(_gr))
            else:
                dl_x = np.nan
                def_cx = np.nan

            # Velocity state (true predecessor regardless of restriction)
            state_key = (gid, gk_team)
            prev_dl_x, prev_dc_x = prev_state.get(state_key, (None, None))
            prev_ts = prev_timestamps.get(state_key)
            actual_dt = (time_s - prev_ts) if prev_ts is not None and time_s > prev_ts else _VELOCITY_WINDOW_S

            if fid_linked:
                period = int(frame_data["period_id"].iloc[0])  # the lookups never cross a period end
                # Score: callback returns home perspective, negate for away
                if score_at_time is not None:
                    sd = score_at_time(gid, period, time_s)
                    if not same_id(gk_team, home_team_id):
                        sd = -sd
                else:
                    sd = 0.0

                # Phase
                ph = phase_at_time(gid, period, time_s) if phase_at_time is not None else 0

                # Carrier
                carrier_team = None
                if carrier_idx is not None:
                    key = (gid, pid, fid)
                    if key in carrier_idx.index:
                        carrier_team = carrier_idx[key]  # type: ignore[call-overload]

                feat = extract_ghost_gk_features_reference(
                    frame_data,
                    gk_team_id=gk_team,
                    goal_x=goal_x,
                    score_diff=sd,
                    phase=ph,
                    ball_carrier_team_id=carrier_team,
                    prev_defensive_line_x=prev_dl_x,
                    prev_defending_centroid_x=prev_dc_x,
                    dt=actual_dt,
                    feature_set=feature_set,
                )
                feature_rows.append(feat)

                # GK position in goal-relative coords for labels (ADR-089: both axes flip,
                # so the target matches the both-axes features and serve_ghost_gk_positions'
                # inverse).
                gk_x_raw = float(gk_row["x"])
                gk_y_raw = float(gk_row["y"])
                gk_x_gr = _to_gr_x(gk_x_raw, flip)
                gk_y_gr = _to_gr_y(gk_y_raw, flip)

                meta_rows.append(
                    {
                        "game_id": gid,
                        "period_id": pid,
                        "frame_id": fid,
                        "gk_team_id": gk_team,
                        "gk_x_gr": gk_x_gr,
                        "gk_y_gr": gk_y_gr,
                        "gk_player_id": gk_row["player_id"],
                        "gk_visibility": gk_row.get("visibility"),
                    }
                )

            # Update velocity state (every frame, linked or not)
            prev_state[state_key] = (dl_x, def_cx)
            prev_timestamps[state_key] = time_s

    if not feature_rows:
        # feature_set-appropriate empty columns, matching the non-empty concat below (a hardcoded
        # faithful 26-col empty frame would fail the position_only width-check in prepare).
        _empty_names = (
            GHOST_GK_FEATURE_NAMES_POSITION_ONLY if feature_set == "position_only" else GHOST_GK_FEATURE_NAMES
        )
        return (
            pd.DataFrame(columns=_empty_names),
            pd.DataFrame(
                columns=[
                    "game_id",
                    "period_id",
                    "frame_id",
                    "gk_team_id",
                    "gk_x_gr",
                    "gk_y_gr",
                    "gk_player_id",
                    "gk_visibility",
                ]
            ),
        )

    features = pd.concat(feature_rows, ignore_index=True)
    meta = pd.DataFrame(meta_rows)
    return features, meta
