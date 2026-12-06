"""The shot scene: one row per (shot, player) in goal-relative coordinates of the attacked goal, plus one ``ball``
row per shot, from tracking frames or from a StatsBomb shot freeze frame (the library xG spec,
docs/superpowers/specs/2026-11-23-library-xg-model-design.md, section 5.2).

Both reductions give the same table, so the fit input (the StatsBomb freeze frame) and the serve input (tracking)
reach the features by one path. The ball position is the EVENT's (``start_x``, ``start_y``), never a frame's ball row.
This is the shot-context path: it imports ``silly_kicks.tracking`` inside its functions only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import silly_kicks.spadl.config as spadlconfig
from silly_kicks._flags import _flag
from silly_kicks.id_compat import canonical_id_series
from silly_kicks.xg._config import XGConfig

#: The scene's columns, in order. ``player_role`` is one of :data:`PLAYER_ROLES`; ``n_masked_positions`` (``Int64``,
#: per shot) is the count of positions the detection rule masked in the frame the scene reads (0 where the provider
#: is read as fully observed, and for a freeze frame, which no detection rule touches).
SHOT_SCENE_COLUMNS = ("game_id", "action_id", "player_role", "gr_x", "gr_y", "n_masked_positions")

#: The roles of a scene row: the defending side's keeper, its outfield players, the shooting side (the shooter left
#: out), and the ball at the event location.
PLAYER_ROLES = ("keeper", "defender", "attacker", "ball")

#: The ``attrs`` key of :func:`shot_scenes_from_freeze_frames` that counts the freeze frames with no shot action.
N_FREEZE_FRAMES_WITHOUT_ACTION = "n_freeze_frames_without_action"

_SHOT_TYPE_IDS = frozenset(spadlconfig.actiontype_id[t] for t in ("shot", "shot_penalty", "shot_freekick"))


def _shots(actions: pd.DataFrame) -> pd.DataFrame:
    return actions[actions["type_id"].isin(_SHOT_TYPE_IDS)]


def _empty() -> pd.DataFrame:
    out = pd.DataFrame({c: pd.Series(dtype=object) for c in SHOT_SCENE_COLUMNS})
    return out.astype({"action_id": "int64", "gr_x": "float64", "gr_y": "float64", "n_masked_positions": "Int64"})


def _shot_rows(shot: pd.Series, roles: list[str], xy: np.ndarray, ball: np.ndarray, n_masked: int) -> pd.DataFrame:
    """One shot's scene rows: goal-relative player positions ``xy``, then the goal-relative event location ``ball``."""
    gr = np.vstack([xy.reshape(-1, 2), ball.reshape(1, 2)])
    return pd.DataFrame(
        {
            "game_id": shot["game_id"],
            "action_id": int(shot["action_id"]),
            "player_role": [*roles, "ball"],
            "gr_x": gr[:, 0],
            "gr_y": gr[:, 1],
            "n_masked_positions": pd.array([n_masked] * len(gr), dtype="Int64"),
        }
    )


def _goal_relative(xy: np.ndarray, goal_x: float) -> np.ndarray:
    """``(n, 2)`` positions made goal-relative to the goal at ``goal_x`` (ADR-051's point reflection)."""
    from silly_kicks.tracking._geometry import to_goal_relative_x_array, to_goal_relative_y_array

    return np.column_stack(
        [to_goal_relative_x_array(xy[:, 0], goal_x=goal_x), to_goal_relative_y_array(xy[:, 1], goal_x=goal_x)]
    )


def _assemble(parts: list[pd.DataFrame]) -> pd.DataFrame:
    if not parts:
        return _empty()
    out = pd.concat(parts, ignore_index=True)
    out["_role"] = out["player_role"].map({r: i for i, r in enumerate(PLAYER_ROLES)})
    out = out.sort_values(["action_id", "_role", "gr_x", "gr_y"], kind="stable").drop(columns="_role")
    return out.reset_index(drop=True)[list(SHOT_SCENE_COLUMNS)]


def shot_scenes_from_freeze_frames(actions: pd.DataFrame, freeze_frames: pd.DataFrame) -> pd.DataFrame:
    """The shot scenes of StatsBomb shot freeze frames, keyed to the SPADL shot actions by ``original_event_id``.

    ``freeze_frames`` is :func:`silly_kicks.providers.statsbomb.parse_shot_freeze_frames` output. Each player's raw
    location is converted by the converter's own ``_convert_locations`` with the freeze frame's fidelity version (the
    path that gave the shot's ``start_x``/``start_y``). StatsBomb events are possession-perspective, so the converted
    positions already stand in the shot's action-LTR frame, where the attacked goal is at ``x = field_length``; they are
    then made goal-relative (ADR-051). A freeze frame with no shot action is skipped and counted in
    ``attrs[N_FREEZE_FRAMES_WITHOUT_ACTION]``; a shot whose freeze frame holds no defending keeper, or more than one,
    has no scene. No detection rule masks a freeze frame: ``n_masked_positions`` is 0.

    Returns
    -------
    pd.DataFrame
        Columns :data:`SHOT_SCENE_COLUMNS`.

    Examples
    --------
    The fit input of the shot-context variant, from a match's raw StatsBomb events and its SPADL actions::

        from silly_kicks.providers.statsbomb import parse_shot_freeze_frames
        from silly_kicks.xg import shot_scenes_from_freeze_frames
        scenes = shot_scenes_from_freeze_frames(actions, parse_shot_freeze_frames(raw_events))
    """
    from silly_kicks.spadl.statsbomb import _convert_locations

    shots = _shots(actions)
    by_event = {str(e): i for i, e in zip(shots.index, shots["original_event_id"], strict=True)}
    event_ids = freeze_frames["event_id"].astype(str)
    matched = event_ids.isin(set(by_event))
    parts: list[pd.DataFrame] = []
    for event_id, grp in freeze_frames[matched.to_numpy()].groupby(event_ids[matched], sort=False):
        shot = shots.loc[by_event[str(event_id)]]
        xy = np.empty((len(grp), 2), dtype=np.float64)
        fidelity = grp["fidelity_version"].to_numpy()
        for version in pd.unique(fidelity):
            rows = fidelity == version
            xy[rows] = _convert_locations(grp["location"].iloc[np.flatnonzero(rows)], int(version))
        teammate = grp["teammate"].to_numpy(dtype=bool)
        keeper = grp["keeper"].to_numpy(dtype=bool) & ~teammate
        if keeper.sum() != 1:
            continue
        roles = np.where(keeper, "keeper", np.where(teammate, "attacker", "defender"))
        goal_x = spadlconfig.field_length
        gr = _goal_relative(xy, goal_x)
        ball = _goal_relative(np.array([[shot["start_x"], shot["start_y"]]], dtype=np.float64), goal_x)
        parts.append(_shot_rows(shot, roles.tolist(), gr, ball, 0))
    out = _assemble(parts)
    out.attrs[N_FREEZE_FRAMES_WITHOUT_ACTION] = int(event_ids[~matched.to_numpy()].nunique())
    return out


def _players(frames: pd.DataFrame) -> pd.DataFrame:
    """The non-ball rows of ``frames`` with canonical game and period keys ``_g`` / ``_p``."""
    players = frames[~_flag(frames["is_ball"]).to_numpy()].copy()
    players["_g"] = canonical_id_series(players["game_id"])
    players["_p"] = canonical_id_series(players["period_id"])
    return players


def _chosen_frames(shots: pd.DataFrame, players: pd.DataFrame, tolerance: float) -> pd.DataFrame:
    """The frame of each shot (``_row`` = the shot's index): the latest frame of its game and period at or before the
    shot, within ``tolerance`` seconds (a frame after the shot is never read). Columns ``_g``, ``_p``,
    ``time_seconds`` (the shot's), ``_row``, ``frame_id`` and ``frame_time_seconds`` (NaN where no frame)."""
    times = players.drop_duplicates(["_g", "_p", "frame_id"])[["_g", "_p", "frame_id", "time_seconds"]]
    # The keys stay object Series, as in `_players`: from a bare object array the constructor of pandas 3 infers the
    # `str` dtype, and merge_asof refuses `by` keys of two dtypes.
    left = pd.DataFrame(
        {
            "_g": canonical_id_series(shots["game_id"]).reset_index(drop=True),
            "_p": canonical_id_series(shots["period_id"]).reset_index(drop=True),
            "time_seconds": pd.to_numeric(shots["time_seconds"]).to_numpy(dtype=np.float64),
            "_row": shots.index.to_numpy(),
        }
    ).sort_values("time_seconds", kind="stable")
    right = times.assign(
        time_seconds=times["time_seconds"].astype(np.float64),
        frame_time_seconds=times["time_seconds"].astype(np.float64),
    ).sort_values("time_seconds")
    return pd.merge_asof(
        left,
        right,
        on="time_seconds",
        by=["_g", "_p"],
        direction="backward",
        tolerance=tolerance,  # type: ignore[arg-type]  # numeric-on-column accepts float; pandas-stubs limitation
        allow_exact_matches=True,
    )


_FRAME_COLUMNS = ("game_id", "action_id", "frame_id", "frame_time_seconds", "n_masked_positions")


def _empty_frames() -> pd.DataFrame:
    out = pd.DataFrame({c: pd.Series(dtype="float64") for c in _FRAME_COLUMNS})
    return out.astype({"frame_id": "Int64", "n_masked_positions": "Int64"})


def _scene_rows(shot: pd.Series, rows: pd.DataFrame, n_masked: int, goal_map) -> pd.DataFrame | None:
    """One shot's scene from the detected rows of its frame, or ``None``: no team, no resolved goal, or not exactly
    one detected defending keeper."""
    from silly_kicks.id_compat import ids_match

    if pd.isna(shot["team_id"]):
        return None
    goal_x = goal_map.attacked_goal(shot["game_id"], shot["period_id"], shot["team_id"], allow_guess=True)
    if goal_x is None:
        return None
    shooting = ids_match(rows["team_id"], shot["team_id"]).to_numpy(dtype=bool)
    known = rows["team_id"].notna().to_numpy()
    defending = known & ~shooting
    keeper = defending & _flag(rows["is_goalkeeper"]).to_numpy()
    if keeper.sum() != 1:
        return None
    attacking = shooting
    if pd.notna(shot["player_id"]):
        attacking = attacking & ~ids_match(rows["player_id"], shot["player_id"]).to_numpy(dtype=bool)
    keep = keeper | defending | attacking
    roles = np.where(keeper, "keeper", np.where(defending, "defender", "attacker"))[keep]
    x = rows["x"].to_numpy(dtype=np.float64)[keep]
    y = rows["y"].to_numpy(dtype=np.float64)[keep]
    gr = _goal_relative(np.column_stack([x, y]), goal_x)
    # the event location stands in the action-LTR frame, where the attacked goal is at x = field_length
    ball = _goal_relative(np.array([[shot["start_x"], shot["start_y"]]], dtype=np.float64), spadlconfig.field_length)
    return _shot_rows(shot, roles.tolist(), gr, ball, n_masked)


def _frame_pass(actions: pd.DataFrame, frames: pd.DataFrame, *, with_scenes: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One pass over the frame each shot reads (`_chosen_frames`): the scenes (:data:`SHOT_SCENE_COLUMNS`; empty
    unless ``with_scenes``, which also resolves the goal map) and the per-shot frame table of `shot_frames`. The
    masked count is the detection rule's for that frame, 0 for a provider read as fully observed."""
    from silly_kicks._frame_index import group_rows
    from silly_kicks.spadl.schema import is_time_unmeasured
    from silly_kicks.tracking._gk_resolve import resolve_defended_goals
    from silly_kicks.tracking._provider_visibility import drop_undetected, masking_provider

    shots = _shots(actions)
    # A shot whose time is not its moment (a "placeholder" or "order_only" `time_source`) reads no frame (ADR-135)
    measured = np.isfinite(pd.to_numeric(shots["time_seconds"]).to_numpy(dtype=np.float64)) & ~is_time_unmeasured(shots)
    shots = shots[measured]
    if shots.empty or frames.empty:
        return _empty(), _empty_frames()
    provider = masking_provider(frames, detection_off=frozenset())  # raises on an entirely null flag
    goal_map = resolve_defended_goals(frames) if with_scenes else None
    players = _players(frames)
    chosen = _chosen_frames(shots, players, XGConfig().link_tolerance_s).set_index("_row").reindex(shots.index)
    groups = group_rows(players, ("_g", "_p", "frame_id"))
    masked: list[object] = []
    parts: list[pd.DataFrame] = []
    for row, g, p, frame_id in zip(shots.index, chosen["_g"], chosen["_p"], chosen["frame_id"], strict=True):
        if pd.isna(frame_id):
            masked.append(pd.NA)
            continue
        rows, n = drop_undetected(groups.get(g, p, int(frame_id)), provider)
        n_masked = 0 if n is None else n  # a provider read as fully observed masks nothing
        masked.append(n_masked)
        if goal_map is not None:
            scene = _scene_rows(shots.loc[row], rows, n_masked, goal_map)
            if scene is not None:
                parts.append(scene)
    per_shot = pd.DataFrame(
        {
            "game_id": shots["game_id"].to_numpy(),
            "action_id": shots["action_id"].to_numpy(),
            "frame_id": pd.array(chosen["frame_id"].to_numpy(), dtype="Int64"),
            "frame_time_seconds": chosen["frame_time_seconds"].to_numpy(dtype=np.float64),
            "n_masked_positions": pd.array(np.asarray(masked, dtype=object), dtype="Int64"),
        }
    )
    return _assemble(parts), per_shot


def shot_frames(actions: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
    """The frame that each shot's tracking scene reads (`shot_scenes_from_frames`), one row per shot with a finite
    time that is its moment (a ``"placeholder"`` or ``"order_only"`` `time_source` has no row, ADR-135): ``game_id``,
    ``action_id``, ``frame_id`` (``Int64``, ``<NA>`` where no frame lies in the window), ``frame_time_seconds`` (NaN
    there) and ``n_masked_positions`` (``Int64``: the positions the detection rule masks in
    that frame, 0 for a provider read as fully observed, ``<NA>`` where no frame). The count stands for every shot
    whose frame was read, a shot that has no scene (for example its keeper masked) included. The validation reports
    the shot-to-frame gap from it.

    Examples
    --------
    The frame each shot of a match reads, and how far before the shot it lies::

        from silly_kicks.xg._scene import shot_frames
        picked = shot_frames(actions, frames)
        shot_time = actions.set_index("action_id").loc[picked["action_id"], "time_seconds"].to_numpy()
        gap_s = shot_time - picked["frame_time_seconds"].to_numpy()  # >= 0: a frame after the shot is never read
    """
    return _frame_pass(actions, frames, with_scenes=False)[1]


def shot_scenes_from_frames(
    actions: pd.DataFrame, frames: pd.DataFrame, *, home_team_id: object | None = None
) -> pd.DataFrame:
    """The shot scenes of tracking frames: for each shot, the LAST frame at or before its time.

    The frame is chosen by a backward as-of join per ``(game_id, period_id)`` on the action's own time (ADR-135),
    within :attr:`XGConfig.link_tolerance_s` before it; a frame after the shot is never read, and a shot with no
    such frame (or with a NaN time, or a ``"placeholder"`` / ``"order_only"`` `time_source`: a time that is not its
    moment, ADR-135) has no scene. Positions are made goal-relative to the goal the shooting team
    attacks, from the one goal map (:func:`~silly_kicks.tracking.resolve_defended_goals`, ADR-055/051); the ball row
    comes from the event's ``start_x``/``start_y`` (the frame's ball row is never read). The detection rule of the
    detection-aware providers applies (ADR-069/109): an undetected player reads as absent and is counted in
    ``n_masked_positions``, an entirely null flag raises ``ValueError``, and a shot whose defending keeper is not
    detected (or not exactly one) has no scene. The shooter is left out of the attacker rows. ``home_team_id`` is
    unused (the goal is resolved from the keepers); it is kept for the call shape of the frame consumers.

    Returns
    -------
    pd.DataFrame
        Columns :data:`SHOT_SCENE_COLUMNS`.

    Examples
    --------
    The serve input of the shot-context variant, from SPADL actions and the match's tracking frames::

        from silly_kicks.xg import compute_xg, shot_scenes_from_frames
        scenes = shot_scenes_from_frames(actions, frames)
        xg = compute_xg(actions, scenes=scenes, model=context_model)
    """
    del home_team_id
    return _frame_pass(actions, frames, with_scenes=True)[0]
