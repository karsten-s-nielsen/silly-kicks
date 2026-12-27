"""Action-grid sampling for rest defense (TF-60, ADR-080).

Rest defense is a property of the IN-POSSESSION team's play, so the sampling grain is that team's
on-ball actions (spec §5): each action carries a freeze-frame (SB360) or links to a tracking frame.
This module turns ``(actions, frames)`` into one row per input action, tagging each with its
possession, its linked frame, the ball's frame-x, the team's own/attacked goal ends (from the
``GoalMap``), a moment-of-loss flag, and -- for actions that fail a gate -- a drop reason. Dropping
is drop-AND-COUNT (every action gets a disposition), so the orchestrator's report conserves.

All orientation comes from the ``GoalMap`` (ADR-055), never team identity; ids compare via
``id_compat`` (ADR-019). Pure: the caller's ``actions``/``frames`` are never mutated.
"""

from __future__ import annotations

from functools import reduce

import pandas as pd

from silly_kicks._flags import _flag
from silly_kicks._missing import agreed, possession_readings
from silly_kicks.id_compat import align_join_keys, canonical_id_series, ids_equal
from silly_kicks.spadl import add_possessions
from silly_kicks.spadl.utils import _chronological_order
from silly_kicks.tracking import link_actions_to_frames
from silly_kicks.tracking.utils import remap_links, resolve_link_positions

from ._columns import RD_FRAME_KEYS, RD_SAMPLE_KEYS
from ._config import RestDefenseParams

# Drop reasons, in the precedence they are applied (a closed vocabulary; a token that VARIES, never
# a constant column -- the das_source idiom).
_NOT_IN_POSSESSION = "not_in_possession"
_STRIDE_SKIP = "stride_skip"
_UNLINKED = "unlinked"
_DEAD_BALL = "dead_ball"
_GOAL_UNRESOLVED = "goal_end_unresolved"
# the linked ball has no x, so its advance is not known; the token of the counterfactual gate
_BALL_COORDS = "ball_coordinates_missing"
_NOT_COMMITTED = "not_committed_forward"

#: Closed vocabulary of ``gate_drop_reason`` values (scored rows carry ``pd.NA``).
GATE_DROP_REASONS = (
    _NOT_IN_POSSESSION,
    _STRIDE_SKIP,
    _UNLINKED,
    _DEAD_BALL,
    _GOAL_UNRESOLVED,
    _BALL_COORDS,
    _NOT_COMMITTED,
)

_LINK_COLS = ["action_id", "frame_id", "time_offset_seconds", "n_candidate_frames", "link_quality_score"]

_OUTPUT_COLS = [
    *RD_SAMPLE_KEYS,
    "possession_id",
    "frame_id",
    "ball_x",
    "own_goal_x",
    "attacked_goal_x",
    "is_possession_loss",
    "gate_drop_reason",
]

#: Shared frozen default (RestDefenseParams is immutable, so one singleton is safe; avoids a B008
#: function-call-in-default).
_DEFAULT_PARAMS = RestDefenseParams()


def _possession_owner(team_ids: pd.Series):
    """Modal (most-frequent) non-NA team id of a possession -- the team that owns the ball."""
    present = team_ids.dropna()
    if present.empty:
        return pd.NA
    modes = present.mode()
    return modes.iloc[0] if not modes.empty else pd.NA


def _ownership(acts: pd.DataFrame, possession: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    """The rows whose team owns their possession, their number in it, and the last of them: the loss of the ball.

    A possession is (game, possession_id): add_possessions restarts its counter per game, so possession_id alone
    merges possession k of every game (spec 2026-11-08 tracking-batch section 4.9, the W9.6 game-split property). The
    game key is the canonical id (ADR-019). A row with no possession has no owner, and a table with none gives no
    group (ADR-141)."""
    key = [canonical_id_series(acts["game_id"]), possession]
    owner = acts["team_id"].groupby(key, sort=False).transform(_possession_owner).reindex(acts.index)
    own = ids_equal(acts["team_id"], owner)
    count = own.groupby(key, sort=False)
    nth = count.cumsum()
    return own, nth, own & nth.eq(count.transform("sum"))


def _several_can_join(readings: tuple[pd.Series, pd.Series, pd.Series], values: pd.Series) -> pd.Series:
    """The rows of a possession that open rows of more than one of the ``values`` can join, and those rows. ``values``
    has a value at each row with no number: its place in the table, or its team. The readings do not hold each owner
    and each last row of such a possession."""
    _, one, other = readings
    held = pd.concat([values, values]).groupby(pd.concat([one, other])).nunique()
    return one.map(held).gt(1) | other.map(held).gt(1)


def select_rest_defense_samples(
    actions: pd.DataFrame,
    frames: pd.DataFrame,
    *,
    goal_map,
    params: RestDefenseParams = _DEFAULT_PARAMS,
    links: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One row per input action, tagged with its rest-defense window disposition (see module docstring).

    Columns: ``game_id, period_id, team_id, action_id`` (``team_id`` is the actor's team, which is the
    in-possession team A on scored rows), ``possession_id``, ``frame_id``, ``ball_x`` (the ball's x in
    the linked frame), ``own_goal_x`` / ``attacked_goal_x`` (from ``goal_map``), ``is_possession_loss``
    (bool; nullable ``boolean`` where the possession of an action is not known and the loss hangs on it), and
    ``gate_drop_reason`` (``pd.NA`` on scored rows; else a :data:`GATE_DROP_REASONS` token).
    A linked frame whose ball row has no x, or that has no ball row, gives ``ball_coordinates_missing``.

    ``not_in_possession`` says that the action's team does not own its possession, or that the owner is not known: the
    action has no ``possession_id``, or the actions with no time that can join its possession can change the owner.
    """
    order = _chronological_order(actions)  # the re-sort that add_possessions applies
    acts = add_possessions(actions).reset_index(drop=True)

    # --- team in possession (the possession owner) + moment-of-loss flag ------------------------
    in_possession, nth, is_loss = _ownership(acts, acts["possession_id"])
    readings = possession_readings(acts)
    if readings is not None:
        numbered = acts["possession_id"].notna()
        owns, _, losses = zip(*(_ownership(acts, numbers) for numbers in readings), strict=True)
        row, team = acts.index.to_series(), canonical_id_series(acts["team_id"])
        is_loss = reduce(agreed, losses).astype("boolean").mask(_several_can_join(readings, row.mask(numbered)))
        owned = reduce(agreed, owns).astype("boolean").mask(_several_can_join(readings, team.mask(numbered)))
        in_possession = numbered & owned.fillna(False).astype(bool)

    # --- stride subsampling (cost control): keep every Nth in-possession action, but always keep
    #     the possession's terminal loss snapshot ------------------------------------------------
    stride_skip = in_possession & (nth - 1).mod(params.possession_stride).ne(0) & ~is_loss.fillna(True).astype(bool)

    # --- link each action to its frame ----------------------------------------------------------
    # W9.5: the caller's links bind to the row order of `actions`; map them through the re-sort. Each
    # action then reads its pointer BY POSITION (W9.4), never by action_id.
    links = remap_links(links, order, acts, actions=actions)
    if links is None:
        links = link_actions_to_frames(acts, frames, on_low_coverage="ignore")[0]
    link_cols = links[_LINK_COLS[1:]].set_axis(resolve_link_positions(acts, links), axis=0)
    link_cols = link_cols[~link_cols.index.duplicated(keep="first")]
    acts = acts.merge(link_cols, left_index=True, right_index=True, how="left").reset_index(drop=True)
    # merge re-orders nothing (how="left" preserves left order) but recompute the row-aligned masks
    in_possession = in_possession.to_numpy()
    stride_skip = stride_skip.to_numpy()

    # --- ball x + ball_state from the linked frame ----------------------------------------------
    ball = (
        frames.loc[_flag(frames["is_ball"]), ["game_id", "period_id", "frame_id", "x", "ball_state"]]
        .rename(columns={"x": "ball_x"})
        .drop_duplicates(subset=RD_FRAME_KEYS, keep="first")
    )
    la, rb = align_join_keys(acts, ball, RD_FRAME_KEYS)
    acts = la.merge(rb, on=RD_FRAME_KEYS, how="left").reset_index(drop=True)

    # --- own / attacked goal ends (GoalMap, built once per match; ADR-055) ----------------------
    g = canonical_id_series(acts["game_id"])
    p = canonical_id_series(acts["period_id"])
    t = canonical_id_series(acts["team_id"])
    ckeys = list(zip(g, p, t, strict=True))
    own_map: dict = {}
    att_map: dict = {}
    for key in set(ckeys):
        cg, cp, ct = key
        own_map[key] = goal_map.get(cg, cp, ct, allow_guess=True)
        att_map[key] = goal_map.attacked_goal(cg, cp, ct, allow_guess=True)
    acts["own_goal_x"] = pd.Series([own_map[k] for k in ckeys], index=acts.index, dtype="float64")
    acts["attacked_goal_x"] = pd.Series([att_map[k] for k in ckeys], index=acts.index, dtype="float64")

    # --- gate: assign the first applicable drop reason (precedence) ------------------------------
    reason = pd.Series(pd.NA, index=acts.index, dtype="object")
    ball_state = acts["ball_state"] if "ball_state" in acts.columns else pd.Series(pd.NA, index=acts.index)
    advance = (acts["ball_x"] - acts["own_goal_x"]).abs()
    ordered = [
        (~pd.Series(in_possession, index=acts.index), _NOT_IN_POSSESSION),
        (pd.Series(stride_skip, index=acts.index), _STRIDE_SKIP),
        (acts["frame_id"].isna(), _UNLINKED),
        (ball_state.eq("dead"), _DEAD_BALL),
        (acts["own_goal_x"].isna(), _GOAL_UNRESOLVED),
        (acts["ball_x"].isna(), _BALL_COORDS),
        (~(advance >= params.min_ball_advance_m).fillna(False), _NOT_COMMITTED),
    ]
    for mask, token in ordered:
        cond = reason.isna() & mask.fillna(False).to_numpy()
        reason = reason.mask(cond, token)

    acts["is_possession_loss"] = (is_loss if is_loss.isna().any() else is_loss.astype(bool)).set_axis(acts.index)
    acts["gate_drop_reason"] = reason
    return acts[_OUTPUT_COLS].reset_index(drop=True)
