"""RuleContext + one pure function per rule + RULE_REGISTRY (TF-51).

See NOTICE for full bibliographic citations (Sumpter module 16.3; Bischofberger/Bauer/Baca
arXiv:2606.19931 for the xT(origin) turnover sizing).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from silly_kicks._frame_index import RowGroups

import numpy as np
import pandas as pd

from silly_kicks.spadl import config as spadlconfig
from silly_kicks.spadl._goals import _SHOT_TYPE_IDS
from silly_kicks.tracking._action_orientation import acting_team_attacks_rtl
from silly_kicks.tracking._opponent_resolution import OpponentPositionMissingError

from ._chaining import possession_tables, recovery_after_pass, resulting_shot_in_possession, with_possessions
from ._line_break_signal import precompute_line_break_between_lines
from ._params import (
    ANCHOR_BAD_TOUCH,
    ANCHOR_CROSS,
    ANCHOR_PASS,
    ANCHOR_SHOT,
    ANCHOR_TAKE_ON,
    RESOLUTION_ANCHOR_ACTOR,
    RULE_BEATEN_1V1,
    RULE_FAILED_CROSS_BLOCK,
    RULE_FAILED_MARKING_THROUGH_BALL,
    RULE_FAILED_PRESSURE_SHOT_ON_TARGET,
    RULE_FORCED_BAD_TOUCH,
    RULE_PRESSURE_ON_MISSED_SHOT,
    RULE_PRESSURE_PASS_FAIL,
    RULE_RECOVERY_DOUBLE_CREDIT,
    RULE_SHOT_BLOCK,
    RULE_SYNCHRONIZED_FINAL_THIRD_PRESSURE,
    SIZING_XG,
    SIZING_XT,
    SIZING_XT_PRESSING,
    DefensiveCreditParams,
)
from ._resolution import _empty, resolve_responsible_defenders
from ._sizing import sized_xt, xg_of_shot

_SHOT_TYPE = spadlconfig.actiontype_id["shot"]
_GOAL_RESULT = spadlconfig.result_id["success"]  # a scored shot is on-target by construction
_TAKE_ON = spadlconfig.actiontype_id["take_on"]
_CROSS = spadlconfig.actiontype_id["cross"]
_PASS = spadlconfig.actiontype_id["pass"]
_BAD_TOUCH = spadlconfig.actiontype_id["bad_touch"]
_SUCCESS = spadlconfig.result_id["success"]
_FAIL = spadlconfig.result_id["fail"]


def _is_failed_pass(a: pd.Series) -> bool:
    return a["type_id"] == _PASS and a["result_id"] == _FAIL


@dataclass
class CreditRow:
    game_id: object
    action_id: object
    player_id: object
    team_id: object
    rule: str
    signed_value: float
    anchor_type: str
    frame_id: object
    sizing: str
    resolution: str  # how the credited player was determined (Item 2, RESOLUTION_VALUES)
    # Task 6 (ADR-077): the resolution ANCHOR (action-LTR) + box-aware search radius the FOV
    # companion rebuilds this credit's region from. Populated for the proximity/lane defender-
    # resolved rows; an anchor_actor row (event-resolved passer/recoverer) keeps the NaN defaults ->
    # its region is _NO_REGION. region_radius is NaN for the lane corridor (a corridor, not a disk).
    origin_x: float = float("nan")
    origin_y: float = float("nan")
    region_radius: float = float("nan")


@dataclass
class RuleContext:
    actions: pd.DataFrame
    frames: pd.DataFrame
    idx: int
    xg_column: str
    xt: object
    blocked_column: str
    params: DefensiveCreditParams
    frame_id: int | None  # resolved linked frame for this action (None when unlinked)
    acting_team_id: object
    flip: bool  # precomputed action-LTR reprojection decision (ADR-028); False, and never read, when not linked
    # per-action between_lines line-break signal (Item 3); a nullable-boolean array of len(actions),
    # indexed by ctx.idx. True fires rule_failed_marking_through_ball; False / short-circuit-0 / <NA>
    # do not. Typed Any: it is an ExtensionArray whose element type varies (bool / pd.NA).
    line_break_between_lines: Any = None
    # ADR-068: an O(1) per-frame lookup built ONCE by compute_defensive_credits and shared across
    # every action x rule. None on the unit-test path (build_single) -> resolve falls back to the
    # per-call boolean filter. Keyed on (period_id, frame_id) (spec W9.4), matching that filter exactly.
    frame_groups: RowGroups | None = None
    # the action's period: with frame_id it names the linked frame (spec W9.4). None on the single-frame
    # unit-test path (build_single), where the one frame is read by frame_id alone.
    period_id: object = None
    # False when the action has no frame that the rules can read: it links to no frame (frame_id None on the batch
    # path), or the direction of its linked frame does not resolve (frame_id names that frame). True on the
    # unit-test path (build_single), where every action reads the one frame.
    linked: bool = True
    # `actions` by each reading of its possessions (possession_tables), built once per game.
    chains: tuple[pd.DataFrame, ...] = ()
    # The inputs that a rule needs after its event gates and that are missing (ADR-141, line B): a rule that could give
    # the action a row and cannot decide it records one entry here, and the action's aggregate credit is missing.
    undetermined: list[str] = field(default_factory=list)

    @property
    def action(self) -> pd.Series:
        return self.actions.iloc[self.idx]

    def defenders(self, *, anchor_x, anchor_y, mode):
        """The responsible defenders at the anchor point. With no frame to read, no anchor point, or an opponent
        with no position that ``mode`` reads (the defenders are then not known, ADR-143 point 7), the rule that asks
        cannot decide: the call records it in ``undetermined`` and gives no defender."""
        if not self.linked or pd.isna(anchor_x) or pd.isna(anchor_y):
            self.undetermined.append(f"defenders: {mode}")
            return _empty()
        try:
            return resolve_responsible_defenders(
                self.actions,
                self.frames,
                anchor_x=anchor_x,
                anchor_y=anchor_y,
                acting_team_id=self.acting_team_id,
                mode=mode,
                params=self.params,
                frame_id=self.frame_id,
                flip=self.flip,
                frame_groups=self.frame_groups,
                period_id=self.period_id,
            )
        except OpponentPositionMissingError:
            self.undetermined.append(f"defenders: {mode}")
            return _empty()

    @classmethod
    def build_single(cls, actions, frames, *, idx, xg_column, xt, blocked_column, params):
        """Convenience builder for unit tests: single action, single frame."""
        act = with_possessions(actions).reset_index(drop=True)
        fid = int(frames["frame_id"].iloc[0]) if "frame_id" in frames.columns and len(frames) else None
        flip_series = acting_team_attacks_rtl(act, frames)
        # single-frame test path: every action is assumed to link to the one frame (frame_id=fid)
        fid_by_pos = np.full(len(act), np.nan if fid is None else float(fid))
        line_break = precompute_line_break_between_lines(
            act,
            frames,
            fid_by_pos=fid_by_pos,
            # Convenience builder for unit tests, whose fixtures are oriented by construction.
            # The production path (_orchestration) gives an unresolved action the route of an
            # action with no linked frame instead; here a
            # fixture that cannot resolve its direction is a fixture defect, and fillna(False)
            # keeps the failure where it belongs -- in the assertion, not in a dtype error.
            flip_by_pos=flip_series.fillna(False).to_numpy(dtype=bool),
        )
        return cls(
            actions=act,
            frames=frames,
            idx=idx,
            xg_column=xg_column,
            xt=xt,
            blocked_column=blocked_column,
            params=params,
            frame_id=fid,
            acting_team_id=act.iloc[idx]["team_id"],
            flip=bool(flip_series.fillna(False).iloc[idx]),
            line_break_between_lines=line_break,
            chains=possession_tables(act),
        )


def _is_true(val) -> bool:
    """Nullable-boolean -> plain bool: True only when definitively True (NA/False/absent -> False)."""
    if pd.isna(val):
        return False
    return bool(val)


def _is_shot(ctx: RuleContext) -> bool:
    """The three shot rules apply to the library's shot class only (``shot``, ``shot_penalty``, ``shot_freekick``; the
    goal rule's ``_SHOT_TYPE_IDS``). Up to 4.145.0 they read only the result, so every successful action fired the
    on-target rule (owner ruling 2026-11-21)."""
    return ctx.action["type_id"] in _SHOT_TYPE_IDS


def _is_blocked(ctx: RuleContext) -> bool:
    return _is_true(ctx.action.get(ctx.blocked_column, pd.NA))


#: The on-target state of a shot that is not a goal and not an open-play shot: the pressure rules read no state for it.
_NOT_OPEN_PLAY = object()


def _on_target_state(ctx: RuleContext):
    """Tri-state on-target: True / False / None (unknown), or ``_NOT_OPEN_PLAY``.

    A goal (result success) is on-target. The reference narrowing: the state of any other shot is read for an
    open-play ``shot`` only; a penalty or a free-kick shot that is not a goal gets ``_NOT_OPEN_PLAY``, and the
    pressure rules give it no row. Otherwise read the precomputed nullable-boolean
    ``_on_target`` column the ORCHESTRATOR attaches: provider outcome -> TF-48
    ``shot_on_target_derived`` fallback. Unknown (NA) -> None: the pressure rules DO NOT fire
    (we never fabricate a sign; a saved shot must not be mistaken for a miss -- P-1).
    """
    a = ctx.action
    if a["result_id"] == _GOAL_RESULT:
        return True
    if a["type_id"] != _SHOT_TYPE:
        return _NOT_OPEN_PLAY
    val = a.get("_on_target", pd.NA)
    if pd.isna(val):
        return None
    return bool(val)


def _sized_xt(ctx: RuleContext, x: float, y: float) -> float:
    """xT sizing for the turnover rules, reflecting under the opt-in pressing lens (Item 1).

    The lens-aware successor to the raw origin lookup: ``pressing_lens=False`` (default) is
    byte-identical to ``extinguished_xt([(x, y)], ctx.xt)[0]``.
    """
    return sized_xt(x, y, ctx.xt, pressing_lens=ctx.params.pressing_lens)


def _xt_sizing_token(ctx: RuleContext) -> str:
    """The turnover rows' ``sizing`` provenance token: ``xt_pressing`` under the lens, else ``xt``."""
    return SIZING_XT_PRESSING if ctx.params.pressing_lens else SIZING_XT


def _shot_credit(ctx: RuleContext, *, rule: str, sign: float, mode: str) -> list[CreditRow]:
    a = ctx.action
    defs = ctx.defenders(anchor_x=a["start_x"], anchor_y=a["start_y"], mode=mode)
    if defs.empty:
        return []
    xg = xg_of_shot(a, xg_column=ctx.xg_column)
    rows = []
    for _, d in defs.iterrows():
        rows.append(
            CreditRow(
                game_id=a["game_id"],
                action_id=a["action_id"],
                player_id=d["player_id"],
                team_id=d["team_id"],
                rule=rule,
                signed_value=sign * xg,
                anchor_type=ANCHOR_SHOT,
                frame_id=ctx.frame_id,
                sizing=SIZING_XG,
                resolution=d["resolution"],  # the mode that actually resolved (lane / nearest_fallback / nearest)
                origin_x=d["origin_x"],
                origin_y=d["origin_y"],
                region_radius=d["region_radius"],
            )
        )
    return rows


# --- shot rules (mutually-exclusive partition of shot outcomes) ---
def rule_pressure_on_missed_shot(ctx: RuleContext) -> list[CreditRow]:
    if not _is_shot(ctx) or _is_blocked(ctx):
        return []
    state = _on_target_state(ctx)
    if state is None:  # on-target unknown: one of the two pressure rules applies, and it cannot be decided
        ctx.undetermined.append(RULE_PRESSURE_ON_MISSED_SHOT)
        return []
    if state is not False:  # fires ONLY when definitively OFF-target
        return []
    return _shot_credit(ctx, rule=RULE_PRESSURE_ON_MISSED_SHOT, sign=+1.0, mode="nearest")


def rule_failed_pressure_shot_on_target(ctx: RuleContext) -> list[CreditRow]:
    if not _is_shot(ctx) or _is_blocked(ctx):
        return []
    state = _on_target_state(ctx)
    if state is None:  # on-target unknown: one of the two pressure rules applies, and it cannot be decided
        ctx.undetermined.append(RULE_FAILED_PRESSURE_SHOT_ON_TARGET)
        return []
    if state is not True:  # fires ONLY when definitively ON-target
        return []
    return _shot_credit(ctx, rule=RULE_FAILED_PRESSURE_SHOT_ON_TARGET, sign=-1.0, mode="nearest")


def rule_shot_block(ctx: RuleContext) -> list[CreditRow]:
    if not _is_shot(ctx) or not _is_blocked(ctx):
        return []
    # Item 2: credit the defender in the shot->goal lane (geometry lives in _resolution).
    return _shot_credit(ctx, rule=RULE_SHOT_BLOCK, sign=+1.0, mode="lane_blocker")


# --- turnover rules (xT(origin)-sized) ---
def rule_pressure_pass_fail(ctx: RuleContext) -> list[CreditRow]:
    a = ctx.action
    if not _is_failed_pass(a):  # anchor: failed pass (spec section 5)
        return []
    defs = ctx.defenders(anchor_x=a["start_x"], anchor_y=a["start_y"], mode="nearest")
    if defs.empty:
        return []
    val = _sized_xt(ctx, a["start_x"], a["start_y"])  # xT(origin) -- same point for both rows
    sizing = _xt_sizing_token(ctx)
    d = defs.iloc[0]
    return [
        CreditRow(
            a["game_id"],
            a["action_id"],
            d["player_id"],
            d["team_id"],
            RULE_PRESSURE_PASS_FAIL,
            +val,
            ANCHOR_PASS,
            ctx.frame_id,
            sizing,
            d["resolution"],  # +presser: proximity-resolved
            d["origin_x"],
            d["origin_y"],
            d["region_radius"],
        ),
        CreditRow(
            a["game_id"],
            a["action_id"],
            a["player_id"],
            a["team_id"],
            RULE_PRESSURE_PASS_FAIL,
            -val,
            ANCHOR_PASS,
            ctx.frame_id,
            sizing,
            RESOLUTION_ANCHOR_ACTOR,  # -passer: the acting-team actor, not proximity-resolved
        ),
    ]


def rule_forced_bad_touch(ctx: RuleContext) -> list[CreditRow]:
    a = ctx.action
    if a["type_id"] != _BAD_TOUCH:  # anchor: bad_touch (spec section 5)
        return []
    defs = ctx.defenders(anchor_x=a["start_x"], anchor_y=a["start_y"], mode="nearest")
    if defs.empty:
        return []
    val = _sized_xt(ctx, a["start_x"], a["start_y"])
    d = defs.iloc[0]
    return [
        CreditRow(
            a["game_id"],
            a["action_id"],
            d["player_id"],
            d["team_id"],
            RULE_FORCED_BAD_TOUCH,
            +val,
            ANCHOR_BAD_TOUCH,
            ctx.frame_id,
            _xt_sizing_token(ctx),
            d["resolution"],
            d["origin_x"],
            d["origin_y"],
            d["region_radius"],
        )
    ]


def rule_synchronized_final_third_pressure(ctx: RuleContext) -> list[CreditRow]:
    a = ctx.action
    if not _is_failed_pass(a):  # anchor: failed pass (spec section 5)
        return []
    if a["start_x"] > ctx.params.synchronized_zone_boundary_x:  # not in carrier's own defensive third
        return []
    defs = ctx.defenders(anchor_x=a["start_x"], anchor_y=a["start_y"], mode="all_within_beyond_nearest")
    if defs.empty:
        return []
    val = _sized_xt(ctx, a["start_x"], a["start_y"])
    sizing = _xt_sizing_token(ctx)
    return [
        CreditRow(
            a["game_id"],
            a["action_id"],
            d["player_id"],
            d["team_id"],
            RULE_SYNCHRONIZED_FINAL_THIRD_PRESSURE,
            +val,
            ANCHOR_PASS,
            ctx.frame_id,
            sizing,
            d["resolution"],
            d["origin_x"],
            d["origin_y"],
            d["region_radius"],
        )
        for _, d in defs.iterrows()
    ]


def rule_recovery_double_credit(ctx: RuleContext) -> list[CreditRow]:
    a = ctx.action
    if not _is_failed_pass(a):  # anchor: failed pass -> own recovery (spec section 5)
        return []
    rec = recovery_after_pass(
        ctx.actions, ctx.idx, max_actions=ctx.params.recovery_max_actions
    )  # single resolver (P-3)
    if rec is None:
        return []
    # each row reflects its OWN sized point under the lens (spec section 3 two-anchor note)
    passer_val = _sized_xt(ctx, a["start_x"], a["start_y"])  # -passer at the passer origin
    rec_val = _sized_xt(ctx, float(rec["start_x"]), float(rec["start_y"]))  # +recoverer at the recovery location
    sizing = _xt_sizing_token(ctx)
    return [
        CreditRow(
            a["game_id"],
            a["action_id"],
            rec["player_id"],
            rec["team_id"],
            RULE_RECOVERY_DOUBLE_CREDIT,
            +rec_val,
            ANCHOR_PASS,
            ctx.frame_id,
            sizing,
            RESOLUTION_ANCHOR_ACTOR,  # +recoverer: resolved from the recovery event, not proximity
        ),
        CreditRow(
            a["game_id"],
            a["action_id"],
            a["player_id"],
            a["team_id"],
            RULE_RECOVERY_DOUBLE_CREDIT,
            -passer_val,
            ANCHOR_PASS,
            ctx.frame_id,
            sizing,
            RESOLUTION_ANCHOR_ACTOR,  # -passer: the acting-team actor
        ),
    ]


# --- chained rules (resulting-shot xG-sized) ---
def _resulting_shot(ctx: RuleContext):
    """The shot that the action leads to in its possession. Where that hangs on an action whose possession is not
    known, the rule that asks cannot decide: the call records it in ``undetermined`` and gives no shot."""
    shots = [
        resulting_shot_in_possession(
            actions,
            ctx.idx,
            attacking_team_id=ctx.action["team_id"],
            max_actions=ctx.params.resulting_shot_max_actions,
        )
        for actions in ctx.chains
    ]
    if len({None if shot is None else shot.name for shot in shots}) > 1:
        ctx.undetermined.append("resulting shot")
        return None
    return shots[0]


def rule_beaten_1v1(ctx: RuleContext) -> list[CreditRow]:
    a = ctx.action
    if a["type_id"] != _TAKE_ON or a["result_id"] != _SUCCESS:
        return []
    shot = _resulting_shot(ctx)
    if shot is None:
        return []
    xg = xg_of_shot(shot, xg_column=ctx.xg_column)
    if not (xg >= ctx.params.beaten_1v1_min_shot_xg):  # NaN-safe: NaN fails the floor -> no row
        return []
    defs = ctx.defenders(anchor_x=a["start_x"], anchor_y=a["start_y"], mode="nearest")
    if defs.empty:
        return []
    d = defs.iloc[0]
    return [
        CreditRow(
            a["game_id"],
            a["action_id"],
            d["player_id"],
            d["team_id"],
            RULE_BEATEN_1V1,
            -xg,
            ANCHOR_TAKE_ON,
            ctx.frame_id,
            SIZING_XG,
            d["resolution"],
            d["origin_x"],
            d["origin_y"],
            d["region_radius"],
        )
    ]


def rule_failed_cross_block(ctx: RuleContext) -> list[CreditRow]:
    a = ctx.action
    if a["type_id"] != _CROSS or a["result_id"] != _SUCCESS:
        return []
    shot = _resulting_shot(ctx)
    if shot is None:
        return []
    xg = xg_of_shot(shot, xg_column=ctx.xg_column)
    rows: list[CreditRow] = []
    # -def at the receipt point (cross end)
    defs = ctx.defenders(anchor_x=a["end_x"], anchor_y=a["end_y"], mode="nearest")
    if not defs.empty:
        d = defs.iloc[0]
        rows.append(
            CreditRow(
                a["game_id"],
                a["action_id"],
                d["player_id"],
                d["team_id"],
                RULE_FAILED_CROSS_BLOCK,
                -xg,
                ANCHOR_CROSS,
                ctx.frame_id,
                SIZING_XG,
                d["resolution"],
                d["origin_x"],
                d["origin_y"],
                d["region_radius"],
            )
        )
    # +blocker if the resulting shot was blocked (nearest opp to the shot origin)
    if _is_true(shot.get(ctx.blocked_column, pd.NA)):
        bdefs = ctx.defenders(anchor_x=shot["start_x"], anchor_y=shot["start_y"], mode="nearest")
        if not bdefs.empty:
            b = bdefs.iloc[0]
            rows.append(
                CreditRow(
                    a["game_id"],
                    a["action_id"],
                    b["player_id"],
                    b["team_id"],
                    RULE_FAILED_CROSS_BLOCK,
                    +xg,
                    ANCHOR_CROSS,
                    ctx.frame_id,
                    SIZING_XG,
                    b["resolution"],
                    b["origin_x"],
                    b["origin_y"],
                    b["region_radius"],
                )
            )
    return rows


def rule_failed_marking_through_ball(ctx: RuleContext) -> list[CreditRow]:
    a = ctx.action
    if a["type_id"] != _PASS or a["result_id"] != _SUCCESS:
        return []
    # Item 3 (spec section 5): fire on a genuine TF-32 ward line-break, precomputed on the ctx.
    # "between_lines" = the pass straddled two adjacent SAME-line defenders (threaded THROUGH the
    # line), NOT "received in the gap between two lines". _is_true collapses the four detector states
    # -- True fires; False / short-circuit-0 do NOT (do NOT write `is True`:
    # np.bool_(True) is True and pd.NA is True are both False, which would make the rule fire never).
    signal = ctx.line_break_between_lines[ctx.idx]
    if not ctx.linked or pd.isna(signal):
        # The signal is read from the linked frame, and here it is missing (<NA>, or no linked frame). The rule can
        # credit the pass only when a shot follows in its possession (the event gate): then it cannot decide it
        # (ADR-141, line B); with no such shot it gives no row.
        if _resulting_shot(ctx) is not None:
            ctx.undetermined.append(RULE_FAILED_MARKING_THROUGH_BALL)
        return []
    if not _is_true(signal):
        return []
    shot = _resulting_shot(ctx)
    if shot is None:
        return []
    xg = xg_of_shot(shot, xg_column=ctx.xg_column)
    defs = ctx.defenders(anchor_x=a["start_x"], anchor_y=a["start_y"], mode="nearest")
    if defs.empty:
        return []
    d = defs.iloc[0]
    return [
        CreditRow(
            a["game_id"],
            a["action_id"],
            d["player_id"],
            d["team_id"],
            RULE_FAILED_MARKING_THROUGH_BALL,
            -xg,
            ANCHOR_PASS,
            ctx.frame_id,
            SIZING_XG,
            d["resolution"],
            d["origin_x"],
            d["origin_y"],
            d["region_radius"],
        )
    ]


RULE_REGISTRY: dict[str, Callable[[RuleContext], list[CreditRow]]] = {
    RULE_PRESSURE_ON_MISSED_SHOT: rule_pressure_on_missed_shot,
    RULE_FAILED_PRESSURE_SHOT_ON_TARGET: rule_failed_pressure_shot_on_target,
    RULE_SHOT_BLOCK: rule_shot_block,
    RULE_PRESSURE_PASS_FAIL: rule_pressure_pass_fail,
    RULE_RECOVERY_DOUBLE_CREDIT: rule_recovery_double_credit,
    RULE_SYNCHRONIZED_FINAL_THIRD_PRESSURE: rule_synchronized_final_third_pressure,
    RULE_FORCED_BAD_TOUCH: rule_forced_bad_touch,
    RULE_FAILED_CROSS_BLOCK: rule_failed_cross_block,
    RULE_FAILED_MARKING_THROUGH_BALL: rule_failed_marking_through_ball,
    RULE_BEATEN_1V1: rule_beaten_1v1,
}
