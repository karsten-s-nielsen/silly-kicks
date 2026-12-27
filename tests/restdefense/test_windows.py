"""select_rest_defense_samples (TF-60, ADR-080) -- action-grid sampling + gates + loss instant."""

from typing import Any

import numpy as np
import pandas as pd

from silly_kicks.restdefense._config import RestDefenseParams
from silly_kicks.restdefense._windows import GATE_DROP_REASONS, select_rest_defense_samples
from silly_kicks.tracking import resolve_defended_goals
from tests.invariants._no_time import actions as made
from tests.invariants._no_time import frames as made_frames
from tests.restdefense._fixtures import make_rest_defense_fixture

_KEYS = ["game_id", "period_id", "team_id", "action_id"]
_EXPECTED_COLS = [
    *_KEYS,
    "possession_id",
    "frame_id",
    "ball_x",
    "own_goal_x",
    "attacked_goal_x",
    "is_possession_loss",
    "gate_drop_reason",
]


def test_selects_advanced_in_possession_actions_and_flags_loss():
    actions, frames = make_rest_defense_fixture()
    gm = resolve_defended_goals(frames)
    s = select_rest_defense_samples(actions, frames, goal_map=gm, params=RestDefenseParams())
    scored = s[s["gate_drop_reason"].isna()]
    assert len(scored) >= 2  # home + away advanced actions
    assert scored["is_possession_loss"].any()  # the terminal loss is flagged
    # the non-advanced action is dropped, not scored:
    assert (s["gate_drop_reason"] == "not_committed_forward").any()
    # conservation: every input in-possession on-ball action is either scored or dropped exactly once
    assert len(s) == len(s.drop_duplicates(subset=_KEYS))


def test_output_schema_and_dtypes():
    actions, frames = make_rest_defense_fixture()
    gm = resolve_defended_goals(frames)
    s = select_rest_defense_samples(actions, frames, goal_map=gm, params=RestDefenseParams())
    assert list(s.columns) == _EXPECTED_COLS
    assert s["is_possession_loss"].dtype == bool
    # one output row per input action (full-population conservation)
    assert len(s) == len(actions)


def test_scored_rows_have_both_orientations():
    actions, frames = make_rest_defense_fixture()
    gm = resolve_defended_goals(frames)
    s = select_rest_defense_samples(actions, frames, goal_map=gm, params=RestDefenseParams())
    scored = s[s["gate_drop_reason"].isna()]
    # a home-possession (team 1, own goal x=0) and an away-possession (team 2, own goal x=105) sample
    assert (scored["own_goal_x"] == 0.0).any()
    assert (scored["own_goal_x"] == 105.0).any()
    # attacked_goal is a real opponent lookup, never 105 - own
    home = scored[scored["own_goal_x"] == 0.0].iloc[0]
    assert home["attacked_goal_x"] == 105.0


def test_committed_forward_gate_boundary():
    actions, frames = make_rest_defense_fixture()
    gm = resolve_defended_goals(frames)
    # a3: home ball at x=30, own goal x=0 -> advance 30 m. Gate at 25 keeps it; at 40 drops it.
    keep = select_rest_defense_samples(actions, frames, goal_map=gm, params=RestDefenseParams(min_ball_advance_m=25.0))
    drop = select_rest_defense_samples(actions, frames, goal_map=gm, params=RestDefenseParams(min_ball_advance_m=40.0))
    a3_keep = keep[keep["action_id"] == 3].iloc[0]
    a3_drop = drop[drop["action_id"] == 3].iloc[0]
    assert pd.isna(a3_keep["gate_drop_reason"])
    assert a3_drop["gate_drop_reason"] == "not_committed_forward"


def test_unlinked_action_is_dropped_and_counted():
    actions, frames = make_rest_defense_fixture()
    # move a0 far in time from any frame -> unlinked
    actions.loc[actions["action_id"] == 0, "time_seconds"] = 999.0
    gm = resolve_defended_goals(frames)
    s = select_rest_defense_samples(actions, frames, goal_map=gm, params=RestDefenseParams())
    a0 = s[s["action_id"] == 0].iloc[0]
    assert a0["gate_drop_reason"] == "unlinked"
    assert pd.isna(a0["frame_id"])


def test_all_drop_reasons_are_in_the_declared_vocabulary():
    actions, frames = make_rest_defense_fixture()
    gm = resolve_defended_goals(frames)
    s = select_rest_defense_samples(actions, frames, goal_map=gm, params=RestDefenseParams())
    seen = set(s["gate_drop_reason"].dropna().unique())
    assert seen <= set(GATE_DROP_REASONS)


def test_purity_does_not_mutate_inputs():
    actions, frames = make_rest_defense_fixture()
    a_before, f_before = actions.copy(), frames.copy()
    gm = resolve_defended_goals(frames)
    select_rest_defense_samples(actions, frames, goal_map=gm, params=RestDefenseParams())
    pd.testing.assert_frame_equal(actions, a_before)
    pd.testing.assert_frame_equal(frames, f_before)


def _gate_reason_of_a3(ball_coords: tuple[str, ...]) -> Any:
    """The gate reason of action a3 (advance 30 m, gate 25 m) when its linked ball row loses ``ball_coords``."""
    actions, frames = make_rest_defense_fixture()
    gm = resolve_defended_goals(frames)
    params = RestDefenseParams(min_ball_advance_m=25.0)
    linked = select_rest_defense_samples(actions, frames, goal_map=gm, params=params)
    a3 = linked[linked["action_id"] == 3].iloc[0]
    ball = (
        frames["is_ball"].astype(bool)
        & (frames["frame_id"] == a3["frame_id"]).to_numpy()
        & (frames["period_id"] == a3["period_id"]).to_numpy()
    )
    assert ball.sum() == 1
    frames.loc[ball, list(ball_coords)] = np.nan
    s = select_rest_defense_samples(actions, frames, goal_map=gm, params=params)
    return s[s["action_id"] == 3].iloc[0]["gate_drop_reason"]


def test_a_ball_with_no_position_is_not_read_as_not_committed():
    # Released: the advance of a ball with no x is NaN, and the gate read it as "not_committed_forward".
    assert _gate_reason_of_a3(("x",)) == "ball_coordinates_missing"
    assert "ball_coordinates_missing" in GATE_DROP_REASONS


def test_the_gate_reads_only_the_x_of_the_ball():
    # The other side: the gate reads the ball's x and not its y, so a ball with an x and no y keeps the action.
    assert pd.isna(_gate_reason_of_a3(("y",)))


def _samples(*rows: str, stride: int = 1) -> pd.DataFrame:
    """The samples of a made table, with a frame at the second of each action that has one."""
    table = made(*rows)
    frames = made_frames(*table["time_seconds"].dropna())
    params = RestDefenseParams(possession_stride=stride)
    return select_rest_defense_samples(table, frames, goal_map=resolve_defended_goals(frames), params=params)


def test_an_action_with_no_possession_number_is_not_in_possession():
    """A possession starts at each place of the third action, before it or after it, and both are of its team."""
    s = _samples("1 pass 1", "1 pass 2", "1 pass ?", "1 pass 22", "2 pass 24")
    assert s["possession_id"].isna().tolist() == [False, False, True, False, False]
    assert s["gate_drop_reason"].iloc[2] == "not_in_possession"


def test_the_stride_skips_no_action_that_can_be_the_loss():
    sure = _samples("1 pass 1", "1 pass 2", "1 pass 6", "2 pass 8", stride=2)
    assert sure["gate_drop_reason"].iloc[1] == "stride_skip"
    s = _samples("1 pass 1", "1 pass 2", "1 pass ?", "1 pass 14", "2 pass 16", stride=2)
    assert s[["is_possession_loss", "gate_drop_reason"]].iloc[1].isna().all()
