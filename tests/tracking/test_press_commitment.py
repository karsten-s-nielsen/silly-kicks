"""Pressure-commitment cue primitive (TF-51 v2 Item 5, spec section 6 / N7)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.tracking._press_commitment import (
    PRESS_COMMITMENT_SOURCE_VALUES,
    PressCommitmentParams,
    compute_press_commitment,
)
from tests.tracking._defensive_credit_fixtures import one_action


def _pc_frames(vx_by_time, *, actor_xy=(95.0, 34.0), def_xy=(94.0, 34.0), speed_source="derived"):
    """Frames over the window: a stationary actor (team 10, id 5), a moving defender (team 20, id 20)
    whose per-frame vx is given, and the ball. Only vx/vy feed the closing-speed slope."""
    rows = []
    for t, vx in vx_by_time:
        fid = round(t * 10)
        common = dict(
            game_id="g1", period_id=1, frame_id=fid, time_seconds=float(t), vy=0.0,
            is_goalkeeper=False, source_provider="test", speed_source=speed_source,
        )  # fmt: skip
        rows.append(
            {
                **common,
                "team_id": 20,
                "player_id": 20,
                "x": def_xy[0],
                "y": def_xy[1],
                "vx": float(vx),
                "is_ball": False,
            }
        )
        rows.append(
            {**common, "team_id": 10, "player_id": 5, "x": actor_xy[0], "y": actor_xy[1], "vx": 0.0, "is_ball": False}
        )
        rows.append(
            {**common, "team_id": np.nan, "player_id": np.nan, "x": 90.0, "y": 34.0, "vx": 0.0, "is_ball": True}
        )
    return pd.DataFrame(rows)


def _pc_action(action_time=10.0):
    return one_action(
        type_name="pass", result_name="success", team_id=10, player_id=5,
        start_x=95.0, start_y=34.0, time_seconds=action_time, action_id=1,
    )  # fmt: skip


def _row(a, frames):
    return compute_press_commitment(a, frames).iloc[0]


def test_source_vocab_is_closed():
    assert set(PRESS_COMMITMENT_SOURCE_VALUES) == {
        "computed", "no_pressing_defender", "velocity_unavailable",
        "window_too_short", "degenerate_axis", "unlinked",
    }  # fmt: skip


def test_committing_press_is_positive():
    # defender accelerating toward the actor (vx 1->3, axis=+x) -> positive slope
    r = _row(_pc_action(), _pc_frames([(9.6, 1.0), (9.8, 2.0), (10.0, 3.0)]))
    assert r["press_commitment_source"] == "computed"
    assert r["press_commitment"] > 0
    assert r["press_commitment_closing_speed"] == pytest.approx(3.0)  # v_close at the action frame


def test_containing_press_is_negative():
    # defender braking (vx 3->1) -> negative slope
    r = _row(_pc_action(), _pc_frames([(9.6, 3.0), (9.8, 2.0), (10.0, 1.0)]))
    assert r["press_commitment_source"] == "computed"
    assert r["press_commitment"] < 0


def test_no_pressing_defender_when_far():
    r = _row(_pc_action(), _pc_frames([(9.6, 1.0), (9.8, 2.0), (10.0, 3.0)], def_xy=(85.0, 34.0)))  # 10 m
    assert r["press_commitment_source"] == "no_pressing_defender"
    assert np.isnan(r["press_commitment"])


def test_window_too_short_when_single_frame():
    r = _row(_pc_action(), _pc_frames([(10.0, 3.0)]))  # one window frame -> < 2 points
    assert r["press_commitment_source"] == "window_too_short"
    assert np.isnan(r["press_commitment"])


def test_degenerate_axis_when_defender_on_top_of_actor():
    r = _row(_pc_action(), _pc_frames([(9.6, 1.0), (9.8, 2.0), (10.0, 3.0)], def_xy=(95.0, 34.2)))  # 0.2 m < 0.5
    assert r["press_commitment_source"] == "degenerate_axis"
    assert np.isnan(r["press_commitment"])


def test_velocity_unavailable_when_all_rows_marked():
    frames = _pc_frames([(9.6, 1.0), (9.8, 2.0), (10.0, 3.0)], speed_source="unavailable")
    r = _row(_pc_action(), frames)
    assert r["press_commitment_source"] == "velocity_unavailable"
    assert np.isnan(r["press_commitment"])


def test_missing_vx_vy_raises_loud():
    frames = _pc_frames([(9.6, 1.0), (9.8, 2.0), (10.0, 3.0)]).drop(columns=["vx", "vy"])
    with pytest.raises(ValueError, match="vx/vy"):
        compute_press_commitment(_pc_action(), frames)


def test_unlinked_action_is_nan():
    # action in a period with no frames -> unlinked
    a = _pc_action()
    a["period_id"] = 2
    r = _row(a, _pc_frames([(9.6, 1.0), (9.8, 2.0), (10.0, 3.0)]))
    assert r["press_commitment_source"] == "unlinked"
    assert np.isnan(r["press_commitment"])


def test_params_validate_positive():
    with pytest.raises(ValueError):
        PressCommitmentParams(press_max_distance_m=-1.0)


def test_a_frames_game_id_spelled_two_ways_is_one_game():
    """Fails when the pressing window compares raw game ids: ``366`` and ``"366"`` are one game (ADR-019). On 4.154.0
    the window kept only the defender's rows spelled like the frame's key, so a computed action lost its value."""
    from tests.id_gate._variants import two_ways
    from tests.id_gate.test_missing_value_gate import _call_of

    fn, kw = _call_of("silly_kicks.tracking.features.add_press_commitment")
    two = two_ways(kw["frames"], "game_id")
    assert two is not None
    want = fn(**kw)
    assert want["press_commitment_source"].eq("computed").any()  # non-vacuous: a press is computed
    pd.testing.assert_frame_equal(fn(**(kw | {"frames": two})), want)


_WINDOW = [(9.6, 1.0), (9.8, 2.0), (10.0, 3.0)]  # the defender closes at 1, 2, 3 m/s; the action is at 10.0 s


def _blank(
    frames: pd.DataFrame, columns: tuple[str, ...], *, time: float, players: tuple[int, ...] = ()
) -> pd.DataFrame:
    """``frames`` with ``columns`` missing in the rows at ``time`` (of ``players`` only, when any are named)."""
    row = frames["time_seconds"].eq(time)
    if players:
        row &= frames["player_id"].isin(players)
    return frames.assign(**{c: frames[c].mask(row) for c in columns})


@pytest.mark.parametrize("players", [(5,), ()], ids=["the actor", "each row"])
def test_an_actor_with_no_position_is_unlinked(players):
    """The linked frame does not hold the actor's position: the source is `unlinked` (no usable actor) and both values
    are missing. Fails when a missing distance reads as far and gives `no_pressing_defender` (4.159.0). The shapes:
    the actor's row alone has no position; no row of the frame has one."""
    frames = _pc_frames(_WINDOW)
    assert _row(_pc_action(), frames)["press_commitment_source"] == "computed"  # non-vacuity: with the position
    r = _row(_pc_action(), _blank(frames, ("x", "y"), time=10.0, players=players))
    assert r["press_commitment_source"] == "unlinked"
    assert np.isnan(r["press_commitment"]) and np.isnan(r["press_commitment_closing_speed"])


def _with_far_opponent(frames: pd.DataFrame) -> pd.DataFrame:
    """``frames`` with a second opponent (id 21) that moves as the defender does, 10 m from the actor."""
    far = frames[frames["player_id"].eq(20).to_numpy(dtype=bool)].assign(player_id=21, x=85.0)
    return pd.concat([frames, far], ignore_index=True)


@pytest.mark.parametrize("players", [(21,), (20,), (20, 21)], ids=["a far opponent", "the presser", "each opponent"])
def test_an_opponent_with_no_position_beside_an_actor_with_one_makes_the_cue_missing(players):
    """The linked frame holds the actor's position and not the position of an opponent: the nearest opponent is not
    known, so both values are missing and the source is `unlinked` (the frame does not hold a position that the cue
    reads). Fails with the cue of the other opponents (4.159.0: `computed` from the presser when the far opponent has
    no position; `no_pressing_defender` when the presser has none)."""
    frames = _with_far_opponent(_pc_frames(_WINDOW))
    assert _row(_pc_action(), frames)["press_commitment_source"] == "computed"  # non-vacuity: with each position
    r = _row(_pc_action(), _blank(frames, ("x", "y"), time=10.0, players=players))
    assert r["press_commitment_source"] == "unlinked"
    assert np.isnan(r["press_commitment"]) and np.isnan(r["press_commitment_closing_speed"])


def test_an_actor_with_a_position_and_no_near_opponent_keeps_no_pressing_defender():
    """The released token for an actor with a position and no opponent within the distance, from the other side of
    the guard of the actor's position."""
    r = _row(_pc_action(), _pc_frames(_WINDOW, def_xy=(85.0, 34.0)))  # 10 m
    assert r["press_commitment_source"] == "no_pressing_defender"
    assert np.isnan(r["press_commitment"]) and np.isnan(r["press_commitment_closing_speed"])


def test_a_missing_end_sample_gives_no_closing_speed():
    """The presser's row at the frame nearest the action has no velocity: the closing speed at that frame is not
    known, so it is missing. The slope keeps its rule over the finite samples, and the source stays `computed`. Fails
    when the value of an earlier frame is given as the closing speed (4.159.0: 2.0, the value at 9.8 s)."""
    frames = _pc_frames([(9.6, 1.0), (9.7, 1.5), (9.8, 2.0), (10.0, 3.0)])
    full = _row(_pc_action(), frames)
    assert full["press_commitment_closing_speed"] == pytest.approx(3.0)  # non-vacuity: with the end velocity
    r = _row(_pc_action(), _blank(frames, ("vx", "vy"), time=10.0, players=(20,)))
    assert r["press_commitment_source"] == "computed"
    assert np.isnan(r["press_commitment_closing_speed"])
    assert r["press_commitment"] == pytest.approx(5.0)  # the slope of 1, 1.5, 2 m/s over 9.6 to 9.8 s


def test_a_missing_middle_sample_keeps_the_closing_speed():
    """A middle row of the window has no velocity: the closing speed is the value of the complete window, and the
    slope keeps its rule over the finite samples."""
    full = _row(_pc_action(), _pc_frames(_WINDOW))
    r = _row(_pc_action(), _blank(_pc_frames(_WINDOW), ("vx", "vy"), time=9.8, players=(20,)))
    assert r["press_commitment_source"] == "computed"
    assert r["press_commitment_closing_speed"] == full["press_commitment_closing_speed"] == pytest.approx(3.0)
    assert r["press_commitment"] == pytest.approx(5.0)  # the slope of 1 and 3 m/s over 9.6 to 10.0 s


def test_too_few_finite_samples_keep_window_too_short():
    """Below the floor of two finite samples the released token `window_too_short` stays, before the rule of the end
    sample: the window of two rows whose end row has no velocity."""
    r = _row(_pc_action(), _blank(_pc_frames([(9.8, 2.0), (10.0, 3.0)]), ("vx", "vy"), time=10.0, players=(20,)))
    assert r["press_commitment_source"] == "window_too_short"
    assert np.isnan(r["press_commitment"]) and np.isnan(r["press_commitment_closing_speed"])
