"""ADR-138: the score and phase lookups of the ghost features, xCross (the score) and the causal census.

Both lookups take ``(game_id, period_id, time_seconds)``: a value never crosses a period end. The score counts the
goal rows of the library goal rule (a shoot-out kick is no goal).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from silly_kicks import tracking
from silly_kicks.tracking._ghost_gk import _build_phase_lookup, _build_score_lookup
from tests.invariants._no_time import actions, frames
from tests.tracking._match_context_probe import _row


def _acts(rows: list[dict]) -> pd.DataFrame:
    """One match ``g`` with both teams present (two pass rows at kick-off), then ``rows`` in their order."""
    return pd.DataFrame([{**r, "action_id": i} for i, r in enumerate([_row(1, 0.0, 1), _row(1, 0.0, 2), *rows])])


# ---- the score: periods --------------------------------------------------------------------------------------


def test_score_counts_a_goal_of_an_earlier_period_and_none_of_a_later_one():
    fn = _build_score_lookup(_acts([_row(1, 30.0, 1, "shot"), _row(2, 10.0, 2, "shot")]), home_team_id=1)
    assert fn("g", 1, 29.0) == 0.0
    assert fn("g", 1, 30.0) == 1.0
    assert fn("g", 1, 2000.0) == 1.0  # a period-1 clock past the period-2 goal's clock: that goal is later
    assert fn("g", 2, 5.0) == 1.0  # the period-1 goal counts in period 2 from its start
    assert fn("g", 2, 10.0) == 0.0


def test_score_in_extra_time():
    rows = [_row(2, 40.0, 1, "shot"), _row(3, 5.0, 2, "shot"), _row(4, 3.0, 1, "shot")]
    fn = _build_score_lookup(_acts(rows), home_team_id=1)
    assert fn("g", 3, 1.0) == 1.0
    assert fn("g", 3, 6.0) == 0.0
    assert fn("g", 4, 1.0) == 0.0  # the goals of periods 1-3 count at period 4
    assert fn("g", 4, 3.0) == 1.0


def test_a_shoot_out_kick_is_no_goal():
    rows = [_row(4, 100.0, 1, "shot"), _row(5, 10.0, 2, "shot_penalty"), _row(5, 20.0, 2, "shot_penalty")]
    fn = _build_score_lookup(_acts(rows), home_team_id=1)
    assert fn("g", 5, 0.0) == 1.0  # a period-5 frame takes the score at the end of period 4
    assert fn("g", 5, 30.0) == 1.0


def test_an_unknown_game_scores_zero():
    fn = _build_score_lookup(_acts([_row(1, 30.0, 1, "shot")]), home_team_id=1)
    assert fn("other", 1, 40.0) == 0.0


# ---- the score: the library goal rule ------------------------------------------------------------------------


def test_a_penalty_a_direct_free_kick_and_an_own_goal_on_a_bad_touch_move_the_score():
    rows = [
        _row(1, 10.0, 1, "shot_penalty"),
        _row(1, 20.0, 2, "shot_freekick"),
        _row(1, 30.0, 1, "bad_touch", "owngoal"),  # an own goal of team 1 counts for team 2
    ]
    fn = _build_score_lookup(_acts(rows), home_team_id=1)
    assert fn("g", 1, 15.0) == 1.0
    assert fn("g", 1, 25.0) == 0.0
    assert fn("g", 1, 35.0) == -1.0


def test_a_missed_shot_is_no_goal():
    fn = _build_score_lookup(_acts([_row(1, 10.0, 1, "shot", "fail")]), home_team_id=1)
    assert fn("g", 1, 20.0) == 0.0


def test_an_own_goal_flips_with_a_null_actor_row_present():
    # a null-actor row (team_id NaN, `_resolve_team_ids`) is no third team for the own-goal flip
    rows = [_row(1, 5.0, float("nan")), _row(1, 30.0, 1, "bad_touch", "owngoal")]
    fn = _build_score_lookup(_acts(rows), home_team_id=1)
    assert fn("g", 1, 35.0) == -1.0


def test_an_own_goal_flips_when_a_team_is_spelled_two_ways():
    acts = _acts([_row(1, 10.0, "1"), _row(1, 30.0, 2, "bad_touch", "owngoal")])
    assert _build_score_lookup(acts, home_team_id=1)("g", 1, 40.0) == 1.0  # team 2's own goal is 1's (ADR-019)


def test_one_game_has_one_key():
    acts = _acts([_row(1, 10.0, 1, "shot"), _row(1, 12.0, 2, "corner_crossed")]).assign(game_id=100.0)
    fn, ph = _build_score_lookup(acts, home_team_id=1), _build_phase_lookup(acts)
    assert [fn(100, 1, 20.0), fn(100.0, 1, 20.0), fn("100", 1, 20.0)] == [1.0, 1.0, 1.0]  # a str() key misses one
    assert [ph(g, 1, 15.0) for g in (100, 100.0, "100")] == [1, 1, 1]


def test_a_goal_counts_for_the_team_the_home_rule_names():
    # ruling 134: a goal or an own goal on a row with no team counts for no team; a third team's goal is not home's
    acts = _acts([_row(1, 10.0, None, "shot"), _row(1, 20.0, None, "bad_touch", "owngoal")])
    assert _build_score_lookup(acts, home_team_id=1)("g", 1, 30.0) == 0.0
    assert _build_score_lookup(_acts([_row(1, 10.0, 3, "shot")]), home_team_id=1)("g", 1, 30.0) == -1.0


# ---- the phase ------------------------------------------------------------------------------------------


def test_phase_window_stays_in_its_own_period():
    fn = _build_phase_lookup(_acts([_row(1, 100.0, 1, "corner_crossed"), _row(3, 5.0, 2, "goalkick")]))
    assert fn("g", 1, 103.0) == 1
    assert fn("g", 2, 103.0) == 0  # period 2 has no set piece at all
    assert fn("g", 3, 8.0) == 2
    assert fn("g", 4, 8.0) == 0


# ---- the period arrives at each caller -----------------------------------------------------------------------


def _recording_builders(calls: list[tuple]):
    def score_builder(_actions, _home):
        def _score(*args):
            calls.append(("score", *args))
            return 0.0

        return _score

    def phase_builder(_actions):
        def _phase(*args):
            calls.append(("phase", *args))
            return 0

        return _phase

    return score_builder, phase_builder


def _assert_period_arrived(calls: list[tuple], period: int, kinds: set[str]) -> None:
    assert calls, "the lookup was never called"
    assert {c[0] for c in calls} == kinds
    assert all(len(c) == 4 and c[2] == period for c in calls), calls[:3]


def test_ghost_gk_passes_the_frame_period():
    from silly_kicks.tracking._ghost_gk import _extract_all_ghost_gk_features
    from tests.tracking.test_ghost_gk import _make_multi_frame_fixture

    calls: list[tuple] = []
    score_builder, phase_builder = _recording_builders(calls)
    frames = _make_multi_frame_fixture(n_frames=3).assign(period_id=2)
    _extract_all_ghost_gk_features(
        frames, home_team_id=1, score_at_time=score_builder(None, None), phase_at_time=phase_builder(None)
    )
    _assert_period_arrived(calls, 2, {"score", "phase"})


def test_ghost_outfield_passes_the_frame_period(monkeypatch):
    from silly_kicks.tracking import _ghost_outfield
    from tests.tracking.test_ghost_outfield_model import _toy_actions, _toy_two_team_frame

    calls: list[tuple] = []
    score_builder, phase_builder = _recording_builders(calls)
    monkeypatch.setattr(_ghost_outfield, "_build_score_lookup", score_builder)
    monkeypatch.setattr(_ghost_outfield, "_build_phase_lookup", phase_builder)
    frame = _toy_two_team_frame().assign(period_id=2)
    _ghost_outfield._extract_all_ghost_outfield_features(frame, _toy_actions().assign(period_id=2), home_team_id=1)
    _assert_period_arrived(calls, 2, {"score", "phase"})


def test_causal_opportunities_pass_the_spell_period(monkeypatch):
    from silly_kicks.causal.opportunities import build_opportunities
    from silly_kicks.tracking import _ghost_gk
    from tests.causal._fixtures import META, WIDE, frames, simple_actions

    calls: list[tuple] = []
    score_builder, _ = _recording_builders(calls)
    monkeypatch.setattr(_ghost_gk, "_build_score_lookup", score_builder)
    f = frames({10.0: 5, 10.2: 5}, {10.0: WIDE, 10.2: WIDE}, period=2)
    a = simple_actions([("cross", 10.1)]).assign(period_id=2)
    build_opportunities(f, a, home_team_id="5", model_metadata=META)
    _assert_period_arrived(calls, 2, {"score"})


# ---- an action with no time ------------------------------------------------------------------------------------

_LOST = float("nan")


def test_a_goal_with_no_time_leaves_the_score_open_until_the_next_action():
    goal = _row(1, _LOST, 1, "shot")
    fn = _build_score_lookup(_acts([_row(1, 10.0, 2), goal, _row(1, 20.0, 2)]), home_team_id=1)
    got = [fn("g", 1, at) for at in (9.999, 10.0, 19.999, 20.0)]
    np.testing.assert_array_equal(got, [0.0, np.nan, np.nan, 1.0])
    fn = _build_score_lookup(_acts([_row(1, 10.0, 2), goal]), home_team_id=1)  # it is the last of its period
    np.testing.assert_array_equal([fn("g", 1, 9.0), fn("g", 1, 3000.0), fn("g", 2, 0.0)], [0.0, np.nan, 1.0])


def test_two_goals_with_no_time_in_one_gap_leave_the_score_open():
    """The score is 0 before both goals and after both, and not between them."""
    rows = [_row(1, 10.0, 1), _row(1, _LOST, 1, "shot"), _row(1, _LOST, 2, "shot"), _row(1, 20.0, 2)]
    fn = _build_score_lookup(_acts(rows), home_team_id=1)
    np.testing.assert_array_equal([fn("g", 1, at) for at in (9.0, 10.0, 15.0, 20.0)], [0.0, np.nan, np.nan, 0.0])


@pytest.mark.parametrize(
    ("later", "at"),
    [
        # sure from the next action, until the corner can be more than 10 s old
        (14.0, {9.9: 0, 10.0: np.nan, 13.9: np.nan, 14.0: 1, 20.0: 1, 20.1: np.nan, 24.0: np.nan, 24.1: 0}),
        # at the next action the corner can be older than 10 s, so the phase is never a sure 1
        (50.0, {9.9: 0, 10.0: np.nan, 30.0: np.nan, 50.0: np.nan, 60.0: np.nan, 60.1: 0}),
    ],
)
def test_the_phase_beside_a_corner_with_no_time(later, at):
    rows = [_row(1, 10.0, 1), _row(1, _LOST, 1, "corner_crossed"), _row(1, later, 2)]
    fn = _build_phase_lookup(_acts(rows))
    np.testing.assert_array_equal([fn("g", 1, second) for second in at], list(at.values()))


def test_the_phase_between_two_set_pieces_of_one_kind_is_sure():
    """The second corner has no time. Before it the first one counts, and after it the second one: 1 at each place."""
    rows = [_row(1, 10.0, 1, "corner_crossed"), _row(1, _LOST, 1, "corner_crossed"), _row(1, 16.0, 2)]
    fn = _build_phase_lookup(_acts(rows))
    assert [fn("g", 1, 13.0), fn("g", 1, 20.0)] == [1, 1]
    np.testing.assert_array_equal(fn("g", 1, 20.1), np.nan)


def test_two_set_pieces_with_no_time_keep_their_order_in_any_table():
    """The goal kick is before the free kick of one gap, so from the next action on the phase is that of the last."""
    table = _acts(
        [_row(1, 0.0, 1), _row(1, _LOST, 1, "goalkick"), _row(1, _LOST, 2, "freekick_short"), _row(1, 5.0, 2)]
    )
    for rows in (table, table.iloc[::-1]):
        fn = _build_phase_lookup(rows)
        assert [fn("g", 1, 6.0), fn("g", 1, 8.0)] == [1, 1]


#: A goal and a corner with no time from 0 to 9 s, and a cross and a corner with none from 9 to 40 s.
_CONTEXT = actions(
    "1 pass 0", "1 shot ?", "1 corner_short ?", "2 pass 9", "1 cross ?", "1 corner_short ?", "2 pass 40", "1 pass 60"
)


def _keepers(pictures, table, **asked):
    out = tracking.prepare_ghost_gk_training_data(
        pictures, home_team_id=1, actions=table, subsample_fps=None, return_meta=True, **asked
    )
    return out[2]["frame_id"], out


def _outfields(pictures, table, **asked):
    out = tracking.prepare_ghost_outfield_training_data(pictures, table, home_team_id=1, both_teams=True, **asked)
    return (out[0] if asked else out)["frame_id"], out


def _shots(pictures, table, **asked):
    out = tracking.prepare_xshot_training_data(pictures, table, home_team_id=1, return_keys=True, **asked)
    assert out[1].dtype.kind == "i"
    return out[3]["frame_id"], out


def _crosses(pictures, table, **asked):
    out = tracking.prepare_xcross_training_data(pictures, table, home_team_id=1, return_meta=True, **asked)
    assert out[1].dtype.kind == "i"
    return out[3]["frame_id"], out


@pytest.mark.parametrize(
    ("prepare", "kept", "left_out"),
    [
        # a frame whose score and phase are both open counts under the score
        (_keepers, [103], {"score": 2, "phase": 1}),
        (_outfields, [103], {"score": 2, "phase": 1}),
        (_shots, [102, 103], {"label": 2}),
        (_crosses, [103], {"score": 2, "label": 1}),
    ],
)
def test_a_training_call_leaves_out_a_sample_whose_context_is_open(prepare, kept, left_out):
    pictures = frames(1.0, 5.5, 12.0, 51.0)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        frame, out = prepare(pictures, _CONTEXT, return_left_out=True)
    assert sorted(set(frame)) == kept
    each = len(frame) // len(kept)  # the samples of one frame
    assert out[-1] == {cause: n * each for cause, n in left_out.items()}
    told = [str(one.message) for one in seen if "left out" in str(one.message)]
    assert len(told) == 1 and f" {sum(out[-1].values())} sample(s) " in told[0]


@pytest.mark.parametrize("prepare", [_keepers, _outfields, _shots, _crosses])
def test_a_training_call_with_each_time_known_leaves_no_sample_out(prepare):
    table = _CONTEXT.assign(time_seconds=[0.0, 1.0, 2.0, 9.0, 13.0, 14.0, 40.0, 60.0])
    pictures = frames(1.0, 5.5, 12.0, 51.0)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*left out")
        frame, asked = prepare(pictures, table, return_left_out=True)
        _, plain = prepare(pictures, table)
    assert set(frame) == {100, 101, 102, 103} and not any(asked[-1].values())
    same = zip(asked[:-1], plain if isinstance(plain, tuple) else (plain,), strict=True)
    assert all(pd.DataFrame(one).equals(pd.DataFrame(other)) for one, other in same)


def test_a_table_with_no_result_leaves_no_sample_out_for_its_score():
    table = _CONTEXT.assign(time_seconds=[0.0, 1.0, 2.0, 9.0, 13.0, 14.0, 40.0, 60.0])
    frame, out = _crosses(frames(1.0, 5.5), table.drop(columns=["result_id", "result_name"]), return_left_out=True)
    assert set(frame) == {100, 101}
    assert dict(out[-1].items()) == {"score": 0, "label": 0}
