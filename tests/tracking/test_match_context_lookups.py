"""ADR-135: the score and phase lookups of the ghost and xCross features (action-time repair spec r15 sections 4.11,
4.12, 4.15 and 5.2).

Both lookups take ``(game_id, period_id, time_seconds)``: a value never crosses a period end. The score counts the
goal rows of the library goal rule (a shoot-out kick is no goal), or, on SkillCorner, the provider's running score.
An ``"order_only"`` row opens no set-piece window and ends none.
"""

from __future__ import annotations

import pandas as pd
import pytest

from silly_kicks.spadl import config as spadlconfig
from silly_kicks.tracking._ghost_gk import _build_phase_lookup, _build_score_lookup

_T = spadlconfig.actiontype_id
_R = spadlconfig.result_id


def _acts(rows: list[dict]) -> pd.DataFrame:
    """One match ``g`` with both teams present (two pass rows at kick-off), then ``rows`` in their order."""
    base = {
        "game_id": "g",
        "period_id": 1,
        "time_seconds": 0.0,
        "team_id": 1,
        "player_id": 7,
        "type_id": _T["pass"],
        "result_id": _R["success"],
    }
    lead = [{"team_id": 1}, {"team_id": 2}]
    return pd.DataFrame([{**base, **r, "action_id": i} for i, r in enumerate([*lead, *rows])])


def _row(period: int, t: float, team, type_name: str = "pass", result: str = "success", **extra) -> dict:
    return {
        "period_id": period,
        "time_seconds": t,
        "team_id": team,
        "type_id": _T[type_name],
        "result_id": _R[result],
        **extra,
    }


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


# ---- the score: the SkillCorner running score ----------------------------------------------------------------


def _sc(rows: list[tuple]) -> pd.DataFrame:
    """Rows ``(period, t, team, team_score, opponent_team_score[, provenance])``.

    Every row is a pass, so the goal rule finds no goal.
    """
    out = []
    for r in rows:
        period, t, team, ts, os_ = r[:5]
        prov = r[5] if len(r) > 5 else "native"
        out.append(_row(period, t, team, team_score=ts, opponent_team_score=os_, action_provenance=prov))
    acts = _acts(out)
    acts.loc[:1, ["team_score", "opponent_team_score"]] = 0
    acts.loc[:1, "action_provenance"] = "native"
    return acts.astype({"team_score": "Int64", "opponent_team_score": "Int64"})


_RUN = [(1, 10.0, 1, 0, 0), (1, 20.0, 2, 0, 0), (1, 30.0, 1, 1, 0), (1, 40.0, 2, 0, 1), (1, 50.0, 1, 1, 0)]


def test_running_score_takes_effect_at_the_native_row_after_the_first_higher_row():
    fn = _build_score_lookup(_sc(_RUN), home_team_id=1)
    assert fn("g", 1, 35.0) == 0.0  # the row at 30 s first shows 1-0 (the scoring possession's end)
    assert fn("g", 1, 40.0) == 1.0  # the effect: the next native row's time


def test_running_score_sides_by_ids_match_with_mixed_id_dtypes():
    acts = _sc(_RUN)
    acts["team_id"] = acts["team_id"].astype("float64")
    fn = _build_score_lookup(acts, home_team_id="1")
    assert fn("g", 1, 45.0) == 1.0
    fn_away = _build_score_lookup(acts, home_team_id=2)
    assert fn_away("g", 1, 45.0) == -1.0


def test_running_score_reads_no_derived_row():
    rows = [*_RUN[:2], (1, 25.0, 1, 3, 0, "derived"), *_RUN[2:]]
    fn = _build_score_lookup(_sc(rows), home_team_id=1)
    assert fn("g", 1, 28.0) == 0.0
    assert fn("g", 1, 45.0) == 1.0


def test_running_score_and_goal_rows_are_never_added():
    acts = _sc(_RUN)
    acts.loc[acts["time_seconds"] == 30.0, ["type_id", "result_id"]] = [_T["shot"], _R["success"]]
    fn = _build_score_lookup(acts, home_team_id=1)
    assert fn("g", 1, 45.0) == 1.0


def test_running_score_crosses_into_the_next_period():
    rows = [(1, 10.0, 1, 0, 0), (1, 20.0, 1, 1, 0), (2, 5.0, 2, 0, 1), (2, 9.0, 1, 1, 0)]
    fn = _build_score_lookup(_sc(rows), home_team_id=1)
    assert fn("g", 1, 25.0) == 0.0  # no native row after it in period 1
    assert fn("g", 2, 4.0) == 0.0
    assert fn("g", 2, 5.0) == 1.0
    assert fn("g", 3, 0.0) == 1.0


def test_running_score_in_a_shoot_out_is_the_score_at_the_end_of_period_4():
    rows = [(4, 10.0, 1, 0, 0), (4, 20.0, 1, 1, 0), (5, 1.0, 2, 3, 1), (5, 2.0, 1, 1, 3, "derived")]
    fn = _build_score_lookup(_sc(rows), home_team_id=1)
    assert fn("g", 4, 25.0) == 0.0  # the change on the last native row of period 4 has no next row there
    assert fn("g", 5, 1.5) == 1.0  # period 5: the last native row before it shows 1-0


def test_a_decreasing_running_score_uses_the_goal_rows():
    rows = [(1, 10.0, 1, 1, 0), (1, 20.0, 1, 0, 0)]
    acts = _sc(rows)
    acts.loc[acts["time_seconds"] == 20.0, ["team_id", "type_id", "result_id"]] = [2, _T["shot"], _R["success"]]
    fn = _build_score_lookup(acts, home_team_id=1)
    assert fn("g", 1, 25.0) == -1.0  # the goal row of team 2, not the running score


def test_a_partly_missing_running_score_uses_the_goal_rows():
    acts = _sc(_RUN)
    acts.loc[acts["time_seconds"] == 20.0, "team_score"] = pd.NA
    acts.loc[acts["time_seconds"] == 40.0, ["team_id", "type_id", "result_id"]] = [2, _T["shot"], _R["success"]]
    fn = _build_score_lookup(acts, home_team_id=1)
    assert fn("g", 1, 45.0) == -1.0


# ---- the phase ------------------------------------------------------------------------------------------


def test_phase_window_stays_in_its_own_period():
    fn = _build_phase_lookup(_acts([_row(1, 100.0, 1, "corner_crossed"), _row(3, 5.0, 2, "goalkick")]))
    assert fn("g", 1, 103.0) == 1
    assert fn("g", 2, 103.0) == 0  # period 2 has no set piece at all
    assert fn("g", 3, 8.0) == 2
    assert fn("g", 4, 8.0) == 0


@pytest.mark.parametrize(
    ("type_name", "result"), [("throw_in", "success"), ("shot", "success"), ("shot_penalty", "success")]
)
def test_an_order_only_set_piece_opens_no_window(type_name, result):
    rows = [
        _row(1, 100.0, 1, "goalkick", time_source="order_only"),
        _row(1, 101.0, 1, type_name, result, time_source="tracking"),
    ]
    fn = _build_phase_lookup(_acts(rows))
    assert fn("g", 1, 100.5) == 0
    assert fn("g", 1, 105.0) == 0


def test_an_order_only_set_piece_leaves_the_next_restart_its_window():
    rows = [
        _row(1, 100.0, 1, "goalkick", time_source="order_only"),
        _row(1, 103.0, 2, "corner_crossed", time_source="tracking"),
    ]
    fn = _build_phase_lookup(_acts(rows))
    assert fn("g", 1, 101.0) == 0
    assert fn("g", 1, 105.0) == 1


def test_an_order_only_row_ends_no_window():
    rows = [
        _row(1, 100.0, 1, "corner_crossed", time_source="tracking"),
        _row(1, 104.0, 2, "goalkick", time_source="order_only"),
    ]
    fn = _build_phase_lookup(_acts(rows))
    assert fn("g", 1, 105.0) == 1


def test_a_table_without_time_source_keeps_the_phase():
    fn = _build_phase_lookup(_acts([_row(1, 100.0, 1, "goalkick")]))
    assert fn("g", 1, 103.0) == 2
    assert fn("g", 1, 111.0) == 0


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


def test_xcross_fit_passes_the_frame_period(monkeypatch):
    from silly_kicks.tracking import _ghost_gk
    from silly_kicks.tracking._xcross_attempt import prepare_xcross_training_data
    from tests.invariants.conftest_id_scalar import frames_attacking_wide, tracking_actions

    calls: list[tuple] = []
    score_builder, _ = _recording_builders(calls)
    monkeypatch.setattr(_ghost_gk, "_build_score_lookup", score_builder)
    prepare_xcross_training_data(
        frames_attacking_wide().assign(period_id=2), tracking_actions().assign(period_id=2), home_team_id=5
    )
    _assert_period_arrived(calls, 2, {"score"})


def test_xcross_serve_passes_the_frame_period(monkeypatch):
    from silly_kicks.tracking import _ghost_gk
    from silly_kicks.tracking._xcross_attempt import compute_xcross_attempt
    from tests.invariants.conftest_id_scalar import frames_attacking_wide, tracking_actions

    calls: list[tuple] = []
    score_builder, _ = _recording_builders(calls)
    monkeypatch.setattr(_ghost_gk, "_build_score_lookup", score_builder)
    compute_xcross_attempt(
        frames_attacking_wide().assign(period_id=2), home_team_id=5, actions=tracking_actions().assign(period_id=2)
    )
    _assert_period_arrived(calls, 2, {"score"})


def test_causal_opportunities_pass_the_spell_period(monkeypatch):
    from silly_kicks.causal.opportunities import build_opportunities
    from silly_kicks.tracking import _ghost_gk
    from tests.causal._fixtures import META, WIDE, frames, simple_actions

    calls: list[tuple] = []
    score_builder, _ = _recording_builders(calls)
    monkeypatch.setattr(_ghost_gk, "_build_score_lookup", score_builder)
    f = frames({10.0: 5, 10.2: 5}, {10.0: WIDE, 10.2: WIDE}, period=2)
    a = simple_actions([("cross", 10.1)]).assign(period_id=2)
    build_opportunities(f, a, home_team_id=5, model_metadata=META)
    _assert_period_arrived(calls, 2, {"score"})


def test_placeholder_row_opens_a_window_as_today():
    # a "placeholder" set piece is not order-only: it opens its phase window as a table without time_source does
    fn = _build_phase_lookup(_acts([_row(1, 100.0, 1, "goalkick", time_source="placeholder")]))
    assert fn("g", 1, 103.0) == 2
    assert fn("g", 1, 111.0) == 0


def test_running_score_reads_a_shoot_out_kick_as_no_goal_as_the_goal_rows_do():
    # a period-5 native row whose provider score rises is a shoot-out kick, not a goal: both paths give the score at
    # the end of period 4
    rows = [(4, 10.0, 1, 1, 1), (4, 50.0, 2, 1, 1), (5, 10.0, 1, 2, 1), (5, 30.0, 2, 1, 2), (5, 40.0, 1, 2, 1)]
    acts = _sc(rows)
    fn = _build_score_lookup(acts, home_team_id=1)
    goal_rows = _build_score_lookup(acts.drop(columns=["team_score", "opponent_team_score"]), home_team_id=1)
    assert fn("g", 4, 200.0) == 0.0
    assert fn("g", 5, 35.0) == 0.0  # the end of period 4 (1-1), not the shoot-out tally
    assert fn("g", 5, 35.0) == goal_rows("g", 5, 35.0)
