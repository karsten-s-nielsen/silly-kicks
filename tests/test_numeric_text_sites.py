"""Numeric text in ``period_id`` or ``time_seconds`` has the meaning of its number at each place that sorts, compares or
looks it up (ADR-141: numeric text is a supported spelling of a complete column).

The numeric-text gate (``tests/id_gate/test_numeric_text_gate.py``) calls every entry on its own complete input; these
cases reach the places that its inputs do not reach (a shoot-out, a period map, a second table with the other
spelling, a later goal kick). Each case calls the function with the ``float64`` column and with the same column as
numeric text, and the two results must be equal.
"""

from __future__ import annotations

import pandas as pd
import pandas.testing as pdt
import pytest

from silly_kicks.spadl import config as spadlconfig


def _as_text(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """The same table with ``col`` as numeric text (``repr`` of each number; a missing value stays missing)."""
    values = df[col].astype(object)
    return df.assign(**{col: values.where(values.isna(), values.map(str))})


_SHOT = spadlconfig.actiontype_id["shot"]
_PEN = spadlconfig.actiontype_id["shot_penalty"]
_SUCCESS = spadlconfig.result_id["success"]
_FAIL = spadlconfig.result_id["fail"]


def test_shot_stopping_leaves_out_a_shoot_out_kick_with_a_text_period() -> None:
    from silly_kicks.shot_stopping import compute_shot_stopping

    actions = pd.DataFrame(
        {
            "game_id": ["1", "1"],
            "period_id": [5, 1],  # a shoot-out kick, then a shot in play
            "team_id": ["10", "10"],
            "type_id": [_PEN, _SHOT],
            "result_id": [_SUCCESS, _FAIL],
            "psxg": [0.75, 0.3],
            "defending_gk_player_id": pd.Series(["99", "99"], dtype=object),
            "defending_gk_team_id": pd.Series(["20", "20"], dtype=object),
            "shot_blocked": pd.array([pd.NA, pd.NA], dtype="boolean"),
        }
    )
    ref, ref_report = compute_shot_stopping(actions, psxg_column="psxg")
    got, got_report = compute_shot_stopping(_as_text(actions, "period_id"), psxg_column="psxg")
    assert got_report.n_shots_faced == ref_report.n_shots_faced == 1
    pdt.assert_frame_equal(got, ref)


def _ltr_actions(period: list[int], team: list[int], type_id: list[int], start_x: list[float]) -> pd.DataFrame:
    n = len(period)
    return pd.DataFrame(
        {
            "game_id": [1] * n,
            "action_id": list(range(n)),
            "period_id": period,
            "time_seconds": [float(10 * i) for i in range(n)],
            "team_id": team,
            "player_id": [7 + i for i in range(n)],
            "start_x": start_x,
            "start_y": [34.0] * n,
            "end_x": start_x,
            "end_y": [34.0] * n,
            "type_id": type_id,
            "result_id": [_SUCCESS] * n,
            "bodypart_id": [0] * n,
        }
    )


def test_to_spadl_ltr_turns_a_shoot_out_with_a_text_period_by_role() -> None:
    from silly_kicks.spadl.orientation import ABSOLUTE_FRAME_HOME_RIGHT, to_spadl_ltr

    # Both teams kick at one goal in the shoot-out, so the away kick is not mirrored.
    actions = _ltr_actions([5, 5], [1, 2], [_PEN, _PEN], [94.0, 94.0])
    ref = to_spadl_ltr(actions, input_convention=ABSOLUTE_FRAME_HOME_RIGHT, home_team_id=1)
    got = to_spadl_ltr(_as_text(actions, "period_id"), input_convention=ABSOLUTE_FRAME_HOME_RIGHT, home_team_id=1)
    assert ref["start_x"].tolist() == [94.0, 94.0]
    pdt.assert_frame_equal(got.assign(period_id=ref["period_id"]), ref)


def test_to_spadl_ltr_reads_the_period_map_for_a_text_period() -> None:
    from silly_kicks.spadl.orientation import PER_PERIOD_ABSOLUTE, to_spadl_ltr

    actions = _ltr_actions([1, 2], [1, 1], [_SHOT, _SHOT], [10.0, 10.0])
    kw = {
        "input_convention": PER_PERIOD_ABSOLUTE,
        "home_team_id": 1,
        "home_attacks_right_per_period": {1: True, 2: False},
    }
    ref = to_spadl_ltr(actions, **kw)
    got = to_spadl_ltr(_as_text(actions, "period_id"), **kw)
    assert ref["start_x"].tolist() == [10.0, spadlconfig.field_length - 10.0]
    pdt.assert_frame_equal(got.assign(period_id=ref["period_id"]), ref)


def test_keeper_roster_override_takes_the_latest_goal_kick_with_a_text_time() -> None:
    from silly_kicks.keeper_identity import resolve_keeper_identities

    # Two goal kicks of team 20 in one period: the later one (10.0 s, player 888) names the keeper.
    actions = pd.DataFrame(
        {
            "game_id": [1, 1],
            "period_id": [1, 1],
            "team_id": [20, 20],
            "player_id": [777, 888],
            "time_seconds": [9.0, 10.0],
            "type_name": ["goalkick", "goalkick"],
        }
    )
    ref, _ = resolve_keeper_identities(actions, identity="roster", roster={20: 99})
    got, _ = resolve_keeper_identities(_as_text(actions, "time_seconds"), identity="roster", roster={20: 99})
    assert [k.gk_id for k in ref.values()] == [888]
    assert {key: k.gk_id for key, k in got.items()} == {key: k.gk_id for key, k in ref.items()}


def test_rest_defense_marks_the_last_action_of_a_possession_with_a_text_time() -> None:
    from silly_kicks.restdefense import RestDefenseParams
    from silly_kicks.restdefense._windows import select_rest_defense_samples
    from silly_kicks.tracking import resolve_defended_goals
    from tests.restdefense._fixtures import make_rest_defense_fixture

    actions, frames = make_rest_defense_fixture()
    # The first possession's two actions are at 8.54 and 10.54 s: the text order of the numbers is not their order.
    actions = actions.assign(time_seconds=actions["time_seconds"] - 1.5)
    frames = frames.assign(time_seconds=frames["time_seconds"] - 1.5)
    goal_map = resolve_defended_goals(frames)
    ref = select_rest_defense_samples(actions, frames, goal_map=goal_map, params=RestDefenseParams())
    got = select_rest_defense_samples(
        _as_text(actions, "time_seconds"), frames, goal_map=goal_map, params=RestDefenseParams()
    )
    assert ref["is_possession_loss"].any()
    pdt.assert_frame_equal(got, ref)


def test_stoppage_summary_reads_a_label_with_a_text_period() -> None:
    from silly_kicks.tracking._stoppages import stoppage_summary

    frames = pd.DataFrame(
        {
            "game_id": 1,
            "period_id": 1,
            "frame_id": [1, 2, 3],
            "time_seconds": [0.0, 1.0, 5.0],
            "stoppage_state": ["live", "dead", "unknown"],
            "stoppage_source": ["events", "events", "events"],
        }
    )
    labels = pd.DataFrame({"period_id": [1], "time_seconds": [1.2]})
    ref = stoppage_summary(frames, horizon_seconds=0.5, label_times=labels)
    got = stoppage_summary(frames, horizon_seconds=0.5, label_times=_as_text(labels, "period_id"))
    assert ref["labels_in_dropped"] == 1
    assert got == ref


def test_defensive_credit_reads_the_frame_of_a_text_period() -> None:
    from silly_kicks.tracking.defensive_credit._params import DefensiveCreditParams
    from silly_kicks.tracking.defensive_credit._resolution import resolve_responsible_defenders
    from tests.tracking._defensive_credit_fixtures import frame_with_defender, one_action

    actions = one_action(start_x=95.0, start_y=34.0)
    frames = frame_with_defender(defender_x=96.0, defender_y=34.0)
    kw = {
        "anchor_x": 95.0,
        "anchor_y": 34.0,
        "acting_team_id": 10,
        "mode": "nearest",
        "params": DefensiveCreditParams(),
        "frame_id": frames["frame_id"].iloc[0],
        "period_id": actions["period_id"].iloc[0],
    }
    ref = resolve_responsible_defenders(actions, frames, **kw)
    got = resolve_responsible_defenders(actions, _as_text(frames, "period_id"), **kw)
    assert list(ref["player_id"]) == [900]
    pdt.assert_frame_equal(got, ref)


def _elastic_scene(shift: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    from tests.tracking.test_elastic_sync_id_dtype import _alignable

    frames, actions = _alignable()
    return (
        frames.assign(time_seconds=frames["time_seconds"] + shift),
        actions.assign(time_seconds=actions["time_seconds"] + shift),
    )


def test_elastic_sync_orders_the_events_of_a_text_time() -> None:
    from silly_kicks.tracking._elastic_sync import align_events_to_frames

    # The passes are at 8.8, 9.6 and 10.4 s: the text order of the numbers is not their order.
    frames, actions = _elastic_scene(8.4)
    ref = align_events_to_frames(actions, frames)
    got = align_events_to_frames(_as_text(actions, "time_seconds"), frames)
    assert len(ref) == 3
    pdt.assert_frame_equal(got.reset_index(drop=True), ref.reset_index(drop=True))


def _contact_scene() -> tuple[pd.DataFrame, pd.DataFrame]:
    from tests.tracking.test_ball_contact import _actions_and_frames

    actions, frames, _player = _actions_and_frames()
    return actions, frames


@pytest.mark.parametrize("col", ["period_id", "time_seconds"])
def test_ball_contacts_carry_the_period_and_time_as_numbers(col: str) -> None:
    """The contacts that ``add_ball_contacts`` reads by period and orders by time hold both as numbers for any
    spelling of the frames, so those two reads see one spelling."""
    from silly_kicks.tracking._ball_contact import add_ball_contacts, detect_ball_contacts

    actions, frames = _contact_scene()
    contacts = detect_ball_contacts(_as_text(frames, col))
    assert contacts["period_id"].dtype == "int64"
    assert contacts["time_seconds"].dtype == "float64"
    ref = add_ball_contacts(actions, frames)
    assert ref["first_contact_player_id"].notna().all()
    pdt.assert_frame_equal(add_ball_contacts(actions, _as_text(frames, col)), ref)


def test_identify_corners_joins_game_interruptions_with_a_text_period_and_time() -> None:
    from silly_kicks.corners import identify_corners

    acts = pd.DataFrame(
        {
            "game_id": ["g1"],
            "original_event_id": ["e"],
            "action_id": [0],
            "period_id": [1],
            "time_seconds": [100.0],
            "team_id": ["t1"],
            "player_id": ["p1"],
            "start_x": [1.0],
            "start_y": [0.5],
            "end_x": [20.0],
            "end_y": [34.0],
            "type_id": [spadlconfig.actiontype_id["corner_crossed"]],
            "result_id": [_SUCCESS],
            "bodypart_id": [0],
        }
    )
    gi = pd.DataFrame(
        {
            "game_id": ["g1"],
            "period_id": [1],
            "time_seconds": [100.0],
            "game_interruption_before": ["corner_for"],
            "start_type": ["pass_reception"],  # not a corner reception: the corner is "unclear"
        }
    )
    ref = identify_corners(acts, provider="skillcorner", gi=gi)
    got = identify_corners(acts, provider="skillcorner", gi=_as_text(_as_text(gi, "period_id"), "time_seconds"))
    assert ref.iloc[0]["corner_kind"] == "unclear"
    pdt.assert_frame_equal(got, ref)


def test_the_score_lookup_orders_the_goals_of_a_text_time() -> None:
    from silly_kicks.tracking._ghost_gk import _build_score_lookup

    # Home scores at 9 s, away at 10 s, home at 50 s: the text order of the times is not their order.
    actions = pd.DataFrame(
        {
            "game_id": [1, 1, 1],
            "period_id": [1, 1, 1],
            "team_id": [1, 2, 1],
            "time_seconds": [9.0, 10.0, 50.0],
            "type_id": [_SHOT, _SHOT, _SHOT],
            "result_id": [_SUCCESS, _SUCCESS, _SUCCESS],
        }
    )
    times = [5.0, 9.5, 20.0, 60.0]
    ref = _build_score_lookup(actions, 1)
    got = _build_score_lookup(_as_text(actions, "time_seconds"), 1)
    assert [ref(1, 1, t) for t in times] == [0.0, 1.0, 0.0, 1.0]
    assert [got(1, 1, t) for t in times] == [ref(1, 1, t) for t in times]
    text = _build_score_lookup(actions.assign(period_id="1.0"), 1)
    assert [text(1, "1.0", t) for t in times] == [ref(1, 1, t) for t in times]


def test_causal_treatment_reads_the_actions_of_a_text_period() -> None:
    from silly_kicks.causal import opportunities as O
    from tests.causal._fixtures import META, actions, spell

    frames = spell(5, 10.0, 10.4)
    acts = actions([[1, 0, 1, 5, 10.3, spadlconfig.actiontype_id["cross"], 1, 20, 8, 14, 6]])  # a cross in the spell
    ref = O.build_opportunities(frames, acts, home_team_id="5", model_metadata=META)
    got = O.build_opportunities(frames, _as_text(acts, "period_id"), home_team_id="5", model_metadata=META)
    assert int(ref["Z"].iloc[0]) == 1
    pdt.assert_frame_equal(got, ref)


def test_causal_outcome_reads_the_actions_of_a_text_period() -> None:
    from silly_kicks.causal import opportunities as O
    from tests.causal._fixtures import META, actions, spell

    frames = spell(5, 10.0, 10.4)
    acts = actions([[1, 0, 1, 5, 11.0, _SHOT, 1, 14, 6, 0, 34]])  # no cross; a shot after the entry
    ref = O.build_opportunities(frames, acts, home_team_id="5", model_metadata=META)
    got = O.build_opportunities(frames, _as_text(acts, "period_id"), home_team_id="5", model_metadata=META)
    assert int(ref["Z"].iloc[0]) == 0 and int(ref["Y"].iloc[0]) == 1
    pdt.assert_frame_equal(got, ref)


# --- One column, two spellings of one period (ADR-141: numeric text is a spelling of its number) -------------------


def test_the_linker_counts_a_frame_once_when_its_rows_spell_the_period_two_ways():
    from silly_kicks.tracking.utils import link_actions_to_frames

    frames = pd.DataFrame(
        {
            "game_id": [1, 1, 1, 1],
            "period_id": pd.Series([1, "1", 1, "1"], dtype=object),
            "frame_id": [10, 10, 11, 11],
            "time_seconds": [1.0, 1.0, 1.04, 1.04],
            "source_provider": "test",
        }
    )
    actions = pd.DataFrame({"game_id": [1], "action_id": [0], "period_id": [1], "time_seconds": [1.02]})
    got, _ = link_actions_to_frames(actions, frames)
    want, _ = link_actions_to_frames(actions, frames.assign(period_id=[1, 1, 1, 1]))
    assert want["n_candidate_frames"].tolist() == [2]
    pd.testing.assert_frame_equal(got, want)


def test_one_frame_holds_one_period_spelled_two_ways():
    from silly_kicks._missing import frame_key

    assert frame_key(pd.DataFrame({"game_id": [7, 7, 7], "period_id": ["1", "1.0", None]}), "f") == (7, "1")
    with pytest.raises(ValueError, match="expects ONE frame"):
        frame_key(pd.DataFrame({"game_id": [7, 7], "period_id": ["1", "2.0"]}), "f")


def test_the_two_gkdv_legs_align_when_one_spells_the_period_as_text():
    from silly_kicks.gkdv._arms import _assert_legs_aligned

    actual = pd.DataFrame({"game_id": [1, 1], "period_id": [1, 1], "frame_id": [5, 5], "player_id": [3, 4]})
    ghost = actual.assign(period_id=pd.Series(["1.0", "1"], dtype=object))
    got = _assert_legs_aligned(actual, ghost, fn="f")
    pd.testing.assert_frame_equal(got[list(actual.columns)], actual)
    with pytest.raises(ValueError, match="not aligned"):
        _assert_legs_aligned(actual, actual.assign(period_id=pd.Series(["1", "2"], dtype=object)), fn="f")
