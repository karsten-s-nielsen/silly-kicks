"""A save, a claim and a pick-up belong to a keeper of the match.

Both converters that make a keeper action from a sign of the provider ask for the keepers of the match with
``goalkeeper_ids``. The tests of that keyword run for both.
"""

import warnings as warnings_module

import pandas as pd
import pytest

from silly_kicks.spadl import add_names, gradientsports, skillcorner
from tests.spadl._gs_clock import with_event_clock
from tests.spadl.test_gradientsports import _df_minimal_pass
from tests.spadl.test_skillcorner_kick_point import _META, _pp


def _convert_gradientsports(**given):
    events = with_event_clock(_df_minimal_pass())
    return gradientsports.convert_to_actions(events, home_team_id=100, home_team_start_left=True, **given)


def _convert_skillcorner(**given):
    events = _pp([{"ts": 10.0, "te": 11.0, "xs": 0.0, "ys": 0.0, "end_type": "possession_loss", "player": "1"}])
    return skillcorner.convert_to_actions(events, _META, **given)


@pytest.fixture(params=[_convert_gradientsports, _convert_skillcorner], ids=["gradientsports", "skillcorner"])
def convert(request):
    """A converter on a small match in which player 1 has an event."""
    return request.param


@pytest.mark.parametrize("given", [None, "1001"])
def test_the_keepers_are_asked_for(convert, given):
    with pytest.raises(ValueError, match="goalkeeper_ids"):
        convert(goalkeeper_ids=given)


def test_a_call_without_the_keepers_raises(convert):
    with pytest.raises(TypeError, match="goalkeeper_ids"):
        convert()


@pytest.mark.parametrize(
    ("given", "warnings"),
    [
        pytest.param((), 1, id="nobody"),
        pytest.param({999999}, 1, id="another match"),
        pytest.param({999999, 1}, 0, id="a keeper who plays"),
    ],
)
def test_a_set_with_no_player_of_the_events_gives_one_warning(convert, given, warnings):
    with warnings_module.catch_warnings(record=True) as seen:
        warnings_module.simplefilter("always")
        convert(goalkeeper_ids=given)
    of_the_keepers = [w for w in seen if "goalkeeper_ids" in str(w.message)]
    assert [w.category for w in of_the_keepers] == [UserWarning] * warnings
    assert all(w.filename == __file__ for w in of_the_keepers)  # the line of the caller


def _ev(kind, player, team, **columns):
    """One event of Gradient Sports. ``kind`` is the type of its possession event, and None is an event with none."""
    event = {"game_event_type": "OTB", "possession_event_type": kind, "player_id": player, "team_id": team}
    place = {"period_id": 1, "ball_x": 0.0, "ball_y": 0.0}
    return event | place | {"set_piece_type": "O", "body_type": "R", "nonEvent": False} | columns


def _events(*events):
    """The events of one match, one second after the other. Players 1 to 11 are of team 100, 12 to 22 of team 200.

    The two keepers come on at the kickoff, so each is a player of the events."""
    on = [_ev(None, player, team, game_event_type="ON") for player, team in ((1, 100), (12, 200))]
    rows = [
        dict.fromkeys(gradientsports.EXPECTED_INPUT_COLUMNS)
        | {"game_id": 10502, "event_id": i, "possession_event_id": i, "time_seconds": max(float(i), 0.0)}
        | event
        for i, event in enumerate([*on, *events], start=-1)
    ]
    kinds = ("player_id", "team_id", "possession_event_id")
    ids = [name for name in gradientsports.EXPECTED_INPUT_COLUMNS if name.endswith(kinds)]
    return with_event_clock(pd.DataFrame(rows).astype(dict.fromkeys(ids, "Int64")))


def _converted(events, keepers=(1, 12)):
    """The actions of the events, with the names of type, result and body part, and the report."""
    actions, report = gradientsports.convert_to_actions(
        events, home_team_id=100, home_team_start_left=True, goalkeeper_ids=keepers
    )
    return add_names(actions).rename(columns=lambda name: name.removesuffix("_name")), report


def _match(*events, keepers=(1, 12)):
    return _converted(_events(*events), keepers)[0]


@pytest.mark.parametrize(
    ("after", "result"),
    [
        pytest.param([_ev("PA", 3, 100)], "success", id="the own side"),
        pytest.param([_ev("PA", 3, None), _ev("PA", 3, 100)], "success", id="the own side, by its player"),
        pytest.param([_ev("PA", 14, 200)], "fail", id="the other side"),
        pytest.param([], "fail", id="nothing"),
        pytest.param([_ev("PA", 3, 100, period_id=2, time_seconds=0.0)], "fail", id="the next period"),
        pytest.param([_ev(None, 3, 100, game_event_type="OUT"), _ev("PA", 3, 100)], "fail", id="the ball is out"),
        pytest.param([_ev("CH", None, None)], "fail", id="an event with no team"),
        pytest.param([_ev("PA", 14, 200, nonEvent=True), _ev("PA", 3, 100)], "success", id="a voided event between"),
    ],
)
def test_a_rebound_of_an_outfield_player(after, result):
    """The player blocks a ball. The block wins it where the own side has the next event."""
    got = _match(_ev("PA", 14, 200), _ev("RE", 2, 100), *after).iloc[1]
    assert (got["type"], got["result"], got["player_id"]) == ("interception", result, "2")


@pytest.mark.parametrize(("card", "of_the_foul"), [(None, "success"), ("Y", "yellow_card")])
def test_a_rebound_with_a_foul_keeps_the_foul(card, of_the_foul):
    """The card belongs to the row of the foul, and the rebound keeps its own result."""
    rebound = _ev("RE", 2, 100, foul_type="I", final_foul_outcome_type=card)
    got = _match(_ev("PA", 14, 200), rebound, _ev("PA", 3, 100))
    assert got["type"].tolist() == ["pass", "interception", "foul", "pass"]
    assert got["is_synthetic"].tolist() == [False, False, True, False]
    assert got["result"].iloc[1:3].tolist() == ["success", of_the_foul]


@pytest.mark.parametrize(("player", "type_name"), [(1, "keeper_save"), (2, "interception")])
def test_an_own_goal_that_fails_its_check(player, type_name):
    """The ball is in the half of the other team, so the row is the rebound of its player."""
    with pytest.warns(UserWarning, match="own-goal"):
        got = _match(_ev("RE", player, 100, shot_outcome_type="G", ball_x=30.0)).iloc[0]
    assert (got["type"], got["result"]) == (type_name, "fail")


def test_an_empty_set_gives_no_keeper_action():
    with pytest.warns(UserWarning, match="goalkeeper_ids"):
        got = _match(_ev("PA", 14, 200), _ev("RE", 1, 100), keepers=())
    assert got["type"].tolist() == ["pass", "interception"]


def _it(player, team, code=None, **columns):
    """A receipt in the own box of the home team. ``code`` is the body part of the first touch."""
    return _ev("IT", player, team, **({"initial_body_type": code, "ball_x": -47.0, "ball_y": 0.0} | columns))


SAVED = _ev("SH", 14, 200, shot_outcome_type="S", keeper_player_id=1)
SAVED_BY_A_BACK = _ev("SH", 14, 200, shot_outcome_type="S", keeper_player_id=2)
MISSED = _ev("SH", 14, 200, shot_outcome_type="F", keeper_player_id=1)
OUT = _ev(None, 3, 100, game_event_type="OUT")
WIDE = {"ball_x": -45.0, "ball_y": 30.0}


@pytest.mark.parametrize(
    ("events", "saves"),
    [
        pytest.param([SAVED, _it(1, 100)], 1, id="the named keeper"),
        pytest.param([SAVED, _it(1, 100, "CA")], 1, id="the named keeper, with the first code"),
        pytest.param([SAVED, _it(1, 100, "TWOHANDS")], 1, id="the named keeper, with the second code"),
        pytest.param([SAVED, OUT, _it(1, 100)], 1, id="a row with no possession event between"),
        pytest.param([SAVED, _ev("PA", 15, 200, nonEvent=True), _it(1, 100)], 1, id="a voided event between"),
        pytest.param([SAVED, _it(1, 100, period_id=2)], 0, id="the next period"),
        pytest.param([SAVED, _it(2, 100)], 0, id="an outfield player"),
        pytest.param([SAVED, _it(12, 200)], 0, id="the other keeper"),
        pytest.param([SAVED, _it(None, 100)], 0, id="no player"),
        pytest.param([SAVED_BY_A_BACK, _it(2, 100)], 0, id="the shot names an outfield player"),
        pytest.param([MISSED, _it(1, 100)], 0, id="a shot that is not saved"),
    ],
)
def test_a_receipt_after_a_saved_shot(events, saves):
    """The keeper whom the saved shot names has the next event: that receipt is the save, at its own time and place."""
    got = _match(*events)
    of_a_keeper = got[got["type"].str.startswith("keeper_")]
    assert of_a_keeper["type"].tolist() == ["keeper_save"] * saves
    for _, save in of_a_keeper.iterrows():
        assert (save["result"], save["player_id"], save["original_event_id"]) == ("success", "1", str(len(events)))
        assert (save["time_seconds"], save["start_x"], save["start_y"]) == (len(events), 5.5, 34.0)
        assert not save["is_synthetic"]


@pytest.mark.parametrize(
    ("before", "result"),
    [
        pytest.param([SAVED], "success", id="a saved shot"),
        pytest.param([SAVED, OUT], "success", id="a saved shot, and the ball is out"),
        pytest.param([SAVED_BY_A_BACK], "success", id="a saved shot that names another player"),
        pytest.param([MISSED], "fail", id="a shot that is not saved"),
        pytest.param([_ev("PA", 14, 200)], "fail", id="a pass"),
    ],
)
def test_the_result_of_a_rebound_of_a_keeper(before, result):
    got = _match(*before, _ev("RE", 1, 100)).iloc[-1]
    assert (got["type"], got["result"]) == ("keeper_save", result)


@pytest.mark.parametrize("code", ["CA", "TWOHANDS"])
@pytest.mark.parametrize(
    ("before", "type_before", "type_name"),
    [
        pytest.param(_ev("CR", 14, 200, **WIDE), "cross", "keeper_claim", id="a cross event that is a cross"),
        pytest.param(_ev("CR", 14, 200), "pass", "keeper_claim", id="a cross event that is a pass"),
        pytest.param(_ev("PA", 14, 200), "pass", "keeper_pick_up", id="a pass event"),
        pytest.param(_ev("CR", 3, 100), "pass", "keeper_pick_up", id="a cross event of the own team"),
        pytest.param(_ev("CR", None, None), "pass", "keeper_pick_up", id="a cross event with no team"),
    ],
)
def test_a_receipt_with_the_hands(before, type_before, type_name, code):
    """The cross event of the provider decides, and not the type that SPADL gives it."""
    got = _match(before, _it(1, 100, code))
    assert got["type"].tolist() == [type_before, type_name]
    assert got["result"].iloc[1] == "success"


@pytest.mark.parametrize(("player", "code"), [(2, "CA"), (1, "R"), (1, None)])
def test_a_receipt_that_is_no_action(player, code):
    got, report = _converted(_events(_ev("PA", 14, 200), _it(player, 100, code)))
    assert got["type"].tolist() == ["pass"]
    assert report.excluded_counts["OTB+IT"] == 1


#: A save, a claim, a pick-up, a rebound of each kind and a receipt that stays out.
EACH_KIND = [
    *(SAVED, _it(1, 100), _ev("CR", 14, 200, **WIDE), _it(1, 100, "CA"), _ev("PA", 15, 200)),
    *(_it(1, 100, "TWOHANDS"), _ev("PA", 14, 200), _ev("RE", 2, 100), _ev("RE", 1, 100), _it(3, 100, "R")),
]


def test_the_report_counts_the_receipts_that_stay_out():
    _, report = _converted(_events(*EACH_KIND))
    assert report.excluded_counts["OTB+IT"] == 1
    assert {name: n for name, n in report.mapped_counts.items() if name.startswith("keeper_")} == {
        "keeper_save": 2,
        "keeper_claim": 1,
        "keeper_pick_up": 1,
    }


def test_a_foul_on_a_receipt_that_becomes_an_action():
    got = _match(_ev("PA", 14, 200), _it(1, 100, "CA", foul_type="I"))
    assert got["type"].tolist() == ["pass", "keeper_pick_up", "foul"]
    assert got["is_synthetic"].tolist() == [False, False, True]


def test_the_order_of_the_input_does_not_matter():
    events = _events(*EACH_KIND)
    pd.testing.assert_frame_equal(_converted(events.iloc[::-1])[0], _converted(events)[0])


def test_the_ids_of_the_keepers_can_have_another_type():
    events = _events(*EACH_KIND)
    pd.testing.assert_frame_equal(_converted(events, keepers={"1", "12"})[0], _converted(events, keepers={1, 12})[0])


@pytest.mark.parametrize(
    ("code", "at_a_rebound", "at_a_pass"),
    [
        ("R", "foot_right", "foot_right"),
        ("L", "foot_left", "foot_left"),
        ("HE", "head", "head"),
        ("O", "other", "other"),
        ("LH", "other", "foot"),
        (None, "other", "foot"),
    ],
)
def test_the_body_part_of_a_keeper_action_and_of_a_pass(code, at_a_rebound, at_a_pass):
    """A code that the converter does not know is no foot of a keeper."""
    got = _match(_ev("RE", 1, 100, body_type=code), _ev("PA", 1, 100, body_type=code))
    assert got["bodypart"].tolist() == [at_a_rebound, at_a_pass]


def test_a_new_keeper_action_has_no_foot():
    got = _match(*[event | {"body_type": None} for event in EACH_KIND])
    of_a_keeper = got[got["type"].str.startswith("keeper_")]
    assert of_a_keeper["type"].tolist() == ["keeper_save", "keeper_claim", "keeper_pick_up", "keeper_save"]
    assert set(of_a_keeper["bodypart"]) == {"other"}
