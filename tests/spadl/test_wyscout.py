import pandas as pd
import pytest

from silly_kicks.spadl import _wyscout_events as wyscout_events
from silly_kicks.spadl import config as spadl
from silly_kicks.spadl import wyscout as wy
from silly_kicks.spadl.schema import SPADL_COLUMNS, ConversionReport


def _make_pass_event(*, event_id: int, milliseconds: float, **extras: object) -> dict[str, object]:
    """A minimal valid Wyscout pass event with optional extra fields."""
    base: dict[str, object] = {
        "type_id": 8,
        "subtype_name": "Simple pass",
        "tags": [{"id": 1801}],
        "player_id": 200,
        "positions": [{"y": 50, "x": 50}, {"y": 40, "x": 60}],
        "game_id": 1,
        "type_name": "Pass",
        "team_id": 100,
        "period_id": 1,
        "milliseconds": milliseconds,
        "subtype_id": 85,
        "event_id": event_id,
    }
    base.update(extras)
    return base


def _make_shot_event(*, event_id: int, milliseconds: float, tags: list[dict], **extras: object) -> dict[str, object]:
    """A minimal valid Wyscout shot event (type 10) with a caller-supplied tags list."""
    base: dict[str, object] = {
        "type_id": 10,
        "subtype_name": "Shot",
        "tags": tags,
        "player_id": 300,
        "positions": [{"y": 50, "x": 90}, {"y": 50, "x": 100}],
        "game_id": 1,
        "type_name": "Shot",
        "team_id": 100,
        "period_id": 1,
        "milliseconds": milliseconds,
        "subtype_id": 100,  # shot on target
        "event_id": event_id,
    }
    base.update(extras)
    return base


def _make_cross_event(*, event_id: int, milliseconds: float, tags: list[dict], **extras: object) -> dict[str, object]:
    """A minimal valid Wyscout open-play cross event (pass type 8, subtype 80)."""
    base: dict[str, object] = {
        "type_id": 8,
        "subtype_name": "Cross",
        "tags": tags,
        "player_id": 200,
        "positions": [{"y": 80, "x": 90}, {"y": 50, "x": 95}],
        "game_id": 1,
        "type_name": "Pass",
        "team_id": 100,
        "period_id": 1,
        "milliseconds": milliseconds,
        "subtype_id": 80,  # _WS_SUBTYPE_CROSS
        "event_id": event_id,
    }
    base.update(extras)
    return base


def test_shot_and_cross_blocked_from_tag_2101():
    events = pd.DataFrame(
        [
            _make_shot_event(event_id=1, milliseconds=1000.0, tags=[{"id": 2101}]),  # blocked shot
            _make_cross_event(event_id=2, milliseconds=2000.0, tags=[{"id": 2101}]),  # blocked cross
            _make_shot_event(event_id=3, milliseconds=3000.0, tags=[]),  # non-blocked shot
        ]
    )
    actions, _ = wy.convert_to_actions(events, home_team_id=100)
    shots = actions[actions["type_id"] == spadl.actiontype_id["shot"]]
    crosses = actions[actions["type_id"] == spadl.actiontype_id["cross"]]
    assert (shots["shot_blocked"] == True).sum() == 1  # noqa: E712  one blocked shot
    assert (shots["shot_blocked"] == False).sum() == 1  # noqa: E712  one non-blocked shot
    assert len(crosses) == 1  # non-vacuity: the cross survived conversion
    assert (crosses["cross_blocked"] == True).all()  # noqa: E712  the cross is blocked
    assert shots["cross_blocked"].isna().all()  # a shot -> cross_blocked NA


# ---------------------------------------------------------------------------
# Tests that use inline DataFrames (no external fixtures required)
# ---------------------------------------------------------------------------


class TestWyscoutPreserveNative:
    """Tests for the ``preserve_native`` kwarg added in 1.1.0.

    Surfaces provider-native fields (e.g. Wyscout's ``subtype_name`` or any
    bronze passthrough such as ``competition_name``) through conversion as
    extra columns alongside the canonical SPADL output.
    """

    @staticmethod
    def _events_with_extras() -> pd.DataFrame:
        return pd.DataFrame(
            [
                _make_pass_event(
                    event_id=10001, milliseconds=1000.0, competition_name="Test League", phase="open_play"
                ),
                _make_pass_event(
                    event_id=10002, milliseconds=2000.0, competition_name="Test League", phase="open_play"
                ),
                _make_pass_event(event_id=10003, milliseconds=3000.0, competition_name="Test League", phase="counter"),
            ]
        )

    def test_default_none_unchanged(self):
        events = self._events_with_extras()
        actions, _ = wy.convert_to_actions(events, home_team_id=100)
        assert "competition_name" not in actions.columns
        assert "phase" not in actions.columns
        assert list(actions.columns) == list(SPADL_COLUMNS.keys())

    def test_empty_list_unchanged(self):
        events = self._events_with_extras()
        actions, _ = wy.convert_to_actions(events, home_team_id=100, preserve_native=[])
        assert list(actions.columns) == list(SPADL_COLUMNS.keys())

    def test_single_field_preserved(self):
        events = self._events_with_extras()
        actions, _ = wy.convert_to_actions(events, home_team_id=100, preserve_native=["competition_name"])
        assert "competition_name" in actions.columns
        non_synthetic = actions[actions["original_event_id"].notna()]
        assert all(v == "Test League" for v in non_synthetic["competition_name"])

    def test_multiple_fields_preserved(self):
        events = self._events_with_extras()
        actions, _ = wy.convert_to_actions(events, home_team_id=100, preserve_native=["competition_name", "phase"])
        assert "competition_name" in actions.columns
        assert "phase" in actions.columns

    def test_missing_field_raises(self):
        events = self._events_with_extras()
        with pytest.raises(ValueError, match="preserve_native"):
            wy.convert_to_actions(events, home_team_id=100, preserve_native=["does_not_exist"])

    def test_overlap_with_schema_raises(self):
        events = self._events_with_extras()
        with pytest.raises(ValueError, match=r"overlap|already"):
            wy.convert_to_actions(events, home_team_id=100, preserve_native=["team_id"])


def test_insert_interception_passes() -> None:
    event = pd.DataFrame(
        [
            {
                "type_id": 8,
                "subtype_name": "Head pass",
                "tags": [{"id": 102}, {"id": 1401}, {"id": 1801}],  # own goal
                "player_id": 38093,
                "positions": [{"y": 56, "x": 5}, {"y": 100, "x": 100}],
                "game_id": 2499737,
                "type_name": "Pass",
                "team_id": 1610,
                "period_id": 2,
                "milliseconds": 2184.793924,
                "subtype_id": 82,
                "event_id": 180427412,
            }
        ]
    )
    actions, _ = wy.convert_to_actions(event, 1610)
    assert len(actions) == 2
    assert actions.at[0, "type_id"] == spadl.actiontypes.index("interception")
    assert actions.at[1, "type_id"] == spadl.actiontypes.index("bad_touch")
    assert actions.at[0, "result_id"] == spadl.results.index("success")
    assert actions.at[1, "result_id"] == spadl.results.index("owngoal")


def test_convert_own_goal_touches() -> None:
    """Tests conversion of own goals following a bad touch.

    Own goals resulting from bad touch events in the Wyscout event
    streams should be included in the SPADL representation.
    """
    # An own goal from the game between Leicester and Stoke on 24 Feb 2018.
    # Stoke's goalkeeper Jack Butland allows a low cross to bounce off his
    # gloves and into the net:
    event = pd.DataFrame(
        [
            {
                "type_id": 8,
                "subtype_name": "Cross",
                "tags": [{"id": 402}, {"id": 801}, {"id": 1802}],
                "player_id": 8013,
                "positions": [{"y": 89, "x": 97}, {"y": 0, "x": 0}],
                "game_id": 2499994,
                "type_name": "Pass",
                "team_id": 1631,
                "period_id": 2,
                "milliseconds": 1496.7290489999993,
                "subtype_id": 80,
                "event_id": 230320305,
            },
            {
                "type_id": 7,
                "subtype_name": "Touch",
                "tags": [{"id": 102}],
                "player_id": 8094,
                "positions": [{"y": 50, "x": 1}, {"y": 100, "x": 100}],
                "game_id": 2499994,
                "type_name": "Others on the ball",
                "team_id": 1639,
                "period_id": 2,
                "milliseconds": 1497.6330749999993,
                "subtype_id": 72,
                "event_id": 230320132,
            },
            {
                "type_id": 9,
                "subtype_name": "Reflexes",
                "tags": [{"id": 101}, {"id": 1802}],
                "player_id": 8094,
                "positions": [{"y": 100, "x": 100}, {"y": 50, "x": 1}],
                "game_id": 2499994,
                "type_name": "Save attempt",
                "team_id": 1639,
                "period_id": 2,
                "milliseconds": 1499.980547,
                "subtype_id": 90,
                "event_id": 230320135,
            },
        ]
    )
    actions, _ = wy.convert_to_actions(event, 1639)
    # NOTE: A dribble is inserted between the bad touch of the goalkeeper and
    # his attempt to save the ball before crossing the line.  This is a
    # side-effect of the dribble insertion heuristic; acceptable for now.
    assert len(actions) == 4
    assert actions.at[1, "type_id"] == spadl.actiontypes.index("bad_touch")
    assert actions.at[1, "result_id"] == spadl.results.index("owngoal")


def test_convert_simulations_precede_by_take_on() -> None:
    events = pd.DataFrame(
        [
            {
                "type_id": 1,
                "subtype_name": "Ground attacking duel",
                "tags": [{"id": 503}, {"id": 701}, {"id": 1802}],
                "player_id": 8327,
                "positions": [{"y": 48, "x": 82}, {"y": 47, "x": 83}],
                "game_id": 2576263,
                "type_name": "Duel",
                "team_id": 3158,
                "period_id": 2,
                "milliseconds": 706.309475 * 1000,
                "subtype_id": 11,
                "event_id": 240828365,
            },
            {
                "type_id": 2,
                "subtype_name": "Simulation",
                "tags": [{"id": 1702}],
                "player_id": 8327,
                "positions": [{"y": 47, "x": 83}, {"y": 0, "x": 0}],
                "game_id": 2576263,
                "type_name": "Foul",
                "team_id": 3158,
                "period_id": 2,
                "milliseconds": 709.1020480000002 * 1000,
                "subtype_id": 25,
                "event_id": 240828368,
            },
        ]
    )

    actions, _ = wy.convert_to_actions(events, 3158)

    assert len(actions) == 1
    assert actions.at[0, "type_id"] == spadl.actiontypes.index("take_on")
    assert actions.at[0, "result_id"] == spadl.results.index("fail")


def test_convert_simulations() -> None:
    events = pd.DataFrame(
        [
            {
                "type_id": 8,
                "subtype_name": "Cross",
                "tags": [{"id": 402}, {"id": 801}, {"id": 1801}],
                "player_id": 20472,
                "positions": [{"y": 76, "x": 92}, {"y": 92, "x": 98}],
                "game_id": 2575974,
                "type_name": "Pass",
                "team_id": 3173,
                "period_id": 1,
                "milliseconds": 1010.5460250000001 * 1000,
                "subtype_id": 80,
                "event_id": 182640540,
            },
            {
                "type_id": 1,
                "subtype_name": "Ground loose ball duel",
                "tags": [{"id": 701}, {"id": 1802}],
                "player_id": 116171,
                "positions": [{"y": 92, "x": 98}, {"y": 43, "x": 87}],
                "game_id": 2575974,
                "type_name": "Duel",
                "team_id": 3173,
                "period_id": 1,
                "milliseconds": 1012.8018770000001 * 1000,
                "subtype_id": 13,
                "event_id": 182640541,
            },
            {
                "type_id": 2,
                "subtype_name": "Simulation",
                "tags": [{"id": 1702}],
                "player_id": 116171,
                "positions": [{"y": 43, "x": 87}, {"y": 100, "x": 100}],
                "game_id": 2575974,
                "type_name": "Foul",
                "team_id": 3173,
                "period_id": 1,
                "milliseconds": 1014.7540220000001 * 1000,
                "subtype_id": 25,
                "event_id": 182640542,
            },
        ]
    )

    actions, _ = wy.convert_to_actions(events, 3157)

    assert len(actions) == 3
    assert actions.at[2, "type_id"] == spadl.actiontypes.index("take_on")
    assert actions.at[2, "result_id"] == spadl.results.index("fail")


@pytest.mark.parametrize(
    ("players", "passes"),
    [(["7", "7"], 0), (["7", "8"], 1), ([None, float("nan")], 0), (["7", None], 1)],
)
def test_a_touch_is_a_pass_if_the_next_player_is_another_one(players, passes) -> None:
    """Two events in a row that name no player keep the touch, as in 4.167.0: the file gave both the player 0."""
    places = {c: [50.0, 50.0] for c in ("start_x", "start_y", "end_x", "end_y")}
    flags = {c: [False, False] for c in ("interception", "missed_ball", "accurate", "not_accurate")}
    events = pd.DataFrame({"type_id": 7, "subtype_id": 72, "team_id": "1", "player_id": players, **places, **flags})
    assert (wyscout_events._convert_touches(events)["type_id"] == 8).sum() == passes


@pytest.mark.parametrize("nobody", [0, 0.0, "0", None])
def test_the_player_zero_is_a_missing_player(nobody) -> None:
    """The file writes 0 where it names no player (ADR-150)."""
    events = [_make_pass_event(event_id=i, milliseconds=1000.0 * i, player_id=p) for i, p in enumerate([nobody, 200])]
    actions, _ = wy.convert_to_actions(pd.DataFrame(events).astype({"player_id": object}), 100)
    assert actions["player_id"].isna().tolist() == [True, False, False]  # the added dribble has the next player


def test_wyscout_keeper_claim() -> None:
    """Bug #37/D44: Wyscout GK claim events must map to keeper_claim."""
    from silly_kicks.spadl.wyscout import _determine_type_id

    event = pd.Series(
        {
            "type_id": 9,
            "subtype_id": 92,
            "fairplay": False,
            "own_goal": False,
            "high": False,
            "take_on_left": False,
            "take_on_right": False,
            "sliding_tackle": False,
            "interception": False,
        }
    )
    assert _determine_type_id(event) == spadl.actiontype_id["keeper_claim"]


def test_wyscout_keeper_punch() -> None:
    """Bug #37/D44: Wyscout GK punch events must map to keeper_punch."""
    from silly_kicks.spadl.wyscout import _determine_type_id

    event = pd.Series(
        {
            "type_id": 9,
            "subtype_id": 93,
            "fairplay": False,
            "own_goal": False,
            "high": False,
            "take_on_left": False,
            "take_on_right": False,
            "sliding_tackle": False,
            "interception": False,
        }
    )
    assert _determine_type_id(event) == spadl.actiontype_id["keeper_punch"]


def test_wyscout_keeper_save_default() -> None:
    """Bug #37/D44: Wyscout GK reflexes/save events still map to keeper_save."""
    from silly_kicks.spadl.wyscout import _determine_type_id

    event = pd.Series(
        {
            "type_id": 9,
            "subtype_id": 90,
            "fairplay": False,
            "own_goal": False,
            "high": False,
            "take_on_left": False,
            "take_on_right": False,
            "sliding_tackle": False,
            "interception": False,
        }
    )
    assert _determine_type_id(event) == spadl.actiontype_id["keeper_save"]


def test_wyscout_returns_tuple():
    event = pd.DataFrame(
        [
            {
                "type_id": 8,
                "subtype_name": "Simple pass",
                "subtype_id": 85,
                "tags": [{"id": 1801}],
                "player_id": 1,
                "positions": [{"y": 50, "x": 50}, {"y": 60, "x": 60}],
                "game_id": 1,
                "type_name": "Pass",
                "team_id": 100,
                "period_id": 1,
                "milliseconds": 1000.0,
                "event_id": 1,
            }
        ]
    )
    result = wy.convert_to_actions(event, 100)
    assert isinstance(result, tuple)
    _actions, report = result
    assert isinstance(report, ConversionReport)
    assert report.provider == "Wyscout"


def test_wyscout_output_columns():
    event = pd.DataFrame(
        [
            {
                "type_id": 8,
                "subtype_name": "Simple pass",
                "subtype_id": 85,
                "tags": [{"id": 1801}],
                "player_id": 1,
                "positions": [{"y": 50, "x": 50}, {"y": 60, "x": 60}],
                "game_id": 1,
                "type_name": "Pass",
                "team_id": 100,
                "period_id": 1,
                "milliseconds": 1000.0,
                "event_id": 1,
            }
        ]
    )
    actions, _ = wy.convert_to_actions(event, 100)
    assert list(actions.columns) == list(SPADL_COLUMNS.keys())


def test_wyscout_gk_aerial_duel_with_goalkeeper_ids():
    """#37: Aerial duels by known GK should become keeper_claim."""
    event = pd.DataFrame(
        [
            {
                "type_id": 1,
                "subtype_name": "Air duel",
                "subtype_id": 10,
                "tags": [{"id": 703}],  # won
                "player_id": 999,
                "positions": [{"y": 50, "x": 5}, {"y": 50, "x": 10}],
                "game_id": 1,
                "type_name": "Duel",
                "team_id": 100,
                "period_id": 1,
                "milliseconds": 5000.0,
                "event_id": 42,
            }
        ]
    )
    actions, _ = wy.convert_to_actions(event, 100, goalkeeper_ids={999})
    assert actions.at[0, "type_id"] == spadl.actiontype_id["keeper_claim"]


def test_wyscout_gk_aerial_duel_without_goalkeeper_ids():
    """Without goalkeeper_ids, aerial duels are not keeper_claim."""
    event = pd.DataFrame(
        [
            {
                "type_id": 1,
                "subtype_name": "Air duel",
                "subtype_id": 10,
                "tags": [{"id": 703}],
                "player_id": 999,
                "positions": [{"y": 50, "x": 5}, {"y": 50, "x": 10}],
                "game_id": 1,
                "type_name": "Duel",
                "team_id": 100,
                "period_id": 1,
                "milliseconds": 5000.0,
                "event_id": 42,
            }
        ]
    )
    actions, _ = wy.convert_to_actions(event, 100)
    # Without goalkeeper_ids, air duels stay as non_action (default duel behavior)
    # or whatever the existing dispatch produces — just NOT keeper_claim
    assert actions.empty or actions.at[0, "type_id"] != spadl.actiontype_id["keeper_claim"]


def test_wyscout_input_validation():
    df = pd.DataFrame({"game_id": [1]})
    with pytest.raises(ValueError, match="Wyscout"):
        wy.convert_to_actions(df, home_team_id=100)
