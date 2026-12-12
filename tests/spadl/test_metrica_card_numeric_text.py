"""ADR-141: Metrica's card pairing reads the period and the time as numbers.

A foul and its card pair when the card is the same player's, in the same period, within 3 s after the foul. A period
or a time spelled as numeric text pairs as its number does, so the foul keeps its card.
"""

from __future__ import annotations

import warnings

import pandas as pd
import pytest

from silly_kicks.spadl import config as spadlconfig
from silly_kicks.spadl import metrica


def _event(eid, typ, t, player, *, subtype=None):
    return {
        "match_id": "G1",
        "event_id": eid,
        "type": typ,
        "subtype": subtype,
        "period": 1,
        "start_time_s": t,
        "end_time_s": t + 0.5,
        "player": player,
        "team": "Home",
        "start_x": 40.0,
        "start_y": 34.0,
        "end_x": 50.0,
        "end_y": 34.0,
    }


def _events() -> pd.DataFrame:
    return pd.DataFrame(
        [
            _event("e1", "PASS", 10.0, "Home_1"),
            _event("e2", "PASS", 20.0, "Home_2"),
            _event("f1", "FAULT", 25.0, "Home_2"),
            _event("c1", "CARD", 26.0, "Home_2", subtype="YELLOW"),
        ]
    )


def _foul_result(events: pd.DataFrame) -> int:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        actions, _ = metrica.convert_to_actions(events, home_team_id="Home", home_team_start_left=True)
    fouls = actions[actions["type_id"] == spadlconfig.actiontype_id["foul"]]
    assert len(fouls) == 1
    return int(fouls["result_id"].iloc[0])


def test_the_foul_takes_its_card_with_numbers():
    assert _foul_result(_events()) == spadlconfig.result_id["yellow_card"]


@pytest.mark.parametrize("column", ["period", "start_time_s"])
def test_the_foul_takes_its_card_with_numeric_text(column):
    events = _events()
    events[column] = events[column].map(lambda v: f"{v:g}").astype(object)
    assert _foul_result(events) == spadlconfig.result_id["yellow_card"]


@pytest.mark.parametrize("dtype", ["object", "string"])
def test_a_card_or_a_foul_with_no_player_pairs_with_none(dtype):
    """A card with no player pairs with no foul, and the foul takes the card of its own player; a foul with no
    player takes no card. Fails when a missing player in a ``string`` column raises (4.154.0 gave these
    results)."""
    no_player_card = _events()
    no_player_card.loc[len(no_player_card)] = _event("c0", "CARD", 25.5, None, subtype="RED")
    no_player_card["player"] = no_player_card["player"].astype(dtype)
    assert _foul_result(no_player_card) == spadlconfig.result_id["yellow_card"]
    no_player_foul = _events()
    no_player_foul.loc[2, "player"] = None
    no_player_foul["player"] = no_player_foul["player"].astype(dtype)
    assert _foul_result(no_player_foul) == spadlconfig.result_id["fail"]
