"""The StatsBomb 360 records through the bridge: the frames, the seen areas and the links (ADR-146).

The slice is StatsBomb open data: five passes of the home team 853 and one save of the keeper of 1207, each with its
record. A picture of another event is made here, because the slice has none.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from silly_kicks.bridge import to_actions, to_frames, to_shot_frames, to_visible_area
from silly_kicks.ingest.statsbomb._map import map_match
from silly_kicks.spadl import config as spadlconfig
from silly_kicks.spadl._sb_coordinates import sb_xy_to_spadl
from silly_kicks.spadl.statsbomb import convert_to_actions
from silly_kicks.tracking import add_visible_area_coverage, link_actions_to_frames
from silly_kicks.tracking._action_orientation import acting_team_attacks_rtl
from silly_kicks.typed_ids import require_typed_ids
from tests._sb_raw import flatten_events
from tests._typed_matches import tables as typed_tables

_SLICE = Path(__file__).parent / "datasets" / "statsbomb" / "three-sixty"
_HOME, _AWAY = "853", "1207"
_PITCH = np.array([105.0, 68.0])
_THROW, _CROSS, _SAVE = 3, 4, 5  # places in the slice: a throw-in and a cross of the home team, the save


def _file(name):
    return json.loads((_SLICE / f"{name}.json").read_text(encoding="utf-8"))


def _tables(records=None, events=None):
    return map_match(_file("metadata"), events or _file("events"), None, records or _file("frames")).tables


def _actions(events=None):
    flat = flatten_events(events or _file("events"), 3893795)
    actions, _ = convert_to_actions(flat, home_team_id=853, xy_fidelity_version=2, shot_fidelity_version=2)
    return actions.astype({"team_id": "str", "game_id": "str"})


def _players(frames, event):
    own = frames[frames["original_event_id"].eq(event["id"]) & ~frames["is_ball"]]
    return own.reset_index(drop=True)


def _of_events(actions, events):
    """The actions of the events themselves, in their order. The converter's dribbles have no event."""
    return actions.set_index("original_event_id").loc[[e["id"] for e in events]].reset_index()


def _areas(tables, actions):
    """``{place of the event in the slice: its polygon}``"""
    event = dict(zip(actions["action_id"], actions["original_event_id"], strict=True))
    place = {e["id"]: i for i, e in enumerate(_file("events"))}
    areas = to_visible_area(tables, actions)
    return {place[event[a]]: polygon for a, polygon in zip(areas["action_id"], areas["polygon"], strict=True)}


def _spadl(locations):
    return sb_xy_to_spadl(np.array([p[:2] for p in locations], dtype=float), fidelity_version=2)


def _one_moment(first, second, *, marks="its"):
    """The events ``first`` and ``second`` at one time, and the second one's record shows the first one's picture.

    ``marks``: the team that ``teammate`` names there. ``"its"`` is the team of the first event, ``"own"`` the team of
    the second, and ``"mixed"`` is neither.
    """
    events, records = _file("events"), _file("frames")
    events[second]["timestamp"] = events[first]["timestamp"]
    records[second] = copy.deepcopy(records[first]) | {"event_uuid": events[second]["id"]}
    for i, player in enumerate(records[second]["freeze_frame"]):
        if marks == "own" or (marks == "mixed" and i % 2):
            player["teammate"] = not player["teammate"]
    return records, events


def test_each_record_gives_the_sides_the_places_and_the_marks_of_its_players():
    frames = require_typed_ids("to_frames", to_frames(_tables()))
    for event, record in zip(_file("events"), _file("frames"), strict=True):
        shown, own, players = record["freeze_frame"], str(event["team"]["id"]), _players(frames, event)
        other = _AWAY if own == _HOME else _HOME
        assert players["team_id"].tolist() == [own if p["teammate"] else other for p in shown]
        assert players["is_goalkeeper"].tolist() == [p["keeper"] for p in shown]
        assert players["is_actor"].tolist() == [p["actor"] for p in shown]
        places = _spadl([p["location"] for p in shown])
        np.testing.assert_allclose(players[["x", "y"]], places if own == _HOME else _PITCH - places, atol=1e-4)
        ball = frames[frames["original_event_id"].eq(event["id"]) & frames["is_ball"]]
        start = _spadl([event["location"]])
        np.testing.assert_allclose(ball[["x", "y"]], start if own == _HOME else _PITCH - start, atol=1e-4)
    assert frames.loc[~frames["is_ball"], "player_id"].is_unique  # no identity: one player has a new id in each frame
    assert frames.groupby("original_event_id")["frame_id"].nunique().eq(1).all() and frames["frame_id"].nunique() == 6


def test_the_home_team_attacks_to_the_right_in_each_frame():
    frames, actions = to_frames(_tables()), _of_events(_actions(), _file("events"))
    way = frames[~frames["is_ball"]].groupby("team_id", observed=True)["team_attacking_direction"].unique()
    assert {team: list(labels) for team, labels in way.items()} == {_HOME: ["ltr"], _AWAY: ["rtl"]}
    assert acting_team_attacks_rtl(actions, frames).tolist() == actions["team_id"].eq(_AWAY).tolist()


def test_a_player_with_no_mark_is_no_keeper_and_perhaps_the_actor():
    records = _file("frames")
    for mark in ("keeper", "actor"):
        del records[0]["freeze_frame"][0][mark]
    player = _players(to_frames(_tables(records)), _file("events")[0]).iloc[0]
    assert not player["is_goalkeeper"] and pd.isna(player["is_actor"])


@pytest.mark.parametrize("marks", ["its", "own"])
def test_a_record_of_the_opponents_picture_has_that_events_direction(marks):
    records, events = _one_moment(_CROSS, _SAVE, marks=marks)
    tables = _tables(records, events)
    assert tables["three_sixty_frames_statsbomb"]["direction_team_id"].to_pylist()[_SAVE] == _HOME
    cross, save = (_players(to_frames(tables), events[i]) for i in (_CROSS, _SAVE))
    same = ["team_id", "x", "y", "is_goalkeeper", "team_attacking_direction"]
    pd.testing.assert_frame_equal(cross[same], save[same])
    assert cross["is_actor"].sum() == 1 and save["is_actor"].isna().all()  # the actor there is the other player
    areas = _areas(tables, _actions(events))
    np.testing.assert_allclose(areas[_SAVE], _PITCH - areas[_CROSS])  # each area has its own acting team to the right


def test_a_record_with_no_known_direction_gives_no_frame_no_area_and_no_link():
    far = _file("events")
    far[_CROSS]["location"] = [110.0, 54.4]  # 3.8 from the actor: the picture is of no event of the moment
    cases = {
        "fits no event": (_CROSS, (_file("frames"), far)),
        "a picture of its own team": (_CROSS, _one_moment(_THROW, _CROSS)),
        "marks of neither team": (_SAVE, _one_moment(_CROSS, _SAVE, marks="mixed")),
    }
    for case, (place, (records, events)) in cases.items():
        tables, actions = _tables(records, events), _of_events(_actions(events), events)
        left = tables["left_out"].to_pandas()
        assert left["reason"].tolist() == ["direction_not_known"], case
        frames = to_frames(tables)
        assert frames["original_event_id"].nunique() == 5 and _players(frames, events[place]).empty, case
        assert sorted(_areas(tables, actions)) == [i for i in range(6) if i != place], case
        pointers, _ = link_actions_to_frames(actions, frames, on_low_coverage="ignore")
        assert np.flatnonzero(pointers["frame_id"].isna()).tolist() == [place], case


def test_an_action_gets_the_frame_of_its_own_event_or_none():
    records, events = _file("frames"), _file("events")
    events[_SAVE]["timestamp"] = events[_CROSS]["timestamp"]
    actions, frames = _of_events(_actions(events), events), to_frames(_tables(records, events))
    pointers, report = link_actions_to_frames(actions, frames)
    own = frames.drop_duplicates("frame_id").set_index("original_event_id")["frame_id"]
    assert pointers["frame_id"].tolist() == own.loc[actions["original_event_id"]].tolist()
    assert pointers["time_offset_seconds"].eq(0).all() and report.n_actions_linked == 6
    without = frames[frames["original_event_id"].ne(events[_SAVE]["id"])]
    by_event, _ = link_actions_to_frames(actions, without, on_low_coverage="ignore")
    assert by_event["frame_id"].isna().tolist() == [False] * 5 + [True]
    by_time, _ = link_actions_to_frames(actions, without.drop(columns="original_event_id"))  # the control
    assert by_time["frame_id"].notna().all()
    with pytest.raises(ValueError, match="the actions have no column original_event_id"):
        link_actions_to_frames(actions.drop(columns="original_event_id"), frames)


def test_each_area_has_the_acting_team_to_the_right_and_holds_the_players():
    from matplotlib.path import Path as Polygon

    tables = _tables()
    areas, frames = _areas(tables, _actions()), to_frames(tables)
    assert sorted(areas) == [0, 1, 2, 3, 4, 5]
    for i, (event, record) in enumerate(zip(_file("events"), _file("frames"), strict=True)):
        polygon = areas[i]
        np.testing.assert_allclose(polygon, _spadl(np.reshape(record["visible_area"], (-1, 2))), atol=1e-9)
        players = _players(frames, event)[["x", "y"]].to_numpy(dtype=float)
        seen = Polygon(polygon).contains_points(
            players if str(event["team"]["id"]) == _HOME else _PITCH - players, radius=1.0
        )
        assert seen.mean() > 0.75  # a player and the area take one step to the pitch


@pytest.mark.parametrize("place", [_CROSS, _SAVE])
def test_a_player_on_the_edge_of_the_area_stays_on_it(place):
    """The area and the players take one step from the cell to its centre, for a team of each side."""
    records = _file("frames")
    corners = [p["location"] for p in records[place]["freeze_frame"][:3]]
    records[place]["visible_area"] = [v for xy in corners for v in xy]
    tables, event = _tables(records), _file("events")[place]
    players = _players(to_frames(tables), event)[["x", "y"]].to_numpy(dtype=float)[:3]
    own_view = players if str(event["team"]["id"]) == _HOME else _PITCH - players
    np.testing.assert_allclose(_areas(tables, _actions())[place], own_view, atol=1e-5)


def test_a_published_area_is_not_clipped_and_one_with_no_use_is_not_an_absent_one():
    records = _file("frames")
    records[0]["visible_area"] = [-5.0, -5.0, 125.0, -5.0, 125.0, 85.0, -5.0, 85.0]
    records[1]["visible_area"] = [1.0, 2.0, 3.0, 4.0]
    records[2]["visible_area"] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    del records[3]["visible_area"]
    tables, actions = _tables(records), _of_events(_actions(), _file("events"))
    areas = _areas(tables, actions)
    assert sorted(areas) == [0, 1, 2, 4, 5]
    wide = areas[0]
    assert wide[:, 0].min() < 0.0 and wide[:, 0].max() > 105.0  # a camera sees past the touchline
    given = add_visible_area_coverage(actions, visible_area=to_visible_area(tables, actions))
    tokens = given["visible_area_source"].tolist()
    assert tokens == ["observed", "degenerate_polygon", "degenerate_polygon", "no_polygon", "observed", "observed"]


_SHOTS = Path(__file__).parent / "datasets" / "statsbomb" / "raw" / "events" / "7298.json"  # 34 shots, whole cells


@pytest.mark.parametrize(("stated", "shift"), [({}, 0.0), ({}, 0.3), ({"shot_fidelity_version": "2"}, 0.0)])
def test_each_shot_gives_a_frame_of_its_own_freeze_frame(stated, shift):
    """The places take the cell that the file states for the shots, or the one that they show if it states none."""
    events = json.loads(_SHOTS.read_text(encoding="utf-8"))
    shots = [e for e in events if e["type"]["name"] == "Shot"]
    for player in (p for e in shots for p in e["shot"]["freeze_frame"]):
        player["location"][0] += shift
    match = _file("metadata") | {"match_id": 7298, "metadata": stated}
    match["home_team"]["home_team_id"], match["away_team"]["away_team_id"] = 746, 971
    tables = map_match(match, events, None, None).tables
    frames, fine = require_typed_ids("to_shot_frames", to_shot_frames(tables)), 2 if stated or shift else 1
    assert frames["original_event_id"].nunique() == len(shots) == 34
    assert not frames["is_actor"].any()  # the list of a shot does not hold the shooter
    for event in shots:
        shown, players, home = event["shot"]["freeze_frame"], _players(frames, event), event["team"]["id"] == 746
        assert players["team_id"].eq("746").tolist() == [p["teammate"] == home for p in shown]
        assert players["is_goalkeeper"].tolist() == [p["position"]["name"] == "Goalkeeper" for p in shown]
        places = sb_xy_to_spadl(np.array([p["location"] for p in shown], dtype=float), fidelity_version=fine)
        np.testing.assert_allclose(players[["x", "y"]], places if home else _PITCH - places, atol=1e-4)
    actions = to_actions(tables)
    actions = actions[actions["type_id"].map(dict(enumerate(spadlconfig.actiontypes))).eq("shot")]
    links, _ = link_actions_to_frames(actions, frames)
    assert links["frame_id"].notna().all()


def test_the_shot_frames_are_those_of_statsbomb_alone():
    with pytest.raises(ValueError, match="to_shot_frames"):
        to_shot_frames(typed_tables("dfl"))
