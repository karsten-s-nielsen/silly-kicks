"""`parse_shot_freeze_frames`: the players StatsBomb recorded around each shot (the event's ``shot.freeze_frame``),
one row per shot and player, read in the provider layer (the library xG spec, section 5.1)."""

from __future__ import annotations

import pandas as pd

from silly_kicks.providers.statsbomb import parse_shot_freeze_frames


def _player(x: float, y: float, *, teammate: bool, keeper: bool = False) -> dict:
    position = {"id": 1, "name": "Goalkeeper"} if keeper else {"id": 23, "name": "Center Forward"}
    return {"location": [x, y], "player": {"id": 1, "name": "P"}, "position": position, "teammate": teammate}


def _events() -> list[dict]:
    shot = {
        "id": "shot-1",
        "type": {"id": 16, "name": "Shot"},
        "location": [100.0, 40.0],
        "shot": {
            "freeze_frame": [
                _player(110.0, 40.0, teammate=False, keeper=True),
                _player(104.0, 38.0, teammate=False),
                _player(106.0, 44.0, teammate=True),
            ]
        },
    }
    shot_without_frame = {"id": "shot-2", "type": {"id": 16, "name": "Shot"}, "location": [90.0, 30.0], "shot": {}}
    pass_ = {"id": "pass-1", "type": {"id": 30, "name": "Pass"}, "location": [50.0, 40.0], "pass": {}}
    return [pass_, shot, shot_without_frame]


def test_one_row_per_shot_and_player():
    ff = parse_shot_freeze_frames(_events())
    assert list(ff.columns) == ["event_id", "teammate", "keeper", "location", "fidelity_version"]
    assert len(ff) == 3 and set(ff["event_id"]) == {"shot-1"}
    assert ff["location"].tolist() == [[110.0, 40.0], [104.0, 38.0], [106.0, 44.0]]
    assert set(ff["fidelity_version"]) == {1}  # integer locations: the converter's low-fidelity grid


def test_non_shot_events_give_no_rows():
    events = [e for e in _events() if e["type"]["name"] != "Shot"]
    # a non-shot event that carries a stray freeze frame still gives no row: the event type decides
    events.append({"id": "pass-2", "type": {"name": "Pass"}, "location": [60.0, 40.0], "shot": _events()[1]["shot"]})
    ff = parse_shot_freeze_frames(events)
    assert ff.empty and list(ff.columns) == ["event_id", "teammate", "keeper", "location", "fidelity_version"]


def test_keeper_and_teammate_flags():
    ff = parse_shot_freeze_frames(_events())
    assert ff["keeper"].tolist() == [True, False, False]
    assert ff["teammate"].tolist() == [False, False, True]
    assert ff["keeper"].dtype == bool and ff["teammate"].dtype == bool


def test_the_fidelity_version_follows_the_converter_rule():
    events = _events()
    events[1]["location"] = [100.3, 40.1]  # a decimal shot location: the converter reads shots at fidelity 2
    assert set(parse_shot_freeze_frames(events)["fidelity_version"]) == {2}
    assert set(parse_shot_freeze_frames(events, shot_fidelity_version=1)["fidelity_version"]) == {1}
    assert isinstance(parse_shot_freeze_frames(events), pd.DataFrame)
