"""The idsse (DFL) penalty row (action-time repair spec r15 section 4.16).

A DFL ``Penalty`` event carries its kick as a nested shot (the parser's ``shot_*`` columns, with its outcome).
The converter types a ``Penalty`` with a nested shot and an outcome as ``shot_penalty``; one with no nested shot is
excluded by name; one with a nested shot but no outcome (bronze from a parser that did not read the outcome) is
excluded with a warning that names the row.
"""

from __future__ import annotations

import warnings

import pandas as pd
import pytest

from silly_kicks.spadl import config as spadlconfig
from silly_kicks.spadl import sportec as sportec_mod

_T = spadlconfig.actiontype_id
_R = spadlconfig.result_id
_HOME = "DFL-CLU-A"


def _events(penalty: dict) -> pd.DataFrame:
    rows = [
        {"event_id": "e1", "event_type": "Play", "timestamp_seconds": 10.0, "player_id": "P1", "x": 50.0, "y": 34.0},
        {"event_id": "e2", "event_type": "Penalty", "timestamp_seconds": 60.0, "player_id": "", "x": 94.0, "y": 34.0}
        | penalty,
        {"event_id": "e3", "event_type": "Play", "timestamp_seconds": 120.0, "player_id": "P3", "x": 52.0, "y": 34.0},
    ]
    df = pd.DataFrame(rows)
    df["match_id"] = "J03WMX"
    df["period"] = 1
    df["team"] = _HOME
    return df


_NESTED = {"penalty_team": _HOME, "shot_player": "DFL-OBJ-J01BGM", "shot_team": _HOME}


def _convert(events: pd.DataFrame) -> pd.DataFrame:
    actions, _ = sportec_mod.convert_to_actions(events, home_team_id=_HOME, home_team_start_left=True)
    return actions


def _penalty_rows(actions: pd.DataFrame) -> pd.DataFrame:
    return actions[actions["type_id"] == _T["shot_penalty"]]


def test_scored_penalty_is_shot_penalty_success() -> None:
    pen = _penalty_rows(_convert(_events(_NESTED | {"shot_outcome_type": "successful"})))
    assert pen["result_id"].tolist() == [_R["success"]]
    assert pen["original_event_id"].tolist() == ["e2"]


def test_missed_penalty_is_shot_penalty_fail() -> None:
    pen = _penalty_rows(_convert(_events(_NESTED | {"shot_outcome_type": "saved"})))
    assert pen["result_id"].tolist() == [_R["fail"]]


def test_penalty_without_nested_shot_is_excluded_by_name() -> None:
    actions = _convert(_events({"penalty_team": _HOME}))
    assert "e2" not in actions["original_event_id"].tolist()


def test_penalty_player_is_nested_shooter() -> None:
    pen = _penalty_rows(_convert(_events(_NESTED | {"shot_outcome_type": "successful"})))
    assert pen["player_id"].tolist() == ["DFL-OBJ-J01BGM"]


def test_penalty_player_id_is_never_overridden() -> None:
    events = _events(_NESTED | {"shot_outcome_type": "successful", "player_id": "DFL-OBJ-OWN"})
    assert _penalty_rows(_convert(events))["player_id"].tolist() == ["DFL-OBJ-OWN"]


def test_penalty_with_a_nested_shot_but_no_outcome_warns_and_names_the_row() -> None:
    with pytest.warns(UserWarning, match=r"e2") as record:
        actions = _convert(_events(_NESTED))
    message = " ".join(str(w.message) for w in record)
    assert "parse_dfl_events" in message
    assert "e2" not in actions["original_event_id"].tolist()


def test_penalty_without_nested_shot_does_not_warn() -> None:
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        _convert(_events({"penalty_team": _HOME}))
    assert not [w for w in record if "Penalty" in str(w.message)]


def test_penalty_is_not_an_unrecognized_event_type() -> None:
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        _convert(_events(_NESTED | {"shot_outcome_type": "successful"}))
    assert not [w for w in record if "unrecognized" in str(w.message) and "Penalty" in str(w.message)]


def test_penalty_time_source_is_event() -> None:
    pen = _penalty_rows(_convert(_events(_NESTED | {"shot_outcome_type": "successful"})))
    assert pen["time_source"].tolist() == ["event"]


def test_the_present_mask_is_plain_bool() -> None:
    """`_present` feeds numpy boolean indexing (``type_ids[mask]``). A nullable ``boolean`` mask becomes an object
    array under pandas 2.1, the declared floor, and numpy refuses an object array as an index."""
    ev = pd.DataFrame({"shot_player": ["P9", None, ""]})
    got = sportec_mod._present(ev, "shot_player")
    assert got.dtype == bool
    assert got.tolist() == [True, False, False]
    absent = sportec_mod._present(ev, "shot_team")
    assert absent.dtype == bool and not absent.any()
