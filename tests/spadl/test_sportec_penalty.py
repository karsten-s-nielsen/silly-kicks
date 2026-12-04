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
    actions, report = sportec_mod.convert_to_actions(
        _events(_NESTED | {"shot_outcome_type": "successful"}), home_team_id=_HOME, home_team_start_left=True
    )
    pen = _penalty_rows(actions)
    assert pen["result_id"].tolist() == [_R["success"]]
    assert pen["original_event_id"].tolist() == ["e2"]
    assert pen["time_source"].tolist() == ["event"]  # the event clock
    assert report.mapped_counts.get("Penalty") == 1 and "Penalty" not in report.unrecognized_counts


def test_missed_penalty_is_shot_penalty_fail() -> None:
    pen = _penalty_rows(_convert(_events(_NESTED | {"shot_outcome_type": "saved"})))
    assert pen["result_id"].tolist() == [_R["fail"]]


def test_penalty_without_nested_shot_is_excluded_by_name() -> None:
    actions, report = sportec_mod.convert_to_actions(
        _events({"penalty_team": _HOME}), home_team_id=_HOME, home_team_start_left=True
    )
    assert "e2" not in actions["original_event_id"].tolist()
    assert report.excluded_counts.get("Penalty") == 1
    assert "Penalty" not in report.unrecognized_counts


def test_penalty_player_is_nested_shooter() -> None:
    pen = _penalty_rows(_convert(_events(_NESTED | {"shot_outcome_type": "successful"})))
    assert pen["player_id"].tolist() == ["DFL-OBJ-J01BGM"]


def test_penalty_player_id_is_never_overridden() -> None:
    events = _events(_NESTED | {"shot_outcome_type": "successful", "player_id": "DFL-OBJ-OWN"})
    assert _penalty_rows(_convert(events))["player_id"].tolist() == ["DFL-OBJ-OWN"]


def test_penalty_with_a_nested_shot_but_no_outcome_warns_and_names_the_row() -> None:
    with pytest.warns(UserWarning, match=r"e2") as record:
        actions, report = sportec_mod.convert_to_actions(
            _events(_NESTED), home_team_id=_HOME, home_team_start_left=True
        )
    message = " ".join(str(w.message) for w in record)
    assert "parse_dfl_events" in message
    assert "e2" not in actions["original_event_id"].tolist()
    assert report.excluded_counts.get("Penalty") == 1  # the report counts the row it could not type


def test_penalty_without_nested_shot_does_not_warn() -> None:
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        _actions, report = sportec_mod.convert_to_actions(
            _events({"penalty_team": _HOME}), home_team_id=_HOME, home_team_start_left=True
        )
    assert not [w for w in record if "Penalty" in str(w.message)]
    assert report.excluded_counts.get("Penalty") == 1 and "Penalty" not in report.mapped_counts  # excluded by name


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


def test_committed_fixture_penalty_through_native_shaping_is_the_home_teams_goal():
    # the fixture is the parser's bronze of J03WMX (scripts/build_idsse_per_period_fixture.py); through native shaping
    # the scored penalty (event 18226500001426) is a shot_penalty of the home team by the nested shooter, at the
    # attacked end
    from tests._idsse_fixtures import idsse_fixture_native

    native = idsse_fixture_native("per_period_match")
    actions, _ = sportec_mod.convert_to_actions(native, home_team_id="home", home_team_start_left=False)
    pen = actions[actions["original_event_id"].astype(str) == "18226500001426"]
    assert pen["type_id"].tolist() == [_T["shot_penalty"]]
    assert pen["result_id"].tolist() == [_R["success"]]
    assert pen["team_id"].tolist() == ["home"]
    assert pen["player_id"].tolist() == ["DFL-OBJ-J01BGM"]
    assert pen["start_x"].iloc[0] > 52.5 + 30.0


def test_a_match_with_a_kept_and_a_dropped_penalty_counts_each_once():
    # one Penalty with its nested shot and outcome (kept) and one with none (dropped): each is counted once, in its
    # own column, and total_events counts every input event
    events = _events(_NESTED | {"shot_outcome_type": "successful"})
    dropped = events.iloc[[1]].assign(event_id="e4", timestamp_seconds=90.0, shot_player=None, shot_team=None)
    dropped["shot_outcome_type"] = None
    events = pd.concat([events, dropped], ignore_index=True).sort_values("timestamp_seconds", kind="stable")
    actions, report = sportec_mod.convert_to_actions(events, home_team_id=_HOME, home_team_start_left=True)
    assert _penalty_rows(actions)["original_event_id"].tolist() == ["e2"]
    assert report.mapped_counts.get("Penalty") == 1
    assert report.excluded_counts.get("Penalty") == 1
    assert report.total_events == len(events) == 4
