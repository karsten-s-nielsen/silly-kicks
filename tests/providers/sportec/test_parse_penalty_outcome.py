"""The parser reads the outcome of a penalty's nested shot (action-time repair spec r15 section 4.16).

A DFL ``<Penalty>`` holds its kick as a nested ``<ShotAtGoal>``, whose outcome is a grandchild tag
(``Penalty > ShotAtGoal > SuccessfulShot``). The single XML pass keeps it in the event's snapshot
(``_event_snapshot``: ``shot_outcomes``) before the element is cleared. The nested-child loop of
``_build_event_row`` flattens the ``ShotAtGoal`` attributes into ``shot_*``, and gives the grandchild outcome tag
the rule the loop has one level up for a ``ShotAtGoal`` event: ``shot_outcome_type`` and the
``shot_outcome_*`` attributes.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest

from silly_kicks.providers.sportec.parse import _build_event_row, _event_snapshot

_HOME = "DFL-CLU-000008"


def _penalty_event(outcome_tag: str | None) -> ET.Element:
    outcome = f'<{outcome_tag} GoalZone="lowLeft" />' if outcome_tag else ""
    return ET.fromstring(  # noqa: S314  # a literal test document, not untrusted input
        '<Event EventId="7" EventTime="2022-08-06T15:40:00.000+02:00" X-Position="94.00" Y-Position="34.00">'
        f'<Penalty Team="{_HOME}" CausingPlayer="DFL-OBJ-0000AA">'
        f'<ShotAtGoal Player="DFL-OBJ-J01BGM" Team="{_HOME}" TypeOfShot="rightLeg">{outcome}</ShotAtGoal>'
        "</Penalty></Event>"
    )


def _row(outcome_tag: str | None) -> dict:
    elem = _penalty_event(outcome_tag)
    return _build_event_row(_event_snapshot(elem, elem[0]), "J03WMX", 1, 0.0, {})


@pytest.mark.parametrize(("tag", "value"), [("SuccessfulShot", "successful"), ("SavedShot", "saved")])
def test_penalty_nested_shot_outcome_is_read(tag: str, value: str) -> None:
    row = _row(tag)
    assert row["shot_outcome_type"] == value
    assert row["shot_player"] == "DFL-OBJ-J01BGM"


def test_penalty_nested_outcome_attributes_take_the_shot_outcome_prefix() -> None:
    assert _row("SuccessfulShot")["shot_outcome_goal_zone"] == "lowLeft"


def test_penalty_without_an_outcome_tag_has_no_outcome() -> None:
    assert "shot_outcome_type" not in _row(None)


def test_a_shot_at_goal_event_keeps_its_outcome_rule() -> None:
    elem = ET.fromstring(  # noqa: S314  # a literal test document, not untrusted input
        '<Event EventId="8" EventTime="2022-08-06T15:41:00.000+02:00">'
        '<ShotAtGoal Player="DFL-OBJ-1" Team="DFL-CLU-000008"><SavedShot GoalZone="high" /></ShotAtGoal></Event>'
    )
    row = _build_event_row(_event_snapshot(elem, elem[0]), "J03WMX", 1, 0.0, {})
    assert row["shot_outcome_type"] == "saved"
    assert row["shot_outcome_goal_zone"] == "high"


@pytest.mark.parametrize(("tag", "value"), [("BlockedShot", "blocked"), ("SuccessfulShot", "successful")])
def test_a_free_kicks_nested_shot_outcome_is_read(tag: str, value: str) -> None:
    """Owner ruling 104: a direct free kick holds its shot the same way (``FreeKick > ShotAtGoal > BlockedShot``)."""
    elem = ET.fromstring(  # noqa: S314  # a literal test document, not untrusted input
        '<Event EventId="9" EventTime="2022-08-06T15:42:00.000+02:00">'
        f'<FreeKick Team="{_HOME}" ExecutionMode="direct"><ShotAtGoal Player="DFL-OBJ-1" Team="{_HOME}" '
        f'AfterFreeKick="true"><{tag} /></ShotAtGoal></FreeKick></Event>'
    )
    row = _build_event_row(_event_snapshot(elem, elem[0]), "J03WMX", 1, 0.0, {})
    assert (row["shot_outcome_type"], row["shot_player"], row["shot_after_free_kick"]) == (value, "DFL-OBJ-1", "true")


def test_penalty_without_a_nested_shot_has_no_outcome() -> None:
    elem = ET.fromstring(  # noqa: S314  # a literal test document, not untrusted input
        f'<Event EventId="8" EventTime="2022-08-06T15:40:00.000+02:00"><Penalty Team="{_HOME}"/></Event>'
    )
    assert "shot_outcome_type" not in _build_event_row(_event_snapshot(elem, elem[0]), "J03WMX", 1, 0.0, {})
