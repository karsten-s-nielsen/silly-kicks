"""``silly_kicks.bridge.to_actions`` against the converter on the provider's own event file (ADR-146).

The typed tables hold the facts of the file, so the actions must be the same to the last bit.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from silly_kicks.bridge import to_actions
from silly_kicks.ingest.skillcorner import read_skillcorner_match
from silly_kicks.spadl import skillcorner
from silly_kicks.spadl._goals import match_goal_counts
from tests._typed_matches import FILES, tables

_SC = FILES["skillcorner"]
_EVENT_TABLES = (
    "metadata",
    "teams",
    "players",
    "events",
    "events_skillcorner",
    "match_information_skillcorner",
    "players_skillcorner",
)


def _from_the_file(events_path) -> pd.DataFrame:
    meta = json.loads(_SC["metadata"].read_text(encoding="utf-8"))
    return skillcorner.convert_to_actions(pd.read_csv(events_path, low_memory=False), meta)[0]


def test_the_actions_are_the_converters_to_the_last_bit():
    actions = to_actions(tables("skillcorner"))
    assert len(actions) > 1000
    pd.testing.assert_frame_equal(actions, _from_the_file(_SC["events"]), check_exact=True)
    match = json.loads(_SC["metadata"].read_text(encoding="utf-8"))
    result = {str(match[f"{side}_team"]["id"]): match[f"{side}_team_score"] for side in ("home", "away")}
    assert match_goal_counts(actions) == result


@pytest.mark.parametrize("missing", ["period", "time_start"])
def test_a_possession_with_no_period_or_no_start_keeps_its_action(tmp_path, missing):
    """The typed tables set such a record aside whole. Its possession took place, so its action stays (ADR-141)."""
    text = pd.read_csv(_SC["events"], dtype=str, keep_default_na=False)
    passes = text.index[(text["event_type"] == "player_possession") & (text["end_type"] == "pass")]
    text.loc[passes[[40, 200]], missing] = ""
    path = tmp_path / "events.csv"
    text.to_csv(path, index=False)
    match = read_skillcorner_match(_SC["metadata"], None, events_path=path)
    assert sum(match.report.left_out.values()) == 2

    actions = to_actions(match.tables)

    assert len(actions) > 1000
    pd.testing.assert_frame_equal(actions, _from_the_file(path), check_exact=True)


def test_the_input_is_not_changed():
    given = tables("skillcorner")
    before = {name: given[name].to_pydict() for name in _EVENT_TABLES}
    to_actions(given)
    assert {name: given[name].to_pydict() for name in _EVENT_TABLES} == before


def test_a_provider_with_no_rule_is_refused_by_name():
    with pytest.raises(ValueError, match=r"to_actions has no rule for the provider 'dfl'"):
        to_actions(tables("dfl"))


def test_a_read_with_no_tracking_file_gives_the_same_event_tables():
    alone = read_skillcorner_match(_SC["metadata"], None, events_path=_SC["events"]).tables
    assert alone["tracking"].num_rows == 0
    for name in _EVENT_TABLES:
        assert alone[name].equals(tables("skillcorner")[name]), name
