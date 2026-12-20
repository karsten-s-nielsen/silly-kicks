"""The atomic conversion reads the library goal rule (spadl/_goals.py)."""

from __future__ import annotations

import pandas as pd

import silly_kicks.atomic.spadl.config as atomicconfig
import silly_kicks.spadl.config as spadlcfg
from silly_kicks.atomic.spadl import base, convert_to_atomic
from silly_kicks.bridge import to_actions, to_frames
from tests._typed_matches import tables
from tests.spadl.test_goals import _probe_ignoring_bad_touch


def _actions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "game_id": [1, 1], "original_event_id": [100, 101], "period_id": [1, 1], "action_id": [0, 1],
            "time_seconds": [10.0, 20.0], "team_id": [1, 2], "player_id": [101, 201], "start_x": [10.0, 50.0],
            "start_y": [34.0, 34.0], "end_x": [0.0, 60.0], "end_y": [34.0, 34.0],
            "type_id": [spadlcfg.actiontype_id["bad_touch"], spadlcfg.actiontype_id["pass"]],
            "result_id": [spadlcfg.result_id["owngoal"], spadlcfg.result_id["success"]],
            "bodypart_id": [spadlcfg.bodypart_id["foot"], spadlcfg.bodypart_id["foot"]],
        }
    )  # fmt: skip


def test_atomic_conversion_uses_goal_mask(monkeypatch):
    owngoal = atomicconfig.actiontype_id["owngoal"]
    assert owngoal in base.convert_to_atomic(_actions())["type_id"].to_numpy()
    monkeypatch.setattr(base, "owngoal_mask", _probe_ignoring_bad_touch(base.owngoal_mask))
    assert owngoal not in base.convert_to_atomic(_actions())["type_id"].to_numpy()


def test_atomic_dfl_actions_carry_the_time_source():
    """Each atomic row of a DFL action keeps its mark; a row made here is ``"derived"`` (ADR-146, ADR-147)."""
    given = tables("dfl")
    actions = to_actions(given, to_frames(given))
    atomic = convert_to_atomic(actions)
    marks, source = (table["time_source"].value_counts() for table in (atomic, actions))
    assert atomic["time_source"].notna().all()
    assert marks["elastic"] == source["elastic"] > 0
    assert set(marks.index) == {"elastic", "derived"}
    assert all(type(v) is str for v in atomic["time_source"])  # text on pandas 2 and 3
