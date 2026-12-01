"""The atomic conversion reads the library goal rule (spadl/_goals.py)."""

from __future__ import annotations

import pandas as pd

import silly_kicks.atomic.spadl.config as atomicconfig
import silly_kicks.spadl.config as spadlcfg
from silly_kicks.atomic.spadl import base


def _probe_ignoring_bad_touch(real):
    """A local copy of the written-out rule that differs on an own goal on ``bad_touch`` (the mutation probe)."""
    from silly_kicks.spadl import config as _c

    def probe(actions):
        return real(actions) & ~actions["type_id"].eq(_c.actiontype_id["bad_touch"])

    return probe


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
