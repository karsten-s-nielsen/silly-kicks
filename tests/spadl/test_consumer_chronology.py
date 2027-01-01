"""Order-sensitive ``add_*`` consumers are robust to non-chronological ``action_id`` (spec §3d).

The public enrichers ``add_possessions`` / ``add_gk_role`` / ``add_pre_shot_gk_context`` /
``add_gk_distribution_metrics`` (+ their atomic mirrors) do neighbour / ``.shift`` / window lookups
over the actions ordered by ``action_id``. A persisted mart may carry a non-chronological
``action_id``, so they must establish order by ``time_seconds`` (with ``action_id`` as the tiebreak)
via the shared ``_sort_actions_chronological_or_action_id`` helper -- not by ``action_id`` alone.
``add_possessions`` is the RED-witness (its possession boundaries flip when the team sequence is
reordered); the other consumers share the same helper, so this pins the helper + its wiring.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import silly_kicks.atomic.spadl.utils as atomic_utils
import silly_kicks.spadl.utils as spadl_utils
from silly_kicks.atomic.spadl import convert_to_atomic
from silly_kicks.spadl import config as spadlconfig
from silly_kicks.spadl.utils import add_possessions

_PASS = spadlconfig.actiontype_id["pass"]


def _base() -> pd.DataFrame:
    # Two possessions by time: team 100 (t=10,11) then team 200 (t=12,13). Gaps are < max_gap_seconds
    # (7.0), so the ONLY possession boundary is the team-change at t=12 -> correct possession_id by
    # time is [0, 0, 1, 1]. (Larger gaps would make each action its own possession and mask the test.)
    return pd.DataFrame(
        {
            "game_id": [1, 1, 1, 1],
            "period_id": [1, 1, 1, 1],
            "time_seconds": [10.0, 11.0, 12.0, 13.0],
            "team_id": [100, 100, 200, 200],
            "player_id": [1, 2, 12, 13],
            "type_id": [_PASS, _PASS, _PASS, _PASS],
            "start_x": [10.0, 20.0, 80.0, 90.0],
            "start_y": [34.0, 34.0, 34.0, 34.0],
            "end_x": [20.0, 30.0, 90.0, 95.0],
            "end_y": [34.0, 34.0, 34.0, 34.0],
        }
    )


def _possessions_by_time(actions: pd.DataFrame) -> list[int]:
    out = add_possessions(actions)
    return out.sort_values("time_seconds")["possession_id"].tolist()


def test_add_possessions_is_action_id_order_insensitive():
    chrono = _base().assign(action_id=[0, 1, 2, 3])
    # action_id order disagrees with time order: the two team-200 rows carry the LOW action_ids.
    shuffled = _base().assign(action_id=[2, 3, 0, 1])

    assert _possessions_by_time(chrono) == _possessions_by_time(shuffled)
    # Pin the chronologically-correct assignment (not just internal consistency).
    assert _possessions_by_time(chrono) == [0, 0, 1, 1]


def _with_a_restart_that_has_no_time() -> pd.DataFrame:
    """Two possessions, with a throw-in of the second team between the two passes of the first one. Nobody knows the
    time of the throw-in. It belongs to another team than the row before it and the row after it, so it is a possession
    of its own at each time that it can have."""
    table = pd.concat([_base().iloc[:1], _base().iloc[2:3], _base().iloc[1:]], ignore_index=True)
    table.loc[1, ["time_seconds", "player_id"]] = np.nan
    table.loc[1, "type_id"] = spadlconfig.actiontype_id["throw_in"]
    return table.assign(action_id=range(5), result_id=1, bodypart_id=0, original_event_id=[f"e{i}" for i in range(5)])


_REORDERING = ("add_possessions", "add_gk_role", "add_gk_distribution_metrics", "add_pre_shot_gk_context")


@pytest.mark.parametrize(
    ("utils", "name"),
    [
        *((spadl_utils, name) for name in (*_REORDERING, "add_restart_coordinates", "add_game_state")),
        *((atomic_utils, name) for name in _REORDERING),
    ],
)
def test_a_row_with_no_time_keeps_its_place(utils, name):
    """ADR-141: the table is in order, so each function gives the rows back in the order of the caller."""
    table = _with_a_restart_that_has_no_time()
    table = convert_to_atomic(table) if utils is atomic_utils else table
    out = getattr(utils, name)(table)
    assert table["time_seconds"].isna().any()
    assert out["action_id"].tolist() == table["action_id"].tolist()
    assert out["type_id"].tolist() == table["type_id"].tolist()


@pytest.mark.parametrize("atomic", [False, True])
def test_a_row_with_no_time_has_the_possession_of_its_place(atomic):
    """The throw-in is a possession between the two passes, as in the table that has its time."""
    table = _with_a_restart_that_has_no_time()
    known = table.fillna({"time_seconds": 10.5})
    if atomic:
        table, known = convert_to_atomic(table), convert_to_atomic(known)
    possessions = atomic_utils.add_possessions if atomic else add_possessions
    out = possessions(table)
    assert out["possession_id"].tolist() == possessions(known)["possession_id"].tolist()
    events = out.dropna(subset=["original_event_id"]).drop_duplicates("original_event_id")
    assert events["possession_id"].tolist() == [0, 1, 2, 3, 3]
    assert possessions(table.assign(time_seconds=np.nan))["possession_id"].isna().all()  # no time at all


@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize(("before", "known"), [(20.0, True), (0.0, False)])
def test_a_keeper_action_with_no_time_counts_in_the_look_back_of_a_shot(atomic, before, known):
    """It lies between the actions beside it: within the 10 s for certain after a pass at 20 s, and open after one at
    0 s. An open answer is missing, in a column that keeps its kind."""
    table = _base().iloc[[0, 2, 1]].assign(time_seconds=[before, np.nan, 25.0], action_id=range(3), result_id=0)
    table["type_id"] = [spadlconfig.actiontype_id[name] for name in ("pass", "keeper_pick_up", "shot")]
    table = table.assign(bodypart_id=0, original_event_id=["a", "b", "c"]).reset_index(drop=True)
    table = convert_to_atomic(table) if atomic else table
    out = (atomic_utils if atomic else spadl_utils).add_pre_shot_gk_context(table)
    shot = out[out["original_event_id"].eq("c")].iloc[0]
    names = ["gk_was_engaged", "gk_actions_in_possession", "gk_was_distributing", "defending_gk_player_id"]
    assert (
        shot[names].tolist() == [True, 1, False, "12" if atomic else 12]
        if known
        else shot[names[:2] + names[3:]].isna().all()
    )
    assert not shot["gk_was_distributing"]  # the same at each place
    kinds = ["bool", "int64"] if known else ["boolean", "Int64"]
    assert out[names[:2]].dtypes.astype(str).tolist() == kinds
