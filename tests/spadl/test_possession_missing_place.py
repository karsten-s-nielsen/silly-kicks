"""ADR-141, line B: a row with no period or no time has no possession.

``add_possessions`` (standard and atomic) gives such a row ``<NA>``, and the column is ``Int64`` for that table only.
A table with no such row keeps ``int64``. On this input the row's sorted place joins the last spell of its own team,
so every other row keeps the possession of the complete input.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.atomic.spadl import config as atomic_config
from silly_kicks.atomic.spadl.utils import add_possessions as atomic_add_possessions
from silly_kicks.spadl import config as spadl_config
from silly_kicks.spadl.utils import add_possessions

_BUILDERS = [
    pytest.param(add_possessions, spadl_config.actiontype_id["pass"], id="standard"),
    pytest.param(atomic_add_possessions, atomic_config.actiontype_id["pass"], id="atomic"),
]
_R = 4  # a row of the second spell (team 20)


def _table(pass_id: int) -> pd.DataFrame:
    """One game: four spells of three passes (teams 10, 20, 10, 20), two seconds apart, in period 1."""
    return pd.DataFrame(
        {
            "game_id": 1,
            "period_id": 1.0,
            "action_id": np.arange(12),
            "time_seconds": np.arange(12, dtype=np.float64) * 2.0,
            "team_id": np.repeat([10, 20, 10, 20], 3),
            "type_id": pass_id,
        }
    )


@pytest.mark.parametrize(("build", "pass_id"), _BUILDERS)
def test_a_complete_table_keeps_an_int64_possession_id(build, pass_id):
    got = build(_table(pass_id))
    assert got["possession_id"].dtype == np.int64
    assert got.set_index("action_id")["possession_id"].tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]


@pytest.mark.parametrize("column", ["period_id", "time_seconds"])
@pytest.mark.parametrize(("build", "pass_id"), _BUILDERS)
def test_a_row_with_no_period_or_no_time_has_no_possession(build, pass_id, column):
    table = _table(pass_id)
    complete = build(table).set_index("action_id")["possession_id"]
    table.loc[_R, column] = np.nan
    got = build(table).set_index("action_id")["possession_id"]
    assert got.dtype == "Int64"
    assert pd.isna(got.loc[_R])
    others = got.drop(index=_R)
    assert others.notna().all()
    assert others.astype(np.int64).equals(complete.drop(index=_R).loc[others.index])


@pytest.mark.parametrize("column", ["period_id", "time_seconds"])
@pytest.mark.parametrize(("build", "pass_id"), _BUILDERS)
def test_a_table_with_no_period_or_no_time_has_no_possession(build, pass_id, column):
    """Every row misses the value, so no row has a place in its period and no row has a possession."""
    table = _table(pass_id)
    assert build(table)["possession_id"].nunique() == 4  # non-vacuous: the complete input gives four possessions
    got = build(table.assign(**{column: np.nan}))
    assert len(got) == len(table)
    assert got["possession_id"].dtype == "Int64"
    assert got["possession_id"].isna().all()
