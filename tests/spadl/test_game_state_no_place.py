"""The state is the score at the row's place (ADR-141). A row with no time has a place, between its neighbours, so it
has its state. A row with no period has none: it stands last in its game, and its ``game_state`` is missing. Every
other row's state equals the complete input's.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.spadl import config
from silly_kicks.spadl.utils import add_game_state

_SPELLINGS = {
    "float NaN": ("float64", np.nan),
    "object None": (object, None),
    "Float64 NA": ("Float64", pd.NA),
}


def _actions() -> pd.DataFrame:
    # team 1 scores at 20 s; R (action 3, team 2, 40 s) is "losing" in the complete input
    rows = [
        (0, 1, "pass", "success", 10.0),
        (1, 1, "shot", "success", 20.0),
        (2, 2, "pass", "success", 30.0),
        (3, 2, "pass", "success", 40.0),
        (4, 1, "pass", "success", 50.0),
    ]
    return pd.DataFrame(
        {
            "game_id": 1,
            "action_id": [r[0] for r in rows],
            "team_id": [r[1] for r in rows],
            "type_id": [config.actiontype_id[r[2]] for r in rows],
            "result_id": [config.result_id[r[3]] for r in rows],
            "period_id": 1,
            "time_seconds": [r[4] for r in rows],
        }
    )


@pytest.mark.parametrize("spelling", list(_SPELLINGS))
@pytest.mark.parametrize("column", ["period_id", "time_seconds"])
def test_a_row_with_no_time_has_the_state_at_its_place_and_one_with_no_period_has_none(column, spelling):
    dtype, missing = _SPELLINGS[spelling]
    complete = add_game_state(_actions()).set_index("action_id")["game_state"]
    assert complete.loc[3] == "losing"  # non-vacuous: R has a state in the complete input
    acts = _actions()
    col = acts[column].astype(dtype)
    col.iloc[3] = missing
    got = add_game_state(acts.assign(**{column: col})).set_index("action_id")["game_state"]
    assert pd.isna(got.loc[3]) if column == "period_id" else got.loc[3] == "losing"
    others = [a for a in complete.index if a != 3]
    assert got.loc[others].tolist() == complete.loc[others].tolist()
