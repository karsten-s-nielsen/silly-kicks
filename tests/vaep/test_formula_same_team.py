"""The VAEP formula's same-team test on a string team column with a missing team (ADR-003)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.spadl import config as spc
from silly_kicks.typed_ids import to_typed_ids
from tests.spadl._id_spellings import _actions

MODULES = ["silly_kicks.vaep.formula", "silly_kicks.atomic.vaep.formula"]


def _case(module):
    """(the formula, fifty actions with text ids, a probability for each)."""
    import importlib

    if module.startswith("silly_kicks.atomic"):
        from silly_kicks.atomic.spadl.base import convert_to_atomic
        from silly_kicks.atomic.spadl.utils import add_names

        a = add_names(convert_to_atomic(_actions()))
    else:
        from silly_kicks.spadl.utils import add_names

        a = add_names(_actions())
    a = to_typed_ids(a).iloc[:50].reset_index(drop=True)
    return importlib.import_module(module), a, pd.Series(np.linspace(0.01, 0.2, len(a)))


@pytest.mark.parametrize("module", MODULES)
def test_a_team_column_of_the_string_dtype_is_refused(module):
    formula, a, p = _case(module)
    for fn in (formula.value, formula.offensive_value, formula.defensive_value):
        with pytest.raises(TypeError, match="team_id is not in the one text form"):
            fn(a.assign(team_id=a["team_id"].astype("string")), p, p)


ALL = ["offensive_value", "defensive_value", "vaep_value"]


@pytest.mark.parametrize("row", [5, 6], ids=["no-team", "after-it"])
@pytest.mark.parametrize("why", ["goal", "gap", "corner"])
@pytest.mark.parametrize("module", MODULES)
def test_a_value_that_does_not_read_the_row_before_stays(module, why, row):
    """Row 5 has no team. Its value and the one of row 6 stay after a goal, and in the standard formula after a gap of
    more than 10 seconds. The offensive value of a corner is fixed there. The atomic formula has neither rule."""
    formula, a, p = _case(module)
    a[["type_name", "result_name"]] = ["pass", "success"]
    a[["type_id", "result_id"]] = [spc.actiontype_id["pass"], spc.result_id["success"]]
    atomic = "atomic" in module
    if why == "gap":
        a.loc[row:, "time_seconds"] += 60.0
    else:
        at, name = (row - 1, "goal" if atomic else "shot") if why == "goal" else (row, "corner_crossed")
        a.loc[at, "type_name"], a.loc[at, "type_id"] = name, spc.actiontype_id.get(name, 0)
    want = formula.value(a, p, p).loc[row]
    a.loc[5, "team_id"] = None
    got = formula.value(a, p, p).loc[row]
    stay = ALL if why == "goal" else [] if atomic else ALL if why == "gap" else ALL[:1]
    assert got.index[got.notna()].tolist() == stay
    assert got[stay].tolist() == want[stay].tolist()


@pytest.mark.parametrize("rows", [[3], [0], [3, 4]], ids=["one-row", "the-first-row", "two-rows"])
@pytest.mark.parametrize("mark", [None, np.nan, pd.NA], ids=["none", "nan", "na"])
@pytest.mark.parametrize("module", MODULES)
def test_a_row_with_no_team_and_the_row_after_it_have_no_value(module, mark, rows):
    """It is not known whether the team before is the same one (ADR-003). Each other row keeps its value."""
    formula, a, p = _case(module)
    gone = sorted({*rows, *(r + 1 for r in rows)})
    want = formula.value(a, p, p)
    assert want.notna().all(axis=None)
    team = a["team_id"].astype(object)
    team.iloc[rows] = mark
    a["team_id"] = team
    out = formula.value(a, p, p)
    assert out.iloc[gone].isna().all(axis=None)
    pd.testing.assert_frame_equal(out.drop(index=gone), want.drop(index=gone))
    for name in ("offensive_value", "defensive_value"):
        pd.testing.assert_series_equal(getattr(formula, name)(a, p, p), out[name], check_names=False)
