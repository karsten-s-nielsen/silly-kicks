"""The VAEP formula's same-team test on a string team column with a missing team (ADR-003)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.spadl._id_spellings import _actions


# VAEP formula: on pandas 3 a string team column with a missing team compares to bool[pyarrow]
@pytest.mark.parametrize("module", ["silly_kicks.vaep.formula", "silly_kicks.atomic.vaep.formula"])
def test_vaep_value_takes_a_missing_team_in_a_string_column(module):
    import importlib

    formula = importlib.import_module(module)
    if module.startswith("silly_kicks.atomic"):
        from silly_kicks.atomic.spadl.base import convert_to_atomic
        from silly_kicks.atomic.spadl.utils import add_names

        a = add_names(convert_to_atomic(_actions())).iloc[:50].reset_index(drop=True)
    else:
        from silly_kicks.spadl.utils import add_names

        a = add_names(_actions()).iloc[:50].reset_index(drop=True)
    a["team_id"] = pd.array([str(t) for t in a["team_id"]], dtype="string")
    own = a.copy()
    own.loc[3, "team_id"] = "a team of its own"
    a.loc[3, "team_id"] = pd.NA
    p = pd.Series(np.linspace(0.01, 0.2, len(a)))
    out, want = formula.value(a, p, p), formula.value(own, p, p)
    # NA gives NaN, as on pandas 2: rows 3 and 4 read the missing team in their same-team test; the rest is as a team
    # of its own
    assert out.index[out.isna().any(axis=1)].tolist() == [3, 4]
    pd.testing.assert_frame_equal(out.drop(index=[3, 4]), want.drop(index=[3, 4]))
