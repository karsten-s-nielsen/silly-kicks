"""The private id seams: ``_raw_ids`` keeps ids above 2**53 exact; ``_same_as_next`` reads one id spelled two
ways as one, a missing id as nothing, by position (ADR-019)."""

from __future__ import annotations

import numpy as np
import pandas as pd


# ids above 2**53 stay distinct in the seam
def test_raw_ids_keep_int64_ids_above_2_53_exact():
    from silly_kicks.id_compat import _raw_ids

    got = _raw_ids(pd.Series([2**53 + 1, pd.NA], dtype="Int64"))
    assert got[0] == 2**53 + 1 and got[0] != 2**53


# the positional seam: one id spelled two ways is one id, a missing id matches nothing, no shift, labels ignored
def test_same_as_next_is_positional_exact_and_spelling_blind():
    from silly_kicks.id_compat import _same_as_next

    s = pd.Series([7, "7", None, None, 2**53, 2**53 + 1, 5, 5], dtype=object, index=[0, 0, 1, 1, 2, 2, 3, 3])
    assert _same_as_next(s).tolist() == [True, False, False, False, False, False, True, False]
    assert _same_as_next(pd.Series([2**53, 2**53 + 1], dtype=np.int64)).tolist() == [False, False]
