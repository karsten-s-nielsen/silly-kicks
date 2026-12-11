"""An action with no period has no anchor end (ADR-141, line B).

The end of an anchor is the time of the next action in the action's period, so an action with no period has a NaN
``end``; its ``start`` is its own time, which it has.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import silly_kicks.spadl.config as c
from silly_kicks.tracking._stoppages import event_stoppage_spans

_SPELLINGS = {
    "float NaN": ("float64", np.nan),
    "object None": (object, None),
    "Float64 NA": ("Float64", pd.NA),
}
_R_TIME = 30.0


def _actions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "period_id": [1, 1, 1, 1],
            "time_seconds": [10.0, 20.0, _R_TIME, 40.0],
            "type_id": c.actiontype_id["pass"],
            "result_id": c.result_id["success"],
        }
    )


def _anchor(anchors: pd.DataFrame) -> pd.Series:
    own = anchors[anchors["start"] == _R_TIME]
    assert len(own) == 1
    return own.iloc[0]


@pytest.mark.parametrize("spelling", list(_SPELLINGS))
def test_an_action_with_no_period_has_no_anchor_end(spelling):
    complete = _anchor(event_stoppage_spans(_actions()).anchors)
    assert complete["end"] == 40.0  # non-vacuous: the complete input gives R the next action's time
    dtype, missing = _SPELLINGS[spelling]
    acts = _actions()
    period = acts["period_id"].astype(dtype)
    period.iloc[2] = missing
    got = _anchor(event_stoppage_spans(acts.assign(period_id=period)).anchors)
    assert got["start"] == _R_TIME
    assert np.isnan(got["end"])


@pytest.mark.parametrize("spelling", list(_SPELLINGS))
def test_a_table_with_no_period_has_no_span_and_no_anchor_end(spelling):
    """Every action misses its period: no span, and each anchor keeps its own start with no end."""
    acts = _actions().assign(type_id=[c.actiontype_id[n] for n in ("pass", "pass", "throw_in", "pass")])
    complete = event_stoppage_spans(acts)
    assert len(complete.spans) == 1  # non-vacuous: the throw-in makes a dead span in the complete input
    assert complete.anchors["end"].notna().all()
    dtype, missing = _SPELLINGS[spelling]
    got = event_stoppage_spans(acts.assign(period_id=pd.Series([missing] * len(acts), index=acts.index, dtype=dtype)))
    assert got.spans.empty
    assert got.anchors["start"].tolist() == acts["time_seconds"].tolist()
    assert got.anchors["end"].isna().all()
