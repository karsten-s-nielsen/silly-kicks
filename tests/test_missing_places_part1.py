"""ADR-141, Part 1: a frame row with no place.

The control test of 7.6 (``test_a_missing_value_changes_no_other_row``) holds line C1 for each place of 6.3 that the
gate calls with its frames: the other rows' values equal the result with that frame row absent, and each counted
mark of the call counts that one row. This file holds what the control test does not:
- that the counted warning is there: each place of 6.3 whose mark is a counted warning leaves the row out through
  ``silly_kicks._missing.with_values`` (ADR-141), which warns once, with the count of the rows that it leaves out;
- line C1 for the pairs with no control case: ``build_coordination_signals`` (the gate builds no ``windows``, so it
  does not call it), and ``resolve_defended_goals`` with no period (its value is a ``GoalMap``, no table: the key of
  the row is in ``.unresolved``, and the rest equals the result with the row absent).
"""

from __future__ import annotations

import re
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest

from silly_kicks.coordination import CoordinationCoverageWarning, build_coordination_signals, period_windows
from tests.id_gate import _row_control as RC
from tests.id_gate.test_missing_value_gate import REFERENCE, _call_of, _counted, _spelled

SIGNALS = "silly_kicks.coordination._signals.build_coordination_signals"
COMPUTE = "silly_kicks.coordination._compute.compute_team_coordination"
GOALS = "silly_kicks.tracking._gk_resolve.resolve_defended_goals"
COLUMNS = ["period_id", "time_seconds"]
#: Each place of 6.3 that counts the frame row it leaves out, with the warning class that counts it.
COUNTED = {
    "silly_kicks.tracking.preprocess._butterworth.resample_frames": UserWarning,
    SIGNALS: CoordinationCoverageWarning,
    COMPUTE: CoordinationCoverageWarning,
    "silly_kicks.coordination._windows.period_windows": CoordinationCoverageWarning,
    "silly_kicks.coordination._windows.possession_windows_from_frames": CoordinationCoverageWarning,
}
_COUNT = re.compile(r": (\d+) row\(s\) have no ")


def _complete(key: str) -> tuple[Any, dict[str, Any]]:
    """(the callable, its complete inputs): the gate's, and for the signals its windows from the complete frames."""
    if key != SIGNALS:  # the gate builds no `windows`: the windows of the complete frames, as the coordination tests
        return _call_of(key)
    frames = _call_of(COMPUTE)[1]["frames"]
    return build_coordination_signals, {"frames": frames, "windows": period_windows(frames)}


@pytest.mark.parametrize("column", COLUMNS)
@pytest.mark.parametrize("key", sorted(COUNTED))
def test_a_frame_row_with_no_place_is_counted_once(key: str, column: str) -> None:
    fn, kw = _complete(key)
    frames = kw["frames"].copy()
    values = frames[column].astype("float64")
    values.iloc[len(values) // 2] = np.nan  # one frame row's value missing
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        fn(**(kw | {"frames": frames.assign(**{column: values})}))
    counts = [
        int(m.group(1)) for w in seen if issubclass(w.category, COUNTED[key]) and (m := _COUNT.search(str(w.message)))
    ]
    assert counts, f"{key}: no warning counts the frame row with no {column}"
    assert counts == [1] * len(counts), f"{key}: the warning counts {counts}, not 1"


@pytest.mark.parametrize("column", COLUMNS)
def test_the_signals_with_a_frame_row_with_no_place_are_as_absent(column: str) -> None:
    """Line C1 for ``build_coordination_signals``, as the control test classes a case (``RC.classify``)."""
    fn, kw = _complete(SIGNALS)
    frames = kw["frames"]

    def call(t: pd.DataFrame) -> tuple[str | None, Any]:
        raised, value, _ = _counted(fn, kw | {"frames": t})
        return raised, value

    cls = RC.classify(call, frames, _spelled(frames, column, REFERENCE, every=False), column)
    assert cls in RC.HOLDS, f"build_coordination_signals, frames.{column}: {cls}"


def test_a_frame_row_with_no_period_is_an_unresolved_key() -> None:
    """Line C1 for ``resolve_defended_goals`` with no period (6.3, ``goals_no_period``): the row's key is in
    ``.unresolved``, and the rest of the ``GoalMap`` equals the result with the row absent."""
    fn, kw = _call_of(GOALS)
    frames = kw["frames"]
    r = len(frames) // 3  # the row that ``_spelled`` makes missing
    got = fn(**(kw | {"frames": _spelled(frames, "period_id", REFERENCE, every=False)}))
    absent = fn(**(kw | {"frames": RC.removed(frames, r)}))
    assert dict(got.resolved) == dict(absent.resolved)
    assert dict(got.guessed) == dict(absent.guessed)
    extra = got.unresolved - absent.unresolved
    assert absent.unresolved <= got.unresolved
    assert len(extra) == 1, f"the keys that the missing period adds to .unresolved: {sorted(map(str, extra))}"
    period = next(iter(extra))[1]
    assert period is None or pd.isna(period), f"the added key {next(iter(extra))} holds a period"
