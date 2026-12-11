"""A converter and an event with no time (ADR-141; the converters' seam).

An event with no time has no place in the order. So every other event converts as if that event were absent, and the
event keeps its own actions. For each converter case and each prefix of its fixture (so that each event is the last
timed event of its period once), each event of the prefix in turn gets its native time missing (float NaN, or NaN in
an ``object`` column of text). The conversion's rows of the other events must equal the conversion with the event
removed, in every column but ``action_id`` (a multiset of rows: the rule fixes no order between equal rows).
"""

from __future__ import annotations

import collections
import warnings

import numpy as np
import pandas as pd
import pytest

from tests.spadl._converter_cases import CONVERTER_CASES

#: The native time columns of each converter case that takes the seam (6.6). SkillCorner holds two times of an event.
_TIME = {
    "statsbomb": ("timestamp",),
    "opta": ("minute",),
    "wyscout": ("milliseconds",),
    "sportec": ("timestamp_seconds",),
    "metrica": ("start_time_s",),
    "skillcorner": ("time_start", "time_end"),
}


def _run(name: str, native: pd.DataFrame) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return CONVERTER_CASES[name].run(native.reset_index(drop=True))


def _cell(v: object) -> object:
    if isinstance(v, (list, tuple, np.ndarray, dict)):
        return str(v)
    if pd.isna(v):  # type: ignore[arg-type]
        return "nan"
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (float, np.floating, int, np.integer)):
        return round(float(v), 9)
    return str(v)


def _rows(actions: pd.DataFrame, cols: list[str]) -> collections.Counter:
    return collections.Counter(tuple(_cell(v) for v in row) for row in actions[cols].itertuples(index=False, name=None))


def _own(original_event_id: object, event_id: object) -> bool:
    s, e = str(original_event_id), str(event_id)
    return s == e or s.startswith(e + "_") or s.replace(".0", "") == e.replace(".0", "")


def _untimed(native: pd.DataFrame, cols: tuple[str, ...], i: int) -> pd.DataFrame:
    out = native.copy()
    for col in cols:
        c = out[col]
        if c.map(lambda v: isinstance(v, str)).any():
            c = c.astype(object)
        else:
            c = pd.to_numeric(c, errors="coerce").astype("float64")
        c.iloc[i] = np.nan
        out[col] = c
    return out


@pytest.mark.parametrize("name", list(_TIME))
def test_an_untimed_event_changes_no_other_row_and_keeps_its_own(name):
    native = CONVERTER_CASES[name].build_input().reset_index(drop=True)
    failures, pairs = [], 0
    for m in range(2, len(native) + 1):
        base = native.iloc[:m]
        for i in range(m):
            pairs += 1
            event_id = base["event_id"].iloc[i]
            untimed = _run(name, _untimed(base, _TIME[name], i))
            removed = _run(name, base.drop(base.index[i]))
            complete = _run(name, base)
            cols = [c for c in untimed.columns if c != "action_id" and c in removed.columns]
            mine = untimed["original_event_id"].map(lambda v, e=event_id: _own(v, e)).to_numpy(dtype=bool)
            if _rows(untimed[~mine], cols) != _rows(removed, cols):
                failures.append(f"prefix {m}, event {event_id!r}: another event's rows differ from the event removed")
            had = complete["original_event_id"].map(lambda v, e=event_id: _own(v, e)).to_numpy(dtype=bool).any()
            if had and not mine.any():
                failures.append(f"prefix {m}, event {event_id!r}: the event has no action of its own")
    assert pairs > 0  # non-vacuous: the fixture holds events
    assert not failures, f"{len(failures)} of {pairs} pairs: " + "; ".join(failures[:5])


def test_gradientsports_refuses_an_event_with_no_event_time_by_name():
    native = CONVERTER_CASES["gradientsports"].build_input().reset_index(drop=True)
    assert len(_run("gradientsports", native)) > 0  # non-vacuous: the complete fixture converts
    with pytest.raises(ValueError, match="have no event_time"):
        _run("gradientsports", _untimed(native, ("event_time",), len(native) // 2))
