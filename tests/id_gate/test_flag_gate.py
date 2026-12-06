"""The flag gate (ADR-139; owner ruling 2026-12-04): every id-gate entry whose input holds a DataFrame with an
``is_ball`` or ``is_goalkeeper`` column gives its bool-flag output for each input class of those columns. A true flag
stays true; a false flag becomes the class's missing or false value. The flag columns themselves are left out of the
compare: an output can carry the caller's column through, in the caller's spelling. Flag text that is no true word and
no false word is refused by name wherever an entry reads the flag (owner ruling 2026-12-04).
"""

from __future__ import annotations

import functools

import numpy as np
import pandas as pd
import pytest

import tests.id_gate.test_id_gate as G
from tests.id_gate import _inputs as I
from tests.id_gate import _variants as V

FLAGS = ("is_ball", "is_goalkeeper")
CLASSES = ("object-none", "object-nan", "boolean-na", "float-nan", "object-text", "object-mixed")
#: The picked entries on the committed tree (the rule: a top-level DataFrame argument with a flag column). A change of
#: the gate's population changes this number; update it with the diff that changes the population (ADR-056).
PICKED_COUNT = 169
#: The picked entries that read no flag: each runs with the flag columns dropped and gives its output. Every other
#: picked entry reads a flag, so it must refuse text that is no true word and no false word, by name (owner ruling
#: 2026-12-04). A change that makes one of these read a flag fails
#: ``test_a_no_read_entry_runs_without_the_flag_columns``; update this set with that diff.
NOT_READ = frozenset(
    "silly_kicks." + k
    for k in (
        "coordination._windows.period_windows",
        "coordination._windows.possession_windows_from_actions",
        "spadl._coordinate_diagnosis.diagnose_coordinates",
        "spadl.base.sort_actions_chronologically",
        "tracking._action_time.restart_gaps",
        "tracking._ball_carrier.derive_team_in_possession",
        "tracking._das.estimate_das_cost",
        "tracking._provider_visibility.detection_aware_provider",
        "tracking._velocity_availability.zero_velocity_if_unavailable",
        "tracking.schema.z_source_for",
        "tracking.utils.filter_extratime_frames",
        "tracking.utils.link_actions_to_frames",
        "tracking.utils.slice_around_event",
        "tracking.utils.validate_id_dtypes",
        "tracking.utils.validate_time_base",
        "tracking.utils.validate_velocity_regime",
    )
)


def _cast(col: pd.Series, cls: str) -> pd.Series:
    true = col.astype(bool).to_numpy()  # the committed columns are bool
    if cls == "object-none":
        return pd.Series(np.where(true, True, None), index=col.index, dtype=object)
    if cls == "object-nan":
        return pd.Series([True if t else np.nan for t in true], index=col.index, dtype=object)
    if cls == "boolean-na":
        return pd.Series(pd.array([True if t else pd.NA for t in true], dtype="boolean"), index=col.index)
    if cls == "float-nan":
        return pd.Series(np.where(true, 1.0, np.nan), index=col.index, dtype="float64")
    if cls == "object-mixed":  # one column, each value spelled two ways: a group or sort key must not split
        out = pd.Series(np.where(true, True, False), index=col.index, dtype=object)
        out.iloc[np.flatnonzero(true)[1::2]] = "True"
        out.iloc[np.flatnonzero(~true)[1::2]] = "False"
        return out
    return pd.Series(np.where(true, "True", "False"), index=col.index, dtype=object)


def _unknown(col: pd.Series) -> pd.Series:
    """Flag text that is no true word and no false word: a true flag "Y", a false flag "N"."""
    return pd.Series(np.where(col.astype(bool).to_numpy(), "Y", "N"), index=col.index, dtype=object)


def _has_flags(value) -> bool:
    return isinstance(value, pd.DataFrame) and any(f in value.columns for f in FLAGS)


def _resolved(i: int):
    fn = I.target(G.RUNS[i])
    kw, fam = I.resolve(I.call_shape(G.RUNS[i], fn))
    return fn, kw, fam


def _picked() -> list[int]:
    out = []
    for i in range(len(G.RUNS)):
        try:
            _, kw, _ = _resolved(i)
        except Exception:  # noqa: S112 -- an entry the gate cannot resolve is the id gate's case, not this one
            continue
        if any(_has_flags(v) for v in kw.values()):
            out.append(i)
    return out


PICKED = _picked()


def _drop_flags(o):
    if isinstance(o, pd.DataFrame):
        return o.drop(columns=[c for c in FLAGS if c in o.columns])
    if isinstance(o, (tuple, list)):
        return type(o)(_drop_flags(x) for x in o)
    if isinstance(o, dict):
        return {k: _drop_flags(v) for k, v in o.items()}
    return o


def _outcome(fn, kw, fam) -> str:
    try:
        ref, _ = V._as_built(fn, kw, fam)
    except Exception as e:
        return f"raises {type(e).__name__}"
    return repr(V.norm(_drop_flags(ref)))


@functools.cache
def _bool_outcome(i: int) -> str:
    return _outcome(*_resolved(i))


def test_the_gate_picks_its_population():
    assert len(PICKED) == PICKED_COUNT


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("i", PICKED, ids=[G.RUNS[i].key for i in PICKED])
def test_a_flag_input_class_reads_as_bool_flags(i, cls):
    fn, kw, fam = _resolved(i)
    kw = {
        k: (v.assign(**{f: _cast(v[f], cls) for f in FLAGS if f in v.columns}) if _has_flags(v) else v)
        for k, v in kw.items()
    }
    assert _outcome(fn, kw, fam) == _bool_outcome(i)


def test_the_no_read_set_is_picked():
    assert NOT_READ <= {G.RUNS[i].key for i in PICKED}


@pytest.mark.parametrize("key", sorted(NOT_READ))
def test_a_no_read_entry_runs_without_the_flag_columns(key):
    i = next(i for i in PICKED if G.RUNS[i].key == key)
    fn, kw, fam = _resolved(i)
    kw = {k: (v.drop(columns=[f for f in FLAGS if f in v.columns]) if _has_flags(v) else v) for k, v in kw.items()}
    assert _outcome(fn, kw, fam) == _bool_outcome(i)


@pytest.mark.parametrize("i", PICKED, ids=[G.RUNS[i].key for i in PICKED])
def test_flag_text_with_no_meaning_is_refused_by_name_or_not_read(i):
    """An entry that reads a flag refuses "Y" / "N" with the seam's ValueError, which names the value; an entry of
    ``NOT_READ`` gives its bool-flag output. No entry reads such text as true or as false."""
    fn, kw, fam = _resolved(i)
    kw = {
        k: (v.assign(**{f: _unknown(v[f]) for f in FLAGS if f in v.columns}) if _has_flags(v) else v)
        for k, v in kw.items()
    }
    if G.RUNS[i].key in NOT_READ:
        assert _outcome(fn, kw, fam) == _bool_outcome(i)
        return
    with pytest.raises(ValueError, match=r"flag text '[YN]' is neither a true word"):
        V._as_built(fn, kw, fam)
