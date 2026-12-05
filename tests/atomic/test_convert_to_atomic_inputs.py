"""``convert_to_atomic`` takes the inputs a caller sends: duplicate index labels, a shuffled order, an id spelled
two ways, ids above 2**53, and a row with no ``action_id``, no time or no period; an ``action_id`` against time
still raises (ADR-065, ADR-019, ADR-003)."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import silly_kicks.spadl.config as spadlconfig
from tests.spadl._id_spellings import _actions, _same, _two_spelled


# convert_to_atomic: duplicate index labels convert
def test_convert_to_atomic_takes_duplicate_index_labels():
    from silly_kicks.atomic.spadl.base import convert_to_atomic

    a = _actions()
    dup = a.copy()
    dup.index = [i // 2 for i in range(len(dup))]
    _same(convert_to_atomic(dup), convert_to_atomic(a))


@pytest.mark.parametrize("dtype", ["int64", "uint64", "Int64", "UInt64"])
def test_convert_to_atomic_keeps_team_ids_above_2_53_apart(dtype):
    from silly_kicks.atomic.spadl.base import convert_to_atomic

    a = _actions()
    teams = {t: i for i, t in enumerate(pd.unique(a["team_id"]))}
    small = a.assign(team_id=pd.array([1000 + teams[t] for t in a["team_id"]], dtype=dtype))
    big = a.assign(team_id=pd.array([2**53 + teams[t] for t in a["team_id"]], dtype=dtype))
    s, b = convert_to_atomic(small), convert_to_atomic(big)
    assert len(s) == len(b)
    assert (b["team_id"].astype("Int64") - 2**53).tolist() == (s["team_id"].astype("Int64") - 1000).tolist()


# convert_to_atomic: a game or team spelled two ways is one
@pytest.mark.parametrize("col", ["game_id", "team_id"])
def test_convert_to_atomic_treats_an_id_spelled_two_ways_as_one(col):
    from silly_kicks.atomic.spadl.base import convert_to_atomic

    a = _actions()
    _same(convert_to_atomic(_two_spelled(a, col)), convert_to_atomic(a))


# convert_to_atomic: a missing action_id takes its place in time, not a raise
def test_convert_to_atomic_takes_a_missing_action_id():
    from silly_kicks.atomic.spadl.base import convert_to_atomic

    a = _actions()
    a["action_id"] = a["action_id"].astype("float64")
    a.loc[a.index[10], "action_id"] = np.nan
    _same(convert_to_atomic(a), convert_to_atomic(_actions()))  # the row takes its place in time


# convert_to_atomic pairs each action with the next one in time: a shuffled input converts as the sorted one
def test_convert_to_atomic_converts_a_shuffled_input_as_the_sorted_one():
    from silly_kicks.atomic.spadl.base import convert_to_atomic

    a = _actions()
    _same(convert_to_atomic(a.sample(frac=1, random_state=7)), convert_to_atomic(a))


# a guard: an input whose action_id runs against time raises (ADR-065); the sort does not hide it
@pytest.mark.parametrize("swap", ["action_id", "time_seconds"])
def test_convert_to_atomic_refuses_an_action_id_against_time(swap):
    from silly_kicks.atomic.spadl.base import convert_to_atomic

    a = _actions().reset_index(drop=True)
    t = a["time_seconds"].to_numpy()
    i = next(i for i in range(100, len(a) - 1) if t[i + 1] > t[i])
    a.loc[[i, i + 1], swap] = a.loc[[i + 1, i], swap].to_numpy()
    with pytest.raises(ValueError, match="non-chronological action_id"):
        convert_to_atomic(a)


# convert_to_atomic: a row with an action_id but no time keeps its action_id place (a guard)
def test_convert_to_atomic_keeps_a_row_without_time_in_its_action_id_place():
    from silly_kicks.atomic.spadl.base import convert_to_atomic

    a = _actions().reset_index(drop=True)
    a["src"] = np.arange(len(a), dtype="float64")
    i = len(a) // 3
    a.loc[i, "time_seconds"] = np.nan
    out = convert_to_atomic(a, preserve_native=["src"])
    src = out["src"].dropna().to_numpy()
    assert (np.diff(src) > 0).all()  # every source row in its own order: the row without time did not move
    assert i in src
    # the time as an object column with the missing value: the same order, and no warning on either pandas major;
    # an object time column with no value at all fills from nothing, with no warning either
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out_obj = convert_to_atomic(a.assign(time_seconds=a["time_seconds"].astype(object)), preserve_native=["src"])
        out_none = convert_to_atomic(a.assign(time_seconds=pd.Series([None] * len(a), dtype=object)))
    np.testing.assert_array_equal(out_obj["src"].dropna().to_numpy(), src)
    assert len(out_none) == len(convert_to_atomic(a.assign(time_seconds=np.nan)))


# convert_to_atomic: an action_id that runs against time raises across two spellings of one game too (ADR-019)
def test_convert_to_atomic_refuses_an_action_id_against_time_across_two_spellings():
    from silly_kicks.atomic.spadl.base import convert_to_atomic

    a = _two_spelled(_actions(), "game_id").reset_index(drop=True)
    g = a["game_id"].astype(object)
    t = a["time_seconds"].to_numpy()
    i = next(
        i
        for i in range(100, len(a) - 1)
        if type(g.iloc[i]) is not type(g.iloc[i + 1])
        and a.at[i, "period_id"] == a.at[i + 1, "period_id"]
        and t[i + 1] > t[i]
    )
    a.loc[[i, i + 1], "time_seconds"] = a.loc[[i + 1, i], "time_seconds"].to_numpy()
    with pytest.raises(ValueError, match="non-chronological action_id"):
        convert_to_atomic(a)


# (owner ruling 2026-12-04, "keep the row") a row with no period stays in its place and pairs with nothing;
# period_id stays int64 unless the input holds a missing period, and only then is nullable
def test_convert_to_atomic_keeps_a_row_without_period():
    from silly_kicks.atomic.spadl.base import convert_to_atomic

    a = _actions().reset_index(drop=True)
    assert convert_to_atomic(a)["period_id"].dtype == np.int64
    a["src"] = np.arange(len(a), dtype="float64")
    i = next(i for i in range(len(a) // 4, len(a)) if a.at[i, "type_id"] == spadlconfig.actiontype_id["pass"])
    a["period_id"] = a["period_id"].astype("float64")
    a.loc[i, "period_id"] = np.nan
    out = convert_to_atomic(a, preserve_native=["src"])
    assert str(out["period_id"].dtype) == "Int64"
    row = out.index[(out["src"] == i).to_numpy()]
    assert len(row) == 1 and pd.isna(out.at[row[0], "period_id"])  # the row stays, with no period
    assert (np.diff(out["src"].dropna().to_numpy()) > 0).all()  # in its place
    assert int(out["period_id"].isna().sum()) == 1  # it pairs with nothing: no extra row comes from it


# the shared chronology check leaves out a row with no period, since its time is relative to a period it does
# not name. Two such rows from different periods have times that run backwards by action_id; both stay, no raise
def test_convert_to_atomic_keeps_rows_without_period_from_two_periods():
    from silly_kicks.atomic.spadl.base import convert_to_atomic

    a = _actions().reset_index(drop=True)
    a["src"] = np.arange(len(a), dtype="float64")
    first_game = (a.groupby("game_id", sort=False).ngroup() == 0).to_numpy()
    is_pass = (a["type_id"] == spadlconfig.actiontype_id["pass"]).to_numpy()
    period = a["period_id"].to_numpy()
    late_first = int(np.flatnonzero(first_game & is_pass & (period == 1))[-1])
    early_second = int(np.flatnonzero(first_game & is_pass & (period == 2))[0])
    t = a["time_seconds"].to_numpy(dtype="float64")
    assert t[late_first] > t[early_second]  # one game; the times run backwards by action_id
    a["period_id"] = a["period_id"].astype("float64")
    a.loc[[late_first, early_second], "period_id"] = np.nan
    out = convert_to_atomic(a, preserve_native=["src"])
    assert out.loc[out["period_id"].isna(), "src"].tolist() == [float(late_first), float(early_second)]
