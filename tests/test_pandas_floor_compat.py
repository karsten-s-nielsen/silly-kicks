"""The library holds at its declared pandas floor, pandas 2.1.1 (``pandas>=2.1.1``, ``numpy>=1.26.0``).

Two pandas changes after the floor carry these tests. Each library test is red on pandas 2.1.1 at the code before
the repair, and green on pandas 2.1.1 and on a later pandas:

- pandas before 2.2.1 compares an object-dtype ``Series`` with a scalar through a routine that needs a WRITEABLE
  buffer. ``PitchControlSurface`` keeps its id arrays read-only, so an id lookup raised "buffer source array is
  read-only". ``silly_kicks.id_compat`` copies such an input on those versions only.
- pandas before 2.2 gives ``.to_numpy()`` of a nullable column holding ``<NA>`` as an object array of ``pd.NA``. A
  compare on it gives ``pd.NA``, and a ``&`` or ``.any()`` on that raises "boolean value of NA is ambiguous".
  ``masked_to_numpy`` gives the pandas 2.2 result (float64 with NaN) on every version.

The oracle of each library test is the same call with the id column as float64 holding NaN: the pandas 2.2 meaning
of the nullable read, on every pandas.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks._pandas_compat import PANDAS_COMPARES_READ_ONLY_OBJECT, masked_to_numpy
from silly_kicks.id_compat import canonical_id_series, ids_differ, ids_equal, ids_isin, ids_match

_PANDAS_AT_LEAST_2_2 = np.lib.NumpyVersion(pd.__version__) >= "2.2.0"


def _read_only(values: list[object]) -> np.ndarray:
    arr = np.array(values, dtype=object)
    arr.flags.writeable = False
    return arr


# --------------------------------------------------------------------------- the read-only object compare


def test_the_read_only_gate_matches_the_running_pandas():
    try:
        _ = pd.Series(_read_only(["11", "22"])) == "11"
        compares = True
    except ValueError as err:
        assert "read-only" in str(err)
        compares = False
    assert compares is PANDAS_COMPARES_READ_ONLY_OBJECT


@pytest.mark.parametrize(
    ("entry", "call"),
    [
        ("ids_match", lambda ro: ids_match(ro, "22")),
        ("ids_isin", lambda ro: ids_isin(ro, {"22"})),
        ("ids_equal", lambda ro: ids_equal(pd.Series(ro), pd.Series(ro))),
        ("ids_differ", lambda ro: ids_differ(pd.Series(ro), pd.Series(ro))),
        ("canonical_id_series", lambda ro: canonical_id_series(pd.Series(ro))),
    ],
)
def test_id_compat_accepts_read_only_object_ids(entry, call):
    ro = _read_only(["11", "22", "33"])
    got = call(ro)
    assert len(got) == 3, entry
    assert not ro.flags.writeable  # the caller's array is not touched


def test_surface_lookup_with_read_only_ids():
    from silly_kicks.tracking.pitch_control._surface import PitchControlSurface

    surface = PitchControlSurface(
        grid_x=np.linspace(0.0, 105.0, 4),
        grid_y=np.linspace(0.0, 68.0, 3),
        surface=np.full((3, 4), 0.5),
        method="spearman",
        attacking_team_id="home",
        per_player_influence=np.stack([np.full((3, 4), float(k + 1)) for k in range(3)]),
        player_ids=np.array(["11", "22", "33"], dtype=object),
        player_team_ids=np.array(["home", "home", "away"], dtype=object),
    )
    assert surface.player_ids is not None
    assert not surface.player_ids.flags.writeable  # the immutability contract holds
    assert surface.player_share("22") == pytest.approx(2.0 / 3.0)
    assert surface.player_surface("33").shape == (3, 4)
    assert not surface.player_ids.flags.writeable  # still read-only after the lookups
    assert surface.player_team_ids is not None and not surface.player_team_ids.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        surface.player_ids[0] = "99"  # the fence: the copy is taken inside id_compat, never on the surface


# --------------------------------------------------------------------------- masked_to_numpy

_MASKED_CASES = [
    (pd.array([1, None, 3], dtype="Int64"), np.float64, [1.0, np.nan, 3.0]),
    (pd.array([1, 2], dtype="Int64"), np.int64, [1, 2]),
    (pd.array([7, None], dtype="UInt8"), np.float64, [7.0, np.nan]),
    (pd.array([1.5, None], dtype="Float32"), np.float32, [1.5, np.nan]),
    (pd.array([1.5, 2.5], dtype="Float64"), np.float64, [1.5, 2.5]),
]


@pytest.mark.parametrize(("values", "dtype", "want"), _MASKED_CASES)
def test_masked_to_numpy_gives_the_pandas_2_2_result_on_every_pandas(values, dtype, want):
    got = masked_to_numpy(pd.Series(values))
    assert got.dtype == dtype
    np.testing.assert_array_equal(got, np.array(want, dtype=dtype))


@pytest.mark.skipif(not _PANDAS_AT_LEAST_2_2, reason="the identity holds from pandas 2.2")
@pytest.mark.parametrize(
    "s",
    [
        *(pd.Series(v) for v, _d, _w in _MASKED_CASES),
        pd.Series([True, None], dtype="boolean"),
        pd.Series(["a", None], dtype="string"),
        pd.Series(["a", None], dtype=object),
        pd.Series([1.0, np.nan]),
        pd.Series([1, 2]),
        pd.Series(["x", "y"], dtype="category"),
    ],
)
def test_masked_to_numpy_equals_to_numpy_from_pandas_2_2(s):
    got, want = masked_to_numpy(s), s.to_numpy()
    assert got.dtype == want.dtype
    assert [str(v) for v in got] == [str(v) for v in want]


@pytest.mark.parametrize(
    "s",
    [
        pd.Series([True, None], dtype="boolean"),
        pd.Series(["a", None], dtype=object),
        pd.Series([1.0, np.nan]),
        pd.Series([1, 2]),
    ],
)
def test_masked_to_numpy_leaves_every_other_dtype_as_to_numpy_gives_it(s):
    got, want = masked_to_numpy(s), s.to_numpy()
    assert got.dtype == want.dtype
    assert [str(v) for v in got] == [str(v) for v in want]


# --------------------------------------------------------------------------- add_possessions (team_id)


def _possession_rows() -> pd.DataFrame:
    from tests.spadl._gk_test_fixtures import _df, _make_action

    return _df(
        [
            _make_action(action_id=0, time_seconds=1.0, team_id=100),
            _make_action(action_id=1, time_seconds=2.0, team_id=100),
            _make_action(action_id=2, time_seconds=3.0, team_id=100, player_id=201),  # team set to <NA> below
            _make_action(action_id=3, time_seconds=4.0, team_id=200),
        ]
    )


def _with_na(frame: pd.DataFrame, col: str, row: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(the column as Int64 with <NA> at ``row``, the oracle: the column as float64 with NaN)."""
    nullable, oracle = frame.copy(), frame.copy()
    values = [None if i == row else v for i, v in enumerate(frame[col].tolist())]
    vals = pd.Series(pd.array(values, dtype="Int64"), index=frame.index)
    nullable[col] = vals
    oracle[col] = vals.astype("float64")
    return nullable, oracle


def test_add_possessions_with_a_nullable_team_id_holding_na():
    from silly_kicks.spadl.utils import add_possessions

    nullable, oracle = _with_na(_possession_rows(), "team_id", 2)
    got = add_possessions(nullable)["possession_id"].to_numpy()
    np.testing.assert_array_equal(got, add_possessions(oracle)["possession_id"].to_numpy())


def test_atomic_add_possessions_with_a_nullable_team_id_holding_na():
    from silly_kicks.atomic.spadl.utils import add_possessions
    from tests.atomic._atomic_test_fixtures import _df, _make_atomic_action

    frame = _df(
        [
            _make_atomic_action(action_id=0, time_seconds=1.0, team_id=100),
            _make_atomic_action(action_id=1, time_seconds=2.0, team_id=100),
            _make_atomic_action(action_id=2, time_seconds=3.0, team_id=100),
            _make_atomic_action(action_id=3, time_seconds=4.0, team_id=200),
        ]
    )
    nullable, oracle = _with_na(frame, "team_id", 2)
    got = add_possessions(nullable)["possession_id"].to_numpy()
    np.testing.assert_array_equal(got, add_possessions(oracle)["possession_id"].to_numpy())


# --------------------------------------------------------------------------- add_pre_shot_gk_context (4 sites)

_GK_OUT = ["gk_was_distributing", "gk_was_engaged", "gk_actions_in_possession", "defending_gk_player_id"]


def _spadl_team_na_rows() -> tuple[pd.DataFrame, int]:
    """A keeper action of an unknown team (``team_id`` <NA>) before a shot: the team read alone."""
    from tests.spadl._gk_test_fixtures import _df, _make_gk_action, _make_shot_action

    rows = [
        _make_gk_action(action_id=0, keeper_action="keeper_pick_up", time_seconds=1.0),
        _make_shot_action(action_id=1, time_seconds=2.0),
    ]
    return _df(rows), 0


def _spadl_player_na_rows() -> tuple[pd.DataFrame, int]:
    """A defending pass with no player (``player_id`` <NA>) after the keeper action: the player read alone."""
    from tests.spadl._gk_test_fixtures import _df, _make_gk_action, _make_pass_action, _make_shot_action

    rows = [
        _make_gk_action(action_id=0, keeper_action="keeper_pick_up", time_seconds=1.0),
        _make_pass_action(action_id=1, team_id=100, player_id=300, time_seconds=1.5),
        _make_shot_action(action_id=2, time_seconds=2.0),
    ]
    return _df(rows), 1


def _atomic_team_na_rows() -> tuple[pd.DataFrame, int]:
    from tests.atomic._atomic_test_fixtures import _df, _make_atomic_gk_action, _make_atomic_shot_action

    rows = [
        _make_atomic_gk_action(action_id=0, keeper_action="keeper_pick_up", time_seconds=1.0),
        _make_atomic_shot_action(action_id=1, time_seconds=2.0),
    ]
    return _df(rows), 0


def _atomic_player_na_rows() -> tuple[pd.DataFrame, int]:
    from tests.atomic._atomic_test_fixtures import (
        _df,
        _make_atomic_gk_action,
        _make_atomic_pass_action,
        _make_atomic_shot_action,
    )

    rows = [
        _make_atomic_gk_action(action_id=0, keeper_action="keeper_pick_up", time_seconds=1.0),
        _make_atomic_pass_action(action_id=1, team_id=100, player_id=300, time_seconds=1.5),
        _make_atomic_shot_action(action_id=2, time_seconds=2.0),
    ]
    return _df(rows), 1


@pytest.mark.parametrize(
    ("module", "rows", "col"),
    [
        ("silly_kicks.spadl.utils", _spadl_team_na_rows, "team_id"),
        ("silly_kicks.spadl.utils", _spadl_player_na_rows, "player_id"),
        ("silly_kicks.atomic.spadl.utils", _atomic_team_na_rows, "team_id"),
        ("silly_kicks.atomic.spadl.utils", _atomic_player_na_rows, "player_id"),
    ],
    ids=["spadl-team_id", "spadl-player_id", "atomic-team_id", "atomic-player_id"],
)
def test_add_pre_shot_gk_context_with_a_nullable_id_holding_na(module, rows, col):
    import importlib

    fn = importlib.import_module(module).add_pre_shot_gk_context
    frame, na_row = rows()
    nullable, oracle = _with_na(frame, col, na_row)
    got, want = fn(nullable)[_GK_OUT], fn(oracle)[_GK_OUT]
    pd.testing.assert_frame_equal(got.reset_index(drop=True), want.reset_index(drop=True))
    assert bool(want["gk_was_engaged"].any())  # non-vacuity: the window held the keeper


@pytest.mark.parametrize("compares_read_only", [True, False], ids=["no-copy branch", "copy branch"])
def test_id_compat_entries_give_the_same_answers_on_both_branches(monkeypatch, compares_read_only):
    # both branches of the floor gate give the same answers: the copy branch (pandas 2.1.1) changes no value, and the
    # no-copy branch passes the array through untouched
    from silly_kicks import _pandas_compat

    if compares_read_only and not _pandas_compat.PANDAS_COMPARES_READ_ONLY_OBJECT:
        pytest.skip("before pandas 2.2.1 the no-copy branch raises by design; the floor takes the copy branch")
    monkeypatch.setattr(_pandas_compat, "PANDAS_COMPARES_READ_ONLY_OBJECT", compares_read_only)
    ids, other = _read_only(["7", "8", "7"]), _read_only(["7", "9", "7"])
    assert ids_match(ids, "7").tolist() == [True, False, True]
    assert ids_equal(pd.Series(ids), pd.Series(other)).tolist() == [True, False, True]
    assert ids_isin(ids, ["8"]).tolist() == [False, True, False]
    assert not ids.flags.writeable
