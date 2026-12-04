"""Tests for the ``silly_kicks._frame_index`` row-group lookup seam (ADR-068)."""

import numpy as np
import pandas as pd

from silly_kicks._frame_index import group_rows


def _frames():
    return pd.DataFrame(
        {
            "game_id": pd.array([1, 1, 1, 2, 2], dtype="Int64"),
            "frame_id": pd.array([10, 10, 11, 10, 10], dtype="Int64"),
            "x": [0.0, 1.0, 2.0, 3.0, 4.0],
        }
    )


def test_single_key_lookup_matches_boolean_filter():
    df = _frames()
    g = group_rows(df, "frame_id")
    # dtype-agnostic key: Python int / str / numpy int all resolve the Int64 group
    for key in (10, "10", np.int64(10)):
        got = g.get(key)
        exp = df[df["frame_id"] == 10]
        pd.testing.assert_frame_equal(got, exp)


def test_multi_key_lookup_matches_boolean_filter():
    df = _frames()
    g = group_rows(df, ("game_id", "frame_id"))
    got = g.get(2, 10)
    exp = df[(df["game_id"] == 2) & (df["frame_id"] == 10)]
    pd.testing.assert_frame_equal(got, exp)


def test_missing_key_returns_empty_frame_not_keyerror():
    df = _frames()
    g = group_rows(df, "frame_id")
    out = g.get(999)  # absent
    assert out.empty
    assert list(out.columns) == list(df.columns)
    assert out.dtypes.equals(df.dtypes)


def test_positions_are_the_rows_of_get():
    df = _frames()
    g = group_rows(df, ("game_id", "frame_id"))
    assert g.positions(1, 10).tolist() == [0, 1]
    assert g.positions("2", 10.0).tolist() == [3, 4]  # dtype-agnostic, like get
    pd.testing.assert_frame_equal(g.frame.take(g.positions(1, 10)), g.get(1, 10))
    miss = g.positions(9, 99)
    assert miss.tolist() == [] and miss.dtype == np.intp


def test_canonical_key_is_the_listed_key():
    df = _frames()
    multi = group_rows(df, ("game_id", "frame_id"))
    assert multi.canonical_key("2", 10.0) in multi.keys()
    assert multi.canonical_key(2, 10) == multi.canonical_key("2", 10.0)
    single = group_rows(df, "frame_id")
    assert single.canonical_key(10.0) in single.keys()
    assert single.frame is df


def test_within_group_order_preserved():
    df = _frames()
    g = group_rows(df, "frame_id")
    # both games' frame_id==10 rows, in source order (x = 0.0, 1.0, 3.0, 4.0)
    assert g.get(10)["x"].tolist() == [0.0, 1.0, 3.0, 4.0]


def test_two_spellings_of_one_key_are_one_group_in_row_order():
    # S3 (ruling 1): int 366 and str "366" canonicalize equal, so they are one group: all its rows, in row order.
    df = pd.DataFrame({"k": pd.array([366, "x", "366", 366], dtype="object"), "x": [0.0, 1.0, 2.0, 3.0]})
    assert group_rows(df, "k").get(366)["x"].tolist() == [0.0, 2.0, 3.0]


def test_contains_single_and_multi_key():
    df = _frames()
    assert 10 in group_rows(df, "frame_id")
    assert 999 not in group_rows(df, "frame_id")
    g = group_rows(df, ("game_id", "frame_id"))
    assert (2, 10) in g  # multi-key membership: pass a tuple
    assert (2, 11) not in g


def test_keys_returns_canonical_keys_usable_in_get():
    df = _frames()
    # single-key: canonical scalars (Int64 -> str "10"/"11"); each round-trips through get()
    g = group_rows(df, "frame_id")
    assert set(g.keys()) == {"10", "11"}
    for k in g.keys():
        assert not g.get(k).empty
    # multi-key: canonical tuples, splattable into get() -> the same rows the boolean filter gives
    gm = group_rows(df, ("game_id", "frame_id"))
    assert set(gm.keys()) == {("1", "10"), ("1", "11"), ("2", "10")}
    got = gm.get(*("2", "10"))
    exp = df[(df["game_id"] == 2) & (df["frame_id"] == 10)]
    pd.testing.assert_frame_equal(got, exp)


def test_group_rows_category_key_is_observed_only_no_phantom_groups():
    """ADR-105 Task 6: a `category` key whose declared categories are WIDER than observed yields ONLY
    the observed groups (no phantom zero-row category keys) and emits no FutureWarning -- observed=True
    is pinned, so behaviour is deterministic across pandas majors (ADR-057). Defensive: ADR-103 made
    frame columns category, and id->category is a deferred retrain-cycle candidate."""
    import warnings

    from silly_kicks._frame_index import group_rows

    df = pd.DataFrame({"k": pd.Categorical(["a", "a", "b"], categories=["a", "b", "z"]), "v": [1, 2, 3]})
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        g = group_rows(df, "k")
    assert set(g._indices) == {"a", "b"}  # NOT "z" -- the zero-row category is not a phantom group
    assert g.get("z").empty  # a genuinely-absent key still misses (empty frame)
    assert len(g.get("a")) == 2


def test_positions_are_the_rows_get_takes():
    """Refit 4.144.0: `positions` gives the row positions `get` takes -- in row order -- and an empty array
    on a miss, so a caller can slice its own column arrays instead of building a frame per lookup."""
    df = pd.DataFrame({"p": [1, 1, 2, 1], "f": [5, 6, 5, 5], "x": [0.1, 0.2, 0.3, 0.4]})
    g = group_rows(df, ("p", "f"))
    pos = g.positions(1, 5)
    assert pos.dtype == np.intp and pos.tolist() == [0, 3]
    pd.testing.assert_frame_equal(df.take(pos), g.get(1, 5))
    assert g.positions(9, 9).tolist() == []
    assert group_rows(df, "p").positions(2).tolist() == [2]
