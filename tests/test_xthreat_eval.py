import numpy as np
import pandas as pd
import pytest

from silly_kicks.typed_ids import to_typed_ids
from silly_kicks.xthreat import (
    GridSpec,
    compute_holdout_nll,
    compute_holdout_nll_per_group,
    holdout_split,
    singh_transition_matrix,
)
from tests._xthreat_helpers import _moves


def test_holdout_split_deterministic_and_disjoint():
    df = to_typed_ids(_moves(n_per_zone=10).assign(game_id=lambda d: d.action_id % 7))
    tr1, ho1 = holdout_split(df, holdout_fraction=0.3)
    _, ho2 = holdout_split(df, holdout_fraction=0.3)
    pd.testing.assert_frame_equal(ho1, ho2)  # deterministic
    assert set(tr1.game_id) & set(ho1.game_id) == set()  # game-level disjoint


def test_compute_holdout_nll_shape_guard():
    g = GridSpec(n_zones_x=6, n_zones_y=4)
    bad = np.zeros((10, 10))
    with pytest.raises(ValueError):
        compute_holdout_nll(bad, _moves(), grid=g)


def test_compute_holdout_nll_synthetic_truth():
    # NLL is lower for the matrix that generated the data than for a uniform matrix.
    g = GridSpec(n_zones_x=6, n_zones_y=4)
    df = _moves(n_per_zone=200)
    T = singh_transition_matrix(df, g)
    n = g.n_zones
    uniform = np.full((n, n), 1.0 / n)
    nll_fit = compute_holdout_nll(T, df, grid=g)
    nll_uniform = compute_holdout_nll(uniform, df, grid=g)
    assert nll_fit < nll_uniform


def test_per_group_returns_dict():
    g = GridSpec(n_zones_x=6, n_zones_y=4)
    df = to_typed_ids(_moves(n_per_zone=20).assign(game_id=lambda d: d.action_id % 3))
    T = singh_transition_matrix(df, g)
    out = compute_holdout_nll_per_group(T, df, grid=g, group_col="game_id")
    assert isinstance(out, dict) and len(out) == 3
    assert all(isinstance(v, float) for v in out.values())


def test_a_column_that_the_caller_names_is_text_and_may_be_a_category():
    df = to_typed_ids(_moves(n_per_zone=10).assign(game_id=lambda d: d.action_id % 7))
    grid = GridSpec(n_zones_x=6, n_zones_y=4)
    matrix = singh_transition_matrix(df, grid)
    season = pd.Series(np.where(df["game_id"] < "4", "25", "26"), index=df.index)

    def held(s):
        _, holdout = holdout_split(df.assign(season=s), holdout_fraction=0.3, key_cols=("season", "game_id"))
        return holdout.index.tolist()

    def by_season(s):
        return compute_holdout_nll_per_group(matrix, df.assign(season=s), grid=grid, group_col="season")

    category = season.astype("category").cat.add_categories("27")  # a season with no row
    assert 0 < len(held(season)) < len(df)
    assert held(category) == held(season)
    assert [*by_season(season)] == ["25", "26"]
    assert by_season(category) == by_season(season)
    for call in (held, by_season):
        with pytest.raises(TypeError, match="season is not text"):
            call(season.astype(int))


def test_a_named_period_may_be_a_number_or_its_text():
    df = to_typed_ids(_moves(n_per_zone=10).assign(game_id=lambda d: d.action_id % 7))
    grid = GridSpec(n_zones_x=6, n_zones_y=4)
    matrix, half = singh_transition_matrix(df, grid), pd.Series(np.arange(len(df)) % 2 + 1, index=df.index)

    def read(column, values):
        table = df.assign(**{column: values})
        _, holdout = holdout_split(table, holdout_fraction=0.3, key_cols=("game_id", column))
        return holdout.index.tolist(), compute_holdout_nll_per_group(matrix, table, grid=grid, group_col=column)

    expected = read("half", half.astype(str))
    assert 0 < len(expected[0]) < len(df) and [*expected[1]] == ["1", "2"]
    for values in (half, half.astype(str), half.astype("Int64")):
        assert read("period_id", values) == expected

    gap = pd.Series(np.arange(len(df)) % 5 == 0, index=df.index)  # a missing period leaves the key of the others
    expected = read("half", half.astype(str).mask(gap))
    assert 0 < len(expected[0]) < len(df) and [*expected[1]] == ["1", "2"]
    for values in (half.astype(object), half.astype(str), half.astype("Int64")):
        assert read("period_id", values.mask(gap)) == expected


def test_the_rows_with_no_match_are_one_match():
    df = to_typed_ids(_moves(n_per_zone=10).assign(game_id=lambda d: d.action_id % 7))
    none = df["game_id"] == "3"
    held = {
        tuple(holdout_split(df.assign(game_id=df["game_id"].mask(none, mark)), holdout_fraction=0.8)[1].index)
        for mark in (None, np.nan, pd.NA)
    }
    assert len(held) == 1
    assert none[list(*held)].sum() in (0, none.sum())
