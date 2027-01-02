"""The rule of the visibility bars (spec 8.2) on made rows: each part has a case that a rule without it gets wrong."""

from __future__ import annotations

from contextlib import nullcontext

import numpy as np
import pandas as pd
import pytest

from scripts._coordination_bars import (
    DECILES,
    decile_of,
    derive_bars,
    ends_of,
    error_interval,
    half_width,
    judge,
    judge_all,
    measured_error,
    spread,
)
from scripts._coordination_derivation import _construct_str, unit_weights
from scripts._coordination_reliability import CONSTRUCT_KEY_COLS, reliability_scored_columns
from silly_kicks.coordination import DEFAULT_PAIRS, CoordinationParams

_SHARES = np.repeat([d + 0.05 for d in DECILES], 60)  # 60 rows in the middle of each decile
_BIN, _LENGTH, _ANGLE = "coord_rp_hist_bin_p000", "coord_rsi_mean_m", "coord_rp_mean_deg"


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(7)


def _rows(value, camera, share=lambda m: _SHARES, matches=7) -> pd.DataFrame:
    """``value(share, match)`` and ``camera(value, share, match)`` of each match, as D1's occlusion pass writes them."""
    parts = []
    for m in range(matches):
        s = share(m)
        v = value(s, m)
        parts.append(pd.DataFrame({"match_id": str(m), "share": s, "value": v, "value_camera": camera(v, s, m)}))
    return pd.concat(parts, ignore_index=True)


def _normal(rng, mean=1.0):
    return lambda s, m: rng.normal(mean * m, 1.0, len(s))


def _noise(rng, sd):
    return lambda v, s, m: v + rng.normal(0, sd, len(v))


def _judge(rows: pd.DataFrame, column: str = _LENGTH, kind: str = "linear") -> dict:
    return judge(rows, column, kind)


def test_the_bar_is_the_lower_edge_of_the_lowest_decile_that_passes(rng):
    assert _judge(_rows(_normal(rng), _noise(rng, 0.05)))["bar"] == 0.0
    split = _judge(_rows(_normal(rng), lambda v, s, m: v + rng.normal(0, 1, len(v)) * np.where(s < 0.6, 9.0, 0.1)))
    assert (split["bar"], split["cause"]) == (0.6, None)
    # the gate lets a share equal to the bar through, so that row stands in the decile above the bar
    at = _rows(
        _normal(rng),
        lambda v, s, m: v + rng.normal(0, 1, len(v)) * np.where(s == 0.7, 9.0, 0.05),
        share=lambda m: np.r_[_SHARES, np.full(200, 0.7)],
    )
    assert _judge(at)["bar"] == 0.8
    for edge in DECILES:
        share = np.array([edge, np.nextafter(edge, 0), 1.0])
        assert ((share >= edge) == (np.array(DECILES)[decile_of(share)] >= edge)).all()


def test_the_interval_of_an_error_draws_whole_matches(rng):
    """Seven matches with the errors 1 to 7: the middle of a draw is 1 in 1.0% of the draws and at most 2 in 12%."""
    match, error = np.repeat(np.arange(7), 60), np.repeat(np.arange(1.0, 8.0), 60)
    assert error_interval(error, match) == [2.0, 6.0]
    # a match with more rows weighs the same, and the order of the rows changes nothing
    more = np.r_[match, np.full(600, 6)], np.r_[error, np.full(600, 7.0)]
    turn = rng.permutation(len(more[0]))
    assert error_interval(more[1], more[0]) == error_interval(more[1][turn], more[0][turn]) == [2.0, 6.0]
    row = _judge(_rows(_normal(rng), _noise(rng, 0.05)))["rows"]["0.9"]
    assert row["interval"][0] <= row["error"] <= row["interval"][1]


def test_a_row_that_rests_at_an_end_of_its_range_proves_nothing(rng):
    def zeros(s, m):
        return np.where(rng.random(len(s)) < 0.8, 0.0, rng.uniform(0.2, 0.8, len(s)))

    wild = _judge(_rows(zeros, lambda v, s, m: np.where(v == 0.0, 0.0, rng.uniform(0, 1, len(v)))), _BIN)
    assert (wild["bar"], wild["cause"]) == (1.0, "error of a row")  # the plain median error is 0 there
    empty = _judge(_rows(lambda s, m: np.zeros(len(s)), lambda v, s, m: v), _BIN)
    assert (empty["bar"], empty["cause"]) == (1.0, "too few matches")

    # two resting values of 40% each: neither holds half of the rows; a rest that the camera moves stays in the test
    def two(s, m):
        return rng.choice([0.0, 1.0, 0.5], len(s), p=[0.4, 0.4, 0.2])

    moved = _judge(_rows(two, lambda v, s, m: np.where(rng.random(len(v)) < 0.3, 1.0 - v, v)), _BIN)
    assert moved["cause"] in ("error of a row", "resting value")
    # a resting value that the range does not name is no estimate, and an exact camera on a count is one
    five = _judge(_rows(lambda s, m: np.where(rng.random(len(s)) < 0.8, 5.0, 1.0), lambda v, s, m: v))
    assert (five["bar"], five["cause"]) == (1.0, "resting value")
    count = _judge(_rows(lambda s, m: rng.integers(1, 12, len(s)) / 12, lambda v, s, m: v), _BIN)
    assert count["bar"] == 0.0


def test_no_guess_that_does_not_know_the_row_passes(rng):
    tail = _judge(_rows(lambda s, m: rng.standard_t(1.5, len(s)), lambda v, s, m: np.full(len(v), np.median(v))))
    skewed = _judge(_rows(lambda s, m: rng.exponential(1.0, len(s)), lambda v, s, m: np.full(len(v), np.log(2) / 2)))
    even = _judge(_rows(lambda s, m: rng.uniform(0, 1, len(s)), _noise(rng, 0.165 / 0.6745)))
    assert {r["cause"] for r in (tail, skewed, even)} == {"error of a row"}
    v = rng.normal(0, 2, 4001)
    for draw in (v, np.exp(v), np.maximum(v, 0.0)):
        best = min(np.median(np.abs(draw - guess)) for guess in np.quantile(draw, np.linspace(0, 1, 201)))
        assert best >= half_width(draw, np.ones(4001), "linear") - 1e-12
    wide = rng.normal(0, 2, 200_000)
    assert spread(wide, np.ones(200_000), "linear") == pytest.approx(2.0, rel=0.02)  # equal to the SD for a normal one


def test_a_decile_is_judged_against_its_own_spread(rng):
    # rows of the upper half differ by 0.1, those of the lower by 5: an error of 0.5 must not pass for the upper ones
    rows = _rows(lambda s, m: rng.normal(0, 1, len(s)) * np.where(s > 0.5, 0.1, 5.0), _noise(rng, 0.5))
    assert _judge(rows)["cause"] == "error of a row"


def test_a_bias_that_a_row_hides_is_seen_in_the_match_means(rng):
    near = _judge(_rows(_normal(rng, 0.1), lambda v, s, m: v + 0.4))
    assert (near["bar"], near["cause"]) == (1.0, "error of a mean")
    assert _judge(_rows(_normal(rng, 1.0), lambda v, s, m: v + 0.4))["bar"] == 0.0  # small beside far match means
    top = _judge(_rows(_normal(rng, 0.1), lambda v, s, m: v + np.where(s > 0.9, 0.4, 0.0)))
    assert (top["bar"], top["cause"]) == (1.0, "error of a mean")  # a lower bar that thins the bias opens nothing
    # the same size at the top with both signs is no bias, so it closes no lower bar
    sides = _judge(_rows(_normal(rng, 0.1), lambda v, s, m: v + np.where(s > 0.9, 0.4 * (-1) ** m, 0.0)))
    assert sides["bar"] < 0.9


def test_too_few_matches_give_no_estimate(rng):
    def without(decile, keep):
        return lambda m: _SHARES[(np.abs(_SHARES - decile - 0.05) > 0.04) | (m < keep)]

    assert _judge(_rows(_normal(rng), _noise(rng, 0.05), without(0.6, 4)))["bar"] == 0.7
    assert _judge(_rows(_normal(rng), _noise(rng, 0.05), without(0.9, 4)))["cause"] == "too few matches"
    assert _judge(_rows(_normal(rng), _noise(rng, 0.05), without(0.9, 0)))["cause"] == "no row above a share"
    few = _rows(_normal(rng), _noise(rng, 0.05), lambda m: _SHARES if m >= 3 else np.array([0.95, 0.85, 0.75]))
    assert _judge(few)["bar"] == 1.0  # a mean of three rows is no match mean
    fixed = rng.permutation(np.linspace(-1, 1, 600))
    same = _rows(lambda s, m: fixed, _noise(rng, 0.05))
    assert _judge(same)["cause"] == "no measure"  # the matches do not differ at all


def test_an_angle_is_judged_the_short_way_round(rng):
    def near_180(s, m):
        return (rng.normal(180, 40, len(s)) + 180) % 360 - 180

    exact = _rows(near_180, lambda v, s, m: (v + rng.normal(0, 5, len(v)) + 180) % 360 - 180)
    assert all(d["error"] <= d["limit"] for d in _judge(exact, _ANGLE, "circular")["rows"].values())
    guess = _rows(lambda s, m: rng.uniform(-180, 180, len(s)), lambda v, s, m: rng.uniform(-180, 180, len(v)))
    judged = _judge(guess, _ANGLE, "circular")
    assert judged["cause"] == "error of a row" and all(d["limit"] < 67 for d in judged["rows"].values())


def test_rows_that_the_camera_cannot_judge_leave_the_test_of_a_row(rng):
    # each player seen: the error is 0 by construction, so half of the top decile must not hide the other half
    seen = _rows(
        _normal(rng),
        lambda v, s, m: v + np.where(s >= 1.0, 0.0, rng.normal(0, 3, len(v))),
        share=lambda m: np.where((_SHARES > 0.9) & (np.arange(600) % 2 == 0), 1.0, _SHARES),
    )
    assert _judge(seen)["cause"] == "error of a row"
    gone = _rows(_normal(rng), lambda v, s, m: np.where(rng.random(len(v)) < 0.4, np.nan, v))
    assert _judge(gone)["bar"] == 0.0 and _judge(gone)["rows"]["0.9"]["rows"] < 0.7 * 7 * 60


def test_each_scored_column_has_one_range():
    from scripts._coordination_derivation import _TABLE_KEYS, _column_family
    from scripts._coordination_reliability import CONSTRUCT_KEY_COLS, reliability_scored_columns

    columns = {c for t in CONSTRUCT_KEY_COLS if t in _TABLE_KEYS for c in reliability_scored_columns(t)}
    drawn = ("_excess", "_percentile", "_surrogate_mean")  # no value where D1 draws no surrogates
    judged = sorted(c for c in columns if _column_family(c) and not c.endswith(drawn))
    assert len(judged) > 30 and all(isinstance(ends_of(c), tuple) for c in judged)
    with pytest.raises(ValueError, match="coord_no_metric"):
        ends_of("coord_no_metric")


def _planted(rng) -> pd.DataFrame:
    """The stretch index: x passes at each share, but only five matches have rows below 0.5; y passes nowhere."""
    x = _rows(_normal(rng), _noise(rng, 0.05), lambda m: _SHARES[(m < 5) | (_SHARES > 0.5)])
    x, y = (
        r.assign(construct=f"column={_LENGTH}|axis={a}")
        for a, r in (("x", x), ("y", _rows(_normal(rng), _noise(rng, 9))))
    )
    return pd.concat([x, y]).assign(family="rsi", column=_LENGTH, kind="linear")


def test_the_bar_of_a_construct_is_the_highest_with_one_match_out(rng):
    bars = derive_bars(_planted(rng))
    x, y = (bars[f"column={_LENGTH}|axis={a}"] for a in "xy")
    assert (x["one_match_out"], x["bar"]) == ([0.0, 0.5], 0.5)  # four matches give no estimate
    assert (y["bar"], y["cause"]) == (1.0, "error of a row")
    CoordinationParams(min_observed_fraction_by_construct={name: r["bar"] for name, r in bars.items()})  # its own names


def test_the_library_takes_each_name_that_the_camera_test_writes_and_no_other():
    """A name that the library refuses stops the run after the camera test. A metric with no range has no bar."""
    pairs = {(p.level, p.signal_a, p.signal_b, p.axis) for p in DEFAULT_PAIRS}
    keys = {"pair": pairs, **{table: {("x",), ("y",)} for table in ("cluster_team", "team_sync", "rsi")}}
    taken = {True: 0, False: 0}
    for table, rows in keys.items():
        for column in reliability_scored_columns(table):
            try:
                judged = isinstance(ends_of(column), tuple)
            except ValueError:
                judged = False
            for key in rows:
                bars = {_construct_str(column, list(CONSTRUCT_KEY_COLS[table]), key): 0.5}
                with nullcontext() if judged else pytest.raises(ValueError, match="no metric has the name"):
                    CoordinationParams(min_observed_fraction_by_construct=bars)
                taken[judged] += 1
    assert min(taken.values()) > 0


def test_each_match_has_the_same_weight(rng):
    from scripts._coordination_bars import match_weights

    match = rng.integers(0, 7, 500)
    np.testing.assert_allclose(
        match_weights(match), unit_weights(np.full(500, "x"), match, provider_neutral=False), rtol=1e-12
    )


# --------------------------------------------------------------------------- the table of the measured error
def _measured(rows: pd.DataFrame, bar: float | None = None, column: str = _LENGTH, kind: str = "linear") -> dict:
    """The entry of one construct of possessions; ``bar`` in the place of the one that the rows give."""
    rows = (
        pd.DataFrame(
            {"window_kind": "possession", "family": "f", "construct": "c", "column": column, "kind": kind}, rows.index
        ).join(rows)
        if "window_kind" not in rows
        else rows
    )
    bars = judge_all(rows) if bar is None else {"c": {"bar": bar}}
    return measured_error(rows, bars)["c"]


def test_possessions_and_halves_have_numbers_of_their_own(rng):
    share = np.full(400, 0.85)
    rows = _rows(_normal(rng), lambda v, s, m: v + np.where(np.arange(len(v)) < 200, 0.2, 0.6), share=lambda m: share)
    kinds = np.tile(np.repeat(["possession", "period"], 200), 7)
    rows = rows.assign(window_kind=kinds, family="f", construct="c", column=_LENGTH, kind="linear")
    cells = _measured(rows)["cells"]
    assert {at: round(cell["error"], 6) for at, cell in cells.items()} == {"0.8": 0.2, "halves": 0.6}
    assert all((c["rows"], c["matches"]) == (1400, 7) and c["spread"] > 0.8 for c in cells.values())


def test_the_signed_error_counts_from_the_bar_up(rng):
    moved = _rows(_normal(rng), lambda v, s, m: v + np.where(s < 0.6, -5.0, 0.4))
    assert _measured(moved)["signed"] == pytest.approx(0.4)
    assert _measured(moved, bar=1.0)["signed"] is None
    turned = _rows(lambda s, m: 179.0 + rng.normal(0, 1, len(s)), lambda v, s, m: (v + 6.0 + 180.0) % 360.0 - 180.0)
    assert _measured(turned, bar=0.5, column=_ANGLE, kind="circular")["signed"] == pytest.approx(6.0)


def test_a_resting_value_is_counted_and_not_judged():
    value = np.tile([0.0, 0.0, 0.0, 0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], 6)
    camera = np.tile([0.0, 0.0, 0.0, 0.3, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], 6)
    got = _measured(_rows(lambda s, m: value, lambda v, s, m: camera, share=lambda m: np.full(60, 0.95)), column=_BIN)
    for part in (got, got["cells"]["0.9"]):
        assert (round(part["rest"], 6), round(part["rest_agreed"], 6)) == (0.4, 0.75)
    assert got["cells"]["0.9"]["rows"] == 7 * 42  # the 18 rows of a match that rest in both are not judged


def test_the_sign_is_right_in_three_of_four():
    value, camera = np.tile([1.0, 2.0, -1.0, -2.0, 0.0], 12), np.tile([1.5, 2.0, -0.5, 0.1, 3.0], 12)
    rows = _rows(lambda s, m: value, lambda v, s, m: camera, share=lambda m: np.full(60, 0.95))
    assert _measured(rows, bar=0.9)["sign_right"] == 0.75
    assert "sign_right" not in _measured(rows, bar=0.9, column="coord_team_sync_pearson_r")
    whole = rows.assign(share=1.0)  # no hidden player: the camera is right by construction
    assert "sign_right" not in _measured(whole, bar=0.9)
