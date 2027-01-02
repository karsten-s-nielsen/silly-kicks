"""Orchestrator compute_team_kpis (TF-52 Task 6): assembly, census, purity, order, companions."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from silly_kicks.team_metrics import (
    TEAM_KPI_COLUMNS,
    TEAM_KPI_METRIC_COLUMNS,
    CounterpressWindow,
    OpenFigure,
    TeamKpiParams,
    _compute,
    compute_team_kpis,
)
from silly_kicks.typed_ids import to_typed_ids
from tests._perf_structural import call_counter
from tests.invariants._no_time import MS
from tests.invariants._no_time import actions as _made
from tests.team_metrics._helpers import INTERCEPTION, PASS, SHOT
from tests.team_metrics._helpers import make_actions as _make_actions


def made(*rows: str) -> pd.DataFrame:
    return to_typed_ids(_made(*rows))


def make_actions(records: list[dict], game_id=1) -> pd.DataFrame:
    return to_typed_ids(_make_actions(records, game_id=game_id))


def _two_team_fixture(game_id=1):
    return make_actions(
        [
            {"team_id": 10, "type_id": PASS, "time_seconds": 0.0, "start_x": 30.0},
            {"team_id": 10, "type_id": PASS, "time_seconds": 4.0, "start_x": 75.0},
            {"team_id": 10, "type_id": SHOT, "time_seconds": 5.0, "start_x": 95.0, "xg": 0.30},
            {"team_id": 20, "type_id": PASS, "time_seconds": 8.0, "start_x": 50.0},
            {"team_id": 20, "type_id": PASS, "time_seconds": 10.0, "start_x": 50.0},
            {"team_id": 10, "type_id": INTERCEPTION, "time_seconds": 12.0, "start_x": 40.0},
            {"team_id": 10, "type_id": PASS, "time_seconds": 14.0, "start_x": 45.0},
        ],
        game_id=game_id,
    )


def test_two_rows_raw_ids_and_conservation():
    samples, report = compute_team_kpis(_two_team_fixture(), xg_column="xg")
    assert len(samples) == 2
    assert set(samples["team_id"]) == {"10", "20"}
    assert list(samples.columns) == list(TEAM_KPI_COLUMNS)
    assert report.n_matches_scored + report.n_matches_excluded_not_two_teams == report.n_matches_in
    assert report.n_shots_with_xg + report.n_shots_null_xg == report.n_shots
    assert report.n_matches_scored == 1 and report.n_matches_in == 1


def test_not_two_teams_excluded_and_counted():
    # game 1 valid (2 teams); game 2 has only one team -> excluded + counted; game 1 still scored.
    good = _two_team_fixture(game_id=1)
    solo = make_actions(
        [
            {"team_id": 30, "type_id": PASS, "time_seconds": 0.0, "start_x": 50.0},
            {"team_id": 30, "type_id": PASS, "time_seconds": 2.0, "start_x": 50.0},
        ],
        game_id=2,
    )
    samples, report = compute_team_kpis(pd.concat([good, solo], ignore_index=True))
    assert report.n_matches_in == 2
    assert report.n_matches_scored == 1
    assert report.n_matches_excluded_not_two_teams == 1
    assert set(samples["game_id"]) == {"1"}  # only the 2-team game is scored


def test_the_rows_with_no_match_are_one_match_in_the_report():
    actions = pd.concat([_two_team_fixture()] * 2, ignore_index=True)
    actions.loc[7:, "game_id"] = pd.Series([None, np.nan, pd.NA, None, np.nan, pd.NA, None], range(7, 14), dtype=object)
    assert len({repr(mark) for mark in actions["game_id"]}) == 4
    _, report = compute_team_kpis(actions)
    assert (report.n_matches_in, report.n_matches_scored, report.n_matches_excluded_not_two_teams) == (2, 1, 1)


def test_purity_input_unmutated():
    actions = _two_team_fixture()
    snapshot = actions.copy(deep=True)
    compute_team_kpis(actions, xg_column="xg")
    pd.testing.assert_frame_equal(actions, snapshot)


def test_order_insensitivity():
    actions = _two_team_fixture()
    permuted = actions.iloc[::-1].reset_index(drop=True)
    s1, _ = compute_team_kpis(actions, xg_column="xg")
    s2, _ = compute_team_kpis(permuted, xg_column="xg")
    s1 = s1.sort_values(["game_id", "team_id"]).reset_index(drop=True)
    s2 = s2.sort_values(["game_id", "team_id"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(s1, s2)


def test_no_xg_column_high_opp_nan_else_unchanged():
    fx = _two_team_fixture()
    with_xg, _ = compute_team_kpis(fx, xg_column="xg")
    no_xg, report = compute_team_kpis(fx, xg_column=None)
    assert no_xg.set_index("team_id").loc["10", "high_opportunity_shots"] is pd.NA
    assert no_xg.set_index("team_id").loc["10", "high_opportunity_shots_post_recovery"] is pd.NA
    # a non-xG KPI is identical with and without the xg column
    a = with_xg.sort_values("team_id").reset_index(drop=True)
    b = no_xg.sort_values("team_id").reset_index(drop=True)
    pd.testing.assert_series_equal(a["ppda"], b["ppda"])
    # census: no xG column -> no shots counted as with-xg
    assert report.n_shots_with_xg == 0


def test_within_ns_companion():
    # team 10 recovers at t=2; the transition-output block (final-third entries, box touches, shots)
    # is re-computed inside the 10s window. Each event has a within-window twin and an outside-window
    # twin, so every companion is exactly half its full-match value.
    fx = make_actions(
        [
            {"team_id": 20, "type_id": PASS, "time_seconds": 0.0, "start_x": 50.0},
            {"team_id": 10, "type_id": INTERCEPTION, "time_seconds": 2.0, "start_x": 40.0},  # recovery
            {"team_id": 10, "type_id": PASS, "time_seconds": 3.0, "start_x": 50.0, "end_x": 80.0},  # entry, in
            {"team_id": 10, "type_id": SHOT, "time_seconds": 4.0, "start_x": 75.0},  # shot (not box), in
            {"team_id": 10, "type_id": PASS, "time_seconds": 5.0, "start_x": 90.0},  # box, in
            {"team_id": 10, "type_id": PASS, "time_seconds": 20.0, "start_x": 90.0},  # box, out
            {"team_id": 10, "type_id": SHOT, "time_seconds": 21.0, "start_x": 75.0},  # shot, out
            {"team_id": 10, "type_id": PASS, "time_seconds": 22.0, "start_x": 50.0, "end_x": 80.0},  # entry, out
        ]
    )
    samples, _ = compute_team_kpis(fx)
    # 2-arg .loc[team, col] returns a scalar (typed Any) -- keeps the comparison out of pyright's
    # `Series[bool]` inference that a Series-row `r["col"] == n` triggers.
    r = samples.set_index("team_id")
    # full-match counts (both twins)
    assert r.loc["10", "final_third_entries"] == 2
    assert r.loc["10", "box_touches"] == 2
    assert r.loc["10", "shots"] == 2
    # each companion captures only the in-window twin -> half the full value (differs, per spec 4.5)
    assert r.loc["10", "final_third_entries_post_recovery"] == 1
    assert r.loc["10", "box_touches_post_recovery"] == 1
    assert r.loc["10", "shots_post_recovery"] == 1


def test_empty_actions():
    empty = make_actions([{"team_id": 10, "type_id": PASS, "time_seconds": 0.0, "start_x": 50.0}]).iloc[:0]
    samples, report = compute_team_kpis(empty)
    assert len(samples) == 0
    assert list(samples.columns) == list(TEAM_KPI_COLUMNS)
    assert report.n_matches_in == 0


# --- The figures of a match beside an action with no time: the value, its mark and its range ---

#: A possession ends after 1 s without an action, so a made gap of 3 s holds each kind of place.
_QUICK = TeamKpiParams(possession_max_gap_seconds=1.0)


def _swept(table: pd.DataFrame, places, params: TeamKpiParams = _QUICK) -> pd.DataFrame:
    """The figures of a made match with its actions with no time at each of these places, by the place and the team."""
    given, tables = table["time_seconds"].to_numpy(dtype="float64"), []
    for k, place in enumerate(places):
        times = given.copy()
        times[np.isnan(given)] = place
        tables.append(table.assign(game_id=str(k), time_seconds=times))
    parts = [
        compute_team_kpis(pd.concat(tables[k : k + 100], ignore_index=True), xg_column="xg", params=params)[0]
        for k in range(0, len(tables), 100)
    ]
    return pd.concat(parts).set_index(["game_id", "team_id"])[TEAM_KPI_METRIC_COLUMNS]


def _fine(low: float, high: float) -> list[float]:
    """Each 10 ms from ``low`` to ``high``, and 1 ms to each side of each half second. The rows of the tables below
    stand on half seconds, so each limit falls on one, and the sweep holds each place of the range."""
    steps = [k / 100 for k in range(round(low * 100), round(high * 100) + 1)]
    halves = [k / 2 + side for k in range(round(low * 2), round(high * 2) + 1) for side in (-MS, MS)]
    return sorted({*steps, *(second for second in halves if low <= second <= high)})


def _ranges(table: pd.DataFrame, params: TeamKpiParams = _QUICK) -> dict[tuple, OpenFigure]:
    _, report = compute_team_kpis(table, xg_column="xg", params=params, with_range=True)
    return {(o.team_id, o.figure): o for o in report.open_figures or ()}


def _not_as_the_sweep(ranges: dict[tuple, OpenFigure], swept: pd.DataFrame) -> list[str]:
    """The figures whose range is not that of the sweep. A count is equal; another figure can end inside the sweep by
    0.01 % of its value, and never outside it. A figure with no value at some place has the same mark in both."""
    out = []
    for figure, team in itertools.product(swept.columns, swept.index.unique("team_id")):
        values = swept[figure].xs(team, level="team_id").astype("float64")
        low, high, missing = values.min(), values.max(), values.isna().any()
        if not (high - low > 1e-9 or (missing and low == low)):
            out += [f"{team} {figure}: not open"] if (team, figure) in ranges else []
            continue
        got = ranges.get((team, figure))
        inside = 0.0 if TEAM_KPI_COLUMNS[figure] == "Int64" else 1e-4
        if got is None or got.can_be_missing != missing:
            out.append(f"{team} {figure}: {got}, and the sweep gives {low} to {high}, missing {missing}")
        elif not (-1e-9 <= got.lowest - low <= inside * abs(low) and -1e-9 <= high - got.highest <= inside * abs(high)):
            out.append(f"{team} {figure}: {got}, and the sweep gives {low} to {high}")
    return out


def test_a_figure_stands_with_the_action_in_the_middle_of_its_range():
    """The third pass has no time: 0.5 to 3.5 s, so 2.0 s in the middle. There it is a possession of its own, because
    1.5 s lie on each side. Team 1 holds the ball for 0.5 + 0 + 0.5 s with 4 passes, and it loses it at 0.5 and 2 s."""
    table = made("1 pass 0", "1 pass 0.5", "1 pass ?", "2 pass 3.5", "2 pass 4", "1 tackle 4.5", "1 pass 5")
    before = table.copy(deep=True)
    samples, report = compute_team_kpis(table, xg_column="xg", params=_QUICK)
    figures = ["pass_tempo", "time_to_recovery_s", "time_to_defensive_action_s"]
    assert samples.set_index("team_id").loc[["1"], figures].to_numpy().tolist() == [[240.0, 2.5, 3.25]]
    assert samples["n_open_spells"].tolist() == [2, 2]  # the first one, which can hold the pass, and that of the pass
    assert report.open_figures is None
    pd.testing.assert_frame_equal(table, before)


def test_the_range_of_a_figure_beside_one_action_with_no_time():
    """The table of the test above. From 0.5 s to just before 1.5 s the pass is in the first possession."""
    table = made("1 pass 0", "1 pass 0.5", "1 pass ?", "2 pass 3.5", "2 pass 4", "1 tackle 4.5", "1 pass 5")
    ranges = _ranges(table)
    by_hand = {
        "pass_tempo": (4 / (1.999 / 60), 240.0),
        "time_to_recovery_s": (1.0, 4.0),
        "time_to_defensive_action_s": (2.5, 4.0),
        "buildup_stayed_phase_one": (0.0, 1.0),
    }
    for figure, (low, high) in by_hand.items():
        got = ranges["1", figure]
        assert (got.game_id, got.lowest, got.highest) == ("1", pytest.approx(low), pytest.approx(high))
    assert _not_as_the_sweep(ranges, _swept(table, _fine(0.5, 3.5))) == []


@pytest.mark.slow
def test_the_range_holds_two_actions_in_one_gap():
    """The lowest tempo of team 1 needs the first of the two at 22.999 s and the second at 29.998 s, just inside the
    7 s after which a possession ends. Fails when the search has no place for the distance of the two."""
    kinds = "clearance pass foul clearance interception shot tackle throw_in clearance pass".split()
    teams, seconds = (2, 1, 1, 1, 1, 1, 2, 1, 2, 2), (2, 6, 10, 16, "?", "?", 43, 49, 53, 54)
    at = (53, 84, 11, 26, 12, 36, 37, 20, 13, 94)
    rows = [f"{a} {b} {c} at={x},34" for a, b, c, x in zip(teams, kinds, seconds, at, strict=True)]
    table, params = made(*rows), TeamKpiParams()
    ranges = _ranges(table, params)
    assert ranges["1", "pass_tempo"].lowest == pytest.approx(60 / 23.998)
    far = [limit + side for limit in (0, 5, 7, 10) for side in (-MS, 0.0, MS)]
    whole = [float(second) for second in range(16, 44)]
    pairs = {(u, v) for u in whole for v in whole} | {(u, u + d) for u in whole for d in far}
    swept = _swept(table, sorted({(round(u, 3), round(v, 3)) for u, v in pairs if 16 <= u <= v <= 43}), params)
    outside = []
    for figure, team in itertools.product(swept.columns, ("1", "2")):
        values = swept[figure].xs(team, level="team_id").astype("float64").dropna()
        if values.empty:
            continue
        low, high, one = values.min(), values.max(), float(values.iloc[0])
        got = ranges.get((team, figure), OpenFigure("1", team, figure, one, one, False))
        if got.lowest > low + 1e-4 * abs(low) or got.highest < high - 1e-4 * abs(high):
            outside.append(f"{team} {figure}: {got}, and the sweep gives {low} to {high}")
    assert outside == []


def test_a_second_action_on_the_second_of_the_first_and_directly_after_it():
    """Team 1 has the ball to the free kick, the first action with no time; its tackle is the second one. The time to a
    defensive action counts from a loss to the first such action after it. Both at 2 s: the tackle at 6 s is the first
    one, 4 s after each loss. At 3.999 and 4 s: 1 ms after the one loss and 2 s after the other."""
    table = made("1 pass 0", "1 pass 1", "1 foul 2", "2 freekick_short ?", "1 tackle ?", "2 pass 4", "1 tackle 6")
    got = _ranges(table, TeamKpiParams())["1", "time_to_defensive_action_s"]
    assert (got.lowest, got.highest, got.can_be_missing) == (pytest.approx(1.0005), pytest.approx(4.0), False)


def test_a_rate_of_a_team_whose_whole_time_hangs_on_the_action():
    """Team 2 has the ball from 2 s to its pass with no time: 0 to 2 s. With 0 s there is no tempo."""
    table = made("1 pass 0", "1 pass 1", "2 pass 2", "2 pass ?", "1 pass 4", "1 pass 5")
    got = _ranges(table, TeamKpiParams())["2", "pass_tempo"]
    assert (got.lowest, got.can_be_missing) == (pytest.approx(60.0), True)


_LIMITS = {
    #: 5 s after the first pass and 5 s before the last one: both regains are quick ones on that second alone.
    "two limits on one second": (
        ("2 pass 0", "1 tackle 4", "2 pass ?", "1 tackle 7", "2 pass 10"),
        (4, 7),
        ("2", "counterpress_regains", 1.0, 2.0, False),
    ),
    #: The possession is 5 s long at the end of the range alone.
    "a limit on an end of the range": (
        ("1 pass 0", "1 pass 3", "1 pass ?", "2 pass 5", "2 pass 6"),
        (3, 5),
        ("1", "possessions_retained_after_ns_pct", 0.0, 1.0, False),
    ),
    #: On the second of the loss, the tackle is no action after it.
    "no value at one place": (
        ("1 pass 0", "1 foul 1", "2 freekick_short 2", "1 tackle ?", "2 pass 4"),
        (2, 4),
        ("1", "time_to_defensive_action_s", 0.001, 2.0, True),
    ),
}


@pytest.mark.parametrize("case", list(_LIMITS))
def test_the_range_reads_each_limit_itself(case):
    rows, ends, (team, figure, low, high, missing) = _LIMITS[case]
    table, params = made(*rows), TeamKpiParams()
    ranges = _ranges(table, params)
    got = ranges[team, figure]
    assert (got.lowest, got.highest, got.can_be_missing) == (pytest.approx(low), pytest.approx(high), missing)
    assert _not_as_the_sweep(ranges, _swept(table, _fine(*ends), params)) == []


_GAPS = {
    #: The mean of three times to a recovery.
    "three gaps and a mean": (
        "1 pass 0,2 pass 1,1 pass ?,1 pass 2,2 pass 2.5,1 pass ?,1 pass 3.5,2 pass 4,1 pass ?,1 pass 5".split(","),
        ((1, 2), (2.5, 3.5), (4, 5)),
        ("1", "time_to_recovery_s", 2 / 3, 5 / 3),
    ),
    #: One possession of team 1, which each of the two can cut.
    "two gaps in one possession and a count": (
        ("2 pass 0", "1 pass 0.5", "1 pass ?", "1 pass 2", "1 pass ?", "1 pass 3.5", "2 pass 4"),
        ((0.5, 2), (2, 3.5)),
        ("1", "buildup_stayed_phase_one", 0.0, 2.0),
    ),
}


@pytest.mark.parametrize("case", list(_GAPS))
def test_each_value_of_the_range_is_a_possible_one(case):
    """With an action in more than one gap the range can be narrower than the sweep, and it holds no value that no table
    gives."""
    rows, gaps, (team, figure, low, high) = _GAPS[case]
    table = made(*rows)
    own = []
    for a, b in gaps:
        halves = [k / 2 + side for k in range(round(a * 2), round(b * 2) + 1) for side in (-MS, 0.0, MS)]
        own.append([second for second in (*halves, (a + b) / 2) if a <= second <= b])
    ranges, swept = _ranges(table), _swept(table, sorted(set(itertools.product(*own))))
    assert (ranges[team, figure].lowest, ranges[team, figure].highest) == (pytest.approx(low), pytest.approx(high))
    for (one, name), got in ranges.items():
        values = swept[name].xs(one, level="team_id").astype("float64").to_numpy()
        assert np.isclose(values, got.lowest, rtol=1e-9).any() and np.isclose(values, got.highest, rtol=1e-9).any()


def test_a_count_that_needs_a_place_in_each_of_two_gaps_is_no_open_figure():
    """The price that the docstring names. The search moves one gap at a time, with the other in its middle. With the
    foul at 4 s and the shot at 34 s team 1 wins the ball in the half of team 2 after its build-up."""
    kinds = ("2 freekick_short 1", "1 tackle 4", "2 foul ?", "2 foul 14", "1 pass 27", "1 shot ?", "1 pass 37")
    at = (53, 32, 56, 23, 39, 74, 52, 42)
    table = made(*(f"{row} at={x},34" for row, x in zip((*kinds, "2 freekick_short 40"), at, strict=True)))
    params, name = TeamKpiParams(), "buildup_opp_won_own_half"
    assert _swept(table, [(4.0, 34.0), (9.0, 32.0)], params)[name].xs("2", level="team_id").tolist() == [1, 0]
    ranges = _ranges(table, params)
    assert ranges and ("2", name) not in ranges


def test_the_last_action_of_a_period_has_no_latest_second():
    """The value has the pass at its earliest second, 5 s. The search ends where the pass has passed the last limit."""
    table = made("1 pass 0", "2 pass 3", "2 pass 5", "2 pass ?")
    samples, report = compute_team_kpis(table, xg_column="xg", with_range=True)
    assert samples.set_index("team_id").loc["2", "pass_tempo"] == 90.0
    assert samples["n_open_spells"].tolist() == [1, 1]
    got = {(o.team_id, o.figure): (o.lowest, o.highest) for o in report.open_figures or ()}
    assert got["2", "pass_tempo"] == (pytest.approx(3 / (8.999 / 60)), pytest.approx(90.0))
    assert got["2", "possessions_retained_after_ns_pct"] == (0.0, 1.0)


def test_a_possession_whose_last_action_has_no_time_is_open():
    samples, _ = compute_team_kpis(made("1 pass 0", "1 pass 3", "1 pass ?", "2 pass 8", "2 pass 9"), xg_column="xg")
    assert samples["n_open_spells"].tolist() == [1, 1]


#: Each limit is another one. Team 2 has two quick regains on one second alone: at 3 s and at 4 s.
_OWN_LIMITS = TeamKpiParams(
    counterpress_window=CounterpressWindow(seconds=3.0), counterpress_seconds=4.0, retained_after_seconds=6.0
)


@pytest.mark.parametrize(
    ("figure", "rows", "highest"),
    [
        ("counterpress_regains", ("2 pass 0", "1 tackle 2", "2 pass ?", "1 tackle 4.5", "2 pass 6"), 2.0),
        ("recoveries_within_ns_pct", ("2 pass 0", "1 tackle 3", "2 pass ?", "1 tackle 6", "2 pass 8"), 1.0),
    ],
)
def test_the_range_reads_the_own_limit_of_each_figure(figure, rows, highest):
    assert _ranges(made(*rows), _OWN_LIMITS)["2", figure].highest == highest


def test_a_match_with_each_time_is_computed_once(monkeypatch):
    """Its figures are those of a call with no range, and nothing is open."""
    calls = call_counter(monkeypatch, _compute, "add_possession_context")
    monkeypatch.setattr(_compute, "_open_spells", lambda *a: pytest.fail("no spell of this match can be open"))
    samples, report = compute_team_kpis(_two_team_fixture(), xg_column="xg", with_range=True)
    assert calls["n"] == 1
    assert report.open_figures == ()
    assert samples["n_open_spells"].tolist() == [0, 0] and samples["n_open_spells"].dtype == "Int64"
    pd.testing.assert_frame_equal(samples, compute_team_kpis(_two_team_fixture(), xg_column="xg")[0])


def test_an_action_with_no_time_opens_its_own_match_alone():
    """Three matches: a complete one, one beside it with an action with no time, and one with no time at all, whose
    actions are in no possession. The last one keeps the figures of such a match, and it has no range."""
    open_ = made("1 pass 0", "1 pass 0.5", "1 pass ?", "2 pass 3.5", "2 pass 4", "1 tackle 4.5", "1 pass 5")
    whole = open_.assign(time_seconds=open_["time_seconds"].fillna(2.0))
    table = pd.concat(
        [whole.assign(game_id="a"), open_.assign(game_id="b"), whole.assign(game_id="c", time_seconds=np.nan)]
    )
    samples, report = compute_team_kpis(table, xg_column="xg", params=_QUICK, with_range=True)
    one, beside, timeless = (samples[samples["game_id"].eq(game)].set_index("team_id") for game in "abc")
    assert [table["n_open_spells"].tolist() for table in (one, beside)] == [[0, 0], [2, 2]]
    pd.testing.assert_frame_equal(one[TEAM_KPI_METRIC_COLUMNS], beside[TEAM_KPI_METRIC_COLUMNS])
    assert (timeless["n_open_spells"] > 0).all()
    assert timeless[["pass_tempo", "time_to_recovery_s"]].isna().all(axis=None)
    assert {o.game_id for o in report.open_figures or ()} == {"b"}


@pytest.mark.parametrize(
    "params",
    [
        TeamKpiParams(counterpress_window=CounterpressWindow(passes=3)),
        TeamKpiParams(possession_max_gap_seconds=float("inf")),
    ],
    ids=["a window of passes", "no limit of a possession"],
)
def test_the_range_leaves_out_a_limit_that_is_no_number_of_seconds(params):
    table = made("1 pass 0", "2 pass 3", "2 pass 5", "2 pass ?")
    assert _ranges(table, params)["2", "possessions_retained_after_ns_pct"].highest == 1.0


def test_the_mark_is_no_figure():
    assert list(TEAM_KPI_COLUMNS)[-1] == "n_open_spells"
    assert "n_open_spells" not in TEAM_KPI_METRIC_COLUMNS
