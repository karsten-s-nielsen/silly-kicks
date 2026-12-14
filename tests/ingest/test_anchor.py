"""The keeper anchor of ADR-035 at ingestion (spec §8.2): its rules on made tables, apart from any adapter.

Each case of the released guard ``tracking.direction.orient_frames_to_ltr_by_geometry`` has a test here: the home
keeper decides; with no home keeper row the away keeper decides; a period with no keeper of either team, and a match
with no home player row, keep the provider direction as ``provider_unchecked`` and are counted.
"""

from __future__ import annotations

import pyarrow as pa
import pytest

from silly_kicks.ingest._anchor import (
    ANCHORED_PERIODS,
    DIRECTION_SOURCES,
    anchor_periods,
    count_unchecked,
    count_unoriented,
    oriented,
)

HOME_KEEPER, AWAY_KEEPER, HOME_PLAYER = "7", "8", "9"


def _tables(periods: list[int], home_x: float) -> dict[str, pa.Table]:
    """Per period: the home keeper at ``home_x``, the away keeper at ``-home_x`` and a home outfield player at 5."""
    ids = [HOME_KEEPER, AWAY_KEEPER, HOME_PLAYER]
    return {
        "periods": pa.table(
            {
                "period_id": pa.array(periods, pa.int64()),
                "home_attacks_right": [True] * len(periods),
                "direction_source": pa.array([None] * len(periods), pa.string()),
            }
        ),
        "players": pa.table({"player_id": ids, "team_id": ["h", "a", "h"], "is_goalkeeper": [True, True, False]}),
        "tracking": pa.table(
            {
                "period_id": pa.array([p for p in periods for _ in ids], pa.int64()),
                "player_id": ids * len(periods),
                "x": [v for _ in periods for v in (home_x, -home_x, 5.0)],
                "y": [1.0, 2.0, 3.0] * len(periods),
            }
        ),
    }


def _anchor(tables: dict[str, pa.Table]) -> dict[str, pa.Table]:
    return anchor_periods(tables, home_team_id="h", positioned={"tracking": ("x", "y")})


def _without(tables: dict[str, pa.Table], *player_ids: str) -> dict[str, pa.Table]:
    tracking = tables["tracking"]
    keep = [p not in player_ids for p in tracking["player_id"].to_pylist()]
    return {**tables, "tracking": tracking.filter(pa.array(keep))}


def _sources(out: dict[str, pa.Table]) -> list[str | None]:
    return out["periods"]["direction_source"].to_pylist()


def _x(out: dict[str, pa.Table], period: int) -> list[float]:
    return [r["x"] for r in out["tracking"].to_pylist() if r["period_id"] == period]


def test_the_anchor_checks_periods_1_to_4_only():
    assert ANCHORED_PERIODS == (1, 2, 3, 4)


def test_the_domain_of_the_source():
    assert DIRECTION_SOURCES == ("provider", "keeper_anchor", "provider_unchecked", "keeper_only")


def test_a_right_direction_is_kept_and_checked():
    out = _anchor(_tables([1, 2], home_x=-40.0))
    assert out["tracking"].equals(_tables([1, 2], home_x=-40.0)["tracking"])
    assert _sources(out) == ["provider", "provider"]
    assert count_unchecked(out["periods"]) == 0


def test_the_home_keeper_corrects_a_mirrored_period():
    out = _anchor(_tables([1, 2], home_x=40.0))
    assert (_sources(out), out["periods"]["home_attacks_right"].to_pylist()) == (["keeper_anchor"] * 2, [False] * 2)
    assert _x(out, 1) == [-40.0, 40.0, -5.0]  # each row of the period reflected


def test_a_shoot_out_is_never_anchored():
    """Period 5 has no direction to check (ADR-035): a home keeper on the half that home attacks moves nothing."""
    out = _anchor(_tables([4, 5], home_x=40.0))
    periods = {p["period_id"]: (p["home_attacks_right"], p["direction_source"]) for p in out["periods"].to_pylist()}
    assert periods == {4: (False, "keeper_anchor"), 5: (True, "provider_unchecked")}
    assert _x(out, 5) == [40.0, -40.0, 5.0]  # as given
    assert _x(out, 4) == [-40.0, 40.0, -5.0]  # non-vacuity: period 4 is reflected


def test_with_no_home_keeper_row_the_away_keeper_decides():
    """As the released guard: the away keepers' median decides; below 0 (the away keeper in the half that away
    attacks) the period is mirrored, above 0 the provider direction is confirmed."""
    mirrored = _anchor(_without(_tables([1], home_x=40.0), HOME_KEEPER))  # the away keeper at -40
    assert (_sources(mirrored), mirrored["periods"]["home_attacks_right"].to_pylist()) == (["keeper_anchor"], [False])
    assert _x(mirrored, 1) == [40.0, -5.0]
    right = _anchor(_without(_tables([1], home_x=-40.0), HOME_KEEPER))  # the away keeper at +40
    assert (_sources(right), _x(right, 1)) == (["provider"], [40.0, 5.0])


def test_the_home_keeper_decides_over_the_away_keeper():
    """Both keepers in the half of the home goal: the home keeper says right, so the away keeper is not read."""
    tables = _tables([1], home_x=-40.0)
    x = [-40.0, -30.0, 5.0]  # the away keeper at -30 would say mirrored
    tables["tracking"] = tables["tracking"].set_column(2, "x", pa.array(x))
    assert _sources(_anchor(tables)) == ["provider"]


def test_a_period_with_no_keeper_of_either_team_is_unchecked_and_counted():
    """The released guard warns ("no GK anchor ... left as-is"); ingestion keeps the provider direction, with its own
    value and a count."""
    tables = _tables([1, 2], home_x=40.0)
    tracking = tables["tracking"]
    keep = [r["period_id"] == 1 or r["player_id"] == HOME_PLAYER for r in tracking.to_pylist()]
    tables["tracking"] = tracking.filter(pa.array(keep))
    out = _anchor(tables)
    assert _sources(out) == ["keeper_anchor", "provider_unchecked"]  # non-vacuity: period 1 is checked
    assert _x(out, 2) == [5.0]  # as given
    assert count_unchecked(out["periods"]) == 1


def test_a_match_with_no_home_player_row_is_unchecked():
    """The released guard raises or warns where no home player has a row; the away keeper alone never decides it."""
    out = _anchor(_without(_tables([1, 2], home_x=40.0), HOME_KEEPER, HOME_PLAYER))  # the away keeper at -40
    assert _sources(out) == ["provider_unchecked", "provider_unchecked"]
    assert _x(out, 1) == [-40.0]  # as given
    assert count_unchecked(out["periods"]) == 2


def test_a_read_with_no_tracking_rows_is_unchecked():
    tables = _tables([1, 2], home_x=40.0)
    tables["tracking"] = tables["tracking"].slice(0, 0)
    assert _sources(_anchor(tables)) == ["provider_unchecked", "provider_unchecked"]


def _no_direction(tables: dict[str, pa.Table], *periods: int) -> dict[str, pa.Table]:
    given = [None if p in periods else True for p in tables["periods"]["period_id"].to_pylist()]
    return {**tables, "periods": tables["periods"].set_column(1, "home_attacks_right", pa.array(given, pa.bool_()))}


def test_a_position_with_no_provider_direction_stays_as_given():
    """The owner's decision of 2026-12-12 23:29 EST: the adapter keeps the rows of such a period for the keepers."""
    assert (oriented(10.0, 2.0, None), oriented(10.0, 2.0, False), oriented(None, 2.0, False)) == (
        (10.0, 2.0),
        (-10.0, -2.0),
        (None, 2.0),
    )


@pytest.mark.parametrize(
    ("home_x", "attacks_right", "x"),
    [(-40.0, True, [-40.0, 40.0, 5.0]), (40.0, False, [-40.0, 40.0, -5.0])],
)
def test_with_no_provider_direction_the_home_keeper_alone_gives_it(home_x, attacks_right, x):
    """Option A (the owner, 2026-12-12 23:29 EST): the keeper check alone orients the period, marked ``keeper_only``."""
    out = _anchor(_no_direction(_tables([1, 2], home_x=home_x), 2))
    periods = [(p["home_attacks_right"], p["direction_source"]) for p in out["periods"].to_pylist()]
    assert periods[1] == (attacks_right, "keeper_only")
    assert periods[0][1] in ("provider", "keeper_anchor")  # non-vacuity: period 1 keeps its provider rule
    assert _x(out, 2) == x
    assert (count_unchecked(out["periods"]), count_unoriented(out["periods"])) == (0, 0)


@pytest.mark.parametrize(("home_x", "attacks_right", "x"), [(40.0, False, [40.0, -5.0]), (-40.0, True, [40.0, 5.0])])
def test_with_no_provider_direction_and_no_home_keeper_row_the_away_keeper_gives_it(home_x, attacks_right, x):
    """The order of C-360: with no home keeper row the away keepers' median decides."""
    out = _anchor(_no_direction(_without(_tables([1], home_x=home_x), HOME_KEEPER), 1))
    assert (_sources(out), out["periods"]["home_attacks_right"].to_pylist()) == (["keeper_only"], [attacks_right])
    assert _x(out, 1) == x


@pytest.mark.parametrize("case", ["no_keeper_of_either_team", "no_home_player_row", "shoot_out", "no_tracking_rows"])
def test_with_no_provider_direction_and_nothing_to_check_the_positions_are_null_and_counted(case):
    """No provider direction and nothing to check: null positions, null direction and source, its own count."""
    periods = [1, 5] if case == "shoot_out" else [1, 2]
    tables = _tables(periods, home_x=40.0)
    if case == "no_keeper_of_either_team":
        tables = _without(tables, HOME_KEEPER, AWAY_KEEPER)
    elif case == "no_home_player_row":
        tables = _without(tables, HOME_KEEPER, HOME_PLAYER)
    elif case == "no_tracking_rows":
        tables = {**tables, "tracking": tables["tracking"].slice(0, 0)}
    blank = periods[1]
    out = _anchor(_no_direction(tables, blank))
    rows = {p["period_id"]: (p["home_attacks_right"], p["direction_source"]) for p in out["periods"].to_pylist()}
    assert rows[blank] == (None, None)
    assert all(r["x"] is None and r["y"] is None for r in out["tracking"].to_pylist() if r["period_id"] == blank)
    assert (count_unoriented(out["periods"]), count_unchecked(out["periods"])) == (1, 0 if case == "shoot_out" else 1)
    if case != "no_tracking_rows":  # non-vacuity: the period had rows with positions, and period 1 keeps its own
        assert any(r["period_id"] == blank for r in tables["tracking"].to_pylist())
        assert all(r["x"] is not None for r in out["tracking"].to_pylist() if r["period_id"] == 1)


def test_a_null_position_beside_a_period_with_no_direction_stays_null():
    """The nulling of a period with no direction leaves each other period as it was: a null stays null, not NaN."""
    tables = _tables([1, 2], home_x=-40.0)
    x = [None, 40.0, 5.0, -40.0, 40.0, 5.0]  # period 1: the home keeper's x is null
    tables["tracking"] = tables["tracking"].set_column(2, "x", pa.array(x, pa.float64()))
    tracking = tables["tracking"]
    keep = [r["period_id"] == 1 or r["player_id"] == HOME_PLAYER for r in tracking.to_pylist()]
    tables = _no_direction({**tables, "tracking": tracking.filter(pa.array(keep))}, 2)  # period 2: nothing to check
    out = _anchor(tables)
    assert count_unoriented(out["periods"]) == 1  # non-vacuity: period 2 is nulled
    assert _x(out, 1) == [None, 40.0, 5.0]
    assert out["tracking"]["x"].null_count == 2  # the null of period 1 and the row of period 2
