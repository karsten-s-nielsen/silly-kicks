import warnings

import numpy as np
import pandas as pd
import pytest

import silly_kicks.spadl.config as spadlconfig
from silly_kicks.typed_ids import to_typed_ids
from silly_kicks.xtgk import MarkovPossessionValue, PressureLevels
from silly_kicks.xtgk._possession_value import mirror_zone, zone_of
from silly_kicks.xthreat._grid import M, N  # M=12 (w), N=16 (l)
from tests.invariants._no_time import actions
from tests.xtgk.conftest import three_band_cohort


def test_mirror_zone_is_an_involution():
    for z in range(M * N):
        assert mirror_zone(mirror_zone(z, N, M), N, M) == z


def test_mirror_zone_reflects_both_axes():
    # deep-left-bottom cell -> attacking-right-top cell (180 deg point reflection)
    z_deep = zone_of(3.0, 4.0, N, M)  # xi~0, low y
    z_far = mirror_zone(z_deep, N, M)
    xi, yj = z_far % N, z_far // N
    assert xi == N - 1 - (z_deep % N)  # column reversed
    assert yj == M - 1 - (z_deep // N)  # row reversed


def _fit_v():
    actions = three_band_cohort()
    pl = PressureLevels().fit(actions["pressure"])
    return MarkovPossessionValue().fit(actions, xg_column="xg", pressure_column="pressure", pressure_levels=pl)


def test_mirrored_turnover_equals_v_at_the_mirror_zone():
    from silly_kicks.xtgk._turnover import MirroredTurnoverCost, TurnoverCost

    v = _fit_v()
    tc = MirroredTurnoverCost(v)
    assert isinstance(tc, TurnoverCost)
    for z in (0, 1, 20, 100):
        assert tc.value(z, 1) == v.value(mirror_zone(z), 1)


def test_pressure_transfer_policy_is_injectable():
    from silly_kicks.xtgk._turnover import MirroredTurnoverCost

    v = _fit_v()
    tc = MirroredTurnoverCost(v, pressure_policy=lambda p: 1)  # opponent always low pressure
    assert tc.value(0, 3) == v.value(mirror_zone(0), 1)


def test_mirrored_surface_and_support_are_point_reflections():
    from silly_kicks.xtgk._turnover import MirroredTurnoverCost

    v = _fit_v()
    tc = MirroredTurnoverCost(v)
    assert np.array_equal(tc.surface(1), np.asarray(v.surface(1))[::-1, ::-1])
    assert np.array_equal(tc.support(1), np.asarray(v.support(1))[::-1, ::-1])


def test_empirical_turnover_credits_the_opponents_post_turnover_shot():
    from silly_kicks.xtgk._turnover import EmpiricalTurnoverValue

    PASS = spadlconfig.actiontype_id["pass"]
    SHOT = spadlconfig.actiontype_id["shot"]
    SUCCESS = spadlconfig.result_id["success"]
    FAIL = spadlconfig.result_id["fail"]
    rows = [
        dict(
            game_id="1",
            period_id=1,
            action_id=0,
            time_seconds=0.0,
            team_id="10",
            player_id="1",
            type_id=PASS,
            result_id=FAIL,
            bodypart_id=0,
            start_x=5.0,
            start_y=34.0,
            end_x=20.0,
            end_y=34.0,
            possession_id=0,
            xg=np.nan,
            pressure=0.1,
        ),
        dict(
            game_id="1",
            period_id=1,
            action_id=1,
            time_seconds=1.0,
            team_id="20",
            player_id="2",
            type_id=PASS,
            result_id=SUCCESS,
            bodypart_id=0,
            start_x=85.0,
            start_y=34.0,
            end_x=100.0,
            end_y=34.0,
            possession_id=1,
            xg=np.nan,
            pressure=0.1,
        ),
        dict(
            game_id="1",
            period_id=1,
            action_id=2,
            time_seconds=2.0,
            team_id="20",
            player_id="2",
            type_id=SHOT,
            result_id=FAIL,
            bodypart_id=0,
            start_x=100.0,
            start_y=34.0,
            end_x=105.0,
            end_y=34.0,
            possession_id=1,
            xg=0.4,
            pressure=0.1,
        ),
    ]
    actions = pd.DataFrame(rows)
    etv = EmpiricalTurnoverValue(min_support=1).fit(actions, xg_column="xg", pressure_column="pressure")
    z_loss = zone_of(5.0, 34.0)
    assert etv.value(z_loss, 1) > 0.0  # opponent's post-turnover shot xg credited to the loss zone


def test_empirical_turnover_ignores_shot_outside_time_window():
    from silly_kicks.xtgk._turnover import EmpiricalTurnoverValue

    PASS = spadlconfig.actiontype_id["pass"]
    SHOT = spadlconfig.actiontype_id["shot"]
    FAIL = spadlconfig.result_id["fail"]
    rows = [
        dict(
            game_id="1",
            period_id=1,
            action_id=0,
            time_seconds=0.0,
            team_id="10",
            player_id="1",
            type_id=PASS,
            result_id=FAIL,
            bodypart_id=0,
            start_x=5.0,
            start_y=34.0,
            end_x=20.0,
            end_y=34.0,
            possession_id=0,
            xg=np.nan,
            pressure=0.1,
        ),
        dict(
            game_id="1",
            period_id=1,
            action_id=1,
            time_seconds=99.0,
            team_id="20",
            player_id="2",
            type_id=SHOT,
            result_id=FAIL,
            bodypart_id=0,
            start_x=100.0,
            start_y=34.0,
            end_x=105.0,
            end_y=34.0,
            possession_id=1,
            xg=0.4,
            pressure=0.1,
        ),  # 99s later -> out of window
    ]
    actions = pd.DataFrame(rows)
    etv = EmpiricalTurnoverValue(window_seconds=10.0, min_support=1).fit(
        actions, xg_column="xg", pressure_column="pressure"
    )
    assert etv.value(zone_of(5.0, 34.0), 1) == 0.0


def test_deep_loss_has_higher_cost_than_final_third_loss():
    from silly_kicks.xtgk._turnover import MirroredTurnoverCost

    v = _fit_v()
    tc = MirroredTurnoverCost(v)
    z_deep = zone_of(3.0, 34.0)
    z_final = zone_of(100.0, 34.0)
    assert tc.value(z_deep, 1) >= tc.value(z_final, 1)


@pytest.mark.parametrize("spelling", ["float NaN", "object None", "Float64 NA"])
@pytest.mark.parametrize("column", ["period_id", "time_seconds"])
def test_the_shot_with_no_time_is_the_next_action_of_a_turnover_and_the_one_with_no_period_is_not(column, spelling):
    """A shot with no time has its place between its neighbours, so the fit is the one of the table with its time. A
    shot with no period has none: the fit equals the fit without it, and one warning counts it."""
    from silly_kicks.xtgk._turnover import EmpiricalTurnoverValue

    pass_, shot = spadlconfig.actiontype_id["pass"], spadlconfig.actiontype_id["shot"]
    common = dict(game_id="1", period_id=1, player_id="1", result_id=spadlconfig.result_id["fail"], bodypart_id=0)
    common |= dict(start_y=34.0, end_y=34.0, pressure=0.1)
    actions = pd.DataFrame(
        [
            common
            | dict(
                action_id=0, time_seconds=0.0, team_id="10", type_id=pass_, start_x=5.0, end_x=20.0, possession_id=0
            ),
            common
            | dict(
                action_id=1, time_seconds=1.0, team_id="20", type_id=shot, start_x=100.0, end_x=105.0, possession_id=1
            ),
            common
            | dict(
                action_id=2, time_seconds=10.0, team_id="10", type_id=pass_, start_x=50.0, end_x=60.0, possession_id=2
            ),
        ]
    ).assign(xg=[np.nan, 0.4, np.nan])
    values = actions[column].tolist()
    values[1] = None
    spelled = {"float NaN": "float64", "object None": object, "Float64 NA": "Float64"}[spelling]

    def fit(table: pd.DataFrame) -> EmpiricalTurnoverValue:
        return EmpiricalTurnoverValue(min_support=1).fit(table, xg_column="xg", pressure_column="pressure")

    without = fit(actions.drop(index=1))
    assert fit(actions).value(zone_of(5.0, 34.0), 1) != without.value(zone_of(5.0, 34.0), 1)  # the shot counts
    want = without if column == "period_id" else fit(actions)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = fit(actions.assign(**{column: pd.Series(values, dtype=spelled)}))
    for p in (1, 2, 3):
        assert np.array_equal(got.surface(p), want.surface(p))
        assert np.array_equal(got.support(p), want.support(p))
    count = "EmpiricalTurnoverValue.fit: 1 row(s) have no period_id, so they are left out."
    assert [str(w.message) for w in caught if "left out" in str(w.message)] == [count] * (column == "period_id")


def test_a_turnover_before_a_shot_with_no_xg_is_in_no_mean():
    """With 0 for the unknown value, the loss reads like one that cost nothing (ADR-152)."""
    from silly_kicks.xtgk._turnover import EmpiricalTurnoverValue

    loss = {"type_id": spadlconfig.actiontype_id["pass"], "result_id": 0, "start_x": 5.0, "team_id": "10", "xg": np.nan}
    shot = {"type_id": spadlconfig.actiontype_id["shot"], "result_id": 0, "start_x": 100.0, "team_id": "20"}
    rows = [{**loss, "possession_id": 0}, {**shot, "possession_id": 1, "xg": np.nan}]
    rows += [{**loss, "possession_id": 2}, {**shot, "possession_id": 3, "xg": 0.4}]
    same = {"game_id": "1", "period_id": 1, "player_id": "1", "bodypart_id": 0, "pressure": 0.1}
    actions = pd.DataFrame(rows).assign(**same, start_y=34.0, end_x=50.0, end_y=34.0)
    actions = actions.assign(action_id=range(4), time_seconds=[0.0, 1.0, 100.0, 101.0])
    etv = EmpiricalTurnoverValue(min_support=1).fit(actions, xg_column="xg", pressure_column="pressure")
    assert etv.value(zone_of(5.0, 34.0), 1) == pytest.approx(0.4)


@pytest.mark.parametrize(("before", "after", "cost"), [(5, 14, None), (5, 9, 0.4), (11, 14, 0.0)])
def test_a_shot_that_can_be_in_the_window_takes_its_loss_out_of_the_mean(before, after, cost):
    """The shot of the opponent has no time: it lies between the rows beside it, and the window ends after 10 s."""
    from silly_kicks.xtgk._turnover import EmpiricalTurnoverValue

    rows = ("1 pass 0 fail at=5,34", f"2 pass {before}", "2 shot ? xg=0.4", f"1 goalkick {after}")
    table = to_typed_ids(actions(*rows))
    etv = EmpiricalTurnoverValue(window_seconds=10.0, min_support=1).fit(
        table, xg_column="xg", pressure_column="pressure"
    )
    zone = zone_of(5.0, 34.0)
    costs = [etv.value(zone, p) for p in (1, 2, 3) if etv.support(p).ravel()[zone]]
    assert costs == ([] if cost is None else [pytest.approx(cost)])
