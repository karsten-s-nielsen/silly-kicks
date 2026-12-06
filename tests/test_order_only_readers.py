"""ADR-135: the action-window readers and an ``"order_only"`` row (action-time repair spec r15 section 4.13).

An ``"order_only"`` row (``is_order_only``) keeps the row order only: no reader takes its time as a moment or as the
bound of a window. On a table with no such row, or without ``time_source``, each reader gives today's values.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.spadl import config as spadlconfig

_T = spadlconfig.actiontype_id
_R = spadlconfig.result_id


def _acts(rows: list[dict]) -> pd.DataFrame:
    base = {
        "game_id": 1,
        "period_id": 1,
        "team_id": 10,
        "player_id": 1,
        "type_id": _T["pass"],
        "result_id": _R["success"],
        "bodypart_id": 0,
        "start_x": 50.0,
        "start_y": 34.0,
        "end_x": 60.0,
        "end_y": 34.0,
        "time_source": "event",
    }
    return pd.DataFrame([{**base, **r, "action_id": i} for i, r in enumerate(rows)])


# ---- VAEP scores / concedes, window="time" -------------------------------------------------------------------------


def _vaep_table(order_only: bool) -> pd.DataFrame:
    return _acts(
        [
            {"time_seconds": 10.0},
            {
                "time_seconds": 11.0,
                "type_id": _T["freekick_short"],
                "time_source": "order_only" if order_only else "event",
            },
            {"time_seconds": 12.0, "type_id": _T["shot"]},
            {"time_seconds": 30.0, "team_id": 20},
        ]
    )


def test_vaep_time_labels_are_nullable_boolean_with_todays_values():
    from silly_kicks.vaep.labels import concedes, scores

    s = scores(_vaep_table(order_only=False), window="time", window_seconds=5.0)["scores"]
    c = concedes(_vaep_table(order_only=False), window="time", window_seconds=5.0)["concedes"]
    assert str(s.dtype) == "boolean" and str(c.dtype) == "boolean"
    assert s.tolist() == [True, True, True, False]
    assert c.tolist() == [False, False, False, False]
    held = _vaep_table(order_only=False)
    held.loc[1, "time_source"] = "placeholder"  # a placeholder row is no order-only row
    for table in (held, held.drop(columns=["time_source"])):
        pd.testing.assert_series_equal(scores(table, window="time", window_seconds=5.0)["scores"], s)
        pd.testing.assert_series_equal(concedes(table, window="time", window_seconds=5.0)["concedes"], c)


def test_vaep_time_label_of_an_order_only_row_is_missing():
    from silly_kicks.vaep.labels import concedes, scores

    s = scores(_vaep_table(order_only=True), window="time", window_seconds=5.0)["scores"]
    c = concedes(_vaep_table(order_only=True), window="time", window_seconds=5.0)["concedes"]
    assert s.isna().tolist() == [False, True, False, False]
    assert c.isna().tolist() == [False, True, False, False]
    assert s.iloc[0] and s.iloc[2]


def test_an_order_only_goal_changes_no_other_vaep_time_label():
    from silly_kicks.vaep.labels import concedes, scores

    acts = _acts(
        [
            {"time_seconds": 10.0},
            {"time_seconds": 11.0, "type_id": _T["shot_penalty"], "time_source": "order_only"},
            {"time_seconds": 11.5, "team_id": 20},
        ]
    )
    assert scores(acts, window="time", window_seconds=5.0)["scores"].tolist()[0] is False
    assert concedes(acts, window="time", window_seconds=5.0)["concedes"].tolist()[2] is False


def test_vaep_time_xg_label_of_an_order_only_row_is_nan():
    from silly_kicks.vaep.labels import scores

    acts = _vaep_table(order_only=True).assign(xg=[0.0, 0.0, 0.3, 0.0])
    out = scores(acts, window="time", window_seconds=5.0, xg_column="xg")["scores"]
    assert out.dtype == np.float64
    assert np.isnan(out.iloc[1])
    assert out.iloc[0] == 0.3


# ---- retains (xT-GK retention labels) ------------------------------------------------------------------------------


def test_retains_of_an_order_only_anchor_is_nan():
    from silly_kicks.xtgk._retention_labels import retains

    rows: list[dict[str, object]] = [{"time_seconds": float(t)} for t in range(0, 30, 2)]
    plain = retains(_acts(rows), window_seconds=10.0)
    rows[1]["time_source"] = "order_only"
    marked = retains(_acts(rows), window_seconds=10.0)
    assert plain.iloc[1] == 1.0
    assert np.isnan(marked.iloc[1])
    assert marked.drop(index=1).equals(plain.drop(index=1))


# ---- EmpiricalTurnoverValue with a finite window -------------------------------------------------------------------


def _turnover_table(source: str) -> pd.DataFrame:
    return _acts(
        [
            {"time_seconds": 0.0, "result_id": _R["fail"], "start_x": 5.0, "possession_id": 0, "time_source": source},
            {"time_seconds": 3.0, "team_id": 20, "type_id": _T["shot"], "result_id": _R["fail"], "start_x": 100.0,
             "possession_id": 1},
        ]
    ).assign(xg=[np.nan, 0.4], pressure=0.1)  # fmt: skip


def _support(etv) -> int:
    return int(sum(int(np.asarray(s).sum()) for s in etv._support.values()))


@pytest.mark.parametrize(("window", "anchors"), [(10.0, 0), (None, 1)])
def test_an_order_only_turnover_anchors_no_time_window(window, anchors):
    from silly_kicks.xtgk._turnover import EmpiricalTurnoverValue

    fit = EmpiricalTurnoverValue(window_seconds=window, min_support=1).fit
    assert _support(fit(_turnover_table("event"), xg_column="xg", pressure_column="pressure")) == 1
    assert _support(fit(_turnover_table("order_only"), xg_column="xg", pressure_column="pressure")) == anchors
    assert _support(fit(_turnover_table("placeholder"), xg_column="xg", pressure_column="pressure")) == 1


# ---- TF-49 packing, the secured window -----------------------------------------------------------------------------


def test_packing_secured_is_missing_when_the_reception_is_order_only():
    from silly_kicks.tracking._packing import secured_reception

    rows: list[dict[str, object]] = [
        {"time_seconds": 10.0, "start_x": 40.0, "end_x": 70.0},
        {"time_seconds": 12.0, "start_x": 70.0, "player_id": 2},
        {"time_seconds": 14.0, "start_x": 75.0, "player_id": 3},
        {"time_seconds": 30.0, "start_x": 80.0, "player_id": 2},
    ]
    line_x = pd.Series([60.0, np.nan, np.nan, np.nan])
    plain = secured_reception(_acts(rows), line_x)
    rows[1]["time_source"] = "order_only"
    marked = secured_reception(_acts(rows), line_x)
    assert plain.notna().iloc[0]
    assert pd.isna(marked.iloc[0])
    rows[1]["time_source"] = "placeholder"  # a placeholder reception is no order-only row
    pd.testing.assert_series_equal(secured_reception(_acts(rows), line_x), plain)


# ---- team metrics: spells ------------------------------------------------------------------------------------------


def _spell_ctx(sources: list[str]) -> pd.DataFrame:
    rows = [
        {"time_seconds": 10.0, "team_id": 10, "possession_id": 0},
        {"time_seconds": 14.0, "team_id": 10, "possession_id": 0},
        {"time_seconds": 20.0, "team_id": 20, "possession_id": 1},
        {"time_seconds": 30.0, "team_id": 10, "possession_id": 2},
        {"time_seconds": 33.0, "team_id": 10, "possession_id": 2},
    ]
    for r, s in zip(rows, sources, strict=True):
        r["time_source"] = s
    return _acts(rows).assign(team_in_possession=lambda d: d["team_id"])


def test_a_spell_skips_its_order_only_rows():
    from silly_kicks.team_metrics._possession import build_spells

    spells = build_spells(_spell_ctx(["order_only", "event", "event", "event", "event"]))
    first = spells.iloc[0]
    assert (first["start_time"], first["end_time"], first["duration_s"]) == (14.0, 14.0, 0.0)


def test_an_all_order_only_spell_has_no_times_and_is_no_recovery():
    from silly_kicks.team_metrics._possession import build_spells

    plain = build_spells(_spell_ctx(["event"] * 5))
    spells = build_spells(_spell_ctx(["event", "event", "order_only", "event", "event"]))
    mid = spells[spells["possession_id"] == 1].iloc[0]
    assert np.isnan(mid["start_time"]) and np.isnan(mid["end_time"]) and np.isnan(mid["duration_s"])
    assert not mid["is_recovery"]
    assert bool(plain[plain["possession_id"] == 1]["is_recovery"].iloc[0])
    # the spell after it keeps its place in the order: it still follows team 20, so it is still a recovery
    assert spells["possession_id"].tolist() == plain["possession_id"].tolist()
    assert bool(spells[spells["possession_id"] == 2]["is_recovery"].iloc[0])


# ---- the possession carve-out brief_window_seconds (SPADL and atomic) ----------------------------------------------


def _brief_rows(source: str) -> list[dict]:
    return [
        {"time_seconds": 10.0},
        {"time_seconds": 11.0, "team_id": 20, "time_source": source},
        {"time_seconds": 11.5},
        {"time_seconds": 13.0},
    ]


@pytest.mark.parametrize(("source", "n_possessions"), [("event", 1), ("placeholder", 1), ("order_only", 3)])
def test_an_order_only_row_is_never_a_brief_opposing_action(source, n_possessions):
    from silly_kicks.spadl.utils import add_possessions

    out = add_possessions(_acts(_brief_rows(source)), merge_brief_opposing_actions=1, brief_window_seconds=2.0)
    assert out["possession_id"].nunique() == n_possessions


@pytest.mark.parametrize(("source", "n_possessions"), [("event", 1), ("placeholder", 1), ("order_only", 3)])
def test_atomic_twin_an_order_only_row_is_never_a_brief_opposing_action(source, n_possessions):
    from silly_kicks.atomic.spadl.utils import add_possessions as atomic_add_possessions

    rows = [{**r, "x": 50.0, "y": 34.0, "dx": 5.0, "dy": 0.0} for r in _brief_rows(source)]
    acts = _acts(rows).drop(columns=["start_x", "start_y", "end_x", "end_y", "result_id"])
    out = atomic_add_possessions(acts, merge_brief_opposing_actions=1, brief_window_seconds=2.0)
    assert out["possession_id"].nunique() == n_possessions


# ---- coordination windows from actions -----------------------------------------------------------------------------


def _coordination(order_only_rows: tuple[int, ...]):
    from tests.coordination._fixtures import make_coordination_actions, make_coordination_match

    f = make_coordination_match(seconds=60.0, hz=5.0, provider="sportec")
    a = make_coordination_actions(f).assign(time_source="event")
    a.loc[list(order_only_rows), "time_source"] = "order_only"
    return f, a


def test_a_possession_of_order_only_rows_opens_no_coordination_window():
    from silly_kicks.coordination._windows import possession_windows_from_actions

    f, plain = _coordination(())
    _, marked = _coordination((2,))
    w_plain = possession_windows_from_actions(plain, f, n_phases=3)
    w_marked = possession_windows_from_actions(marked, f, n_phases=3)
    assert len(w_marked) == len(w_plain) - 1
    t2, t3 = float(plain["time_seconds"].iloc[2]), float(plain["time_seconds"].iloc[3])
    assert t2 not in set(w_marked["start_time_s"].astype(float)) | set(w_marked["end_time_s"].astype(float))
    before = w_marked[w_marked["start_time_s"].astype(float) == float(plain["time_seconds"].iloc[1])].iloc[0]
    assert float(before["end_time_s"]) == t3  # the previous window ends at the next other row


def test_an_order_only_restart_interval_runs_between_the_other_rows():
    from silly_kicks.coordination._windows import _event_intervals

    acts = _acts(
        [
            {"time_seconds": 10.0},
            {"time_seconds": 50.0, "type_id": _T["throw_in"], "time_source": "order_only"},
            {"time_seconds": 70.0},
        ]
    )
    plain = _event_intervals(acts.assign(time_source="event"), 0.0)[(1, 1)].tolist()
    marked = _event_intervals(acts, 0.0)[(1, 1)].tolist()
    assert plain == [[10.0, 50.0]]
    assert marked == [[10.0, 70.0]]


def test_a_goal_with_an_unmeasured_time_opens_no_coordination_interval():
    from silly_kicks.coordination._windows import _event_intervals

    acts = _acts(
        [
            {"time_seconds": 10.0, "type_id": _T["shot_penalty"], "time_source": "placeholder"},
            {"time_seconds": 70.0},
        ]
    )
    assert _event_intervals(acts.assign(time_source="event"), 0.0)[(1, 1)].tolist() == [[10.0, 70.0]]
    assert (1, 1) not in _event_intervals(acts, 0.0)


def test_retains_without_order_only_gives_todays_values():
    # a table with no order-only row keeps the values of a table with no time_source column
    from silly_kicks.xtgk._retention_labels import retains

    rows: list[dict[str, object]] = [{"time_seconds": float(t)} for t in range(0, 30, 2)]
    rows[1].update(type_id=_T["corner_crossed"], time_source="placeholder")
    acts = _acts(rows)
    got = retains(acts, window_seconds=10.0)
    pd.testing.assert_series_equal(got, retains(acts.drop(columns=["time_source"]), window_seconds=10.0))
    assert got.iloc[1] == 1.0


def test_event_intervals_without_order_only_give_todays_values():
    # a placeholder restart is no order-only row: it splits the interval as a table with no time_source column does
    from silly_kicks.coordination._windows import _event_intervals

    acts = _acts(
        [
            {"time_seconds": 10.0},
            {"time_seconds": 50.0, "type_id": _T["throw_in"], "time_source": "placeholder"},
            {"time_seconds": 70.0},
        ]
    )
    got = _event_intervals(acts, 0.0)
    want = _event_intervals(acts.drop(columns=["time_source"]), 0.0)
    assert {k: v.tolist() for k, v in got.items()} == {k: v.tolist() for k, v in want.items()}
    assert got[(1, 1)].tolist() == [[10.0, 50.0]]


def test_spells_without_order_only_give_todays_values():
    # a placeholder row is no order-only row: the spells keep the values of a table with no time_source column
    from silly_kicks.team_metrics._possession import build_spells

    ctx = _spell_ctx(["placeholder", "event", "placeholder", "event", "event"])
    got = build_spells(ctx)
    pd.testing.assert_frame_equal(got, build_spells(ctx.drop(columns=["time_source"])))
    assert got["start_time"].tolist() == [10.0, 20.0, 30.0]


def test_event_intervals_skip_an_order_only_row_before_a_restart():
    # a restart after an order-only row: its interval runs from the previous other row, never from the order-only one
    from silly_kicks.coordination._windows import _event_intervals

    acts = _acts(
        [
            {"time_seconds": 10.0},
            {"time_seconds": 11.0, "team_id": 20, "type_id": _T["corner_crossed"], "time_source": "order_only"},
            {"time_seconds": 15.0, "type_id": _T["throw_in"], "time_source": "placeholder"},
            {"time_seconds": 20.0},
        ]
    )
    assert set(map(tuple, _event_intervals(acts, 0.0)[(1, 1)].tolist())) == {(10.0, 15.0)}


def test_possession_windows_without_order_only_give_todays_values():
    # a placeholder row is no order-only row: the windows keep the values of a table with no time_source column
    from silly_kicks.coordination._windows import possession_windows_from_actions

    f, acts = _coordination(())
    acts.loc[2, "time_source"] = "placeholder"
    pd.testing.assert_frame_equal(
        possession_windows_from_actions(acts, f, n_phases=3),
        possession_windows_from_actions(acts.drop(columns=["time_source"]), f, n_phases=3),
    )
