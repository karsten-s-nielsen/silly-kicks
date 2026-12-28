"""The keeper battery of the corners: its unit, its two readings and its gates, on made values (ADR-151)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from scripts import validate_corner_gk as V
from silly_kicks.corners import add_corner_gk
from tests.corners.test_keeper import corner_table, keeper_frames

DEPTH = "gk_setup_depth_m"


def _rows(n_teams=6, keepers=2, matches=12, corners=4, *, keeper_sd=0.0, team_sd=0.0, seed=0):
    """Corners of ``keepers`` keepers of each team in ``matches`` matches each, with a made effect of each kind."""
    rng = np.random.default_rng(seed)
    parts = []
    for t in range(n_teams):
        team = rng.normal(0, team_sd)
        for k in range(keepers):
            mine = rng.normal(0, keeper_sd)
            for m in range(matches):
                values = 1.5 + team + mine + rng.normal(0, 0.3) + rng.normal(0, 0.5, corners)
                keys = {"provider": "p", "match_id": f"{t}-{k}-{m}", "team": f"t{t}", "keeper": f"k{t}{k}"}
                parts.append(pd.DataFrame({**keys, "season": f"s{m % 2}", "competition": "c", DEPTH: values}))
    rows = pd.concat(parts, ignore_index=True)
    for column in V.COLUMNS:
        rows[column] = rows.get(column, np.nan)
    flat = {"gk_setup_to_contact_m": 5.0, "gk_touch_to_contact_m": 4.0, "touch_lateral_m": 1.0}
    return rows.assign(**flat, gk_detected_fraction=1.0, setup_marked=False, touch_marked=False)


def test_a_keeper_is_named_by_time_and_a_period_with_two_keepers_names_none_without_it(monkeypatch):
    from silly_kicks import keeper_identity as K

    two = {("g", p, t): K.KeeperIdentity(f"{t}1", "native", (p, t) == (1, "b"), t) for p in (1, 2) for t in "ab"}
    monkeypatch.setattr(K, "resolve_keeper_identities", lambda *_args, **_kwargs: (two, None))
    match = SimpleNamespace(actions=pd.DataFrame(columns=["type_id", "result_id", "bodypart_id"]), frames=None)
    corners = pd.DataFrame({"game_id": "g", "period_id": [1, 1, 2, 2], "t_kick": [10.0, 50.0, 10.0, 70.0]})
    corners["attacking_team_id"] = "a"
    got = V.keepers_of(corners, match, None)
    assert got["keeper"].fillna("none").tolist() == ["none", "none", "b1", "b1"] and set(got["team"]) == {"b"}
    spells = [(1, "b1", 0.0, 30.0), (1, "b2", 30.0, np.nan), (2, "b2", 0.0, 60.0)]
    on = pd.DataFrame(spells, columns=["period_id", "player_id", "start_time_seconds", "end_time_seconds"])
    got = V.keepers_of(corners, match, on.assign(game_id="g", team_id="b", source="starting_xi"))
    assert got["keeper"].fillna("none").tolist() == ["b1", "b2", "b2", "none"]


def test_a_table_of_keepers_with_ids_as_numbers_or_as_text_gives_the_same_rows(tmp_path):
    """The staged tables have numbers, and a later staging writes text. The actions and the frames have text."""
    from scripts._toy_corpora import _corner_gk_toy

    ctx = SimpleNamespace(data_root=_corner_gk_toy(tmp_path), params={"dataset": "toycorner"})
    (ref, *_) = [r for r in V._refs(ctx) if r.provider == "statsbomb"]
    match, possessions, keepers = V._load(ref, ctx)
    assert keepers is not None
    ids = ["game_id", "team_id", "player_id"]
    rows: dict[type, Any] = {
        kind: V._work((match, possessions, keepers.astype(dict.fromkeys(ids, kind))), ctx) for kind in (int, str)
    }
    assert rows[str]["keeper"].isin(["11", "21"]).all()
    pd.testing.assert_frame_equal(rows[int], rows[str])


def test_the_side_of_the_first_touch_is_the_contact_and_else_the_possession():
    windows = pd.DataFrame({"period_id": 1, "first_contact_time": [10.0, 20.0, 30.0, 40.0, np.nan]})
    windows["corner_side"], windows["touch_y"] = ["left", "left", "right", None, "right"], [np.nan] * 3 + [30.0] * 2
    contacts = pd.DataFrame({"period_id": 1, "time_seconds": [10.0, 20.0, 30.0], "contact_x": [99.0, 6.0, 99.0]})
    contacts["contact_y"] = 40.0  # 6 m from the middle of the goal; the second one shows an attack to the left
    got = V.lateral_of_the_first_touch(windows, contacts)
    np.testing.assert_allclose(got, [6.0, -6.0, -6.0, np.nan, 4.0])


def test_a_corner_with_no_keeper_is_in_no_gate():
    rows = _rows(n_teams=1, keepers=1, matches=2)
    rows.loc[rows["match_id"].eq("0-0-0"), "keeper"] = None
    assert set(V.named_readings(rows, DEPTH)["match_id"]) == {"0-0-1"}


def test_the_second_reading_leaves_out_marked_places_and_corners_that_are_mostly_not_detected():
    rows = _rows(n_teams=1, keepers=1, matches=1).assign(gk_touch_depth_m=2.0, gk_change_depth_m=0.5)
    rows.loc[0, "touch_marked"] = True
    rows.loc[[1, 2, 3], "gk_detected_fraction"] = [0.49, np.nan, 0.5]  # an unknown share is no low share
    out = V.without_marks(rows)
    assert out.index.tolist() == [0, 2, 3]
    first = out.iloc[0]
    assert first[["gk_touch_depth_m", "gk_change_depth_m"]].isna().all() and pd.notna(first[DEPTH])


def test_the_study_reads_a_keeper_whom_the_camera_saw():
    """The keeper is an estimate at the kick alone: the reading at the first touch stays, the change goes."""
    seen, estimated = (
        V.readings_of_seen_keepers(add_corner_gk(corner_table(), keeper_frames(hide={"gk": hidden}))).iloc[0]
        for hidden in ((), range(80, 111))
    )
    gone = [c for c in seen.index if c.startswith(("gk_setup_", "gk_change_", "gk_displacement_"))]
    assert len(gone) == 8 and seen[gone].notna().all() and estimated[gone].isna().all()
    kept = [c for c in seen.index if c.startswith("gk_touch_")]
    assert len(kept) == 5 and estimated[kept].notna().all()
    pd.testing.assert_series_equal(estimated[kept], seen[kept], check_exact=True)
    assert 0 < estimated["gk_detected_fraction"] < 1


def test_a_team_effect_alone_is_found_one_way_and_not_net_of_the_team():
    got = V.discrimination(V.named_readings(_rows(team_sd=1.0), DEPTH), DEPTH, n_orders=200)
    assert got["keeper_one_way"]["p"] < 0.01 and got["keeper_net_of_team"]["p"] > 0.05
    assert set(got) == {"keeper_one_way", "keeper_net_of_team"}  # a team one way is its keepers too
    assert got["keeper_net_of_team"]["n_team_seasons"] == 12


def test_a_team_that_changes_between_seasons_is_no_keeper():
    """The first keeper has most matches of the first season and the second keeper most of the second one."""
    rows, first = _rows(matches=12), lambda k, m: (m < 9) == (k == 0)
    k, m = (rows["match_id"].str.split("-").str[i].astype(int) for i in (1, 2))
    rows["season"] = np.where([first(a, b) for a, b in zip(k, m, strict=True)], "s0", "s1")
    rows[DEPTH] += np.where(rows["season"].eq("s1"), 1.0, 0.0)
    table = V.named_readings(rows, DEPTH)
    assert V.discrimination(table, DEPTH, n_orders=200)["keeper_net_of_team"]["p"] > 0.05
    one_season = table.assign(season="s0")  # the seasons are not known: the change of the team reads as the keeper
    assert V.discrimination(one_season, DEPTH, n_orders=200)["keeper_net_of_team"]["p"] < 0.01


def test_a_keeper_effect_is_found_net_of_the_team_and_in_the_other_season():
    table = V.named_readings(_rows(keeper_sd=1.0), DEPTH)
    assert V.discrimination(table, DEPTH, n_orders=200)["keeper_net_of_team"]["p"] < 0.01
    held = V.transfer(table, DEPTH, n_orders=200)
    assert held["season_to_season"]["p"] < 0.01 and held["season_to_season"]["n"] == 12
    assert held["split_half"]["r"] > 0.8


def test_the_level_of_a_season_is_no_habit_of_a_keeper():
    """Half of the keepers have the seasons 0 and 1, the others 1 and 2, and each season has a level of its own."""
    rows = _rows()
    team, match = (rows["match_id"].str.split("-").str[i].astype(int) for i in (0, 2))
    season = match % 2 + (team >= 3)
    rows = rows.assign(season=season.astype(str), **{DEPTH: rows[DEPTH] + 10 * season})
    held = V.transfer(V.named_readings(rows, DEPTH), DEPTH, n_orders=200)["season_to_season"]
    assert held["n"] == 12 and held["p"] > 0.05


def test_a_team_that_changes_its_keeper_in_a_match_gives_two_units():
    rows = _rows(n_teams=2)
    rows.loc[rows["match_id"].eq("0-1-0"), "match_id"] = "0-0-0"
    got = V.discrimination(V.named_readings(rows, DEPTH), DEPTH, n_orders=10)
    assert (got["keeper_one_way"]["n_units"], got["keeper_net_of_team"]["n_units"]) == (48, 48)


def test_a_keeper_of_two_teams_is_two_keepers_inside_a_team():
    rows = _rows(n_teams=2).replace({"keeper": {"k10": "k00"}})
    got = V.discrimination(V.named_readings(rows, DEPTH), DEPTH, n_orders=10)
    assert (got["keeper_one_way"]["n_groups"], got["keeper_net_of_team"]["n_groups"]) == (3, 4)


def test_a_match_with_no_season_and_a_team_with_one_keeper_have_no_part_net_of_the_team():
    rows = _rows(n_teams=2)
    rows = rows[rows["keeper"].ne("k11")].copy()
    rows.loc[rows["match_id"].isin(["0-0-0", "0-1-0"]), "season"] = None
    got = V.discrimination(V.named_readings(rows, DEPTH), DEPTH, n_orders=10)
    assert got["keeper_one_way"]["n_units"] == 36
    assert (got["keeper_net_of_team"]["n_units"], got["keeper_net_of_team"]["n_team_seasons"]) == (22, 2)


def test_a_keeper_with_too_few_matches_is_in_no_gate():
    few, enough = (V.discrimination(V.named_readings(_rows(matches=m), DEPTH), DEPTH, n_orders=10) for m in (4, 5))
    assert few["keeper_one_way"]["n"] == 0 and np.isnan(few["keeper_one_way"]["p"])
    assert enough["keeper_one_way"]["n_units"] == 60


def test_the_t_statistic_counts_matches_and_not_corners():
    rows = _rows(n_teams=1, keepers=1, matches=3)
    rows["gk_touch_to_contact_m"] += np.repeat([0.0, 0.1, 0.2], 4)
    got = V.responsiveness(rows)["move_to_the_first_touch_m"]
    assert (got["mean"], got["n"], got["n_matches"]) == (pytest.approx(-0.9), 12, 3)
    assert got["t_vs_0"] == pytest.approx(-0.9 / (0.1 / np.sqrt(3))) and got["p"] == pytest.approx(0.00204, abs=1e-5)


def test_a_first_touch_of_the_keeper_is_in_no_response():
    rows = _rows(n_teams=1, keepers=1, matches=3)
    rows.loc[[0, 1], "gk_touch_to_contact_m"] = [1.99, 2.0]
    got = V.responsiveness(rows)
    assert (got["move_to_the_first_touch_m"]["n"], got["move_with_the_touches_at_the_keeper_m"]["n"]) == (11, 12)


def test_the_side_of_the_first_touch_has_no_p():
    """The check of its test did not pass, so the memo describes it (ADR-151)."""
    rows = _rows(n_teams=1, keepers=1, matches=1).assign(gk_change_lateral_m=[-1.0, 1.0, 2.0, 3.0])
    got = V.responsiveness(rows.assign(touch_lateral_m=[-9.0, -1.0, 1.0, 2.0]))["side_of_the_first_touch"]
    assert got == {"rank_corr": pytest.approx(1.0), "sign_agreement": 0.75, "n": 4}


@pytest.mark.parametrize(
    ("p", "n", "named", "other"),
    [
        (0.001, 4, "too few", "too few"),
        (0.0039, 5, "shown", "shown"),
        (0.004, 5, "shown", "open"),
        (0.0399, 5, "shown", "open"),
        (0.04, 5, "open", "open"),
        (0.0599, 5, "open", "open"),
        (0.06, 5, "not shown", "not shown"),
        (np.nan, 5, "not shown", "not shown"),
    ],
)
def test_each_p_has_one_word(p, n, named, other):
    assert (V.verdict(p, n, named=True), V.verdict(p, n)) == (named, other)


def test_the_main_claim_alone_has_the_limit_of_a_named_question(monkeypatch):
    asked = []
    monkeypatch.setattr(V, "verdict", lambda _p, _n, *, named=False: asked.append(named) or "")
    rows = _rows(n_teams=1, matches=1)
    V.reduce_rows(pd.concat([rows.assign(provider=p) for p in ("skillcorner", "statsbomb")]), n_orders=2)
    # two readings of two providers in gate 1; three readings of the main column in the three legs of gates 2 and 3
    assert sum(asked) == 2 * 2 + 3 * 3


def test_the_third_reading_of_the_main_claim_leaves_out_one_league_season():
    """Not the league in another season, and not another league in that season."""
    league, season = V.LEFT_OUT
    rows = _rows(n_teams=3).assign(provider=V.MAIN_CLAIM[0], competition=league, season=season)
    rows.loc[rows["team"].eq("t1"), "season"] = "2025/2026"
    rows.loc[rows["team"].eq("t2"), "competition"] = "another league"
    got = V.reduce_rows(pd.concat([rows, rows.assign(provider="statsbomb")]), n_orders=10)
    third = got[V.MAIN_CLAIM[0]]["without_one_season"]
    assert set(third) == {"n_matches", DEPTH} and "without_one_season" not in got["statsbomb"]
    legs = third[DEPTH]["discrimination"]
    assert (third["n_matches"], third[DEPTH]["n_keeper_matches"], third[DEPTH]["n_readings"]) == (48, 48, 192)
    assert (legs["keeper_one_way"]["n_groups"], legs["keeper_net_of_team"]["n_team_seasons"]) == (4, 2)
    assert got[V.MAIN_CLAIM[0]]["all_readings"][DEPTH]["n_readings"] == 288


def test_each_provider_is_read_alone():
    rows = pd.concat([_rows(n_teams=2), _rows(n_teams=2).assign(provider="q")], ignore_index=True)
    got = V.reduce_rows(rows, n_orders=10)
    assert set(got) == {"p", "q"} and got["p"]["n_keepers"] == 4
    never_read = got["p"]["all_readings"]["gk_touch_depth_m"]  # as each place at the first touch of a freeze frame
    assert never_read["n_readings"] == 0 and np.isnan(never_read["discrimination"]["keeper_one_way"]["p"])
