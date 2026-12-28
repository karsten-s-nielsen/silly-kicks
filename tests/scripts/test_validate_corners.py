"""CI-safe unit slice for scripts/validate_corners.py (pure stat kernels; corpus battery is e2e)."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts import validate_corners
from scripts.validate_corners import sb360_init_divergence
from silly_kicks.spadl import config as spadlconfig
from silly_kicks.xg import XG_FEATURES
from tests.scripts._script_population import string_literals


def test_sb360_init_divergence_bounds_the_reassignment():
    from silly_kicks.corners._zones import RunZoneModel

    rng = np.random.default_rng(0)
    init = np.vstack([rng.normal([90.0, 25.0], 1.0, size=(60, 2)), rng.normal([90.0, 43.0], 1.0, size=(60, 2))])
    target = np.vstack(
        [
            rng.normal([100.0, 28.0], 1.0, size=(40, 2)),
            rng.normal([100.0, 40.0], 1.0, size=(40, 2)),
            rng.normal([86.0, 34.0], 1.0, size=(40, 2)),  # top-of-box / second-ball edge (in-region)
        ]
    )
    model = RunZoneModel().fit(init, target, init_k=2, target_k=3)
    init_xy = np.array([[90.0, 25.0], [90.0, 43.0]])
    kick_xy = init_xy + 0.5  # small shift -> low divergence
    res = sb360_init_divergence(init_xy, kick_xy, model)
    assert res["n_players"] == 2
    assert res["delta_mean_m"] == pytest.approx(np.hypot(0.5, 0.5))
    assert 0.0 <= res["zone_reassignment_rate"] <= 1.0


def test_the_counts_are_pooled_and_the_xg_of_each_provider_stands_alone():
    """The xG of each provider comes from another model, so a difference between them is no difference of teams."""
    from scripts.validate_corners import reduce_samples, reduce_xg

    rows = [
        ("A", "idsse", 1, 3, 0.4),
        ("A", "idsse", 0, 2, 0.2),
        ("B", "statsbomb", 0, 1, 0.1),
        ("B", "statsbomb", 1, 4, 0.6),
        ("A", "skillcorner", 0, 2, float("nan")),
        ("B", "skillcorner", 1, 3, float("nan")),
    ]
    samples = pd.DataFrame(rows, columns=["team_id", "provider", "n_goals", "n_shots", "sum_xg"])
    samples["n_goals"] = samples["n_goals"].astype("Int64")
    samples["n_shots"] = samples["n_shots"].astype("Int64")
    samples["game_id"] = range(len(samples))

    out = reduce_samples(samples)
    assert set(out["responsiveness"]) == {"n_goals_mean", "n_shots_mean"}
    assert out["responsiveness"]["n_shots_mean"] == pytest.approx(2.5)  # model-free, all six corners
    assert set(out["discrimination_one_way"]) == {"n_goals", "n_shots"}
    cp = out["cross_provider"]
    assert set(cp) == {"idsse", "statsbomb", "skillcorner"}
    assert cp["skillcorner"]["n_shots_mean"] == pytest.approx(2.5)  # model-free leg present per provider
    by_provider = reduce_xg(samples)
    assert set(by_provider) == {"idsse", "statsbomb"}  # a provider with no xG has no block
    assert by_provider["idsse"]["responsiveness"] == {"sum_xg_mean": pytest.approx(0.3)}


def test_each_mean_stands_with_the_number_of_its_corners():
    """A corner with no time of the kick has no counts, so the number of corners is not the number behind the mean."""
    from scripts.validate_corners import reduce_samples

    samples = pd.DataFrame(
        {
            "provider": ["skillcorner", "skillcorner", "idsse"],
            "team_id": ["a", "a", 1],
            "game_id": [1, 1, 2],
            "n_shots": pd.array([1, pd.NA, 0], dtype="Int64"),
            "n_goals": pd.array([1, pd.NA, 0], dtype="Int64"),
        }
    )
    out = reduce_samples(samples)
    assert out["n_corners"] == 3 and out["n_behind_the_means"]["n_goals"] == 2
    assert out["responsiveness"]["n_goals_mean"] == 0.5
    here = out["cross_provider"]["skillcorner"]
    assert (here["n"], here["n_behind_the_means"]["n_goals"], here["n_goals_mean"]) == (2, 1, 1.0)


def test_reduce_samples_handles_mixed_dtype_team_ids_across_providers():
    # Pooled rows can mix str and int team ids (the loader gives str, an older file can hold int). A bare
    # np.unique(team_id) sort crashes ("'<' not supported between 'int' and 'str'"); reduce must
    # canonicalize + provider-qualify the team key (ADR-019), and never merge same-spelling ids.
    from scripts.validate_corners import reduce_samples

    rows = [
        ("7", "skillcorner", 0, 2, float("nan")),  # str id
        ("7", "skillcorner", 1, 3, float("nan")),
        (7, "statsbomb", 0, 1, 0.1),  # int id, SAME spelling, DIFFERENT provider/team
        (7, "statsbomb", 1, 2, 0.3),
    ]
    samples = pd.DataFrame(rows, columns=["team_id", "provider", "n_goals", "n_shots", "sum_xg"])
    out = reduce_samples(samples.assign(game_id=range(4)))  # must NOT raise
    assert out["n_teams"] == 2  # skillcorner:7 and statsbomb:7 stay distinct, never merged
    assert "n_shots" in out["discrimination_one_way"] and "n_goals" in out["discrimination_one_way"]


def test_dominant_routine_handles_all_nan_rows():
    # A short/unclear corner is an all-NaN coefficient row -> -1 bucket, never an "All-NaN slice" crash.
    from scripts.validate_corners import dominant_routine

    coeffs = np.array([[0.1, 0.9, 0.2], [np.nan, np.nan, np.nan], [0.5, 0.0, 0.0]])
    assert dominant_routine(coeffs).tolist() == [1, -1, 0]


def test_derive_season_july_split():
    from scripts.validate_corners import derive_season

    assert derive_season("2025-02-01") == "2024/2025"  # Feb -> prior July's season
    assert derive_season("2024-08-10") == "2024/2025"  # Aug -> that July's season
    assert derive_season("2025-07-01") == "2025/2026"  # July boundary flips forward
    assert derive_season("2025-06-30") == "2024/2025"  # June stays in the prior season
    assert derive_season(None) is None
    assert derive_season("not-a-date") is None


def test_the_level_of_the_defending_team_is_not_the_team_that_attacks_it():
    """Six attacking teams face one weak and one strong defence unequally often: net of the opponent nothing is left."""
    from scripts.validate_corners import reduce_xg

    rng = np.random.default_rng(0)
    rows = []
    for t in range(6):
        for m in range(20):
            weak = m < 3 * t + 2
            for value in rng.normal(1.0 if weak else 0.0, 0.3, 4):
                rows.append({"team_id": t, "defending_team_id": 10 + weak, "game_id": f"{t}-{m}", "sum_xg": value})
    samples = pd.DataFrame(rows).assign(provider="idsse", season="2024/2025")
    out = reduce_xg(samples)["idsse"]["net_of_team"]["sum_xg"]
    assert out["team_one_way"]["p"] < 0.05 < out["net_of_opponent_season"]["p"]


def test_a_defending_team_that_changes_between_seasons_is_not_the_team_that_attacks_it():
    """One defence is weak in its first season, and six attacking teams meet it there unequally often."""
    from scripts.validate_corners import reduce_xg

    rng = np.random.default_rng(0)
    rows = []
    for t in range(6):
        for m in range(20):
            first = m < 3 * t + 2
            season = "2023/2024" if first else "2024/2025"
            for value in rng.normal(1.0 if first else 0.0, 0.3, 4):
                row = {"team_id": t, "defending_team_id": 10, "game_id": f"{t}-{m}", "season": season, "sum_xg": value}
                rows.append(row)
    samples = pd.DataFrame(rows).assign(provider="idsse")
    assert reduce_xg(samples)["idsse"]["net_of_team"]["sum_xg"]["net_of_opponent_season"]["p"] > 0.05
    one_season = reduce_xg(samples.assign(season="2024/2025"))["idsse"]["net_of_team"]["sum_xg"]
    assert one_season["net_of_opponent_season"]["p"] < 0.05  # with no season the change reads as the attacking team


def test_team_season_transfer_nets_out_league_baseline():
    # TF46-IMPL-04: the test must bite on the LEAVE-TEAM-OUT league netting, not just sign persistence
    # (chance metrics are non-negative, so a raw-mean sign trivially persists across seasons). T_cross is
    # ABOVE its league in 2023/2024 but BELOW it in 2024/2025, so its NETTED residual flips sign while its
    # raw mean (0.7 then 0.4, both positive) does not. With the netting sign_agreement = 2/3; drop the
    # baseline (resid = raw mean) and it becomes 3/3 -> this assertion goes RED. T_hi/T_lo stay one side.
    from scripts.validate_corners import team_season_transfer

    cells = {
        ("T_cross", "2023/2024"): 0.7,
        ("T_cross", "2024/2025"): 0.4,
        ("T_hi", "2023/2024"): 0.8,
        ("T_hi", "2024/2025"): 0.9,
        ("T_lo", "2023/2024"): 0.2,
        ("T_lo", "2024/2025"): 0.5,
    }
    rows = [{"team": t, "season": s, "v": v} for (t, s), v in cells.items() for _ in range(5)]
    res = team_season_transfer(pd.DataFrame(rows), "v", "team", "season")
    assert res["n_transfer_teams"] == 3
    assert res["sign_agreement"] == pytest.approx(2 / 3)  # only T_cross flips sign once netted of the league


def test_team_season_transfer_degenerate_below_three_pairs():
    from scripts.validate_corners import team_season_transfer

    rows = [
        {"team": t, "season": s, "v": lvl}
        for s in ("2023/2024", "2024/2025")
        for t, lvl in (("T1", 0.8), ("T2", 0.2))
        for _ in range(6)
    ]
    res = team_season_transfer(pd.DataFrame(rows), "v", "team", "season")
    assert res["n_transfer_teams"] == 2  # <3 pairs -> honest NaN, never a fabricated correlation
    assert np.isnan(res["sign_agreement"]) and np.isnan(res["resid_corr"])


def test_reduce_samples_net_of_team_and_transfer_when_columns_present():
    # With the confound columns present, reduce adds net_of_team (team/opponent/routine legs) + transfer.
    from scripts.validate_corners import reduce_xg

    rows = [
        {
            "team_id": atk,
            "defending_team_id": "D",
            "game_id": f"{season}-{atk}-{i // 2}",
            "provider": "idsse",
            "dom_routine": i % 3,
            "season": season,
            "n_goals": ngoals,
            "n_shots": nshots,
            "sum_xg": lvl,  # distinct, persistent team levels -> non-degenerate residuals both seasons
        }
        for season in ("2023/2024", "2024/2025")
        for atk, lvl, ngoals, nshots in (("A", 0.7, 1, 3), ("B", 0.2, 0, 1), ("C", 0.45, 0, 2))
        for i in range(8)
    ]
    out = reduce_xg(pd.DataFrame(rows))["idsse"]
    legs = out["net_of_team"]["sum_xg"]
    assert {"team_one_way", "net_of_opponent_season", "routine_fixed_effect"} <= set(legs)
    # 48 corners, and the unit is the team in one match: 24
    assert {(leg["n"], leg["n_units"]) for leg in legs.values()} == {(48, 24)}
    assert "transfer" in out and "sum_xg" in out["transfer"]


def test_reduce_samples_omits_net_of_team_without_confound_columns():
    # The minimal sample frame (no defending_team_id/season) must still reduce -- legs are conditional.
    from scripts.validate_corners import reduce_samples

    samples = pd.DataFrame({"team_id": ["A", "A", "B", "B"], "n_goals": [0, 1, 0, 1], "n_shots": [2, 3, 1, 2]})
    samples = samples.assign(provider="idsse", game_id=range(4))
    out = reduce_samples(samples)
    assert "net_of_team" not in out and "transfer" not in out  # absent without the confound columns


def test_injection_firewall_no_outcome_vector():
    # the power harness takes an InjectionSpec recipe, never an observed-outcome vector (unrepresentable)
    import inspect

    from silly_kicks.causal.power import att_power_curve

    params = set(inspect.signature(att_power_curve).parameters)
    assert "injection" in params
    assert "Y" not in params and "outcomes" not in params  # observed outcome is structurally unrepresentable


@pytest.mark.repo_guard
def test_a_row_made_before_the_limit_of_the_start_is_never_read_again():
    """The key of a stored row holds the name of its schema and not the commit, so a new meaning needs a new name."""
    held = string_literals(ast.parse(Path(validate_corners.__file__).read_text(encoding="utf-8")))
    names = {s for s in held if s.startswith(("corner-validity-", "corner-divergence-"))}
    assert len(names) == 2 and names.isdisjoint({"corner-validity-8", "corner-divergence-2"})


def _made_corners(seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """60 matches with 10 shots each: every second one comes 3 s after a corner, and a header scores less."""
    rng = np.random.default_rng(seed)
    n = 600
    shots = pd.DataFrame({name: rng.uniform(0, 1, n) for name in XG_FEATURES["players"]}).assign(
        game_id=np.repeat([f"g{i}" for i in range(60)], 10),
        period_id=1,
        time_seconds=np.tile(np.arange(10) * 100.0 + 3, 60),
        type_id=spadlconfig.actiontype_id["shot"],
        is_header=(rng.uniform(size=n) < 0.4).astype(float),
        is_penalty=False,
        provider="skillcorner",
    )
    shots["result_id"] = (rng.uniform(size=n) < np.where(shots["is_header"] == 1, 0.1, 0.3)).astype(int)
    corners = shots[::2][["game_id", "period_id"]].assign(t_kick=shots["time_seconds"][::2] - 3)
    corners = corners.assign(t_outcome=corners["t_kick"] + 6, provider="skillcorner").reset_index(drop=True)
    return corners.assign(corner_id=range(len(corners)), sum_xg=np.nan), shots


def test_a_provider_with_no_xg_gets_the_sums_of_a_model_of_its_own_shots():
    corners, shots = _made_corners()
    here, given = corners.copy(), corners.assign(provider="statsbomb", sum_xg=0.5)
    out, level = validate_corners.own_xg(pd.concat([here, given], ignore_index=True), shots)
    assert out["sum_xg"][out["provider"] == "statsbomb"].eq(0.5).all()
    sums = out["sum_xg"][out["provider"] == "skillcorner"]
    assert sums.notna().all() and sums.nunique() > 100
    goals = shots["result_id"][::2]
    assert set(level) == {"skillcorner"} and set(level["skillcorner"]) == {"place", "players"}
    place = level["skillcorner"]["place"]
    assert (place["all"]["n_shots"], place["all"]["n_goals"]) == (300, int(goals.sum()))
    assert place["all"]["xg_minus_goals"] == pytest.approx(sums.sum() - goals.sum())
    assert place["headers"]["n_shots"] + place["foot"]["n_shots"] == 300
    for part in (place[name] for name in ("all", "headers", "foot")):
        assert part["low"] < part["xg_minus_goals"] < part["high"] and part["low"] < 0 < part["high"]


def test_the_sums_may_be_read_where_the_level_of_the_headers_and_of_the_others_holds():
    """Not with a wrong level, not with two errors that cancel out, and not where few goals make each interval wide."""
    parts = [_made_corners(seed) for seed in range(12)]
    corners, shots = (
        pd.concat([p[i].assign(game_id=f"{n}-" + p[i]["game_id"]) for n, p in enumerate(parts)]) for i in (0, 1)
    )
    corners["corner_id"], right = range(len(corners)), np.where(shots["is_header"] == 1, 0.1, 0.3)

    def level(xg):
        return validate_corners.xg_level(corners, shots.assign(xg=xg))

    assert level(right)["may_be_read"] is True
    assert level(right + 0.1)["all"]["low"] > 0 and level(right + 0.1)["may_be_read"] is False
    near = level(right + 0.02)  # inside a quarter of the goals, and yet too high
    assert 0 < near["foot"]["low"] < near["foot"]["high"] < near["foot"]["n_goals"] / 4
    assert near["may_be_read"] is False
    swapped = level(np.where(shots["is_header"] == 1, 0.22, 0.22))
    assert swapped["all"]["low"] < 0 < swapped["all"]["high"] and swapped["may_be_read"] is False
    few = validate_corners.xg_level(parts[0][0], parts[0][1].assign(xg=right[:600]))
    assert few["headers"]["low"] < 0 < few["headers"]["high"] and few["may_be_read"] is False


@pytest.mark.parametrize("cut", ["one match", "no goal", "no players"])
def test_a_provider_with_too_few_shots_has_no_own_xg_and_stops_no_other_one(cut):
    corners, shots = _made_corners()
    if cut == "one match":
        corners, shots = corners[corners["game_id"] == "g0"], shots[shots["game_id"] == "g0"]
    elif cut == "no goal":
        shots["result_id"] = 0
    else:
        shots["keeper_line_distance"] = np.nan
    out, level = validate_corners.own_xg(corners, shots)
    assert out["sum_xg"].notna().any() == (cut == "no players")
    assert list(level["skillcorner"]["players"]) == ["no_fit"]


def test_the_shoot_out_is_no_part_of_the_shots():
    shot = {"game_id": "g", "team_id": "A", "player_id": "a", "bodypart_id": 0, "result_id": 1, "start_x": 94.0}
    actions = pd.DataFrame([{**shot, "start_y": 34.0, "end_x": 105.0, "end_y": 34.0, "time_seconds": 9.0}] * 2)
    actions = actions.assign(action_id=[0, 1], period_id=[1, 5], type_id=spadlconfig.actiontype_id["shot_penalty"])
    rows = validate_corners._shot_rows(SimpleNamespace(actions=actions, frames=None, provider="skillcorner"))
    assert rows["period_id"].tolist() == [1]


def test_a_shot_with_no_xg_leaves_the_level_and_takes_no_other_shot_with_it():
    corners, shots = _made_corners()
    second = shots[::2].assign(time_seconds=shots["time_seconds"][::2] + 1, is_header=1.0, xg=np.nan)
    level = validate_corners.xg_level(corners, pd.concat([shots.assign(xg=0.2), second], ignore_index=True))
    assert level["all"]["n_shots"] == 300


def test_the_coverage_counts_the_marks_that_the_xg_reads():
    _, shots = _made_corners()
    shots.loc[:4, "is_penalty"], shots.loc[:9, "keeper_line_distance"] = True, np.nan
    mark = pd.array([pd.NA] * 7 + [True] * 20 + [False] * 573, dtype="boolean")  # 3 of the 20 have no xG
    cover = validate_corners.xg_coverage(shots.assign(is_free_kick=0.0, xg_reads_estimate=mark))
    assert cover["skillcorner"] == {
        "n_shots": 600,
        "n_goals": int(shots["result_id"].sum()),
        "n_headers": int(shots["is_header"].sum()),
        "n_free_kicks": 0,
        "n_penalties": 5,
        "n_with_the_players": 590,
        "n_with_an_estimate": 17,
    }
