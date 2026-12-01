"""TF-53 Rung-2 calibration kernels (3-way Brier / calibration slope / CV rho / reduce)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from scripts.validate_match_outcome_calibration import (
    calibration_slope,
    cv_rho_by_fold,
    reduce_calibration,
    team_outcome_probabilities,
    three_way_brier,
)
from silly_kicks.match_outcome import apply_dependence, goal_count_pmf
from tests.scripts.test_match_outcome_train import _fake_corpus


def test_three_way_brier_perfect_is_zero():
    probs = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    assert three_way_brier(probs, [0, 1, 2]) == 0.0


def test_three_way_brier_uniform_is_two_thirds():
    probs = np.full((5, 3), 1.0 / 3.0)
    assert abs(three_way_brier(probs, [0, 1, 2, 0, 1]) - 2.0 / 3.0) < 1e-12


def test_calibration_slope_recovers_one_on_calibrated_data():
    rng = np.random.default_rng(0)
    probs = rng.dirichlet(np.ones(3), size=6000)
    outcomes = np.array([rng.choice(3, p=p) for p in probs])  # y ~ Categorical(p) -> calibrated
    assert abs(calibration_slope(probs, outcomes) - 1.0) < 0.15


def test_calibration_slope_below_one_when_overconfident():
    # Concentrated base (no near-0/1 probs -> no separability artifact); outcomes from the base truth,
    # predictions MILDLY sharpened -> over-confident, so recalibration must shrink the logits (slope<1).
    rng = np.random.default_rng(1)
    base = rng.dirichlet(np.full(3, 4.0), size=6000)
    outcomes = np.array([rng.choice(3, p=p) for p in base])
    sharp = base**1.5
    sharp = sharp / sharp.sum(axis=1, keepdims=True)
    slope = calibration_slope(sharp, outcomes)
    assert 0.3 < slope < 0.95


def _simulate_cv_matches(rho_true: float, *, n: int = 120, seed: int = 0) -> list[tuple]:
    rng = np.random.default_rng(seed)
    matches = []
    for k in range(n):
        hx = rng.uniform(0.05, 0.4, size=int(rng.integers(3, 9))).tolist()
        ax = rng.uniform(0.05, 0.4, size=int(rng.integers(3, 9))).tolist()
        joint = apply_dependence(goal_count_pmf(hx), goal_count_pmf(ax), rho=rho_true)
        flat = joint.flatten()
        i, j = np.unravel_index(int(rng.choice(flat.size, p=flat / flat.sum())), joint.shape)
        matches.append((f"g{k}", hx, ax, int(i), int(j)))
    return matches


def test_cv_rho_folds_are_disjoint_and_cover_all():
    folds = cv_rho_by_fold(_simulate_cv_matches(0.08), 3)
    assert len(folds) == 3
    all_games = {f"g{k}" for k in range(120)}
    covered_test = set()
    for fo in folds:
        train, test = set(fo["train_game_ids"]), set(fo["test_game_ids"])
        assert train.isdisjoint(test)  # held-out never in the fit set
        assert train | test == all_games  # each fold splits the full corpus
        covered_test |= test
        assert np.isfinite(fo["rho"])
    assert covered_test == all_games  # every game is held out in exactly one fold


def test_cv_rho_recovers_positive_dependence():
    folds = cv_rho_by_fold(_simulate_cv_matches(0.12, n=200), 4)
    assert float(np.mean([fo["rho"] for fo in folds])) > 0.03


def test_team_outcome_probabilities_independent_matches_outer():
    own, opp = goal_count_pmf([0.5, 0.3]), goal_count_pmf([0.4])
    pw, pd_, pl = team_outcome_probabilities(own, opp, rho=None)
    assert abs(pw + pd_ + pl - 1.0) < 1e-12


def test_reduce_calibration_per_config():
    df = pd.DataFrame(
        {
            "config": ["independent"] * 2 + ["dixon_coles"] * 2,
            "game_id": ["g0", "g0", "g0", "g0"],
            "team_id": [1, 2, 1, 2],
            "p_win": [1.0, 0.0, 0.9, 0.05],
            "p_draw": [0.0, 0.0, 0.05, 0.05],
            "p_loss": [0.0, 1.0, 0.05, 0.9],
            "xpoints": [3.0, 0.0, 2.75, 0.2],
            "outcome": [0, 2, 0, 2],
            "points": [3, 0, 3, 0],
        }
    )
    summary = reduce_calibration([df])
    out = summary.set_index("config").to_dict("index")
    assert out["independent"]["brier"] == 0.0  # perfect predictions
    assert out["independent"]["n"] == 2
    assert out["dixon_coles"]["brier"] > 0.0
    assert set(summary.columns) >= {"brier", "calibration_slope", "mean_xpoints", "mean_points", "xpoints_bias"}


def test_the_pipeline_writes_the_metrics_and_the_table(tmp_path, monkeypatch):
    """The ADR-128 pipeline (refit 4.144.0, the HF move) end to end on the toy open data, served by the toy server."""
    pytest.importorskip("statsbombpy")  # the open-data pin needs it (the test extras on CI; absent from some venvs)
    from scripts import validate_match_outcome_calibration as cal
    from scripts._toy_corpora import toy_session
    from tests._statsbombpy_guard import preserved_open_data_paths
    from tests.scripts._stage_harness import export, run_in_process

    with preserved_open_data_paths(), toy_session(cal.PIPELINE.module, tmp_path / "data") as (data, env):
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        ctx = run_in_process(cal.PIPELINE, ["--folds", "2"], store=tmp_path / "store", data_root=data)
        out = export(ctx, tmp_path / "out")
    assert sorted(f.name for f in out.iterdir()) == ["metrics.json", "per_config_calibration.parquet"]
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["n_matches"] >= 3
    assert {r["config"] for r in metrics["per_config"]} == {"independent", "collapse", "dixon_coles", "both"}
    assert all(r["n"] == 2 * metrics["n_matches"] for r in metrics["per_config"])  # two teams per match
    assert metrics["input_contract"]["driver"] == "validate_match_outcome_calibration"
    assert "run_commit" in metrics and len(metrics["cv_rho_by_fold"]) == 2
    assert metrics["n_attempted"] == metrics["n_matches"] and metrics["n_failed"] == 0


def _run_calibration(tmp_path, monkeypatch) -> dict:
    pytest.importorskip("statsbombpy")
    from scripts import validate_match_outcome_calibration as cal
    from scripts._toy_corpora import toy_session
    from tests._statsbombpy_guard import preserved_open_data_paths
    from tests.scripts._stage_harness import export, run_in_process

    with preserved_open_data_paths(), toy_session(cal.PIPELINE.module, tmp_path / "data") as (data, env):
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        ctx = run_in_process(cal.PIPELINE, ["--folds", "2"], store=tmp_path / "store", data_root=data)
        out = export(ctx, tmp_path / "out")
    return json.loads((out / "metrics.json").read_text(encoding="utf-8"))


def test_a_match_whose_prepass_fails_leaves_the_corpus_and_the_rest_are_scored(tmp_path, monkeypatch):
    """As the legacy prepass `for_each` did: the failed match is recorded and left out; the study runs on the rest."""
    from scripts import validate_match_outcome_calibration as cal

    full = _run_calibration(tmp_path / "a", monkeypatch)["n_matches"]
    real = cal.extract_stats_slice

    def flaky(match_id, actions, **kwargs):
        if str(match_id) == "7298":
            raise ValueError("planted failure")
        return real(match_id, actions, **kwargs)

    monkeypatch.setattr(cal, "extract_stats_slice", flaky)
    metrics = _run_calibration(tmp_path / "b", monkeypatch)
    assert metrics["n_matches"] == full - 1 and metrics["n_failed"] == 0


def test_a_match_that_fails_to_score_is_counted_and_the_rest_are_scored(tmp_path, monkeypatch):
    """As the legacy scoring `for_each` did: ``n_failed`` counts it, ``n_attempted`` is every two-team match."""
    from scripts import validate_match_outcome_calibration as cal

    real = cal._build_rows

    def flaky(mid, **kwargs):
        if str(mid) == "7298":
            raise ValueError("planted failure")
        return real(mid, **kwargs)

    monkeypatch.setattr(cal, "_build_rows", flaky)
    metrics = _run_calibration(tmp_path, monkeypatch)
    assert (metrics["n_attempted"], metrics["n_failed"]) == (metrics["n_matches"], 1)
    assert all(r["n"] == 2 * (metrics["n_matches"] - 1) for r in metrics["per_config"])


def test_a_match_without_two_teams_leaves_the_cv_corpus(tmp_path):
    """A one-team match gives an empty stats row: it is dropped from the corpus, as before the move."""
    from scripts import validate_match_outcome_calibration as cal

    one_team = pd.DataFrame(
        {"team_id": [1, 1], "type_id": [0, 0], "result_id": [1, 1], "period_id": [1, 1], "time_seconds": [1.0, 2.0]}
    )
    assert cal.extract_stats_slice("x", one_team, gap=5.0).empty


def test_stats_prepass_reduce_equals_in_memory():
    """ADR-052 U-shape: the per-match stats prepass + reduce rebuild the SAME CV corpus the
    pre-migration in-memory pass built, so cv_rho_by_fold fits identical per-fold rho (order-independent
    -- the reduce sorts game ids)."""
    from scripts.validate_match_outcome_calibration import (
        _team_stats,
        extract_stats_slice,
        stats_from_shards,
    )
    from silly_kicks.match_outcome import MatchOutcomeParams

    gap = MatchOutcomeParams().possession_max_gap_seconds
    corpus = _fake_corpus(6)

    in_memory = []
    for _p, mid, actions, _f, _h in corpus:
        stats = _team_stats(actions, "xg", gap=gap)
        if stats is None:
            continue
        teams = list(stats.keys())
        in_memory.append(
            (
                mid,
                stats[teams[0]]["indep"],
                stats[teams[1]]["indep"],
                stats[teams[0]]["goals"],
                stats[teams[1]]["goals"],
            )
        )

    shards = [extract_stats_slice(mid, actions, gap=gap) for _p, mid, actions, _f, _h in corpus]
    by_game, cv = stats_from_shards(shards)
    assert len(by_game) == len(in_memory)
    assert [f["rho"] for f in cv_rho_by_fold(cv, 2)] == [f["rho"] for f in cv_rho_by_fold(in_memory, 2)]
    assert [f["rho"] for f in cv_rho_by_fold(list(reversed(cv)), 2)] == [f["rho"] for f in cv_rho_by_fold(in_memory, 2)]


def _match_rows(rows, *, game_id=1):
    """SPADL rows ``(period, t, team, type_name, result_name, xg)`` of one match (the goal-rule fixtures)."""
    import pandas as pd

    from silly_kicks.spadl import config as spc

    return pd.DataFrame(
        [
            {"game_id": game_id, "action_id": i, "period_id": p, "time_seconds": t, "team_id": team,
             "player_id": 7, "type_id": spc.actiontype_id[ty], "result_id": spc.result_id[res], "bodypart_id": 0,
             "start_x": 80.0, "start_y": 34.0, "end_x": 90.0, "end_y": 34.0, "xg": xg}
            for i, (p, t, team, ty, res, xg) in enumerate(rows)
        ]
    )  # fmt: skip


#: A 1-1 match (a shot goal for team 1, an own goal on a bad touch by team 1 for team 2) decided on penalties.
_SHOOTOUT_MATCH = [
    (1, 100.0, 1, "shot", "success", 0.4),
    (1, 200.0, 2, "shot", "fail", 0.1),
    (2, 300.0, 1, "bad_touch", "owngoal", float("nan")),
    (5, 1.0, 1, "shot_penalty", "success", 0.76),
    (5, 2.0, 2, "shot_penalty", "fail", 0.76),
    (5, 3.0, 1, "shot_penalty", "success", 0.76),
]


def test_team_stats_read_the_match_rows_and_the_library_rule():
    # the validator's goals and shots are the match rows by the library rule
    import numpy as np

    from scripts.validate_match_outcome_calibration import _team_stats

    stats = _team_stats(_match_rows(_SHOOTOUT_MATCH), "xg", gap=7.0)
    assert stats is not None
    assert (stats[1]["goals"], stats[2]["goals"]) == (1, 1)
    assert np.allclose(sorted(stats[1]["indep"]), [0.4]) and np.allclose(sorted(stats[2]["indep"]), [0.1])
