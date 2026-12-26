"""TF-63 win-probability trainer: smoke + the leakage-free-strength gate (spec §5.2, load-bearing)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import silly_kicks.spadl.config as C
from scripts.train_win_probability import (
    _attach_strength,
    _games_frame,
    _team_final_goals,
    calibration_metrics,
    chronological_strength,
    main,
    match_shard,
)
from silly_kicks.win_probability import (
    WinProbabilityModel,
    WinProbabilityParams,
    compute_win_probability,
)
from silly_kicks.win_probability._chain import expected_total_goals
from tests.spadl.test_goals import _SHOOTOUT_MATCH, _match_rows

SHOT = C.actiontype_id["shot"]
PASS = C.actiontype_id["pass"]
SUCC = C.result_id["success"]
FAIL = C.result_id["fail"]
OG = C.result_id["owngoal"]


def test_module_imports_without_statsbombpy_and_main_is_argparse_guarded():
    # statsbombpy / _sb_open_data / _driver / _provenance are function-local imports, so the module
    # imports clean in CI (no network dep) and main() does not run on import.
    assert callable(main)
    assert callable(chronological_strength) and callable(match_shard)


def _pooled(m3_a_xg: float) -> pd.DataFrame:
    """3 matches (A=1 vs B=2) on ascending dates; one shot each carrying xg. m3's A-xg is the knob."""
    rows = []
    spec = [
        ("m1", "2020-01-01", 1.0, 0.0),  # A supremacy +1
        ("m2", "2020-01-02", 0.5, 0.5),  # A supremacy  0
        ("m3", "2020-01-03", m3_a_xg, 0.0),  # A supremacy +m3_a_xg (LATER than m1/m2)
    ]
    for gid, date, a_xg, b_xg in spec:
        for team, xg in ((1, a_xg), (2, b_xg)):
            rows.append(
                {
                    "game_id": gid,
                    "period_id": 1,
                    "team_id": team,
                    "player_id": None,
                    "time_seconds": 10.0,
                    "type_id": SHOT,
                    "result_id": SUCC,
                    "xg": xg,
                    "home_team_id": 1,
                    "match_date": date,
                }
            )
    return pd.DataFrame(rows)


def test_strength_is_leakage_free_by_date():
    # spec §5.2: base_strength(match m, team t) uses ONLY strictly-earlier matches. Perturbing a LATER
    # match (m3) must leave an EARLIER match's (m1, m2) strength byte-identical.
    s_lo = chronological_strength(_pooled(0.2))
    s_hi = chronological_strength(_pooled(3.0))
    # earlier matches unchanged under the future perturbation
    assert s_lo[("m1", 1)] == s_hi[("m1", 1)] == 0.0  # no prior -> 0
    assert s_lo[("m2", 1)] == s_hi[("m2", 1)]  # m2's prior is only m1 (unaffected by m3)
    assert abs(s_lo[("m2", 1)] - 1.0) < 1e-12  # supremacy(m1, A) = +1
    # m3 itself DOES change (its prior mean is fixed, but m3's OWN supremacy differs -> future matches
    # would differ; m3's strength is the mean of m1,m2 and is identical, proving m3 uses only priors)
    assert s_lo[("m3", 1)] == s_hi[("m3", 1)]  # strength(m3) = mean(prior m1,m2) -> independent of m3's xg
    assert abs(s_lo[("m3", 1)] - 0.5) < 1e-12  # mean(+1, 0)


def _two_spelling_pooled() -> pd.DataFrame:
    """Team A is 366 in m1 and "366" in m2; in m2 it scores once under each spelling and team 512 scores an own goal."""
    spec = [
        ("m1", "2020-01-01", 366, SHOT, FAIL, 0.6),  # A supremacy in m1: 0.6 - 0.2
        ("m1", "2020-01-01", 512, SHOT, FAIL, 0.2),
        ("m2", "2020-01-02", "366", SHOT, SUCC, 0.4),
        ("m2", "2020-01-02", 366, SHOT, SUCC, 0.3),
        ("m2", "2020-01-02", 512, PASS, OG, float("nan")),
    ]
    cols = ("game_id", "match_date", "team_id", "type_id", "result_id", "xg")
    return pd.DataFrame([dict(zip(cols, r, strict=True)) for r in spec]).assign(
        period_id=1, player_id=None, time_seconds=10.0, home_team_id=366
    )


def test_two_spellings_of_one_team_are_one_team():
    # The id fix (ADR-019): 366 and "366" are ONE team in the goal count, the corpus goal rate and the running strength.
    pooled = _two_spelling_pooled()
    assert _team_final_goals(pooled[pooled["game_id"] == "m2"]) == {"366": 3, 512: 0}  # first spelling; the own goal
    by_match = [sum(_team_final_goals(g).values()) for _, g in pooled.groupby("game_id", sort=False)]
    assert sum(by_match) / pooled["game_id"].nunique() == 1.5  # the corpus rate, by train_win_probability.py:296-298
    s = chronological_strength(pooled)
    assert s[("m2", 366)] == pytest.approx(0.4) and s[("m2", "366")] == pytest.approx(0.4)  # one running mean
    m2 = _attach_strength(pooled, s).query("game_id == 'm2'")
    assert m2["base_strength"].tolist()[:2] == pytest.approx([0.4, 0.4])  # both spellings get it


def test_a_goal_on_a_teamless_row_counts_for_no_team():
    """Owner ruling 134: a goal on a row with no team counts for no team in the goal count, so a 1-1 match with one
    such goal is a draw in the calibration labels (never two winners) and the corpus rate counts 2 goals. 4.149.0 kept
    it under a missing-team key: both teams "won" and the rate counted 3."""
    from silly_kicks.win_probability import WIN_PROBABILITY_TRAINING
    from silly_kicks.win_probability._training import _actual_win

    g = pd.DataFrame(
        {"game_id": ["g1"] * 3, "period_id": [1, 1, 2], "team_id": pd.Series([366, 512, None], dtype=object),
         "type_id": [SHOT] * 3, "result_id": [SUCC] * 3}
    )  # fmt: skip
    assert WIN_PROBABILITY_TRAINING.final_goals(g) == {366: 1, 512: 1}
    assert _actual_win(g) == {("g1", 366): 0.0, ("g1", 512): 0.0}
    assert WIN_PROBABILITY_TRAINING.corpus_goals_per_match(g) == 2.0


def _synthetic_corpus(n_matches: int = 6) -> pd.DataFrame:
    """A tiny shard-shaped pooled corpus (the columns match_shard emits) for the reduce path."""
    rows = []
    for g in range(n_matches):
        gid = f"m{g}"
        home, away = 1, 2
        date = f"2020-01-{g + 1:02d}"
        aid = 0
        # a scored shot for each team at different minutes + filler + a late pass (final minute ~93)
        specs = [
            (1, home, 300.0, SHOT, SUCC, 0.3 + 0.05 * g),  # home scores p1
            (1, away, 1500.0, SHOT, FAIL, 0.2),
            (2, home, 600.0, PASS, SUCC, float("nan")),
            (2, away, 900.0, SHOT, SUCC, 0.25),  # away scores p2
            (2, home, 2850.0, PASS, SUCC, float("nan")),  # sets final minute ~92.5
        ]
        for period, team, t, typ, res, xg in specs:
            rows.append(
                {
                    "game_id": gid,
                    "action_id": aid,
                    "period_id": period,
                    "team_id": team,
                    "player_id": None,
                    "time_seconds": t,
                    "type_id": typ,
                    "result_id": res,
                    "xg": xg,
                    "home_team_id": home,
                    "match_date": date,
                }
            )
            aid += 1
    return pd.DataFrame(rows)


def test_reduce_path_runs_end_to_end_on_synthetic_corpus():
    # The gate that SHOULD precede any DGX run: exercise the trainer's reduce (strength -> fit ->
    # calibration_metrics -> compute_win_probability -> certify -> expected-goals) on a tiny synthetic
    # corpus WITHOUT statsbombpy. This is the path where the action_id shard-omission crashed on the DGX;
    # a local run of it catches that class of bug in ~1s instead of via a live job.
    pooled = _synthetic_corpus(6)
    params = WinProbabilityParams.default()
    pooled = _attach_strength(pooled, chronological_strength(pooled))
    games = _games_frame(pooled)

    metrics = calibration_metrics(pooled, games, params)  # <- this call KeyError'd on action_id on the DGX
    assert metrics["n_oof"] > 0 and np.isfinite(metrics["ece"])

    model = WinProbabilityModel(params=params).fit(pooled, games=games, strength_column="base_strength")
    model.certify_coherence()  # must not raise
    _samples, report = compute_win_probability(pooled, model=model, games=games, strength_column="base_strength")
    assert report.n_matches_scored == 6 and report.n_actions == len(pooled)
    n = params.regulation_minutes // params.interval_minutes

    def hz(d, mm):
        return model._hazard(score_diff=d, minutes_remaining=mm, base_strength=0.0, home=True, man_advantage=0)

    assert np.isfinite(expected_total_goals(hz, hz, n_intervals=n, K=params.lattice_pad))


def test_reduce_path_would_have_caught_action_id_omission():
    # Non-vacuity: the reduce path FAILS if the shard drops action_id (the exact DGX bug). Proves the
    # end-to-end test above is a real guard, not a shape that happens to pass.
    pooled = _synthetic_corpus(6).drop(columns=["action_id"])
    pooled = _attach_strength(pooled, chronological_strength(pooled))
    with pytest.raises(KeyError):
        calibration_metrics(pooled, _games_frame(pooled), WinProbabilityParams.default())


def test_match_shard_shape():
    actions = pd.DataFrame(
        {
            "game_id": ["g"] * 2,
            "action_id": [0, 1],
            "period_id": [1, 1],
            "team_id": [1, 2],
            "player_id": [10, 20],
            "time_seconds": [1.0, 2.0],
            "type_id": [SHOT, PASS],
            "result_id": [SUCC, SUCC],
            "xg": [0.3, float("nan")],
        }
    )
    shard = match_shard(actions, home_team_id=1, match_date="2020-05-05")
    assert list(shard.columns) == [
        "game_id",
        "action_id",
        "period_id",
        "team_id",
        "player_id",
        "time_seconds",
        "type_id",
        "result_id",
        "xg",
        "home_team_id",
        "match_date",
    ]
    assert (shard["home_team_id"] == 1).all() and (shard["match_date"] == "2020-05-05").all()


def test_shard_carries_the_columns_compute_win_probability_needs():
    # Regression (DGX run): the shard MUST carry every column the reduce feeds compute_win_probability
    # + derive_match_states, or the pooled corpus KeyErrors. action_id (a WIN_PROBABILITY_KEYS column)
    # was the one dropped -- synthetic fixtures always had it, so only the real trainer run caught it.
    from silly_kicks.win_probability import WIN_PROBABILITY_KEYS

    actions = pd.DataFrame(
        {
            "game_id": ["g"],
            "action_id": [0],
            "period_id": [1],
            "team_id": [1],
            "player_id": [10],
            "time_seconds": [1.0],
            "type_id": [SHOT],
            "result_id": [SUCC],
            "xg": [0.3],
        }
    )
    shard = match_shard(actions, home_team_id=1, match_date="2020-05-05")
    required = set(WIN_PROBABILITY_KEYS) | {"period_id", "team_id", "time_seconds", "type_id", "result_id", "player_id"}
    assert required <= set(shard.columns), (
        f"shard missing compute-required columns: {sorted(required - set(shard.columns))}"
    )


def test_calibration_metrics_prints_one_line_per_fold(capsys):
    """HFU spec 15.3: each CV fold prints ``[progress] win_probability fold <k>/<n> in <s> s``."""
    import re

    pooled = _synthetic_corpus(6)
    pooled = _attach_strength(pooled, chronological_strength(pooled))
    calibration_metrics(pooled, _games_frame(pooled), WinProbabilityParams.default())
    lines = [ln for ln in capsys.readouterr().err.splitlines() if ln.startswith("[progress] win_probability fold ")]
    assert [ln.split()[3] for ln in lines] == [f"{k}/5" for k in range(1, 6)]
    assert all(re.fullmatch(r"\[progress\] win_probability fold \d/5 in \d+\.\d s", ln) for ln in lines), lines


def test_model_expected_goals_runs_the_away_hazard_as_away():
    # Hand-written logistic hazards: the home flag (+0.8 log-odds) belongs to the home team only. The expected value
    # comes from the independent forward recursion (cycle 6, A3): the chain itself carried the defect R1.
    from silly_kicks.win_probability import WIN_PROBABILITY_TRAINING
    from tests.win_probability._forward_oracle import expected_goals

    params = WinProbabilityParams.default()
    model = WinProbabilityModel(params=params)
    model._beta, model._intercept, model._fitted = np.array([0.1, -0.005, 0.0, 0.8, 0.0]), -4.0, True

    def hz(sign, home):
        return lambda d, mm: 1.0 / (1.0 + np.exp(-(0.1 * sign * d - 0.005 * mm + 0.8 * home - 4.0)))

    n = params.regulation_minutes // params.interval_minutes
    want = expected_goals(hz(1, 1.0), hz(-1, 0.0), n_intervals=n, pad=params.lattice_pad)
    assert WIN_PROBABILITY_TRAINING.model_expected_goals(model, params) == pytest.approx(want, rel=1e-12)


def _two_length_corpus() -> pd.DataFrame:
    """Two matches of different lengths (m1 ends 7.5 minutes later and has no known home) with their own strengths."""
    pooled = _synthetic_corpus(2)
    last = pooled.groupby("game_id")["action_id"].transform("max").eq(pooled["action_id"])
    pooled.loc[last & pooled["game_id"].eq("m1"), "time_seconds"] = 3300.0
    pooled.loc[pooled["game_id"].eq("m1"), "home_team_id"] = None  # both sides of m1 at home 0
    strengths = {("m0", 1): 0.5, ("m0", 2): -0.3, ("m1", 1): -0.2, ("m1", 2): 0.4}
    pooled["base_strength"] = [strengths[(g, t)] for g, t in zip(pooled["game_id"], pooled["team_id"], strict=True)]
    return pooled


def test_model_goals_per_match_runs_each_match_over_its_length_and_its_strengths():
    """A3 (cycle 6): the mean over the matches of the chain from 0-0 over each match's own intervals (the minutes
    left as the fit's rows hold them), each team's own strength, man advantage 0. The expected value comes from the
    independent recursion, and it differs from the 90-minute, strength-0 value (non-vacuous)."""
    from silly_kicks.win_probability import WIN_PROBABILITY_TRAINING
    from tests.win_probability._forward_oracle import expected_goals

    params = WinProbabilityParams.default()
    model = WinProbabilityModel(params=params)
    beta, b0 = np.array([0.1, -0.005, 0.6, 0.8, 0.3]), -4.0
    model._beta, model._intercept, model._fitted = beta, b0, True
    pooled = _two_length_corpus()
    totals = []
    for final_min, (s_a, s_b), home_a in ((92.5, (0.5, -0.3), 1.0), (100.0, (-0.2, 0.4), 0.0)):
        n = int(np.ceil(final_min / params.interval_minutes))

        def hz(sign, strength, home, final_min=final_min, n=n):
            def h(d, m):
                left = final_min - (n - m) * params.interval_minutes
                return float(1.0 / (1.0 + np.exp(-(beta @ [sign * d, left, strength, home, 0.0] + b0))))

            return h

        totals.append(expected_goals(hz(1, s_a, home_a), hz(-1, s_b, 0.0), n_intervals=n, pad=params.lattice_pad))
    got = WIN_PROBABILITY_TRAINING.model_goals_per_match(model, pooled, _games_frame(pooled), params)
    assert got == pytest.approx(float(np.mean(totals)), rel=1e-12)
    assert abs(got - WIN_PROBABILITY_TRAINING.model_expected_goals(model, params)) > 1e-3


def test_model_goals_per_match_keeps_each_interval_beside_a_goal_with_no_time():
    """The fit leaves out a row of one team where the goal is its label, and of both where it is their score. The
    minutes left, the strength and the side of such a row are known, so the expected goals are those of the match."""
    from silly_kicks.win_probability import WIN_PROBABILITY_TRAINING

    params = WinProbabilityParams.default()
    model = WinProbabilityModel(params=params)
    model._beta, model._intercept, model._fitted = np.array([0.1, -0.005, 0.6, 0.8, 0.3]), -4.0, True
    pooled = _two_length_corpus()
    goal = pooled["type_id"].eq(SHOT) & pooled["result_id"].eq(SUCC)
    untimed = pooled.assign(time_seconds=pooled["time_seconds"].mask(goal.cumsum().eq(1) & goal))
    assert untimed["time_seconds"].isna().sum() == 1
    complete, got = (
        WIN_PROBABILITY_TRAINING.model_goals_per_match(model, table, _games_frame(table), params)
        for table in (pooled, untimed)
    )
    assert got == complete


@pytest.mark.parametrize(
    ("change", "gate", "ok"),
    [
        ({"ece": 0.10}, "ece_within_max", True),
        ({"ece": 0.1001}, "ece_within_max", False),
        ({"reliability_slope": 1.25}, "slope_within_tol", True),
        ({"reliability_slope": 0.7499}, "slope_within_tol", False),
        ({"model_goals_per_match": 2.99}, "goals_per_match_within_tol", True),
        ({"model_goals_per_match": 3.01}, "goals_per_match_within_tol", False),
    ],
)
def test_the_win_probability_gates_from_both_sides(change, gate, ok):
    """A2 (cycle 6): the model card's three criteria, each just inside and just outside its limit; the other two
    gates hold."""
    from silly_kicks.win_probability import WIN_PROBABILITY_TRAINING

    metrics = {"ece": 0.05, "reliability_slope": 1.0, "model_goals_per_match": 2.9, "corpus_goals_per_match": 2.9}
    gates = WIN_PROBABILITY_TRAINING.acceptance_gates(metrics | change, WinProbabilityParams.default())
    assert gates[gate] is ok
    assert all(v for k, v in gates.items() if k != gate)


def test_calibration_brier_scores_each_p_win_against_the_result(monkeypatch):
    # A stub serves known p_win and the targets are the teams' match results, so the out-of-fold Brier is known.
    import silly_kicks.win_probability as wp

    pooled = _synthetic_corpus(6)  # every match 1-1
    won = pooled["game_id"].isin(["m0", "m2"])  # here the away goal becomes a miss: the home team (1) wins 1-0
    pooled.loc[won & pooled["action_id"].eq(3), "result_id"] = FAIL
    pooled["p_win"] = np.linspace(0.1, 0.6, len(pooled))
    monkeypatch.setattr(wp, "compute_win_probability", lambda te, **kw: (te, None))
    y = (won & pooled["team_id"].eq(1)).to_numpy(dtype=float)  # the targets by construction; a draw is 0
    want = float(np.mean((pooled["p_win"].to_numpy() - y) ** 2))
    got = calibration_metrics(pooled, _games_frame(pooled), WinProbabilityParams.default())["brier"]
    assert got == pytest.approx(want)


def test_final_goals_read_the_library_rule_and_the_match_rows():
    # a shoot-out goal is no goal of the match; an own goal on a bad touch is one for the other team
    from scripts.train_win_probability import _team_final_goals

    assert _team_final_goals(_match_rows(_SHOOTOUT_MATCH)) == {1: 1, 2: 1}


def test_chronological_strength_reads_no_shootout_shot():
    # the trainer's strength reads the match rows only
    from scripts.train_win_probability import chronological_strength

    pooled = _match_rows(_SHOOTOUT_MATCH).assign(match_date="2022-12-18")
    later = _match_rows([(1, 10.0, 1, "pass", "success", float("nan"))], game_id=2).assign(match_date="2022-12-20")
    import pandas as pd

    s = chronological_strength(pd.concat([pooled, later], ignore_index=True))
    assert abs(s[(2, 1)] - (0.4 - 0.1)) < 1e-12  # team 1's supremacy over the match rows of game 1


def test_a_match_with_a_shot_of_no_xg_is_in_no_strength():
    """The supremacy of such a match is not known: with 0 for the shot, its team reads as the weaker one (ADR-152)."""
    pooled = _pooled(0.2)
    pooled.loc[pooled["game_id"].eq("m2") & pooled["team_id"].eq(1), "xg"] = np.nan
    strength = chronological_strength(pooled)
    assert strength[("m3", 1)] == pytest.approx(1.0) and strength[("m3", 2)] == pytest.approx(-1.0)  # m1 alone
