"""The match-outcome dependence trainer reads the library goal rule and the match rows only."""

from __future__ import annotations

import numpy as np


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


def test_match_tuples_read_the_match_rows_and_the_library_rule():
    from scripts.train_match_outcome_dependence import _match_tuples

    (home_xgs, away_xgs, home_goals, away_goals) = _match_tuples(_match_rows(_SHOOTOUT_MATCH), "xg")[0]
    assert (home_goals, away_goals) == (1, 1)  # the shoot-out decides no score; the own goal counts for team 2
    assert np.allclose(sorted(home_xgs), [0.4]) and np.allclose(sorted(away_xgs), [0.1])  # no shoot-out xG


# ---- the refit's acceptance gates in metrics.json; the fit check is the direct optimum check -----------


def _synthetic_matches(n: int = 240, seed: int = 0) -> list[tuple]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        home, away = rng.uniform(0.05, 0.4, rng.integers(4, 14)), rng.uniform(0.05, 0.4, rng.integers(4, 14))
        out.append((home, away, int(rng.poisson(home.sum())), int(rng.poisson(away.sum()))))
    return out


def test_a_refit_passes_its_acceptance_gates():
    from scripts.train_match_outcome_dependence import acceptance_gates, fit_rho

    matches = _synthetic_matches()
    gates, detail = acceptance_gates(matches, fresh_rho=fit_rho(matches), committed_rho=-0.02)
    assert gates == {"rho_inside_bounds": True, "fit_reaches_the_likelihood_optimum": True}
    assert {"nll_fresh", "nll_committed", "nll_rho_zero", "oof_nll_fresh"} <= set(detail)


def test_a_rho_moved_beyond_the_fit_tolerance_fails_the_fit_check():
    from scripts.train_match_outcome_dependence import FIT_XATOL, acceptance_gates, fit_rho

    matches = _synthetic_matches()
    moved = fit_rho(matches) + 50 * FIT_XATOL
    gates, _ = acceptance_gates(matches, fresh_rho=moved, committed_rho=0.0)
    assert gates["fit_reaches_the_likelihood_optimum"] is False


def test_a_rho_at_a_bound_fails_the_bounds_gate():
    from scripts.train_match_outcome_dependence import acceptance_gates

    gates, _ = acceptance_gates(_synthetic_matches(), fresh_rho=0.4999, committed_rho=0.0)
    assert gates["rho_inside_bounds"] is False


def test_the_fit_check_reads_no_committed_rho():
    from scripts.train_match_outcome_dependence import acceptance_gates, fit_rho

    matches = _synthetic_matches()
    rho = fit_rho(matches)
    a, _ = acceptance_gates(matches, fresh_rho=rho, committed_rho=-0.4)
    b, _ = acceptance_gates(matches, fresh_rho=rho, committed_rho=0.4)
    assert a == b


def test_acceptance_gates_pass_a_refit_of_the_same_matches_in_any_order():
    # the fit check reads the fit, not the match order: a refit of the same matches in any order passes
    from scripts.train_match_outcome_dependence import acceptance_gates, fit_rho

    matches = _synthetic_matches()
    committed = fit_rho(matches)
    rng = np.random.default_rng(7)
    for _ in range(4):
        perm = [matches[i] for i in rng.permutation(len(matches))]
        gates, _ = acceptance_gates(perm, fresh_rho=fit_rho(perm), committed_rho=committed)
        assert gates["fit_reaches_the_likelihood_optimum"] is True


def test_acceptance_gates_pass_when_the_fresh_rho_fits_the_data_better():
    # refit mode (ADR-130): the fresh rho replaces the committed one on purpose; it fits the matches no worse
    from scripts.train_match_outcome_dependence import acceptance_gates, fit_rho

    matches = _synthetic_matches()
    gates, detail = acceptance_gates(matches, fresh_rho=fit_rho(matches), committed_rho=0.3)
    assert gates == {"rho_inside_bounds": True, "fit_reaches_the_likelihood_optimum": True}
    assert detail["nll_fresh"] <= detail["nll_committed"]


def test_acceptance_gates_pass_a_refit_against_a_tighter_optimum():
    # the arithmetic of a tighter optimum differs only by rounding: the committed rho passes against it
    from typing import cast

    from scipy.optimize import OptimizeResult, minimize_scalar

    from scripts.train_match_outcome_dependence import acceptance_gates, fit_rho
    from silly_kicks.match_outcome._training import _nll  # the likelihood the trainer fits

    matches = _synthetic_matches()
    committed = fit_rho(matches)
    tight = cast(
        OptimizeResult,
        minimize_scalar(lambda r: _nll(r, matches), bounds=(-0.5, 0.5), method="bounded", options={"xatol": 1e-12}),
    )
    gates, detail = acceptance_gates(matches, fresh_rho=committed, committed_rho=float(tight.x))
    assert gates["fit_reaches_the_likelihood_optimum"] is True
    assert detail["nll_drop_at_neighbours"] <= 0.0
