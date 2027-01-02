"""The match-outcome dependence trainer reads the library goal rule and the match rows only."""

from __future__ import annotations

import numpy as np

from silly_kicks.typed_ids import to_typed_ids
from tests.spadl.test_goals import _SHOOTOUT_MATCH, _match_rows


def test_match_tuples_read_the_match_rows_and_the_library_rule():
    from scripts.train_match_outcome_dependence import _match_tuples

    (home_xgs, away_xgs, home_goals, away_goals) = _match_tuples(to_typed_ids(_match_rows(_SHOOTOUT_MATCH)), "xg")[0]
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
