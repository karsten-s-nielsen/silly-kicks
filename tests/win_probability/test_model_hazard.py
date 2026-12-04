import sys

import numpy as np

from silly_kicks.win_probability import WinProbabilityModel, WinProbabilityParams


def _inject(m: WinProbabilityModel, beta, intercept):
    m._beta = np.asarray(beta, dtype="float64")
    m._intercept = float(intercept)
    m._isotonic = None
    m._fitted = True
    return m


def test_hazard_serves_pure_numpy_no_sklearn(monkeypatch):
    m = _inject(WinProbabilityModel(params=WinProbabilityParams.default()), [0.1, -0.01, 0.2, 0.05, 0.1], -3.0)
    monkeypatch.setitem(sys.modules, "sklearn", None)  # forbid sklearn at serve
    ph = m._hazard(score_diff=0, minutes_remaining=45.0, base_strength=0.0, home=True, man_advantage=0)
    assert 0.0 < ph < 1.0


def test_fit_then_serve_roundtrip(sample_two_match_actions, sample_games):
    m = WinProbabilityModel(params=WinProbabilityParams.default()).fit(sample_two_match_actions, games=sample_games)
    w, draw, loss = m.predict_outcome(
        score_diff=0, minutes_remaining=90.0, base_strength=0.0, home=True, man_advantage=0
    )
    assert abs(w + draw + loss - 1.0) < 1e-9


def test_kickoff_anchor_symmetric_when_no_home_effect():
    # §9.1 KICKOFF ANCHOR (TF63-PLAN-01): even strength + zero home coeff -> P(win)==P(loss) at (0-0).
    m = _inject(WinProbabilityModel(params=WinProbabilityParams.default()), [0.3, -0.005, 0.2, 0.0, 0.1], -3.0)
    w, _draw, loss = m.predict_outcome(
        score_diff=0, minutes_remaining=90.0, base_strength=0.0, home=True, man_advantage=0
    )
    assert abs(w - loss) < 1e-9


def test_kickoff_anchor_home_advantage_sign():
    m = _inject(WinProbabilityModel(params=WinProbabilityParams.default()), [0.3, -0.005, 0.2, 0.5, 0.1], -3.0)
    wh, _, _ = m.predict_outcome(score_diff=0, minutes_remaining=90.0, base_strength=0.0, home=True, man_advantage=0)
    wa, _, _ = m.predict_outcome(score_diff=0, minutes_remaining=90.0, base_strength=0.0, home=False, man_advantage=0)
    assert wh > wa


def _interval_training_with_a_missing_result(extra_foul: bool):
    import pandas as pd

    from silly_kicks.spadl import config as C
    from silly_kicks.win_probability._model import _build_interval_training
    from tests.win_probability.conftest import _match

    m = _match("g1", 600, 1800)
    if extra_foul:
        foul = m.iloc[[0]].assign(action_id=99, type_id=C.actiontype_id["foul"], result_id=C.result_id["fail"])
        m = pd.concat([m, foul], ignore_index=True)
    na = m.copy()
    na["result_id"] = na["result_id"].astype("Int64")
    na.loc[(na["action_id"] == 99) if extra_foul else na.index[2], "result_id"] = pd.NA  # the foul / B's failed shot
    games = pd.DataFrame({"game_id": ["g1"], "home_team_id": ["A"]})
    params = WinProbabilityParams.default()
    return _build_interval_training(m, games, None, params), _build_interval_training(na, games, None, params)


def test_interval_training_reads_a_foul_with_a_missing_result_as_no_card():
    for a, b in zip(*_interval_training_with_a_missing_result(extra_foul=True), strict=True):
        np.testing.assert_array_equal(a, b)


def test_interval_training_reads_a_missing_result_as_no_goal():
    # a shot with a missing result (a nullable result_id) is no goal and no red card, as in derive_match_states
    for a, b in zip(*_interval_training_with_a_missing_result(extra_foul=False), strict=True):
        np.testing.assert_array_equal(a, b)


def test_the_hazard_grid_is_the_scalar_hazard_case_by_case():
    """A3 (cycle 6): ``_hazard_grid`` evaluates the serve path's scalar ``_hazard`` on a grid of states (row ``i`` for
    ``minutes_remaining[i]``, column ``j`` for ``score_diffs[j]``), so the one feature order is pinned."""
    m = _inject(WinProbabilityModel(params=WinProbabilityParams.default()), [0.3, -0.005, 0.2, 0.5, 0.1], -3.0)
    diffs, minutes = np.arange(-3, 4), np.array([90.0, 45.5, 1.0])
    for home in (True, False):
        for adv in (-1, 0, 1):
            grid = m._hazard_grid(diffs, minutes, base_strength=0.4, home=home, man_advantage=adv)
            want = [
                [
                    m._hazard(
                        score_diff=int(d), minutes_remaining=float(t), base_strength=0.4, home=home, man_advantage=adv
                    )
                    for d in diffs
                ]
                for t in minutes
            ]
            np.testing.assert_allclose(grid, want, rtol=1e-15, atol=0.0)
