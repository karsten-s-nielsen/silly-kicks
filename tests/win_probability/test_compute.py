import numpy as np
import pandas as pd
import pytest

from silly_kicks.spadl import config as C
from silly_kicks.win_probability import (
    WinProbabilityModel,
    WinProbabilityParams,
    compute_win_probability,
    goal_leverage,
)
from silly_kicks.win_probability._model import _build_interval_training
from silly_kicks.win_probability._state import derive_match_states

PASS = C.actiontype_id["pass"]
FOUL = C.actiontype_id["foul"]
SUCC = C.result_id["success"]
OG = C.result_id["owngoal"]
RED = C.result_id["red_card"]
YEL = C.result_id["yellow_card"]
_P = WinProbabilityParams.default()


def _fitted(actions, games):
    return WinProbabilityModel(params=_P).fit(actions, games=games)


def test_conservation_and_counts(sample_two_match_actions, sample_games):
    m = _fitted(sample_two_match_actions, sample_games)
    _, report = compute_win_probability(sample_two_match_actions, model=m, games=sample_games)
    assert report.n_matches_in == 2
    assert report.n_matches_scored == 2
    assert report.n_matches_excluded_not_two_teams == 0
    assert report.n_matches_scored + report.n_matches_excluded_not_two_teams == report.n_matches_in
    assert report.n_actions == len(sample_two_match_actions)


@pytest.mark.parametrize("mark", [None, np.nan, pd.NA], ids=["None", "nan", "NA"])
def test_a_match_with_no_home_team_has_no_value(sample_two_match_actions, sample_games, mark):
    m = _fitted(sample_two_match_actions, sample_games)
    games = sample_games.astype({"home_team_id": object})
    games.loc[1, "home_team_id"] = mark
    samples, _ = compute_win_probability(sample_two_match_actions, model=m, games=games)
    none = samples["game_id"] == "g2"
    assert samples.loc[none, "p_win"].isna().all()
    assert samples.loc[~none, "p_win"].notna().all()


def test_all_actions_have_a_row(sample_two_match_actions, sample_games):
    m = _fitted(sample_two_match_actions, sample_games)
    samples, _ = compute_win_probability(sample_two_match_actions, model=m, games=sample_games)
    assert len(samples) == len(sample_two_match_actions)


def test_non_two_team_excluded_and_counted(sample_two_match_actions, sample_games):
    # add a one-team game g3 (only team A) -> excluded_not_two_teams, NaN metrics, counted.
    g3 = pd.DataFrame(
        {
            "game_id": ["g3", "g3"],
            "action_id": [0, 1],
            "period_id": [1, 1],
            "team_id": ["A", "A"],
            "time_seconds": [10, 20],
            "type_id": [PASS, PASS],
            "result_id": [SUCC, SUCC],
        }
    )
    actions = pd.concat([sample_two_match_actions, g3], ignore_index=True)
    m = _fitted(sample_two_match_actions, sample_games)
    samples, report = compute_win_probability(actions, model=m, games=sample_games)
    assert report.n_matches_in == 3
    assert report.n_matches_excluded_not_two_teams == 1
    g3_rows = samples[samples["game_id"] == "g3"]
    assert (g3_rows["win_prob_source"] == "excluded_not_two_teams").all()
    assert g3_rows["p_win"].isna().all()


def test_scored_probs_sum_to_one(sample_two_match_actions, sample_games):
    m = _fitted(sample_two_match_actions, sample_games)
    samples, _ = compute_win_probability(sample_two_match_actions, model=m, games=sample_games)
    scored = samples[samples["win_prob_source"] == "scored"].dropna(subset=["p_win"])
    s = scored["p_win"] + scored["p_draw"] + scored["p_loss"]
    assert np.allclose(s.to_numpy(), 1.0, atol=1e-9)


def test_table_lookup_matches_predict_outcome(sample_two_match_actions, sample_games):
    # SPEC-12: the per-match table lookup must equal a direct predict_outcome roll for an action's state.
    m = _fitted(sample_two_match_actions, sample_games)
    states = derive_match_states(sample_two_match_actions, games=sample_games, params=_P)
    samples, _ = compute_win_probability(sample_two_match_actions, model=m, games=sample_games)
    # pick g1 action_id 0 (0-0, early, team A home)
    st = states[(states["game_id"] == "g1") & (states["action_id"] == 0)].iloc[0]
    w, draw, loss = m.predict_outcome(
        score_diff=int(st["score_diff"]),
        minutes_remaining=float(st["minutes_remaining"]),
        base_strength=0.0,
        home=bool(st["home"]),
        man_advantage=int(st["man_advantage"]),
    )
    row = samples[(samples["game_id"] == "g1") & (samples["action_id"] == 0)].iloc[0]
    assert abs(row["p_win"] - w) < 1e-9 and abs(row["p_draw"] - draw) < 1e-9 and abs(row["p_loss"] - loss) < 1e-9


def test_goal_leverage_aligns(sample_two_match_actions, sample_games):
    m = _fitted(sample_two_match_actions, sample_games)
    samples, _ = compute_win_probability(sample_two_match_actions, model=m, games=sample_games)
    lev = goal_leverage(sample_two_match_actions, model=m, games=sample_games)
    assert len(lev) == len(sample_two_match_actions)
    np.testing.assert_allclose(lev.to_numpy(), samples["win_prob_leverage"].to_numpy(), equal_nan=True, atol=1e-12)


def test_purity_no_mutation(sample_two_match_actions, sample_games):
    m = _fitted(sample_two_match_actions, sample_games)
    snap = sample_two_match_actions.copy()
    compute_win_probability(sample_two_match_actions, model=m, games=sample_games)
    pd.testing.assert_frame_equal(sample_two_match_actions, snap)


def _with_cards(actions: pd.DataFrame) -> pd.DataFrame:
    """Each match with a B own goal, a B red card and an A second yellow more. The strength misses on A's goal rows."""
    b_shot = actions[actions["action_id"] == 2]  # B's missed shot: the template of the added rows
    added = [
        b_shot.assign(action_id=5, period_id=2, time_seconds=2800, result_id=OG),
        b_shot.assign(action_id=6, period_id=2, time_seconds=60, type_id=FOUL, result_id=RED),
        b_shot.assign(action_id=7, team_id="A", period_id=2, time_seconds=120, type_id=FOUL, result_id=YEL),
        b_shot.assign(action_id=8, team_id="A", period_id=2, time_seconds=180, type_id=FOUL, result_id=YEL),
    ]
    a = pd.concat([actions, *added], ignore_index=True).assign(player_id="9")
    return a.assign(strength=a["team_id"].map({"A": 0.3, "B": -0.2}).where(a["action_id"] != 1))


def test_goals_and_cards_tally_by_team(sample_two_match_actions, sample_games):
    states = derive_match_states(_with_cards(sample_two_match_actions), games=sample_games, params=_P)
    last = states.groupby("game_id").tail(1)[["own_score", "opp_score", "man_advantage"]]  # A's pass at 92.5 min
    assert last.to_numpy().tolist() == [[2, 1, 0], [2, 1, 0]]  # A 2 (goal, own goal) - B 1; one red each


def test_the_fit_rows_hold_the_goals_the_strength_and_the_red_card(sample_two_match_actions, sample_games):
    x, y, _ = _build_interval_training(_with_cards(sample_two_match_actions), sample_games, "strength", _P)
    assert y.sum() == 6 and (x[:, 2] != 0).all() and (x[:, 4] != 0).any()  # 3 goals a match; strength; red


def test_the_strength_reaches_the_score(sample_two_match_actions, sample_games):
    a = _with_cards(sample_two_match_actions)
    m = WinProbabilityModel(params=_P).fit(a, games=sample_games, strength_column="strength")
    with_it, report = compute_win_probability(a, model=m, games=sample_games, strength_column="strength")
    assert report.n_matches_scored == 2
    without, _ = compute_win_probability(a, model=m, games=sample_games)
    assert not np.allclose(without["p_win"], with_it["p_win"], equal_nan=True)


def _with_a_pass(actions, place, period_id, time_seconds=np.nan):
    """``g1`` with one more pass of team A, with no time by default, before the row ``place`` of its table."""
    g1 = actions[actions["game_id"] == "g1"]
    row = g1.iloc[[0]].assign(period_id=period_id, time_seconds=time_seconds, type_id=PASS, result_id=SUCC)
    g1 = pd.concat([g1.iloc[:place], row, g1.iloc[place:]]).assign(action_id=range(len(g1) + 1))
    return pd.concat([g1, actions[actions["game_id"] != "g1"]], ignore_index=True)


@pytest.mark.parametrize("period_id", [2, 3])
def test_a_match_with_no_known_end_says_so(sample_two_match_actions, sample_games, period_id):
    """The last pass of ``g1`` has no time, in the last period or in one of its own. Each other row keeps the
    probabilities that the rows with a time give, and the mark says that the end of the match is not known."""
    m = _fitted(sample_two_match_actions, sample_games)
    known, _ = compute_win_probability(sample_two_match_actions, model=m, games=sample_games)
    actions = _with_a_pass(sample_two_match_actions, 5, period_id)
    got, _ = compute_win_probability(actions, model=m, games=sample_games)
    old = got.drop(index=got.index[actions["time_seconds"].isna().to_numpy()]).reset_index(drop=True)
    figures = ["p_win", "p_draw", "p_loss", "win_prob_leverage"]
    pd.testing.assert_frame_equal(old[figures], known[figures])
    assert old.groupby("game_id")["win_prob_source"].unique().map(list).to_dict() == {
        "g1": ["scored_end_unknown"],
        "g2": ["scored"],
    }


def test_the_end_of_a_match_is_known_beside_other_actions_with_no_time(sample_two_match_actions, sample_games):
    """A pass with no time at the end of the first half, and one that a pass with a time follows."""
    m = _fitted(sample_two_match_actions, sample_games)
    for place, period_id in ((3, 1), (4, 2)):
        actions = _with_a_pass(sample_two_match_actions, place, period_id)
        got, _ = compute_win_probability(actions, model=m, games=sample_games)
        timed = got[~actions["time_seconds"].isna().to_numpy()]
        assert timed["win_prob_source"].eq("scored").all()


def test_a_row_of_the_shoot_out_does_not_hang_on_the_end(sample_two_match_actions, sample_games):
    """No minute is left there, whenever the match ended."""
    m = _fitted(sample_two_match_actions, sample_games)
    actions = _with_a_pass(_with_a_pass(sample_two_match_actions, 5, 2), 6, 5, time_seconds=10.0)
    got, _ = compute_win_probability(actions, model=m, games=sample_games)
    assert got["win_prob_source"].tolist()[4:7] == ["scored_end_unknown", "scored_end_unknown", "scored"]
