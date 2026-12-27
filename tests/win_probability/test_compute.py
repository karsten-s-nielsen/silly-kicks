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


def test_integer_game_id_works(sample_two_match_actions):
    # id-dtype: integer game_ids route through canonical_id_series without raising.
    a = sample_two_match_actions.copy()
    a["game_id"] = a["game_id"].map({"g1": 1, "g2": 2})
    games = pd.DataFrame({"game_id": [1, 2], "home_team_id": ["A", "A"]})
    m = _fitted(a, games)
    samples, report = compute_win_probability(a, model=m, games=games)
    assert report.n_matches_scored == 2
    assert len(samples) == len(a)


def _two_spellings(actions: pd.DataFrame, *, mixed: bool) -> pd.DataFrame:
    """Teams 366 (home) and 512 with a B own goal, a B red card and an A second yellow in each match.

    ``mixed`` spells A's goal and A's second yellow "366". The strength is NaN on A's goal rows, so only a canonical
    team key gives those rows A's strength.
    """
    b_shot = actions[actions["action_id"] == 2]  # B's missed shot: the template of the added rows
    added = [
        b_shot.assign(action_id=5, period_id=2, time_seconds=2800, result_id=OG),
        b_shot.assign(action_id=6, period_id=2, time_seconds=60, type_id=FOUL, result_id=RED),
        b_shot.assign(action_id=7, team_id="A", period_id=2, time_seconds=120, type_id=FOUL, result_id=YEL),
        b_shot.assign(action_id=8, team_id="A", period_id=2, time_seconds=180, type_id=FOUL, result_id=YEL),
    ]
    a = pd.concat([actions, *added], ignore_index=True).assign(player_id=9)
    a["team_id"] = a["team_id"].map({"A": 366, "B": 512}).astype(object)
    a["strength"] = a["team_id"].map({366: 0.3, 512: -0.2}).where(a["action_id"] != 1)
    if mixed:
        a.loc[a["action_id"].isin([1, 8]), "team_id"] = "366"
    return a


def test_two_spellings_of_one_team_tally_as_one_team(sample_two_match_actions, sample_games):
    # ADR-019: the goals, the red card and the second yellow tally under the canonical team; rows keep their spelling.
    games = sample_games.assign(home_team_id=366)
    one, two = (_two_spellings(sample_two_match_actions, mixed=m) for m in (False, True))
    s1, s2 = (derive_match_states(x, games=games, params=_P) for x in (one, two))
    pd.testing.assert_frame_equal(s2.drop(columns="team_id"), s1.drop(columns="team_id"))
    assert set(s2.loc[s2["action_id"] == 1, "team_id"]) == {"366"}
    last = s1.groupby("game_id").tail(1)[["own_score", "opp_score", "man_advantage"]]  # A's pass at 92.5 min
    assert last.to_numpy().tolist() == [[2, 1, 0], [2, 1, 0]]  # A 2 (goal, own goal) - B 1; one red each


def test_two_spellings_of_one_team_give_equal_fit_rows(sample_two_match_actions, sample_games):
    # ADR-019: 366 and "366" are ONE team in the hazard-fit rows (goals, own goal, red card, strength).
    games = sample_games.assign(home_team_id=366)
    one, two = (_two_spellings(sample_two_match_actions, mixed=m) for m in (False, True))
    x1, y1, g1 = _build_interval_training(one, games, "strength", _P)
    for got, want in zip(_build_interval_training(two, games, "strength", _P), (x1, y1, g1), strict=True):
        np.testing.assert_array_equal(got, want)
    assert y1.sum() == 6 and (x1[:, 2] != 0).all() and (x1[:, 4] != 0).any()  # 3 goals a match; strength; red


def test_two_spellings_of_one_team_score_as_one_team(sample_two_match_actions, sample_games):
    # ADR-019: a match with 366 and "366" is scored (base excluded it) with the values of the one-spelling match.
    games = sample_games.assign(home_team_id=366)
    one, two = (_two_spellings(sample_two_match_actions, mixed=m) for m in (False, True))
    m = WinProbabilityModel(params=_P).fit(one, games=games, strength_column="strength")
    (s1, r1), (s2, r2) = (
        compute_win_probability(x, model=m, games=games, strength_column="strength") for x in (one, two)
    )
    assert r2 == r1 and r1.n_matches_scored == 2
    cols = ["p_win", "p_draw", "p_loss", "win_prob_leverage", "win_prob_source"]
    pd.testing.assert_frame_equal(s2[cols], s1[cols])
    s0, _ = compute_win_probability(one, model=m, games=games)
    assert not np.allclose(s0["p_win"], s1["p_win"], equal_nan=True)  # the strength reaches the score


def test_games_frame_may_spell_the_game_id_another_way(sample_two_match_actions, sample_games):
    # ADR-019: the actions spell the games 1 and 2, the games frame "1" and "2"; the home team is still found.
    a = sample_two_match_actions.assign(game_id=sample_two_match_actions["game_id"].map({"g1": 1, "g2": 2}))
    g_int, g_str = (sample_games.assign(game_id=ids) for ids in ([1, 2], ["1", "2"]))
    s1, s2 = (derive_match_states(a, games=g, params=_P) for g in (g_int, g_str))
    pd.testing.assert_frame_equal(s2, s1)
    assert s1["state_source"].eq("resolved").all() and s1["home"].any()
    x1, x2 = (_build_interval_training(a, g, None, _P)[0] for g in (g_int, g_str))
    np.testing.assert_array_equal(x2, x1)


def test_two_spellings_of_one_game_are_one_match_in_the_fit(sample_two_match_actions, sample_games):
    # ADR-019: game 1 spelled 1 and "1" in one frame is ONE match in the hazard-fit rows.
    one = sample_two_match_actions.assign(game_id=sample_two_match_actions["game_id"].map({"g1": 1, "g2": 2}))
    two = one.astype({"game_id": object})
    two.loc[3:4, "game_id"] = "1"  # the last two rows of game 1
    games = sample_games.assign(game_id=[1, 2])
    for got, want in zip(*(_build_interval_training(x, games, None, _P) for x in (two, one)), strict=True):
        np.testing.assert_array_equal(got, want)
    two.loc[:1, "game_id"] = "1"  # the "1" spelling first: the fit runs (np.unique of mixed spellings raised)
    m1, m2 = (WinProbabilityModel(params=_P).fit(x, games=games) for x in (one, two))
    assert m1._beta is not None and m2._beta is not None
    assert (m2._beta.tolist(), m2._intercept) == (m1._beta.tolist(), m1._intercept)


def test_two_spellings_of_one_player_give_one_second_yellow(sample_two_match_actions, sample_games):
    # ADR-019: the yellows of player 9 and "9" are one player's two yellows, so A goes down to ten.
    games = sample_games.assign(home_team_id=366)
    one = _two_spellings(sample_two_match_actions, mixed=False)
    two = one.astype({"player_id": object})
    two.loc[two["action_id"] == 8, "player_id"] = "9"  # A's second yellow
    s1, s2 = (derive_match_states(x, games=games, params=_P) for x in (one, two))
    pd.testing.assert_frame_equal(s2, s1)


def test_two_spellings_of_one_game_are_one_game_when_scored(sample_two_match_actions, sample_games):
    # ADR-019: game 1 spelled 1 and "1" in one frame is ONE game for the states and the scores (base sorts the "1" row
    # after game 2 and splits the game, without an error); each row keeps its own spelling.
    one = sample_two_match_actions.assign(game_id=sample_two_match_actions["game_id"].map({"g1": 1, "g2": 2}))
    two = one.astype({"game_id": object})
    two.loc[1, "game_id"] = "1"  # A's goal, mid-match in game 1
    games = sample_games.assign(game_id=[1, 2])
    s1, s2 = (derive_match_states(x, games=games, params=_P) for x in (one, two))
    pd.testing.assert_frame_equal(s2.drop(columns="game_id"), s1.drop(columns="game_id"))
    assert [g for g in s2["game_id"] if isinstance(g, str)] == ["1"]
    m = _fitted(one, games)
    (w1, r1), (w2, r2) = (compute_win_probability(x, model=m, games=games) for x in (one, two))
    assert r2 == r1 and r1.n_matches_scored == 2
    pd.testing.assert_frame_equal(w2.drop(columns="game_id"), w1.drop(columns="game_id"))


def test_one_type_ids_fit_by_their_raw_ids(monkeypatch, sample_two_match_actions, sample_games):
    # The speed path: one-type team_id and game_id columns key the fit by their raw ids, never by canonical keys.
    import silly_kicks.id_compat as idc
    from silly_kicks.win_probability import _model

    for mod in (idc, _model):
        monkeypatch.setattr(mod, "canonical_id_series", lambda s: pytest.fail("keyed"), raising=False)
    for frame in (sample_two_match_actions, _two_spellings(sample_two_match_actions, mixed=False)):
        WinProbabilityModel(params=_P).fit(frame, games=sample_games)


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
