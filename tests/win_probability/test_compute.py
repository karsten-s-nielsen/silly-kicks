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


def test_a_shootout_row_is_no_part_of_the_fit(sample_two_match_actions, sample_games):
    """A shoot-out row (period 5) adds no goal and no clock to the hazard fit (`spadl._goals.in_match_mask`, ADR-138):
    the interval rows and the coefficients equal those of the match without the shoot-out."""
    shootout = pd.DataFrame(
        {"game_id": ["g1"] * 3, "action_id": [100, 101, 102], "period_id": [5, 5, 5], "team_id": ["A", "B", "A"],
         "time_seconds": [1.0, 2.0, 3.0], "type_id": [C.actiontype_id["shot_penalty"]] * 3,
         "result_id": [C.result_id["success"], C.result_id["fail"], C.result_id["success"]]}
    )  # fmt: skip
    with_shootout = pd.concat([sample_two_match_actions, shootout], ignore_index=True)
    built = [_build_interval_training(x, sample_games, None, _P) for x in (with_shootout, sample_two_match_actions)]
    for got, want in zip(*built, strict=True):
        np.testing.assert_array_equal(got, want)
    m1, m2 = (_fitted(x, sample_games) for x in (sample_two_match_actions, with_shootout))
    assert m1._beta is not None and m2._beta is not None
    assert (m2._beta.tolist(), m2._intercept) == (m1._beta.tolist(), m1._intercept)


def test_a_shootout_row_has_the_end_state_probabilities_and_no_leverage(sample_two_match_actions, sample_games):
    # a shoot-out row gets the end state of the match and a leverage of 0
    import numpy as np
    import pandas as pd

    from silly_kicks.spadl import config as C
    from silly_kicks.win_probability import WinProbabilityModel, compute_win_probability

    g1 = sample_two_match_actions[sample_two_match_actions["game_id"] == "g1"]
    shootout = pd.DataFrame(
        {"game_id": ["g1", "g1"], "action_id": [100, 101], "period_id": [5, 5], "team_id": ["A", "B"],
         "time_seconds": [1.0, 2.0], "type_id": [C.actiontype_id["shot_penalty"]] * 2,
         "result_id": [C.result_id["success"], C.result_id["fail"]]}
    )  # fmt: skip
    acts = pd.concat([g1, shootout], ignore_index=True)
    out, _ = compute_win_probability(acts, model=WinProbabilityModel.bundled(), games=sample_games)
    p5 = out[out["period_id"] == 5]
    assert len(p5) == 2
    assert (p5["win_prob_leverage"] == 0.0).all()
    # g1 ends 1-1: both teams get the probabilities of the same end state (score level, 0 minutes left)
    assert np.isfinite(p5[["p_win", "p_draw", "p_loss"]].to_numpy()).all()
    assert np.allclose(p5["p_win"].to_numpy(), p5["p_win"].iloc[0]) and np.allclose(
        p5["p_draw"].to_numpy(), p5["p_draw"].iloc[0]
    )
    # the match rows keep the values they have without the shoot-out
    base, _ = compute_win_probability(g1, model=WinProbabilityModel.bundled(), games=sample_games)
    pd.testing.assert_frame_equal(out[out["period_id"] != 5].reset_index(drop=True), base.reset_index(drop=True))


def test_win_prob_leverage_states_the_change_of_the_win_probability():
    # high for a late go-ahead goal; low for a late equalizer by a trailing team
    from silly_kicks.feature_glossary import FEATURE_GLOSSARY

    text = FEATURE_GLOSSARY["win_prob_leverage"].definition
    assert "late go-ahead goal" in text
    assert "late equalizer by a trailing team" in text
    assert "High for a late equalizer" not in text


def test_the_leverage_glossary_entry_reads_a_late_equalizer_by_a_trailing_team_as_low():
    # the leverage is the change of the win probability: a late go-ahead goal is high, a late equalizer by a trailing
    # team is low (the entry once said "high for a late equalizer")
    from silly_kicks.feature_glossary import glossary_entry

    text = " ".join(glossary_entry("win_prob_leverage").definition.split())
    assert "High for a late go-ahead goal; low for a late equalizer by a trailing team" in text
