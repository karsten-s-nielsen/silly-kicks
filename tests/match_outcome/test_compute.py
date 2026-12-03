"""compute_match_outcome (TF-53 Task 2): mirror-consistency, census, honest-NaN, face validity."""

from __future__ import annotations

import pandas as pd
import pytest

from silly_kicks.match_outcome import MatchOutcomeParams, compute_match_outcome
from tests.match_outcome._helpers import PASS, SHOT, make_actions, rows_by

#: The naive baseline (both corrections OFF) -- used where a test asserts exact Poisson-binomial math.
#: The package DEFAULT is now both corrections ON (ADR-097), so PB-core assertions pin this explicitly.
_INDEP = MatchOutcomeParams(same_possession="independent", team_dependence="independent")


def _two_team(xgs_home, xgs_away, *, home=10, away=20, game_id=1):
    recs = [{"team_id": home, "type_id": SHOT, "xg": x} for x in xgs_home]
    recs += [{"team_id": away, "type_id": SHOT, "xg": x} for x in xgs_away]
    return make_actions(recs, game_id=game_id)


def test_two_team_rows_are_mirror_consistent():
    s, _ = compute_match_outcome(_two_team([0.5, 0.2], [0.3]), xg_column="xg")
    r = rows_by(s)
    r10, r20 = r[10], r[20]
    assert r10["p_win"] == pytest.approx(r20["p_loss"])
    assert r10["p_loss"] == pytest.approx(r20["p_win"])
    assert r10["p_draw"] == pytest.approx(r20["p_draw"])
    assert r10["xpoints"] == pytest.approx(3 * r10["p_win"] + r10["p_draw"])


def test_report_conserves():
    fx = pd.concat([_two_team([0.5], [0.4], game_id=1), _two_team([0.2], [0.1], game_id=2)], ignore_index=True)
    s, rep = compute_match_outcome(fx, xg_column="xg")
    assert rep.n_matches_scored + rep.n_matches_excluded_not_two_teams == rep.n_matches_in == 2
    assert rep.n_shots_with_xg + rep.n_shots_null_xg == rep.n_shots == 4
    assert len(s) == 4


def test_non_two_team_excluded_and_counted():
    one = make_actions([{"team_id": 10, "type_id": SHOT, "xg": 0.5}], game_id=9)  # single team
    two = _two_team([0.3], [0.3], game_id=1)
    _, rep = compute_match_outcome(pd.concat([one, two], ignore_index=True), xg_column="xg")
    assert rep.n_matches_in == 2 and rep.n_matches_scored == 1 and rep.n_matches_excluded_not_two_teams == 1


def test_no_shots_team_scores_zero():
    fx = make_actions([{"team_id": 10, "type_id": SHOT, "xg": 0.6}, {"team_id": 20, "type_id": PASS}], game_id=1)
    s, _ = compute_match_outcome(fx, xg_column="xg")
    r = rows_by(s)
    r10, r20 = r[10], r[20]
    # team 20 has no shot -> P(0)=1; team 10 wins iff it scores its one shot
    assert r10["p_win"] == pytest.approx(0.6)
    assert r20["p_loss"] == pytest.approx(0.6)
    assert r10["p_draw"] == pytest.approx(0.4)
    assert r20["expected_goals"] == 0.0


def test_nan_xg_shot_excluded_but_counted():
    fx = _two_team([0.5, float("nan")], [0.3], game_id=1)  # one NaN-xg shot for team 10
    s, rep = compute_match_outcome(fx, xg_column="xg", params=_INDEP)  # PB-core math: pin independent
    assert rep.n_shots == 3 and rep.n_shots_with_xg == 2 and rep.n_shots_null_xg == 1
    # the NaN shot is dropped from the pmf -> team 10 pmf is that of a single 0.5 shot
    r = rows_by(s)
    assert r[10]["p_win"] == pytest.approx(0.35)  # 0.5*(1-0.3)=0.35


def test_missing_xg_column_is_honest_all_draw():
    s, _ = compute_match_outcome(_two_team([0.5], [0.4]), xg_column="not_a_column")
    r = rows_by(s)
    assert r[10]["p_draw"] == pytest.approx(1.0)  # no xG -> 0-0 with certainty


def test_face_validity_ordering_and_magnitude():
    # West Ham (0.41 win in the course) has HIGHER total xG than Arsenal (0.33)
    arsenal = [0.3, 0.25, 0.2, 0.15, 0.15, 0.12, 0.1, 0.1, 0.1, 0.1]  # ~1.57
    westham = [0.4, 0.3, 0.25, 0.2, 0.15, 0.12, 0.1, 0.1, 0.1]  # ~1.72
    s, _ = compute_match_outcome(_two_team(arsenal, westham), xg_column="xg", params=_INDEP)  # PB-core anchor
    r = rows_by(s)
    r10, r20 = r[10], r[20]
    assert r20["p_win"] > r10["p_win"]  # higher-xG team more likely to win
    for col in ("p_win", "p_draw", "p_loss"):
        assert 0.15 < r10[col] < 0.55  # rough magnitude band (no tune-to-target)


def test_order_insensitive_and_pure():
    fx = _two_team([0.5, 0.2], [0.3, 0.1])
    before = fx.copy(deep=True)
    s1, _ = compute_match_outcome(fx, xg_column="xg")
    s2, _ = compute_match_outcome(fx.iloc[::-1].reset_index(drop=True), xg_column="xg")
    pd.testing.assert_frame_equal(
        s1.sort_values("team_id").reset_index(drop=True), s2.sort_values("team_id").reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(fx, before)  # input unmutated


def test_default_is_both_corrections():
    # ADR-097: the package default is collapse + dixon_coles, not the naive independent baseline.
    assert MatchOutcomeParams().same_possession == "collapse"
    assert MatchOutcomeParams().team_dependence == "dixon_coles"
    # Behaviourally: on a fixture with a same-possession multi-shot (collapse bites) and both teams
    # scoring (dixon tau bites), the DEFAULT compute (loads the bundled rho) differs from independent.
    fx = make_actions(
        [
            {"team_id": 10, "type_id": SHOT, "xg": 0.5, "time_seconds": 0.0},
            {"team_id": 10, "type_id": SHOT, "xg": 0.5, "time_seconds": 0.5},  # same possession as prev
            {"team_id": 20, "type_id": SHOT, "xg": 0.4, "time_seconds": 30.0},
        ],
        game_id=1,
    )
    default = rows_by(compute_match_outcome(fx, xg_column="xg")[0])  # both (bundled rho)
    indep = rows_by(compute_match_outcome(fx, xg_column="xg", params=_INDEP)[0])
    assert abs(default[10]["p_win"] - indep[10]["p_win"]) > 1e-3  # corrections move the number
    for r in (default, indep):  # both remain valid simplices
        assert abs(r[10]["p_win"] + r[10]["p_draw"] + r[10]["p_loss"] - 1.0) < 1e-12


def test_two_spellings_of_one_team_score_as_one_team():
    # ADR-019: 10 and "10" are ONE team, and its row takes the first spelling (base excluded the match). With the
    # default params, spadl.add_possessions must also see one team (no possession break at a spelling change).
    one = _two_team([0.5, 0.2], [0.3])
    two = one.astype({"team_id": object})
    two.loc[1, "team_id"] = "10"  # team 10's second shot
    for params in (_INDEP, MatchOutcomeParams()):
        (s1, r1), (s2, r2) = (compute_match_outcome(x, xg_column="xg", params=params) for x in (one, two))
        assert r2 == r1 and r1.n_matches_scored == 1
        pd.testing.assert_frame_equal(s2, s1)


def test_one_type_ids_compute_no_canonical_key(monkeypatch):
    # The speed path: one-type game_id and team_id columns key by their raw ids, never by canonical keys (ADR-019).
    import silly_kicks.id_compat as idc
    from silly_kicks.match_outcome import _compute

    for mod in (idc, _compute):
        monkeypatch.setattr(mod, "canonical_id_series", lambda s: pytest.fail("keyed"), raising=False)
    actions = _two_team([0.3, 0.2], [0.1])
    for frame in (actions, actions.astype({"team_id": str})):
        compute_match_outcome(frame, xg_column="xg")


def _probe_ignoring_bad_touch(real):
    """A local copy of the written-out rule that differs on an own goal on ``bad_touch`` (the mutation probe)."""
    from silly_kicks.spadl import config as _c

    def probe(actions):
        return real(actions) & ~actions["type_id"].eq(_c.actiontype_id["bad_touch"])

    return probe


def test_match_outcome_census_uses_goal_mask(monkeypatch):
    # the census counts own goals by the library rule: an own goal on a bad touch is one
    from silly_kicks.match_outcome import _compute
    from tests.match_outcome._helpers import BAD_TOUCH, OWNGOAL

    acts = make_actions(
        [{"team_id": 10, "type_id": SHOT, "xg": 0.3}, {"team_id": 20, "type_id": BAD_TOUCH, "result_id": OWNGOAL}]
    )
    assert compute_match_outcome(acts, xg_column="xg")[1].n_own_goals == 1
    monkeypatch.setattr(_compute, "owngoal_mask", _probe_ignoring_bad_touch(_compute.owngoal_mask))
    assert compute_match_outcome(acts, xg_column="xg")[1].n_own_goals == 0


def test_a_shootout_row_is_no_part_of_the_match():
    # for shots and goals, a row is in the match when its period is present and is not 5
    from tests.match_outcome._helpers import SHOT_PENALTY, SUCCESS

    base = _two_team([0.5, 0.2], [0.3])
    shootout = make_actions(
        [{"team_id": 10, "type_id": SHOT_PENALTY, "result_id": SUCCESS, "xg": 0.76},
         {"team_id": 20, "type_id": SHOT_PENALTY, "result_id": SUCCESS, "xg": 0.76}]
    ).assign(period_id=5)  # fmt: skip
    with_so = pd.concat([base, shootout], ignore_index=True)
    s0, r0 = compute_match_outcome(base, xg_column="xg")
    s1, r1 = compute_match_outcome(with_so, xg_column="xg")
    pd.testing.assert_frame_equal(s0, s1)
    assert r1.n_shots == r0.n_shots


def test_a_game_with_no_period_is_excluded_and_counted():
    # A row with no period is out of the match (owner ruling 135), so a game of such rows has no two teams.
    fx = make_actions(
        [
            {"team_id": 10, "type_id": SHOT, "xg": 0.3, "result_id": 0},
            {"team_id": 20, "type_id": SHOT, "xg": 0.2, "result_id": 0},
        ]
    )
    fx["period_id"] = pd.array([pd.NA, pd.NA], dtype="Int64")
    samples, rep = compute_match_outcome(fx, xg_column="xg")
    assert len(samples) == 0
    assert (rep.n_matches_in, rep.n_matches_scored, rep.n_matches_excluded_not_two_teams) == (1, 0, 1)


def test_a_table_with_no_period_column_keeps_every_row():
    # No period_id column (possible on the independent path, which needs no possessions): no period rule applies.
    fx = make_actions(
        [
            {"team_id": 10, "type_id": SHOT, "xg": 0.3, "result_id": 0},
            {"team_id": 20, "type_id": SHOT, "xg": 0.2, "result_id": 0},
        ]
    )
    params = MatchOutcomeParams(same_possession="independent")
    without, _ = compute_match_outcome(fx.drop(columns=["period_id"]), xg_column="xg", params=params)
    with_col, _ = compute_match_outcome(fx, xg_column="xg", params=params)
    pd.testing.assert_frame_equal(without, with_col)


def test_a_team_only_in_the_shootout_leaves_a_one_team_match():
    # The two-team count reads the match rows: a team with rows only in period 5 is no team of the match.
    fx = make_actions(
        [
            {"team_id": 10, "type_id": SHOT, "xg": 0.3, "result_id": 0},
            {"team_id": 20, "type_id": SHOT, "xg": 0.78, "period_id": 5},
        ]
    )
    samples, rep = compute_match_outcome(fx, xg_column="xg")
    assert len(samples) == 0
    assert (rep.n_matches_in, rep.n_matches_scored, rep.n_matches_excluded_not_two_teams) == (1, 0, 1)


def test_rows_with_a_missing_game_id_are_no_match():
    # as before this release: a row with no game id belongs to no game, so the census counts no match for it
    fx = pd.concat([_two_team([0.5], [0.4], game_id=1), _two_team([0.2], [0.1], game_id=2)], ignore_index=True)
    fx["game_id"] = pd.array([1, 1, pd.NA, pd.NA], dtype="Int64")
    _, rep = compute_match_outcome(fx, xg_column="xg")
    assert (rep.n_matches_in, rep.n_matches_scored, rep.n_matches_excluded_not_two_teams) == (1, 1, 0)
