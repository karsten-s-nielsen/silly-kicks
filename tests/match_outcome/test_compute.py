"""compute_match_outcome (TF-53 Task 2): mirror-consistency, census, honest-NaN, face validity."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.match_outcome import (
    MATCH_OUTCOME_COLUMNS,
    MATCH_OUTCOME_METRIC_COLUMNS,
    MatchOutcomeParams,
    OpenFigure,
    compute_match_outcome,
)
from tests.invariants._no_time import actions as made
from tests.match_outcome._helpers import PASS, SHOT, make_actions, rows_by
from tests.spadl.test_goals import _probe_ignoring_bad_touch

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


# --- A shot beside an action with no time: the value, its mark and its range ---

_COLLAPSE = MatchOutcomeParams(team_dependence="independent")


def test_a_shot_that_can_be_in_the_possession_of_another_shot():
    """The second shot has no time: 0 to 12 s, so 6 s in the middle, in the possession of the first one. Together they
    are one chance of 1 - 0.8 * 0.7 = 0.44. From 7 s on they are two: one goal at 0.38 and two at 0.06."""
    table = made("1 shot 0 fail xg=0.2", "1 shot ? fail xg=0.3", "1 pass 12", "2 shot 30 fail xg=0.5")
    samples, report = compute_match_outcome(table, xg_column="xg", params=_COLLAPSE, with_range=True)
    assert rows_by(samples)[1]["p_win"] == pytest.approx(0.44 * 0.5)
    assert samples["n_open_shots"].tolist() == [2, 2] and samples["n_open_shots"].dtype == "Int64"
    ranges = {(o.team_id, o.figure): o for o in report.open_figures or ()}
    got = ranges[1, "p_win"]
    assert isinstance(got, OpenFigure)
    assert (got.lowest, got.highest) == (pytest.approx(0.22), pytest.approx(0.38 * 0.5 + 0.06))
    assert {figure for _, figure in ranges} == {"p_win", "p_draw", "p_loss", "xpoints"}  # no goal more is expected
    plain, report = compute_match_outcome(table, xg_column="xg", params=_COLLAPSE)
    assert report.open_figures is None
    pd.testing.assert_frame_equal(plain, samples)


_OPEN_SHOTS = {
    #: At both ends of the gap the two stand on one second. Between them they can be 7 s apart.
    "two in one gap": (("1 pass 0", "1 shot ? fail", "1 shot ? fail", "1 pass 20", "2 shot 30"), 2),
    #: The pass joins the two shots from 3 s to 7 s.
    "beside a pass with no time": (("1 shot 0 fail", "1 pass ?", "1 shot 10 fail", "2 shot 30"), 2),
    #: A gap of 15 s holds a break of 7 s at each place of the pass.
    "far from each other": (("1 shot 0 fail", "1 pass ?", "1 shot 15 fail", "2 shot 30"), 0),
    #: The gap is 14 s at least, so the pass is 7 s from one of the two at each place. With 13 s it can join them.
    "two limits apart": (("1 shot 0 fail", "1 pass ?", "1 shot 14 fail", "2 shot 30"), 0),
    "less than two limits apart": (("1 shot 0 fail", "1 pass ?", "1 shot 13 fail", "2 shot 30"), 2),
    #: A shot of the other team ends the possession.
    "a shot of each team": (("1 shot 0 fail", "2 shot ? fail", "1 shot 4 fail"), 0),
    #: Alone it can be with the shot at 0 s or with none.
    "a shot with no xG": (("1 shot 0 fail", "1 shot ? fail xg=nan", "1 pass 12", "2 shot 30"), 0),
    "each time known": (("1 shot 0 fail", "1 shot 6 fail", "2 shot 30"), 0),
}


@pytest.mark.parametrize("case", list(_OPEN_SHOTS))
def test_the_open_shots(case):
    rows, want = _OPEN_SHOTS[case]
    samples, _ = compute_match_outcome(made(*rows), xg_column="xg", params=_COLLAPSE)
    assert samples["n_open_shots"].tolist() == [want, want]


def test_a_match_with_each_time_looks_for_no_open_shot(monkeypatch):
    from silly_kicks.match_outcome import _compute

    monkeypatch.setattr(_compute, "_open_shots", lambda *a: pytest.fail("no shot of this match can be open"))
    table = made(*_OPEN_SHOTS["each time known"][0])
    samples, report = compute_match_outcome(table, xg_column="xg", params=_COLLAPSE, with_range=True)
    assert samples["n_open_shots"].tolist() == [0, 0] and report.open_figures == ()


def test_with_each_shot_alone_nothing_is_open():
    table = made("1 shot 0 fail", "1 shot ? fail", "1 pass 12", "2 shot 30")
    samples, report = compute_match_outcome(table, xg_column="xg", params=_INDEP, with_range=True)
    assert samples["n_open_shots"].tolist() == [0, 0] and report.open_figures == ()


def test_a_table_with_no_row_has_no_open_figure():
    _, report = compute_match_outcome(made("1 shot 0").iloc[:0], xg_column="xg", with_range=True)
    assert report.open_figures == ()


def test_the_mark_is_no_figure():
    assert list(MATCH_OUTCOME_COLUMNS)[-1] == "n_open_shots"
    assert "n_open_shots" not in MATCH_OUTCOME_METRIC_COLUMNS


def test_the_range_reads_the_gap_of_a_possession():
    """The two shots of team 1 are one chance only with each gap under 7 s: at no end of the range, and not with the
    two at one second."""
    rows = ("1 shot 9 fail", "1 foul ?", "1 interception ?", "1 shot 24 fail", "2 shot 45 fail")
    table = made(*rows).assign(xg=[0.3, np.nan, np.nan, 0.3, 0.3])
    _, report = compute_match_outcome(table, xg_column="xg", params=_COLLAPSE, with_range=True)
    assert "p_win" in {o.figure for o in report.open_figures or ()}
