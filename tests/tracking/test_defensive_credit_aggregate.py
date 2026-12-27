import numpy as np
import pandas as pd
import pytest

from silly_kicks.spadl import config as spadlconfig
from silly_kicks.tracking import add_defensive_credit, compute_defensive_credits
from tests.tracking._defensive_credit_fixtures import frame_with_defender, one_action


def _pass_scene(fitted_xt):
    a = one_action(type_name="pass", result_name="fail", start_x=95.0, start_y=34.0, team_id=10, player_id=5)
    a["shot_blocked"] = pd.array([pd.NA], dtype="boolean")
    a["cross_blocked"] = pd.array([pd.NA], dtype="boolean")
    a["shot_on_target_derived"] = pd.array([pd.NA], dtype="boolean")  # present -> no TF-48 fallback
    a["xg"] = [np.nan]
    f = frame_with_defender(defender_x=96.0, defender_y=34.0)
    return a, f


def test_aggregate_excludes_acting_team_passer_debit(fitted_xt):
    a, f = _pass_scene(fitted_xt)
    out = add_defensive_credit(a, f, xg_column="xg", xt=fitted_xt)
    # pressure_pass_fail emits +presser(team 20) and -passer(team 10). Aggregate is defending-scoped:
    # net reflects the DEFENDING credit only, not cancel to 0.
    assert out["defensive_credit_plus"].iloc[0] > 0
    assert out["defensive_credit_minus"].iloc[0] == 0.0  # -passer excluded (acting team)
    assert out["defensive_credit_net"].iloc[0] == pytest.approx(out["defensive_credit_plus"].iloc[0])
    assert out["n_defensive_credits"].iloc[0] >= 1


def test_aggregate_always_finite_no_credit_action(fitted_xt):
    a, f = _pass_scene(fitted_xt)
    f.loc[f["player_id"] == 900, "x"] = 60.0  # defender far -> no credit
    out = add_defensive_credit(a, f, xg_column="xg", xt=fitted_xt)
    assert out["defensive_credit_net"].iloc[0] == 0.0
    assert out["n_defensive_credits"].iloc[0] == 0


def test_aggregate_is_pure(fitted_xt):
    a, f = _pass_scene(fitted_xt)
    before = a.copy()
    add_defensive_credit(a, f, xg_column="xg", xt=fitted_xt)
    pd.testing.assert_frame_equal(a, before)  # input unmutated


@pytest.mark.parametrize("column", ["time_seconds", "period_id"])
def test_an_action_with_no_time_or_period_has_a_missing_credit(fitted_xt, column):
    """An action with no time or no period links to no frame, so the rule that can credit it cannot decide: its four
    credit values are missing, not the 0 of an action that no defender credits (line B, ADR-141). Fails when the
    action with no time or no period gets 0.0 or 0. The other action, at the same place with its time and its
    period, keeps its credit."""
    a, f = _pass_scene(fitted_xt)
    two = pd.concat([a, a.assign(action_id=2)], ignore_index=True)
    cols = ["defensive_credit_net", "defensive_credit_plus", "defensive_credit_minus"]
    complete = add_defensive_credit(two, f, xg_column="xg", xt=fitted_xt)
    assert (complete["defensive_credit_plus"] > 0).all()  # non-vacuity: with its time, each action has a credit
    place = two[column].astype("float64")
    place.iloc[1] = np.nan
    out = add_defensive_credit(two.assign(**{column: place}), f, xg_column="xg", xt=fitted_xt)
    assert out[cols].iloc[[1]].isna().to_numpy().all()
    assert out["n_defensive_credits"].isna().tolist() == [False, True]
    keep = [*cols, "n_defensive_credits"]
    pd.testing.assert_frame_equal(out[keep].iloc[[0]], complete[keep].iloc[[0]])


@pytest.mark.parametrize(("column", "lost"), [("time_seconds", False), ("period_id", True)])
def test_a_goal_kick_with_no_time_keeps_the_zero_that_no_rule_changes(fitted_xt, column, lost):
    """No rule credits a goal kick, wherever it stands in its period. With no period it has no place in its game."""
    a, f = _pass_scene(fitted_xt)
    out = add_defensive_credit(
        a.assign(type_id=spadlconfig.actiontype_id["goalkick"], **{column: np.nan}), f, xg_column="xg", xt=fitted_xt
    )
    four = out[["defensive_credit_net", "defensive_credit_plus", "defensive_credit_minus", "n_defensive_credits"]]
    assert four.isna().to_numpy().tolist() == [[lost] * 4]
    assert four.fillna(0).eq(0).to_numpy().all()


_CREDIT = ["defensive_credit_net", "defensive_credit_plus", "defensive_credit_minus"]


def _missing(out: pd.DataFrame, row: int) -> bool:
    """The four credit values of the action at ``row`` are missing."""
    return bool(out[_CREDIT].iloc[row].isna().all()) and bool(pd.isna(out["n_defensive_credits"].iloc[row]))


def _later(actions: pd.DataFrame, rows, seconds: float = 400.0) -> pd.DataFrame:
    """``actions`` with the actions at ``rows`` moved ``seconds`` later, so that they link to no frame."""
    t = actions["time_seconds"].astype("float64")
    t.iloc[rows] = t.iloc[rows] + seconds
    return actions.assign(time_seconds=t)


def test_an_unlinked_action_at_a_rule_that_reads_its_defenders_has_a_missing_credit(fitted_xt):
    """A failed pass passes the event gates of `pressure_pass_fail`, and that rule then reads the defenders of the
    linked frame. With no linked frame the rule cannot decide, so the four values are missing (line B, ADR-141).
    Fails when the action gets 0.0 and 0, or the credit of another frame of its game (4.154.0: 0.933 and 1, from
    the frame 400 s away). The other action, linked to the frame, keeps its credit."""
    a, f = _pass_scene(fitted_xt)
    two = pd.concat([a, a.assign(action_id=2)], ignore_index=True)
    out = add_defensive_credit(_later(two, [1]), f, xg_column="xg", xt=fitted_xt)
    assert _missing(out, 1)
    assert out["defensive_credit_plus"].iloc[0] > 0  # non-vacuity: the linked action is credited


def _unlinked_recovery_scene():
    """A failed pass and the opponent's interception 2 s later; the only frame is at 50 s, so neither action links.
    `rule_recovery_double_credit` reads no frame and gives the pass two rows; `pressure_pass_fail` reads defenders."""
    passing = one_action(
        action_id=1, type_name="pass", result_name="fail", start_x=60.0, end_x=70.0, time_seconds=300.0
    )
    regain = one_action(
        action_id=2,
        type_name="interception",
        result_name="success",
        team_id=20,
        player_id=200,
        start_x=70.0,
        end_x=70.0,
        time_seconds=302.0,
    )
    actions = pd.concat([passing, regain], ignore_index=True)
    for col in ("shot_blocked", "cross_blocked", "shot_on_target_derived"):
        actions[col] = pd.array([pd.NA, pd.NA], dtype="boolean")
    actions["xg"] = [np.nan, np.nan]
    return actions, frame_with_defender(defender_x=61.0, defender_y=34.0)


def test_an_unlinked_action_with_rows_of_a_rule_that_reads_no_frame_has_a_missing_credit(fitted_xt):
    """The aggregate is a sum over the rules. The unlinked failed pass gets two `recovery_double_credit` rows, and
    `pressure_pass_fail` cannot decide it: the sum is not known, so the four values are missing (line B, ADR-141). The
    long form keeps the two rows. Fails when the pass gets the sum of the recovery rows alone (0.667 and 1),
    or the credit of another frame of its game (4.154.0: 1.267 and 2)."""
    actions, frames = _unlinked_recovery_scene()
    with pytest.warns(UserWarning, match="link_rate 0.00"):
        long = compute_defensive_credits(actions, frames, xg_column="xg", xt=fitted_xt)
    assert long["rule"].tolist() == ["recovery_double_credit", "recovery_double_credit"]  # non-vacuity
    with pytest.warns(UserWarning, match="link_rate 0.00"):
        out = add_defensive_credit(actions, frames, xg_column="xg", xt=fitted_xt)
    assert _missing(out, 0)


def _possession_with_shot(*, shot: bool):
    """A successful pass by team 10 at 300 s, then (when ``shot``) a shot of the same possession 2 s later. The only
    frame is at 50 s, so no action links."""
    passing = one_action(
        action_id=1, type_name="pass", result_name="success", start_x=80.0, end_x=95.0, time_seconds=300.0
    )
    rows = [passing]
    if shot:
        rows.append(
            one_action(action_id=2, type_name="shot", result_name="fail", start_x=95.0, end_x=105.0, time_seconds=302.0)
        )
    actions = pd.concat(rows, ignore_index=True)
    n = len(actions)
    actions["shot_blocked"] = pd.array([False] * n, dtype="boolean")
    actions["cross_blocked"] = pd.array([pd.NA] * n, dtype="boolean")
    actions["shot_on_target_derived"] = pd.array([False] * n, dtype="boolean")
    actions["xg"] = [0.2] * n
    return actions, frame_with_defender(defender_x=81.0, defender_y=34.0)


def test_an_unlinked_successful_pass_is_missing_only_when_its_possession_ends_in_a_shot(fitted_xt):
    """`failed_marking_through_ball` has two event gates (a successful pass, and a shot later in the possession) and
    one frame signal (the line break). An unlinked successful pass with a later shot passes the event gates, and the
    rule cannot decide it: its credit is missing. With no later shot the rule gives it no row whatever its frame: its
    credit is 0.0 and 0, as for a linked action. Fails when the missing signal alone makes the credit missing (both
    passes missing), or when an unlinked action gets 0.0 and 0 at a rule that cannot decide it."""
    with pytest.warns(UserWarning, match="link_rate 0.00"):
        with_shot = add_defensive_credit(*_possession_with_shot(shot=True), xg_column="xg", xt=fitted_xt)
    assert _missing(with_shot, 0)
    with pytest.warns(UserWarning, match="link_rate 0.00"):
        no_shot = add_defensive_credit(*_possession_with_shot(shot=False), xg_column="xg", xt=fitted_xt)
    assert no_shot[_CREDIT].iloc[0].tolist() == [0.0, 0.0, 0.0]
    assert no_shot["n_defensive_credits"].iloc[0] == 0


def _linked_shot(type_name: str, on_target):
    a = one_action(type_name=type_name, result_name="fail", start_x=95.0, start_y=34.0)
    a["shot_blocked"] = pd.array([False], dtype="boolean")
    a["cross_blocked"] = pd.array([pd.NA], dtype="boolean")
    a["shot_on_target_derived"] = pd.array([on_target], dtype="boolean")
    a["xg"] = [0.2]
    return a, frame_with_defender(defender_x=96.0, defender_y=34.0)


def test_a_linked_open_play_shot_with_no_on_target_state_has_a_missing_credit(fitted_xt):
    """A linked open-play shot that is not a goal is credited by `pressure_on_missed_shot` when it is off target, and
    by `failed_pressure_shot_on_target` when it is on target. With no on-target state neither rule can decide it, so
    its credit is missing (line B, ADR-141). Fails when it gets 0.0 and 0 (4.154.0)."""
    out = add_defensive_credit(*_linked_shot("shot", pd.NA), xg_column="xg", xt=fitted_xt)
    assert _missing(out, 0)
    off = add_defensive_credit(*_linked_shot("shot", False), xg_column="xg", xt=fitted_xt)
    assert off["defensive_credit_plus"].iloc[0] == pytest.approx(0.2)  # non-vacuity: a known state is credited


@pytest.mark.parametrize("type_name", ["shot_penalty", "shot_freekick"])
def test_a_set_piece_shot_that_is_not_a_goal_keeps_a_credit_of_zero(fitted_xt, type_name):
    """The two pressure rules read the on-target state of an open-play shot only (the reference narrowing). A penalty
    or a free-kick shot that is not a goal gets no row from them whatever its state, so its credit is 0.0 and 0, not
    missing. Fails when the narrowing is read as an unknown state."""
    out = add_defensive_credit(*_linked_shot(type_name, pd.NA), xg_column="xg", xt=fitted_xt)
    assert out[_CREDIT].iloc[0].tolist() == [0.0, 0.0, 0.0]
    assert out["n_defensive_credits"].iloc[0] == 0


def test_a_linked_action_with_no_start_point_at_a_rule_that_anchors_there_has_a_missing_credit(fitted_xt):
    """`pressure_pass_fail` reads the defenders at the start point of a failed pass. A linked failed pass with no start
    point gives that lookup no anchor, so the rule cannot decide it and its credit is missing. Fails when it gets 0.0
    and 0 (4.154.0). The same pass with its start point is credited."""
    a, f = _pass_scene(fitted_xt)
    out = add_defensive_credit(a.assign(start_x=np.nan), f, xg_column="xg", xt=fitted_xt)
    assert _missing(out, 0)
    assert add_defensive_credit(a, f, xg_column="xg", xt=fitted_xt)["defensive_credit_plus"].iloc[0] > 0
