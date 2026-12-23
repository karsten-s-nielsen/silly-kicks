import contextlib

import numpy as np
import pandas as pd
import pytest

from silly_kicks.tracking import OrientationUnresolvedWarning, add_defensive_credit
from silly_kicks.tracking.defensive_credit import (
    DEFENSIVE_CREDIT_RULES,
    DefensiveCreditParams,
    _orchestration,
    compute_defensive_credits,
)
from silly_kicks.tracking.defensive_credit._params import (
    ANCHOR_TYPE_VALUES,
    RESOLUTION_VALUES,
    SIZING_VALUES,
)
from tests.tracking._defensive_credit_fixtures import NO_DIRECTION_SHAPES, frame_with_defender, no_direction, one_action
from tests.tracking.test_defensive_credit_aggregate import _missing, _pass_scene, _unlinked_recovery_scene

_LONG_COLS = [
    "game_id",
    "period_id",
    "action_id",
    "player_id",
    "team_id",
    "rule",
    "signed_value",
    "anchor_type",
    "frame_id",
    "sizing",
    "resolution",
    # ADR-077/Task 6: additive per-credit region-anchor columns (proximity/lane FOV companion).
    "origin_x",
    "origin_y",
    "region_radius",
]


def _shot_scene(fitted_xt):
    actions = one_action(type_name="shot", result_name="fail", start_x=95.0, start_y=34.0)
    actions["shot_blocked"] = pd.array([False], dtype="boolean")
    actions["cross_blocked"] = pd.array([pd.NA], dtype="boolean")
    # deterministic OFF-target so the orchestrator does not need the TF-48 frame fallback.
    actions["shot_on_target_derived"] = pd.array([False], dtype="boolean")
    actions["xg"] = [0.2]
    frames = frame_with_defender(defender_x=96.0, defender_y=34.0)
    return actions, frames


def test_long_form_schema_and_values(fitted_xt):
    actions, frames = _shot_scene(fitted_xt)
    out = compute_defensive_credits(actions, frames, xg_column="xg", xt=fitted_xt)
    assert list(out.columns) == _LONG_COLS
    assert (out["rule"] == "pressure_on_missed_shot").all()
    assert out["signed_value"].iloc[0] == pytest.approx(0.2)
    assert set(out["sizing"]) <= set(SIZING_VALUES)
    assert set(out["anchor_type"]) <= set(ANCHOR_TYPE_VALUES)
    assert set(out["resolution"]) <= set(RESOLUTION_VALUES)


def test_pressured_saved_shot_is_negative_end_to_end(fitted_xt):
    # THE P-1 regression at the orchestrator level.
    actions, frames = _shot_scene(fitted_xt)
    actions["shot_on_target_derived"] = pd.array([True], dtype="boolean")  # a save = on-target
    out = compute_defensive_credits(actions, frames, xg_column="xg", xt=fitted_xt)
    assert (out["rule"] == "failed_pressure_shot_on_target").all()
    assert out["signed_value"].iloc[0] == pytest.approx(-0.2)


def test_closed_vocabulary(fitted_xt):
    actions, frames = _shot_scene(fitted_xt)
    out = compute_defensive_credits(actions, frames, xg_column="xg", xt=fitted_xt)
    assert set(out["rule"]) <= set(DEFENSIVE_CREDIT_RULES)


def test_rules_gating_disables_a_rule(fitted_xt):
    actions, frames = _shot_scene(fitted_xt)
    params = DefensiveCreditParams(rules=frozenset(set(DEFENSIVE_CREDIT_RULES) - {"pressure_on_missed_shot"}))
    out = compute_defensive_credits(actions, frames, xg_column="xg", xt=fitted_xt, params=params)
    assert "pressure_on_missed_shot" not in set(out["rule"])
    out2 = compute_defensive_credits(actions, frames, xg_column="xg", xt=fitted_xt)
    assert "pressure_on_missed_shot" in set(out2["rule"])


def test_fired_but_unsizable_is_nan_row(fitted_xt):
    actions, frames = _shot_scene(fitted_xt)
    actions["xg"] = [np.nan]
    out = compute_defensive_credits(actions, frames, xg_column="xg", xt=fitted_xt)
    assert len(out) == 1 and np.isnan(out["signed_value"].iloc[0])


def test_no_defender_no_row(fitted_xt):
    actions, frames = _shot_scene(fitted_xt)
    frames.loc[frames["player_id"] == 900, "x"] = 80.0  # move defender far
    out = compute_defensive_credits(actions, frames, xg_column="xg", xt=fitted_xt)
    assert out.empty


# The declared long form, spelled out here so that a change of one declared dtype in the library turns the test red.
_DECLARED = dict.fromkeys(["game_id", "action_id", "player_id", "team_id", "rule", "anchor_type", "sizing"], "object")
_DECLARED |= {"period_id": "int64", "resolution": "object", "signed_value": "float64", "frame_id": "Int64"}
_DECLARED |= dict.fromkeys(["origin_x", "origin_y", "region_radius"], "float64")


def _game(game, act_kind, frm_kind, rows) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One game whose credit rows are `rows`: "none", "defender" (a pressured missed shot) or "actor" (a failed pass
    under pressure: the presser's row from the frames and the passer's row from the action)."""
    actions, frames = _shot_scene(None)
    if rows == "actor":
        actions = one_action(type_name="pass", result_name="fail", start_x=95.0, start_y=34.0, xg=np.nan)
        for c in ("shot_blocked", "shot_on_target_derived"):
            actions[c] = pd.array([pd.NA], dtype="boolean")
    actions["game_id"], actions["action_id"], frames["game_id"] = game, game, game
    if rows == "none":  # the defender moves away
        frames.loc[frames["player_id"] == 900, "x"] = 80.0
    if act_kind == "str":
        actions = actions.astype({c: str for c in ("game_id", "action_id", "team_id", "player_id")})
    ids = frames[["game_id", "player_id", "team_id"]].astype("Int64")  # production: NA ball row, category team
    frames[ids.columns] = (
        ids.astype("string").astype(object) if frm_kind == "str" else ids.astype({"team_id": "category"})
    )
    return actions, frames


def _credits(xt, *games: tuple[pd.DataFrame, pd.DataFrame]) -> pd.DataFrame:
    actions, frames = (pd.concat(p, ignore_index=True) for p in zip(*games, strict=True))
    return compute_defensive_credits(actions, frames, xg_column="xg", xt=xt)


@pytest.mark.parametrize("act_kind", ["int", "str"])
@pytest.mark.parametrize("frm_kind", ["production", "str"])
def test_the_long_form_has_its_declared_dtypes_for_any_rows_games_and_id_kinds(fitted_xt, act_kind, frm_kind):
    games = {rows: _game(g, act_kind, frm_kind, rows) for g, rows in enumerate(("none", "defender", "actor"), 1)}
    calls = {rows: _credits(fitted_xt, game) for rows, game in games.items()}
    empty4 = _game(4, act_kind, frm_kind, "none")  # a second credit-less game with its own ids
    calls |= {
        "all three": _credits(fitted_xt, *games.values()),
        "two empty": _credits(fitted_xt, games["none"], empty4),
    }
    actors = calls["actor"]["player_id"].astype(str).tolist()  # non-vacuous: each row source fired as named
    assert calls["none"].empty and len(calls["defender"]) and "100" in actors and "900" in actors
    wrong = {k: {c: str(t) for c, t in out.dtypes.items()} for k, out in calls.items()}
    assert all(w == _DECLARED for w in wrong.values()), wrong


def test_frame_lookup_is_period_aware_within_one_game(fitted_xt):
    # Spec W9.4 (owner ruling 2026-11-23, review A-02): the frame key is (period_id, frame_id). Frame 500 repeats
    # in both periods of one game: period 1 has a near defender, period 2 only a far one. A period-2 shot must
    # read period 2's frame, so no pressure credit fires.
    actions, _ = _shot_scene(fitted_xt)
    near_p1 = frame_with_defender(defender_x=96.0, defender_y=34.0, period_id=1)
    far_p2 = frame_with_defender(defender_x=80.0, defender_y=34.0, period_id=2)
    frames = pd.concat([near_p1, far_p2], ignore_index=True)
    out = compute_defensive_credits(actions.assign(period_id=2), frames, xg_column="xg", xt=fitted_xt)
    assert out.empty
    # non-vacuity: the same shot in period 1 reads the near defender and is credited
    out1 = compute_defensive_credits(actions.assign(period_id=1), frames, xg_column="xg", xt=fitted_xt)
    assert (out1["rule"] == "pressure_on_missed_shot").any()


def test_xg_column_missing_fails_loud(fitted_xt):
    actions, frames = _shot_scene(fitted_xt)
    actions = actions.drop(columns=["xg"])
    with pytest.raises(ValueError, match="xg_column"):
        compute_defensive_credits(actions, frames, xg_column="xg", xt=fitted_xt)


def test_mirror_invariance_home_vs_away(fitted_xt):
    """Same physical situation as a home and an away action -> identical action-LTR credit (ADR-028);
    asymmetric + extreme fixture so a y-symmetric one can't pass vacuously."""
    home_actions = one_action(type_name="shot", result_name="fail", start_x=95.0, start_y=20.0, team_id=10)
    home_actions["shot_blocked"] = pd.array([False], dtype="boolean")
    home_actions["xg"] = [0.2]
    home_actions["shot_on_target_derived"] = pd.array([False], dtype="boolean")
    home_frames = frame_with_defender(defender_x=96.0, defender_y=20.0, acting_team_id=10, home_team_id=10)
    home = compute_defensive_credits(home_actions, home_frames, xg_column="xg", xt=fitted_xt)

    # AWAY: acting team 20 != home(10). action-LTR (95,20) -> frame (10,48); defender frame (9,48).
    away_actions = one_action(type_name="shot", result_name="fail", start_x=95.0, start_y=20.0, team_id=20)
    away_actions["shot_blocked"] = pd.array([False], dtype="boolean")
    away_actions["xg"] = [0.2]
    away_actions["shot_on_target_derived"] = pd.array([False], dtype="boolean")
    away_frames = frame_with_defender(
        defender_x=9.0, defender_y=48.0, acting_team_id=20, home_team_id=10, defender_team_id=10
    )
    away = compute_defensive_credits(away_actions, away_frames, xg_column="xg", xt=fitted_xt)

    assert not home.empty and not away.empty
    assert home["signed_value"].iloc[0] == pytest.approx(away["signed_value"].iloc[0])
    assert home["rule"].iloc[0] == away["rule"].iloc[0]


def test_sizing_regression_dangerous_turnover_scores_higher(fitted_xt):
    """A turnover forced near the defending goal (high xT(origin)) >> the same turnover deep in own half."""

    def _pass_scene(sx):
        a = one_action(type_name="pass", result_name="fail", start_x=sx, start_y=34.0, team_id=10, player_id=5)
        a["shot_blocked"] = pd.array([pd.NA], dtype="boolean")
        a["xg"] = [np.nan]
        a["shot_on_target_derived"] = pd.array([pd.NA], dtype="boolean")
        f = frame_with_defender(defender_x=sx + 1.0, defender_y=34.0)
        return compute_defensive_credits(
            a, f, xg_column="xg", xt=fitted_xt, params=DefensiveCreditParams(rules=frozenset({"pressure_pass_fail"}))
        )

    near = _pass_scene(95.0)  # near attacked goal -> high xT(origin)
    deep = _pass_scene(10.0)  # own half -> low xT(origin)
    near_plus = near[near["signed_value"] > 0]["signed_value"].iloc[0]
    deep_plus = deep[deep["signed_value"] > 0]["signed_value"].iloc[0]
    assert near_plus > deep_plus


# --- the shot rules fire on the library's shot class only (owner ruling 2026-11-21; pre-4.144 they fired on every
# successful action, because a goal-on-target state read the result alone) ---
_SHOT_RULES = {"pressure_on_missed_shot", "failed_pressure_shot_on_target", "shot_block"}


def _scene(type_name, result_name, *, blocked=pd.NA, xg=np.nan):
    actions = one_action(type_name=type_name, result_name=result_name, start_x=95.0, start_y=34.0)
    actions["shot_blocked"] = pd.array([blocked], dtype="boolean")
    actions["cross_blocked"] = pd.array([pd.NA], dtype="boolean")
    actions["shot_on_target_derived"] = pd.array([pd.NA], dtype="boolean")
    actions["xg"] = [xg]
    return actions, frame_with_defender(defender_x=96.0, defender_y=34.0)


@pytest.mark.parametrize(
    ("type_name", "result_name", "blocked"),
    [
        ("pass", "success", pd.NA),
        ("dribble", "success", pd.NA),
        ("cross", "success", pd.NA),
        ("take_on", "success", pd.NA),
        ("pass", "success", True),  # a blocked flag on a non-shot does not make it a shot
    ],
)
def test_the_shot_rules_do_not_fire_on_a_non_shot(fitted_xt, type_name, result_name, blocked):
    actions, frames = _scene(type_name, result_name, blocked=blocked)
    out = compute_defensive_credits(actions, frames, xg_column="xg", xt=fitted_xt)
    assert not set(out["rule"]) & _SHOT_RULES


def test_a_successful_pass_counts_no_defensive_credit(fitted_xt):
    from silly_kicks.tracking import add_defensive_credit

    actions, frames = _scene("pass", "success")
    out = add_defensive_credit(actions, frames, xg_column="xg", xt=fitted_xt)
    assert out["n_defensive_credits"].iloc[0] == 0


@pytest.mark.parametrize("type_name", ["shot", "shot_penalty", "shot_freekick"])
def test_a_scored_shot_of_the_shot_class_still_fires_the_on_target_rule(fitted_xt, type_name):
    actions, frames = _scene(type_name, "success", xg=0.3)
    out = compute_defensive_credits(actions, frames, xg_column="xg", xt=fitted_xt)
    assert out["rule"].tolist() == ["failed_pressure_shot_on_target"]
    assert out["signed_value"].iloc[0] == pytest.approx(-0.3)


def test_an_action_with_no_linked_frame_gets_no_credit(fitted_xt):
    """An action with no frame within the link tolerance gets no credit that needs a frame (line B, ADR-141): the
    defenders of another frame of its game are not its defenders. On 4.154.0 the action read every frame of its
    game and was credited with a missing frame_id."""
    actions, _ = _shot_scene(fitted_xt)
    far = frame_with_defender(action_time=300.0, frame_id=900, defender_x=96.0, defender_y=34.0)
    with pytest.warns(UserWarning, match="link_rate 0.00"):  # the action links to no frame
        out = compute_defensive_credits(actions, far, xg_column="xg", xt=fitted_xt)
    assert out.empty
    # non-vacuity: the same defender in the action's own frame is credited
    near = frame_with_defender(defender_x=96.0, defender_y=34.0)
    out = compute_defensive_credits(actions, near, xg_column="xg", xt=fitted_xt)
    assert (out["rule"] == "pressure_on_missed_shot").any()


def test_a_rule_that_reads_no_frame_keeps_its_rows_for_an_action_with_no_linked_frame(fitted_xt):
    """`rule_recovery_double_credit` is sized from the events and reads no frame, so a failed pass with no linked frame
    keeps its two rows, with the link's mark (`frame_id` missing): the route of 4.80.0 keeps the action and lets each
    rule decide. The rules that read defenders give it no row: the frame of another time is not its frame."""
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
    actions["shot_blocked"] = pd.array([pd.NA, pd.NA], dtype="boolean")
    actions["cross_blocked"] = pd.array([pd.NA, pd.NA], dtype="boolean")
    actions["shot_on_target_derived"] = pd.array([pd.NA, pd.NA], dtype="boolean")
    actions["xg"] = [np.nan, np.nan]
    frames = frame_with_defender(defender_x=61.0, defender_y=34.0)  # one frame at 50 s: no action links to it
    with pytest.warns(UserWarning, match="link_rate 0.00"):
        out = compute_defensive_credits(actions, frames, xg_column="xg", xt=fitted_xt)
    assert out["rule"].tolist() == ["recovery_double_credit", "recovery_double_credit"]
    assert out["frame_id"].isna().all()


@pytest.mark.parametrize("shape", NO_DIRECTION_SHAPES)
def test_an_action_with_no_direction_and_a_credit_event_has_a_missing_total(fitted_xt, shape):
    """A failed pass under pressure in a frame whose direction does not resolve: `pressure_pass_fail` passes its event
    gates and cannot read the defenders, so the three totals are missing and the count is `<NA>` (line B, ADR-141),
    as for an action with no linked frame. Fails when the action is skipped and gets 0.0 and 0 (4.159.0)."""
    a, f = _pass_scene(fitted_xt)
    oriented = add_defensive_credit(a, f, xg_column="xg", xt=fitted_xt)
    assert oriented["defensive_credit_plus"].iloc[0] > 0  # non-vacuity: with its direction the pass is credited
    with pytest.warns(OrientationUnresolvedWarning):
        out = add_defensive_credit(a, no_direction(f, shape), xg_column="xg", xt=fitted_xt)
    assert _missing(out, 0)


@pytest.mark.parametrize("shape", NO_DIRECTION_SHAPES)
def test_an_action_with_no_direction_and_no_credit_event_keeps_0(fitted_xt, shape):
    """A successful pass passes no rule's event gate, so with no direction it keeps the released 0 in each total and
    the count 0: no rule could credit it."""
    actions, frames = _scene("pass", "success")
    with pytest.warns(OrientationUnresolvedWarning):
        out = add_defensive_credit(actions, no_direction(frames, shape), xg_column="xg", xt=fitted_xt)
    totals = ["defensive_credit_net", "defensive_credit_plus", "defensive_credit_minus"]
    assert out[totals].iloc[0].tolist() == [0.0] * 3
    assert out["n_defensive_credits"].iloc[0] == 0


class _DirectionReadError(Exception):
    """A rule read the direction of its context."""


def _guard_the_direction(monkeypatch: pytest.MonkeyPatch, built: list) -> None:
    """Give the rules a context whose direction raises when it is read, and record the ``(idx, linked)`` of each
    context that the orchestration builds."""

    class _Guarded(_orchestration.RuleContext):
        def __init__(self, **kwargs) -> None:
            super().__init__(**kwargs)
            built.append((kwargs["idx"], kwargs["linked"]))

        def __getattribute__(self, name: str):
            if name == "flip":
                raise _DirectionReadError
            return super().__getattribute__(name)

    monkeypatch.setattr(_orchestration, "RuleContext", _Guarded)


@pytest.mark.parametrize("shape", NO_DIRECTION_SHAPES)
def test_no_rule_reads_the_direction_of_an_action_that_has_none(fitted_xt, monkeypatch, shape):
    """The rules run for an action whose direction does not resolve, and none of them reads its direction. Fails when
    the action is skipped and gets no context (4.159.0). The same guard raises on the oriented action, whose rules read
    its direction (non-vacuity)."""
    a, f = _pass_scene(fitted_xt)
    built: list = []
    _guard_the_direction(monkeypatch, built)
    with pytest.raises(_DirectionReadError):
        compute_defensive_credits(a, f, xg_column="xg", xt=fitted_xt)
    built.clear()
    with pytest.warns(OrientationUnresolvedWarning):
        compute_defensive_credits(a, no_direction(f, shape), xg_column="xg", xt=fitted_xt)
    assert built == [(0, False)]


def _unresolved_warning(shape: str) -> contextlib.AbstractContextManager:
    """The check of the direction warning for a scene whose second action is of team 20: the function warns only when
    no action's direction resolves, and in the shape `acting_team` the action of team 20 keeps its direction."""
    return pytest.warns(OrientationUnresolvedWarning) if shape == "no_positions" else contextlib.nullcontext()


@pytest.mark.parametrize("shape", NO_DIRECTION_SHAPES)
def test_an_unresolved_direction_takes_the_unlinked_route(fitted_xt, shape):
    """An action whose direction does not resolve takes the route of an action with no linked frame: the rule that reads
    no frame (`recovery_double_credit`) gives the failed pass its two rows with the values of the unlinked route, and
    the rules that read the defenders give none. Each row keeps the frame that the action links to. Fails when the
    action is skipped and has no row (4.159.0)."""
    actions, far = _unlinked_recovery_scene()
    with pytest.warns(UserWarning, match="link_rate 0.00"):
        unlinked = compute_defensive_credits(actions, far, xg_column="xg", xt=fitted_xt)
    near = pd.concat(
        [
            frame_with_defender(action_time=t, frame_id=fid, defender_x=61.0, defender_y=34.0)
            for t, fid in ((300.0, 3000), (302.0, 3020))
        ],
        ignore_index=True,
    )
    oriented = compute_defensive_credits(actions, near, xg_column="xg", xt=fitted_xt)
    assert "pressure_pass_fail" in set(oriented["rule"])  # non-vacuity: oriented, a rule reads the defenders
    with _unresolved_warning(shape):
        out = compute_defensive_credits(actions, no_direction(near, shape), xg_column="xg", xt=fitted_xt)
    assert out["rule"].tolist() == ["recovery_double_credit", "recovery_double_credit"]
    pd.testing.assert_frame_equal(out.drop(columns="frame_id"), unlinked.drop(columns="frame_id"))
    assert out["frame_id"].tolist() == [3000, 3000]
