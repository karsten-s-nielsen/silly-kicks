"""SkillCorner: the restart is its own derived row (ADR-135; action-time repair spec r15 sections 4.2, 4.18).

``infer_restarts(pp)`` reads ``player_possession`` rows in reception order, with SPADL-frame places in each
possession team's own frame (the converter's transform), and returns one derived row per restart marker.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from silly_kicks.spadl import config as spadlconfig
from silly_kicks.spadl._skillcorner_inference import infer_restarts
from silly_kicks.tracking._gk_geometry import _CORNER_X, _RULE_POINT

_T = spadlconfig.actiontype_id
_R = spadlconfig.result_id
_B = spadlconfig.bodypart_id

_DEFAULTS: dict[str, object] = {
    "period": 1,
    "team_id": "A",
    "x_start": 50.0,
    "y_start": 34.0,
    "x_end": 55.0,
    "y_end": 34.0,
    "game_interruption_before": "",
    "game_interruption_after": "",
}


def _pp(rows: list[dict]) -> pd.DataFrame:
    """Possessions in reception order; each lasts 2 s and the next starts 3 s after its start."""
    out = []
    for i, r in enumerate(rows):
        d = dict(_DEFAULTS)
        d.update(r)
        d.setdefault("event_id", f"e{i}")
        d.setdefault("start_seconds", 10.0 + 3.0 * i)
        d.setdefault("time_seconds", float(d["start_seconds"]) + 2.0)  # type: ignore[arg-type]
        out.append(d)
    return pd.DataFrame(out)


def _kinds(rows: pd.DataFrame) -> list[str]:
    names = spadlconfig.actiontypes
    return [names[int(t)] for t in rows["type_id"]]


# --- the count rule ---------------------------------------------------------------------------------------------


def test_paired_markers_are_one_restart() -> None:
    pp = _pp([{"game_interruption_after": "corner_for"}, {"game_interruption_before": "corner_for"}])
    out = infer_restarts(pp)
    assert len(out) == 1
    assert out["original_event_id"].tolist() == ["e1"]


def test_before_only_marker_is_one_restart() -> None:
    pp = _pp([{}, {"game_interruption_before": "throw_in_for"}])
    out = infer_restarts(pp)
    assert _kinds(out) == ["throw_in"]
    assert out["original_event_id"].tolist() == ["e1"]


def test_after_only_marker_is_one_restart_keyed_to_the_next_possession() -> None:
    pp = _pp([{"game_interruption_after": "free_kick_against"}, {"game_interruption_before": "goal_kick_for"}])
    out = infer_restarts(pp).sort_values("time_seconds").reset_index(drop=True)
    assert _kinds(out) == ["freekick_crossed", "goalkick"]
    assert out["original_event_id"].tolist() == ["e1", "e1"]


def test_a_period_end_restart_is_not_counted() -> None:
    pp = _pp([{"game_interruption_after": "corner_for"}, {"period": 2}])
    assert len(infer_restarts(pp)) == 0


# --- the team ---------------------------------------------------------------------------------------------------


def test_before_marker_team_for_and_against() -> None:
    pp = _pp([{"team_id": "B"}, {"team_id": "A", "game_interruption_before": "corner_against"}])
    assert infer_restarts(pp)["team_id"].tolist() == ["B"]


def test_after_only_marker_team_is_relative_to_the_marked_possession() -> None:
    pp = _pp([{"team_id": "B", "game_interruption_after": "throw_in_against"}, {"team_id": "B"}, {"team_id": "A"}])
    assert infer_restarts(pp)["team_id"].tolist() == ["A"]


def test_disagreeing_pair_takes_the_before_marker() -> None:
    pp = _pp(
        [
            {"team_id": "A", "game_interruption_after": "free_kick_for"},
            {"team_id": "A", "game_interruption_before": "free_kick_against"},
            {"team_id": "B"},
        ]
    )
    assert infer_restarts(pp)["team_id"].tolist() == ["B"]


# --- the subtype ------------------------------------------------------------------------------------------------


def test_corner_short_when_the_first_possession_is_the_teams_within_15_m() -> None:
    pp = _pp(
        [
            {"x_end": 100.0, "y_end": 60.0},
            {"game_interruption_before": "corner_for", "x_start": 100.0, "y_start": 60.0},
        ]
    )
    assert _kinds(infer_restarts(pp)) == ["corner_short"]


def test_corner_crossed_when_the_first_reception_is_far() -> None:
    pp = _pp(
        [
            {"x_end": 100.0, "y_end": 60.0},
            {"game_interruption_before": "corner_for", "x_start": 90.0, "y_start": 40.0},
        ]
    )
    assert _kinds(infer_restarts(pp)) == ["corner_crossed"]


def test_corner_crossed_when_the_other_team_receives() -> None:
    pp = _pp(
        [
            {"x_end": 100.0, "y_end": 60.0},
            {"team_id": "B", "game_interruption_before": "corner_against", "x_start": 4.0, "y_start": 10.0},
        ]
    )
    out = infer_restarts(pp)
    assert _kinds(out) == ["corner_crossed"]
    assert out["team_id"].tolist() == ["A"]


def test_after_only_restart_takes_the_crossed_subtype() -> None:
    pp = _pp([{"game_interruption_after": "corner_for", "x_end": 100.0, "y_end": 60.0}, {"team_id": "B"}])
    assert _kinds(infer_restarts(pp)) == ["corner_crossed"]


def test_corner_with_no_known_side_measures_to_the_nearer_flag() -> None:
    # The first possession of the period carries the marker: no previous possession gives the side.
    pp = _pp([{"game_interruption_before": "corner_for", "x_start": 102.0, "y_start": 3.0}])
    out = infer_restarts(pp)
    assert _kinds(out) == ["corner_short"]
    assert out["start_x"].iloc[0] == _CORNER_X
    assert math.isnan(out["start_y"].iloc[0])


def test_free_kick_with_no_known_spot_is_crossed() -> None:
    # a carries an "after" marker of another restart kind, so its end gives this free kick no place.
    pp = _pp(
        [
            {"game_interruption_after": "throw_in_for"},
            {"game_interruption_before": "free_kick_for", "x_start": 55.0, "y_start": 34.0},
        ]
    )
    out = infer_restarts(pp)
    fk = out[out["type_id"] != _T["throw_in"]]
    assert _kinds(fk) == ["freekick_crossed"]
    assert fk[["start_x", "start_y"]].isna().all(axis=None)


# --- the start --------------------------------------------------------------------------------------------------


def test_goal_kick_starts_at_the_rule_point() -> None:
    pp = _pp([{"team_id": "B"}, {"game_interruption_before": "goal_kick_for"}])
    out = infer_restarts(pp)
    assert (out["start_x"].iloc[0], out["start_y"].iloc[0]) == _RULE_POINT


def test_corner_starts_at_the_flag_on_the_side_of_the_previous_end() -> None:
    pp = _pp([{"x_end": 98.0, "y_end": 64.0}, {"game_interruption_before": "corner_for"}])
    out = infer_restarts(pp)
    assert (out["start_x"].iloc[0], out["start_y"].iloc[0]) == (_CORNER_X, spadlconfig.field_width)


def test_corner_side_is_mirrored_into_the_restart_teams_frame() -> None:
    # B's possession ended at its own y = 64; in A's frame that is y = 4, the near touchline.
    pp = _pp([{"team_id": "B", "x_end": 7.0, "y_end": 64.0}, {"game_interruption_before": "corner_for"}])
    out = infer_restarts(pp)
    assert (out["start_x"].iloc[0], out["start_y"].iloc[0]) == (_CORNER_X, 0.0)


def test_throw_in_starts_at_the_previous_end_x_on_its_touchline() -> None:
    pp = _pp([{"x_end": 40.0, "y_end": 66.0}, {"game_interruption_before": "throw_in_for"}])
    out = infer_restarts(pp)
    assert (out["start_x"].iloc[0], out["start_y"].iloc[0]) == (40.0, spadlconfig.field_width)


def test_free_kick_starts_at_the_previous_end_in_the_restart_teams_frame() -> None:
    pp = _pp([{"team_id": "B", "x_end": 30.0, "y_end": 10.0}, {"game_interruption_before": "free_kick_for"}])
    out = infer_restarts(pp)
    assert out["start_x"].iloc[0] == pytest.approx(spadlconfig.field_length - 30.0)
    assert out["start_y"].iloc[0] == pytest.approx(spadlconfig.field_width - 10.0)


@pytest.mark.parametrize(
    ("marker", "start"),
    [("corner_for", (_CORNER_X, np.nan)), ("goal_kick_for", _RULE_POINT), ("throw_in_for", (np.nan, np.nan))],
)
def test_a_restart_after_an_after_only_restart_has_no_place_but_its_rule(marker: str, start: tuple) -> None:
    pp = _pp([{"game_interruption_after": "free_kick_for"}, {"game_interruption_before": marker}])
    out = infer_restarts(pp)
    row = out[out["type_id"] != _T["freekick_crossed"]].iloc[0]
    np.testing.assert_array_equal([row["start_x"], row["start_y"]], np.asarray(start, dtype=float))


# --- the end ----------------------------------------------------------------------------------------------------


def test_end_is_the_first_reception_in_the_restart_teams_frame() -> None:
    pp = _pp([{}, {"team_id": "B", "game_interruption_before": "throw_in_against", "x_start": 20.0, "y_start": 30.0}])
    out = infer_restarts(pp)
    assert out["end_x"].iloc[0] == pytest.approx(spadlconfig.field_length - 20.0)
    assert out["end_y"].iloc[0] == pytest.approx(spadlconfig.field_width - 30.0)


def test_after_only_restart_ends_at_its_start() -> None:
    pp = _pp([{"game_interruption_after": "free_kick_for", "x_end": 60.0, "y_end": 20.0}, {"team_id": "B"}])
    out = infer_restarts(pp)
    assert (out["end_x"].iloc[0], out["end_y"].iloc[0]) == (out["start_x"].iloc[0], out["start_y"].iloc[0])


# --- the result -------------------------------------------------------------------------------------------------


def test_result_success_when_the_first_possession_is_the_teams() -> None:
    pp = _pp([{}, {"game_interruption_before": "throw_in_for"}])
    out = infer_restarts(pp)
    assert out["result_id"].tolist() == [_R["success"]]
    assert out["result_source"].tolist() == ["inferred"]


def test_result_fail_when_the_other_team_receives() -> None:
    pp = _pp([{}, {"team_id": "B", "game_interruption_before": "throw_in_against"}])
    assert infer_restarts(pp)["result_id"].tolist() == [_R["fail"]]


@pytest.mark.parametrize(
    ("next_team", "goal_marker", "expected"),
    [("B", "goal_against", "success"), ("A", "goal_against", "fail"), ("A", "goal_for", "success")],
)
def test_after_only_restart_followed_by_a_goal(next_team: str, goal_marker: str, expected: str) -> None:
    # A's corner, then a goal with no possession between: the goal marker names its own possession's side.
    pp = _pp(
        [{"game_interruption_after": "corner_for"}, {"team_id": next_team, "game_interruption_before": goal_marker}]
    )
    corner = infer_restarts(pp)
    assert corner["result_id"].tolist() == [_R[expected]]


def test_after_only_restart_followed_by_another_restart_fails() -> None:
    pp = _pp([{"game_interruption_after": "corner_for"}, {"team_id": "A", "game_interruption_before": "goal_kick_for"}])
    out = infer_restarts(pp)
    corner = out[out["type_id"] == _T["corner_crossed"]]
    assert corner["result_id"].tolist() == [_R["fail"]]


# --- the time and the row fields --------------------------------------------------------------------------------


def test_time_of_a_restart_with_a_first_possession_is_a_placeholder() -> None:
    pp = _pp([{}, {"game_interruption_before": "throw_in_for", "start_seconds": 40.0}])
    out = infer_restarts(pp)
    assert out["time_seconds"].tolist() == [pytest.approx(39.98)]
    assert out["time_source"].tolist() == ["placeholder"]


def test_time_of_an_after_only_restart_is_order_only() -> None:
    pp = _pp([{"game_interruption_after": "throw_in_for"}, {"team_id": "B", "start_seconds": 40.0}])
    out = infer_restarts(pp)
    assert out["time_seconds"].tolist() == [pytest.approx(39.97)]
    assert out["time_source"].tolist() == ["order_only"]


@pytest.mark.parametrize(("marker", "bodypart"), [("throw_in_for", "other"), ("corner_for", "foot")])
def test_derived_row_fields(marker: str, bodypart: str) -> None:
    pp = _pp([{}, {"game_interruption_before": marker, "period": 1}])
    row = infer_restarts(pp).iloc[0]
    assert pd.isna(row["player_id"])
    assert row["bodypart_id"] == _B[bodypart]
    assert row["action_provenance"] == "derived"
    assert row["period_id"] == 1


def test_no_marker_gives_an_empty_table_with_the_columns() -> None:
    out = infer_restarts(_pp([{}, {}]))
    assert len(out) == 0
    assert {"type_id", "time_source", "original_event_id"} <= set(out.columns)


# --- the converter ----------------------------------------------------------------------------------------------

_META = {"pitch_length": 105.0, "pitch_width": 68.0, "home_team": {"id": "A"}, "away_team": {"id": "B"}, "id": 1}
_EVENT_COLS: dict[str, object] = {
    "event_type": "player_possession",
    "start_type": "pass_reception",
    "end_type": "pass",
    "x_start": 0.0,
    "y_start": 0.0,
    "x_end": 5.0,
    "y_end": 0.0,
    "game_interruption_before": "",
    "game_interruption_after": "",
    "is_header": False,
    "hand_pass": False,
    "player_targeted_x_reception": float("nan"),
    "player_targeted_y_reception": float("nan"),
    "team_score": 0,
    "opponent_team_score": 0,
}


def _events(rows: list[dict]) -> pd.DataFrame:
    out = []
    for i, r in enumerate(rows):
        d = dict(_EVENT_COLS)
        d.update(r)
        d.setdefault("event_id", f"e{i}")
        d.setdefault("player_id", f"p{i}")
        d.setdefault("period", 1)
        d.setdefault("time_start", f"10:{2 * i:02d}.0")
        d.setdefault("time_end", f"10:{2 * i + 1:02d}.0")
        out.append(d)
    return pd.DataFrame(out)


def _goal_kick_events() -> pd.DataFrame:
    return _events(
        [
            {"team_id": "B", "end_type": "shot", "game_interruption_after": "goal_kick_against"},
            {"team_id": "A", "game_interruption_before": "goal_kick_for", "end_type": "pass"},
            {"team_id": "A"},
        ]
    )


def test_first_possession_takes_its_own_type() -> None:
    """The possession after a restart is the receiver's; it is a pass, and the goal kick is a derived row."""
    from silly_kicks.spadl.skillcorner import convert_to_actions

    actions, _ = convert_to_actions(_goal_kick_events(), _META)
    native = actions[(actions["action_provenance"] == "native") & (actions["original_event_id"] == "e1")]
    assert _kinds(native) == ["pass"]
    derived = actions[actions["type_id"] == _T["goalkick"]]
    assert derived["action_provenance"].tolist() == ["derived"]
    assert derived["original_event_id"].tolist() == ["e1"]
    assert derived["time_source"].tolist() == ["placeholder"]


def test_preserve_native_list_carries_the_running_score() -> None:
    from silly_kicks.spadl.skillcorner import convert_to_actions

    actions, _ = convert_to_actions(_goal_kick_events(), _META, preserve_native=["team_score", "opponent_team_score"])
    assert {"team_score", "opponent_team_score"} <= set(actions.columns)
    derived = actions[actions["action_provenance"] == "derived"]
    assert derived["team_score"].isna().all()


def test_preserve_native_true_keeps_todays_columns() -> None:
    from silly_kicks.spadl.skillcorner import convert_to_actions

    plain, _ = convert_to_actions(_goal_kick_events(), _META)
    kept, _ = convert_to_actions(_goal_kick_events(), _META, preserve_native=True)
    assert list(kept.columns) == list(plain.columns)
    pd.testing.assert_frame_equal(kept, plain)
