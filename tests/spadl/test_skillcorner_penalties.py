"""SkillCorner penalty rows (ADR-135; action-time repair spec r15 sections 4.17, 4.18).

``infer_penalties(pp, match_metadata)`` reads ``player_possession`` rows in reception order (SPADL-frame places in
each possession team's frame) and returns one derived ``shot_penalty`` row per penalty marker.
"""

from __future__ import annotations

import pandas as pd
import pytest

from silly_kicks.spadl import config as spadlconfig
from silly_kicks.spadl._skillcorner_inference import infer_penalties, infer_restarts
from silly_kicks.tracking._gk_geometry import _PENALTY_SPOT

_T = spadlconfig.actiontype_id
_R = spadlconfig.result_id
_B = spadlconfig.bodypart_id
_META = {"home_team": {"id": "A"}, "away_team": {"id": "B"}, "home_team_score": 1, "away_team_score": 0}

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


def _pp(rows: list[dict], *, scores: bool = False) -> pd.DataFrame:
    out = []
    for i, r in enumerate(rows):
        d = dict(_DEFAULTS)
        if scores:
            d.update({"team_score": 0, "opponent_team_score": 0})
        d.update(r)
        d.setdefault("event_id", f"e{i}")
        d.setdefault("start_seconds", 10.0 + 3.0 * i)
        d.setdefault("time_seconds", float(d["start_seconds"]) + 2.0)  # type: ignore[arg-type]
        out.append(d)
    return pd.DataFrame(out)


# --- the count rule ---------------------------------------------------------------------------------------------


def test_paired_penalty_markers_are_one_row() -> None:
    pp = _pp([{"game_interruption_after": "penalty_for"}, {"game_interruption_before": "penalty_for"}])
    out = infer_penalties(pp, _META)
    assert out["type_id"].tolist() == [_T["shot_penalty"]]
    assert out["original_event_id"].tolist() == ["e1"]


def test_before_only_penalty_is_one_row() -> None:
    out = infer_penalties(_pp([{}, {"game_interruption_before": "penalty_for"}]), _META)
    assert len(out) == 1


def test_after_only_penalty_is_one_row_keyed_to_the_next_possession() -> None:
    pp = _pp([{"game_interruption_after": "penalty_for"}, {"team_id": "B", "game_interruption_before": "goal_against"}])
    out = infer_penalties(pp, _META)
    assert out["original_event_id"].tolist() == ["e1"]


def test_a_period_end_penalty_counts_and_takes_the_marked_possessions_id() -> None:
    pp = _pp([{"game_interruption_after": "penalty_for"}, {"period": 2}])
    out = infer_penalties(pp, _META)
    assert out["original_event_id"].tolist() == ["e0"]
    assert out["period_id"].tolist() == [1]


# --- the row ----------------------------------------------------------------------------------------------------


def test_penalty_row_fields() -> None:
    row = infer_penalties(_pp([{}, {"game_interruption_before": "penalty_for"}]), _META).iloc[0]
    assert pd.isna(row["player_id"])
    assert row["bodypart_id"] == _B["foot"]
    assert row["action_provenance"] == "derived"
    assert row["result_source"] == "inferred"
    assert (row["start_x"], row["start_y"], row["end_x"], row["end_y"]) == (*_PENALTY_SPOT, *_PENALTY_SPOT)


@pytest.mark.parametrize(("marker", "team"), [("penalty_for", "A"), ("penalty_against", "B")])
def test_penalty_team_by_the_marker_rule(marker: str, team: str) -> None:
    out = infer_penalties(_pp([{}, {"game_interruption_before": marker}]), _META)
    assert out["team_id"].tolist() == [team]


# --- the result -------------------------------------------------------------------------------------------------


def test_after_only_penalty_with_a_score_rise_is_a_goal() -> None:
    pp = _pp(
        [
            {"game_interruption_after": "penalty_for", "team_score": 0, "opponent_team_score": 0},
            {"team_id": "B", "team_score": 0, "opponent_team_score": 1},
        ],
        scores=True,
    )
    assert infer_penalties(pp, _META)["result_id"].tolist() == [_R["success"]]


def test_after_only_penalty_without_a_score_rise_fails() -> None:
    pp = _pp([{"game_interruption_after": "penalty_for"}, {"team_id": "B"}], scores=True)
    assert infer_penalties(pp, _META)["result_id"].tolist() == [_R["fail"]]


def test_paired_penalty_fails_even_with_a_rebound_goal_at_the_next_possession() -> None:
    pp = _pp(
        [
            {"game_interruption_after": "penalty_for"},
            {"game_interruption_before": "penalty_for", "team_score": 1, "opponent_team_score": 0},
        ],
        scores=True,
    )
    assert infer_penalties(pp, _META)["result_id"].tolist() == [_R["fail"]]


@pytest.mark.parametrize(
    ("next_team", "marker", "expected"), [("B", "goal_against", "success"), ("B", "goal_for", "fail")]
)
def test_without_running_scores_the_goal_marker_decides(next_team: str, marker: str, expected: str) -> None:
    pp = _pp([{"game_interruption_after": "penalty_for"}, {"team_id": next_team, "game_interruption_before": marker}])
    assert infer_penalties(pp, _META)["result_id"].tolist() == [_R[expected]]


def test_a_period_end_penalty_reads_the_first_possession_of_the_next_period() -> None:
    pp = _pp(
        [
            {"game_interruption_after": "penalty_for", "team_score": 0, "opponent_team_score": 0},
            {"period": 2, "team_id": "B", "team_score": 0, "opponent_team_score": 1},
        ],
        scores=True,
    )
    assert infer_penalties(pp, _META)["result_id"].tolist() == [_R["success"]]


@pytest.mark.parametrize(("meta_score", "expected"), [(1, "success"), (0, "fail")])
def test_last_period_penalty_with_no_later_event_reads_the_metadata_final_score(meta_score: int, expected: str) -> None:
    pp = _pp([{"game_interruption_after": "penalty_for", "team_score": 0, "opponent_team_score": 0}], scores=True)
    meta = dict(_META, home_team_score=meta_score)
    assert infer_penalties(pp, meta)["result_id"].tolist() == [_R[expected]]


def test_last_period_penalty_without_a_metadata_score_fails() -> None:
    pp = _pp([{"game_interruption_after": "penalty_for", "team_score": 0, "opponent_team_score": 0}], scores=True)
    meta = {"home_team": {"id": "A"}, "away_team": {"id": "B"}}
    assert infer_penalties(pp, meta)["result_id"].tolist() == [_R["fail"]]


# --- the time ---------------------------------------------------------------------------------------------------


def test_paired_penalty_time_is_a_placeholder() -> None:
    pp = _pp(
        [{"game_interruption_after": "penalty_for"}, {"game_interruption_before": "penalty_for", "start_seconds": 40.0}]
    )
    out = infer_penalties(pp, _META)
    assert out["time_seconds"].tolist() == [pytest.approx(39.98)]
    assert out["time_source"].tolist() == ["placeholder"]


def test_after_only_penalty_time_is_order_only() -> None:
    pp = _pp([{"game_interruption_after": "penalty_for"}, {"team_id": "B", "start_seconds": 40.0}])
    out = infer_penalties(pp, _META)
    assert out["time_seconds"].tolist() == [pytest.approx(39.97)]
    assert out["time_source"].tolist() == ["order_only"]


def test_period_end_penalty_time_is_the_previous_row_plus_10_ms() -> None:
    pp = _pp([{"game_interruption_after": "penalty_for", "time_seconds": 2700.0}, {"period": 2}])
    out = infer_penalties(pp, _META)
    assert out["time_seconds"].tolist() == [pytest.approx(2700.01)]
    assert out["time_source"].tolist() == ["order_only"]


# --- the key (section 4.18) -------------------------------------------------------------------------------------


def test_a_shared_possession_gives_two_keys() -> None:
    # p1 is the first possession of a corner gap (key p1, corner) and the marked possession of an "after"-only
    # penalty, whose row takes the next possession's id (key p2, penalty).
    pp = _pp(
        [
            {"game_interruption_after": "corner_for"},
            {"event_id": "p1", "game_interruption_before": "corner_for", "game_interruption_after": "penalty_for"},
            {"event_id": "p2", "team_id": "B", "game_interruption_before": "goal_against"},
        ]
    )
    restarts = infer_restarts(pp)
    penalties = infer_penalties(pp, _META)
    assert restarts["original_event_id"].tolist() == ["p1"]
    assert penalties["original_event_id"].tolist() == ["p2"]


@pytest.mark.parametrize(("marker", "team"), [("penalty_for", "A"), ("penalty_against", "B")])
def test_after_only_penalty_team_is_relative_to_the_marked_possession(marker: str, team: str) -> None:
    pp = _pp([{"team_id": "A", "game_interruption_after": marker}, {"team_id": "B"}])
    assert infer_penalties(pp, _META)["team_id"].tolist() == [team]


def test_before_only_penalty_time_is_a_placeholder_and_without_a_goal_it_fails() -> None:
    pp = _pp([{}, {"game_interruption_before": "penalty_for", "start_seconds": 40.0}])
    out = infer_penalties(pp, _META)
    assert out["time_seconds"].tolist() == [pytest.approx(39.98)]
    assert out["time_source"].tolist() == ["placeholder"]
    assert out["result_id"].tolist() == [_R["fail"]]
