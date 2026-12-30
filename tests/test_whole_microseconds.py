"""Two times compare in whole microseconds (ADR-146).

A time in seconds has an error in its last bit: ``0.8 - 0.7 > 0.1``. So a frame that stands exactly on the edge of a
window was in it or out of it by that error. Each case here has a time exactly on an edge, with the error on the side
that the old compare got wrong.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks._missing import whole_micros
from silly_kicks.bridge import to_frames
from silly_kicks.coordination._signals import _window_ranges
from silly_kicks.corners import FrameSnapshots
from silly_kicks.keeper_identity import _keeper_covering
from silly_kicks.spadl import config as spadlconfig
from silly_kicks.tracking import (
    BALL_HAS_EACH_POSITION,
    first_contact_in_window,
    link_actions_to_frames,
    slice_around_event,
)
from silly_kicks.tracking._ghost_gk import _SET_PIECE_DECAY_SECONDS, _build_phase_lookup, _build_score_lookup
from silly_kicks.tracking._occurrence_labels import _build_occurrence_labels
from silly_kicks.tracking.utils import _count_within
from silly_kicks.typed_ids import to_typed_ids
from tests._typed_matches import tables


def _actions(*times: float, kind: str = "pass") -> pd.DataFrame:
    n = len(times)
    return pd.DataFrame(
        {
            "game_id": [1] * n,
            "action_id": range(n),
            "period_id": [1] * n,
            "time_seconds": times,
            "team_id": [7] * n,
            "player_id": [3] * n,
            "type_id": [spadlconfig.actiontype_id[kind]] * n,
            "result_id": [spadlconfig.result_id["success"]] * n,
        }
    )


def _frames(*times: float) -> pd.DataFrame:
    n = len(times)
    return pd.DataFrame(
        {
            "game_id": [1] * n,
            "period_id": [1] * n,
            "frame_id": range(1, n + 1),
            "time_seconds": times,
            "team_id": [7] * n,
            "player_id": [3] * n,
            "is_ball": [False] * n,
            "x": [10.0 * (i + 1) for i in range(n)],
            "y": [30.0] * n,
            "source_provider": ["sportec"] * n,
        }
    )


def _contacts(*times: float) -> pd.DataFrame:
    n = len(times)
    return pd.DataFrame(
        {
            "period_id": [1] * n,
            "time_seconds": times,
            "player_id": [3] * n,
            "contact_source": ["resolved"] * n,
        }
    )


def test_a_missing_time_stays_missing():
    np.testing.assert_array_equal(whole_micros([0.1 + 0.2, np.nan]), [300_000.0, np.nan])


def test_the_premise_each_edge_of_this_file_has_the_error():
    """If a case here had no error in its last bit, its test would pass with the old compare too."""
    assert 0.8 - 0.7 > 0.1
    assert 0.1 + 0.2 > 0.3
    assert 0.8 - 0.6 > 0.2
    assert 0.8 - 0.7 > 0.9 - 0.8
    assert 0.7 + 0.1 < 0.8


def test_a_frame_at_the_tolerance_is_linked():
    pointers, _ = link_actions_to_frames(_actions(0.6), _frames(0.8), tolerance_seconds=0.2)
    assert pointers["frame_id"].tolist() == [1]


def test_of_two_frames_at_one_distance_the_earlier_one_is_linked():
    pointers, _ = link_actions_to_frames(_actions(0.8), _frames(0.7, 0.9), tolerance_seconds=0.2)
    assert pointers["frame_id"].tolist() == [1]


def test_the_count_of_the_candidates_holds_both_edges():
    assert _count_within(np.array([0.4, 0.8, np.nan]), np.array([0.6]), 0.2).tolist() == [2]


def test_a_slice_holds_the_frame_on_its_first_edge():
    out = slice_around_event(_actions(0.8), _frames(0.1, 0.8), pre_seconds=0.7)
    assert sorted(out["frame_id"]) == [1, 2]


def test_a_contact_at_the_open_end_of_a_window_is_outside():
    found = first_contact_in_window(_contacts(0.3), 1, 0.0, 0.1 + 0.2, ball_gaps=BALL_HAS_EACH_POSITION)
    assert found.state == "no_contact"


def test_a_contact_at_the_start_of_a_window_is_inside():
    found = first_contact_in_window(_contacts(0.1), 1, 0.8 - 0.7, 1.0, ball_gaps=BALL_HAS_EACH_POSITION)
    assert found.state == "contact"


def test_the_nearest_snapshot_of_two_at_one_distance_is_the_earlier_one():
    snapshot = FrameSnapshots(to_typed_ids(_frames(0.7, 0.9))).nearest(1, 0.8, "7")
    assert snapshot is not None
    assert snapshot["x"].tolist() == [10.0]


def test_a_keeper_interval_ends_at_its_end():
    rows = [(0.0, 0.1 + 0.2, "first"), (0.1 + 0.2, np.inf, "second")]
    assert _keeper_covering(rows, 0.3) == "second"


def test_an_event_at_the_horizon_is_a_label():
    index = pd.DataFrame({"game_id": [1], "period_id": [1], "time_seconds": [0.7], "team_id": [7]})
    event = pd.DataFrame({"game_id": [1], "period_id": [1], "time_seconds": [0.8], "team_id": [7]})
    assert _build_occurrence_labels(index, event, horizon=0.1, frame_team_col="team_id").tolist() == [1]
    late = event.assign(time_seconds=0.800002)
    assert _build_occurrence_labels(index, late, horizon=0.1, frame_team_col="team_id").tolist() == [0]


def test_a_set_piece_phase_holds_its_last_moment():
    start = next(t / 10 for t in range(1, 100) if (t + 10 * _SET_PIECE_DECAY_SECONDS) / 10 - t / 10 > 10)
    phase = _build_phase_lookup(_actions(start, kind="freekick_crossed"))
    assert phase(1, 1, round(start + _SET_PIECE_DECAY_SECONDS, 1)) == 1
    assert phase(1, 1, start + _SET_PIECE_DECAY_SECONDS + 0.001) == 0


def test_a_goal_counts_from_its_own_moment():
    score = _build_score_lookup(_actions(0.1 + 0.2, kind="shot"), home_team_id=7)
    assert score(1, 1, 0.3) == 1.0


def test_a_window_of_a_signal_starts_at_the_sample_on_its_edge():
    window = pd.DataFrame({"start_time_s": [0.8 - 0.7], "end_time_s": [0.1 + 0.2]})
    assert _window_ranges(window, np.array([0.0, 0.1, 0.2, 0.3, 0.4])).tolist() == [[0, 1, 3]]


@pytest.mark.parametrize("provider", ["skillcorner", "gradientsports", "dfl"])
def test_the_clock_of_a_frame_is_its_whole_microseconds(provider):
    """The SkillCorner frames had the arithmetic of the match clock, with its own error in the last bit."""
    seconds = to_frames(tables(provider))["time_seconds"].to_numpy()
    np.testing.assert_array_equal(seconds, whole_micros(seconds) / 1e6)
