"""The corner run encoder reads ``is_ball`` through the flag seam (``corners/_encode.py``, the attacking
players at the frame nearest a time). The id gate cannot run ``compute_corner_run_encoding`` (no input builder for
``corners``), so this test holds the read.
"""

from __future__ import annotations

import pandas as pd
import pytest

from silly_kicks.corners._encode import _nearest_frame_xy


def _frames(is_ball: list) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "period_id": [1, 1, 1],
            "frame_id": [10, 10, 10],
            "time_seconds": [5.0, 5.0, 5.0],
            "team_id": [7, 7, 7],
            "player_id": [1, 2, 3],
            "is_ball": pd.Series(is_ball, dtype=object),
            "x": [90.0, 95.0, 100.0],
            "y": [30.0, 34.0, 38.0],
        }
    )


def test_text_flags_read_by_their_word() -> None:
    """``"False"`` is false: the three player rows stay (``main`` read the text as true and dropped them all)."""
    got = _nearest_frame_xy(_frames(["False", "False", "False"]), 1, 5.0, 7)
    assert got is not None
    assert got["player_id"].tolist() == [1, 2, 3]


def test_a_ball_row_with_a_text_flag_is_left_out() -> None:
    got = _nearest_frame_xy(_frames(["False", "True", False]), 1, 5.0, 7)
    assert got is not None
    assert got["player_id"].tolist() == [1, 3]


def test_a_flag_the_seam_cannot_read_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match="flag text 'Y'"):
        _nearest_frame_xy(_frames(["Y", False, False]), 1, 5.0, 7)
