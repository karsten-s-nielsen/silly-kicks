"""The corner run encoder reads ``is_ball`` through the flag seam (``corners/_encode.py``: ``FrameSnapshots`` reads the
flags of all rows once, at build). The id gate cannot run ``compute_corner_run_encoding`` (no input builder for
``corners``), so this test holds the read.

``FrameSnapshots`` is imported inside each test that calls ``nearest``, and the module imports only names that 4.153.0
has, so the bad-flag case (through ``compute_corner_run_encoding``) collects and runs on 4.153.0 too, where it is red by
behaviour: 4.153.0 read the flags of the rows that a lookup selected, so a bad flag in another team's row passed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.corners import RunZoneModel, compute_corner_run_encoding


def _frames(is_ball: list) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "period_id": [1, 1, 1],
            "frame_id": [10, 10, 10],
            "time_seconds": [5.0, 5.0, 5.0],
            "team_id": ["7", "7", "7"],
            "player_id": ["1", "2", "3"],
            "is_ball": pd.Series(is_ball, dtype=object),
            "x": [90.0, 95.0, 100.0],
            "y": [30.0, 34.0, 38.0],
        }
    )


def _nearest(frames: pd.DataFrame, period: int, t: float, team_id: object) -> pd.DataFrame | None:
    from silly_kicks.corners import FrameSnapshots  # here, so that the module collects on 4.153.0

    return FrameSnapshots(frames).nearest(period, t, team_id)


def test_text_flags_read_by_their_word() -> None:
    """``"False"`` is false: the three player rows stay (``main`` read the text as true and dropped them all)."""
    got = _nearest(_frames(["False", "False", "False"]), 1, 5.0, "7")
    assert got is not None
    assert got["player_id"].tolist() == ["1", "2", "3"]


def test_a_ball_row_with_a_text_flag_is_left_out() -> None:
    got = _nearest(_frames(["False", "True", False]), 1, 5.0, "7")
    assert got is not None
    assert got["player_id"].tolist() == ["1", "3"]


def test_a_flag_the_seam_cannot_read_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match="flag text 'Y'"):
        _nearest(_frames(["Y", False, False]), 1, 5.0, "7")


def test_an_unreadable_flag_in_another_teams_row_is_refused_at_build() -> None:
    """Fails when a bad flag outside the selected rows passes (4.153.0 encoded the corner: it read only the selected
    rows' flags). The index reads every row's flag once at build (owner's word, section 9 item 8)."""
    later = _frames([False, False, False]).assign(frame_id=11, time_seconds=7.0)
    frames = pd.concat([_frames([False, False, False]), later, later.iloc[[0]].assign(team_id="8", is_ball="Y")])
    cols = ["game_id", "corner_id", "period_id", "attacking_team_id", "corner_side", "corner_kind", "t_init"]
    corners = pd.DataFrame([("g1", 0, 1, "7", "left", "direct", 5.0)], columns=cols).assign(t_target=7.0)
    points = np.random.default_rng(0).normal([95.0, 34.0], 5.0, size=(120, 2))
    model = RunZoneModel().fit(points, points + np.array([10.0, 0.0]), init_k=2, target_k=2)
    with pytest.raises(ValueError, match="flag text 'Y'"):
        compute_corner_run_encoding(corners, frames, model=model)
