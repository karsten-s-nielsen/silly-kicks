"""The Gradient Sports pining loader reads each object's RAW detection flags (refit spec 5.10): the ``visibility``
and ``confidence`` of ``homePlayers`` / ``awayPlayers`` / ``balls`` become ``visibility_native`` / ``confidence_native``
-- never the ``*Smoothed`` copies -- on the rows ``_gs_frame_rows`` builds for the converter.
"""

from __future__ import annotations

from scripts._loader_pining import _gs_frame_rows


def _record(*, raw=("VISIBLE", "HIGH"), smoothed=("ESTIMATED", "LOW"), ball=("ESTIMATED", "LOW"), with_ball=True):
    player = {"jerseyNum": 4, "x": 1.0, "y": 2.0, "visibility": raw[0], "confidence": raw[1]}
    smooth = {"jerseyNum": 4, "x": 1.5, "y": 2.5, "visibility": smoothed[0], "confidence": smoothed[1]}
    rec = {
        "period": 1,
        "frameNum": 100,
        "periodElapsedTime": 3.0,
        "homePlayers": [player],
        "homePlayersSmoothed": [smooth],
        "awayPlayers": [dict(player, jerseyNum=9, visibility="ESTIMATED", confidence="LOW")],
        "awayPlayersSmoothed": [dict(smooth, jerseyNum=9, visibility="VISIBLE", confidence="HIGH")],
    }
    if with_ball:
        rec["balls"] = [{"x": 0.0, "y": 0.0, "z": 0.3, "visibility": ball[0], "confidence": ball[1]}]
        rec["ballsSmoothed"] = [{"x": 0.1, "y": 0.1, "z": 0.2, "visibility": "VISIBLE", "confidence": "HIGH"}]
    return rec


def test_loader_reads_raw_not_smoothed():
    rows = _gs_frame_rows([_record()], game_id=7)
    by = {(r["team_side"], r["is_ball"]): r for r in rows}
    assert by[("home", False)]["visibility_native"] == "VISIBLE" and by[("home", False)]["x_centered"] == 1.0
    assert by[("away", False)]["visibility_native"] == "ESTIMATED"
    assert by[(None, True)]["visibility_native"] == "ESTIMATED" and by[(None, True)]["z"] == 0.3


def test_loader_carries_confidence():
    rows = _gs_frame_rows([_record()], game_id=7)
    assert [r["confidence_native"] for r in rows] == ["HIGH", "LOW", "LOW"]


def test_a_record_without_a_ball_object_gives_no_ball_row():
    rows = _gs_frame_rows([_record(with_ball=False)], game_id=7)
    assert len(rows) == 2 and not any(r["is_ball"] for r in rows)
