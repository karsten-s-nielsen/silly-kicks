"""M4 (spec 3.3): the DFL position parse checked by hand on one small XML.

The XML has a second-half player before a first-half player, a referee, a player frame without X, a player frame
before the period's first ball frame, and player frames with no ball frame. The test is green on 4.153.0 by design (M4
keeps every value); it fails when the array form changes a value, the row order, the timestamp rule or the ball join.
"""

from __future__ import annotations

import pandas as pd

from silly_kicks.providers.sportec import MatchInfo, parse_dfl_tracking

_XML = """<?xml version='1.0' encoding='utf-8'?><PutDataRequest><Positions>
<FrameSet GameSection="secondHalf" TeamId="A" PersonId="pB"><Frame N="200" X="10" Y="5" T="t3" /></FrameSet>
<FrameSet GameSection="firstHalf" TeamId="H" PersonId="pA"><Frame N="101" X="1.23456" Y="2.5" S="3" M="true" T="t1" />
<Frame N="102" Y="2.5" /><Frame N="99" X="1.23456" Y="-2.5" A="0.5" D="7" M="false" /></FrameSet>
<FrameSet GameSection="firstHalf" TeamId="referee" PersonId="r1"><Frame N="101" X="0" Y="0" /></FrameSet>
<FrameSet GameSection="firstHalf" TeamId="BALL"><Frame N="100" X="0.5" Y="0.25" Z="0.1" />
<Frame N="101" X="0.75" Y="0.5" Z="1.25" S="4" M="true" BallPossession="1" BallStatus="1" T="tb" /></FrameSet>
<FrameSet GameSection="secondHalf" TeamId="BALL"><Frame N="201" X="9" Y="9" /></FrameSet>
</Positions></PutDataRequest>"""
_NA = None  # a missing value, whatever the column's dtype
_HAND = {  # period then file order; N=102 has no X (no row); the timestamp counts from the period's lowest frame so far
    "period": [1, 1, 2],
    "frame": [101, 99, 200],
    "timestamp": [0.04, 0.0, 0.0],
    "player_id": ["pA", "pA", "pB"],
    "team": ["home", "home", "away"],
    "team_id": ["H", "H", "A"],
    "is_goalkeeper": [True, True, False],
    "x": [1.2346, 1.2346, 10.0],
    "y": [2.5, -2.5, 5.0],
    "t": ["t1", _NA, "t3"],
    "s": [3.0, _NA, _NA],
    "a": [_NA, 0.5, _NA],
    "d": [_NA, 7.0, _NA],
    "m": [True, False, _NA],
    "ball_x": [0.75, _NA, _NA],
    "ball_z": [1.25, _NA, _NA],
    "ball_s": [4.0, _NA, _NA],
    "ball_m": [True, _NA, _NA],
    "ball_t": ["tb", _NA, _NA],
    "ball_possession": ["1", _NA, _NA],
    "ball_status": ["1", _NA, _NA],
    "match_id": ["J03WMX"] * 3,
    "frame_rate": [25] * 3,
    "competition_native_id": ["C1"] * 3,
    "away_team_id_native": ["A"] * 3,
}


def test_the_position_parse_equals_the_hand_values(tmp_path):
    path = tmp_path / "positions.xml"
    path.write_text(_XML, encoding="utf-8")
    info = MatchInfo("H", "A", {"pA": "home", "pB": "away"}, frozenset({"pA"}), "C1", "S1", 105.0, 68.0)
    got = parse_dfl_tracking(str(path), match_info=info, match_id="J03WMX")
    assert {c: [None if pd.isna(v) else v for v in got[c].tolist()] for c in _HAND} == _HAND
