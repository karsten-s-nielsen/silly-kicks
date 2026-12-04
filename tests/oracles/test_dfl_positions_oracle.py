"""Oracle of the DFL position-XML parse (refit spec 5.8b and 9): ``parse_dfl_tracking`` with the columnar parse
(each distinct attribute string converted once, columns instead of row dicts) equals the reference bit for bit --
values, dtypes, column order, index, and the log records -- on the committed IDSSE slice and on a synthetic file that
holds every edge the parser handles. Production scale: every idsse match of the pining cache
(``scripts/oracles/dfl_positions.py``, on the DGX).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest

from scripts.oracles.compare import first_difference
from silly_kicks.providers.sportec import parse, parse_dfl_match_info, parse_dfl_tracking
from tests.oracles._reference.dfl_positions import parse_dfl_tracking_reference

_FIX = Path(__file__).resolve().parents[1] / "datasets" / "sportec" / "idsse_slice"
_MATCH_ID = "J03WMX"


@pytest.fixture(scope="module")
def match_info():
    return parse_dfl_match_info(str(_FIX / "info.xml"))


def _frame(n, **attrs) -> str:
    body = " ".join(f'{k}="{v}"' for k, v in attrs.items())
    return f'<Frame N="{n}" {body} />' if n is not None else f"<Frame {body} />"


def _synthetic_xml(match_info) -> str:
    """Two player FrameSets per half, a referee, an unknown section, a ball set for the first half only (so the
    second half has no ball and every second-half row misses the ball join), and the attribute edges."""
    players = list(match_info.player_team_map)[:3]
    gk = sorted(match_info.gk_player_ids)[:1]
    p1, p2, p3 = players[0], players[1], (gk or players)[0]
    first = "".join(
        [
            _frame(
                10010, X="1.25", Y="-3.5", S="5.123456", A="0.5", D="0.12", M="true", T="2022-01-01T15:30:00.000+01:00"
            ),
            _frame(10011, X="1.30", Y="NaN", S="5.1", M="FALSE"),  # NaN Y: the row is dropped
            _frame(10012, X="", Y="2.0"),  # empty X: dropped
            _frame(10013, X="2.000049", Y="-0.00004", S="nan", A="abc", D="1e-5", M="yes"),
            _frame(10014, X="-52.5", Y="34.0", S="-0.0", A="1E2", D="", M=""),
            _frame(None, X="3.0", Y="4.0"),  # no N: frame 0
            _frame(10009, X="0.1", Y="0.2", S="12.34"),  # below the ball-min: a new period start
        ]
    )
    second = "".join(_frame(20000 + i, X=f"{i}.5", Y=f"-{i}.25", S=f"{i * 0.37:.6f}") for i in range(6))
    ball = "".join(
        _frame(
            10000 + i,
            X=f"{i}.0",
            Y="1.0",
            Z="0.25",
            S="3.3",
            A="0.1",
            D="0.2",
            M="true",
            BallPossession="1",
            BallStatus="1",
        )
        for i in range(0, 15)
    )
    return (
        '<?xml version="1.0" encoding="utf-8"?><PutDataRequest><Positions>'
        f'<FrameSet GameSection="firstHalf" TeamId="T1" PersonId="{p1}">{first}</FrameSet>'
        f'<FrameSet GameSection="secondHalf" TeamId="T1" PersonId="{p1}">{second}</FrameSet>'
        f'<FrameSet GameSection="firstHalf" TeamId="T2" PersonId="{p2}">{first}</FrameSet>'
        f'<FrameSet GameSection="secondHalf" TeamId="" PersonId="{p3}">{second}</FrameSet>'
        f'<FrameSet GameSection="firstHalf" TeamId="T9" PersonId="UNKNOWN-PERSON">{first}</FrameSet>'
        f'<FrameSet GameSection="firstHalf" TeamId="referee" PersonId="REF1">{first}</FrameSet>'
        f'<FrameSet GameSection="overtimeThird" TeamId="T1" PersonId="{p1}">{first}</FrameSet>'
        f'<FrameSet GameSection="overtimeThird" TeamId="BALL">{ball}</FrameSet>'
        f'<FrameSet GameSection="firstHalf" TeamId="BALL">{ball}</FrameSet>'
        "</Positions></PutDataRequest>"
    )


def _both(path, match_info, caplog):
    with caplog.at_level(logging.INFO, logger=parse.logger.name):
        caplog.clear()
        old = parse_dfl_tracking_reference(str(path), match_info=match_info, match_id=_MATCH_ID)
        old_logs = [(r.levelno, r.getMessage()) for r in caplog.records]
        caplog.clear()
        new = parse_dfl_tracking(str(path), match_info=match_info, match_id=_MATCH_ID)
        new_logs = [(r.levelno, r.getMessage()) for r in caplog.records]
    return old, new, old_logs, new_logs


def _assert_same(old, new):
    assert list(old.columns) == list(new.columns)
    assert list(old.dtypes) == list(new.dtypes)
    assert old.index.equals(new.index)
    assert first_difference(old, new) is None


def test_the_parse_equals_the_reference_on_the_idsse_slice(match_info, caplog):
    old, new, old_logs, new_logs = _both(_FIX / "positions.xml", match_info, caplog)
    _assert_same(old, new)
    assert old_logs == new_logs
    assert len(new) > 1000  # non-vacuous


def test_the_parse_equals_the_reference_on_every_edge(match_info, caplog, tmp_path):
    path = tmp_path / "positions.xml"
    path.write_text(_synthetic_xml(match_info), encoding="utf-8")
    old, new, old_logs, new_logs = _both(path, match_info, caplog)
    _assert_same(old, new)
    assert old_logs == new_logs
    assert set(new["period"]) == {1, 2} and new["ball_x"].isna().any() and new["ball_x"].notna().any()


@pytest.mark.parametrize(
    "body", ["", '<FrameSet GameSection="firstHalf" TeamId="BALL"><Frame N="1" X="1" /></FrameSet>']
)
def test_a_file_without_player_rows_equals_the_reference(match_info, caplog, tmp_path, body):
    path = tmp_path / "positions.xml"
    path.write_text(f'<?xml version="1.0"?><PutDataRequest><Positions>{body}</Positions></PutDataRequest>', "utf-8")
    old, new, old_logs, new_logs = _both(path, match_info, caplog)
    _assert_same(old, new)
    assert old_logs == new_logs


def test_each_distinct_attribute_string_is_parsed_once(match_info, monkeypatch):
    calls = {"n": 0}
    real = parse._parse_float_or_none

    def counting(raw):
        calls["n"] += 1
        return real(raw)

    monkeypatch.setattr(parse, "_parse_float_or_none", counting)
    out = parse_dfl_tracking(str(_FIX / "positions.xml"), match_info=match_info, match_id=_MATCH_ID)
    assert calls["n"] < len(out)  # was five per player row plus six per ball frame


def test_the_oracle_has_teeth(match_info):
    old = parse_dfl_tracking_reference(str(_FIX / "positions.xml"), match_info=match_info, match_id=_MATCH_ID)
    new = parse_dfl_tracking(str(_FIX / "positions.xml"), match_info=match_info, match_id=_MATCH_ID)
    new.loc[0, "x"] = np.nextafter(new.loc[0, "x"], np.inf)
    assert first_difference(old, new) is not None
