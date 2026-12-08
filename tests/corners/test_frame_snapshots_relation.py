"""``FrameSnapshots.nearest`` against a brute-force scan written here (the H14 speed-up's relation, spec 3.3).

This test is the one holder of ``nearest``'s id behaviour: the id gate's entry for ``FrameSnapshots`` compares nothing
(the class has no public attributes), and the id-scalar registry reads functions and class signatures only, not a
method. So the id-dtype cases below (the frames' ``team_id`` as int64, ``Int64``, text and ``category``; the argument
as an int and as its text) are the only check that a team spelled two ways is one team here (ADR-019).

Each case fails when ``nearest`` picks another frame or other rows than the scan: the first row of minimal time
distance among the team's player rows of the period, and every player row of that frame, in row order.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks._flags import _flag
from silly_kicks.corners import FrameSnapshots
from silly_kicks.id_compat import ids_match


def _scan(frames: pd.DataFrame, period: int, t: float, team) -> pd.DataFrame | None:
    """The brute-force answer: no index, one pass over the rows."""
    keep = (frames["period_id"] == period).to_numpy() & ids_match(frames["team_id"], team).to_numpy()
    if "is_ball" in frames.columns:
        keep &= ~_flag(frames["is_ball"]).to_numpy()
    sub = frames[keep]
    if sub.empty:
        return None
    at = int(np.abs(sub["time_seconds"].to_numpy(dtype=float) - t).argmin())
    rows = sub[sub["frame_id"].to_numpy() == sub["frame_id"].to_numpy()[at]]
    return rows[["player_id", "x", "y"]].reset_index(drop=True)


def _match() -> pd.DataFrame:
    """Two periods, two teams, a ball row per frame, frames 1 and 2 equally near t = 1.5 (a tie), period 3 empty."""
    rows = []
    for period in (1, 2):
        for fid, t in ((1, 1.0), (2, 2.0), (3, 3.5)):
            for team, players in ((7, (71, 72)), (8, (81,))):
                for p in players:
                    rows.append((period, fid, t, team, p, float(p + fid), float(period), False))
            rows.append((period, fid, t, pd.NA, pd.NA, 50.0, 34.0, True))
    cols = ["period_id", "frame_id", "time_seconds", "team_id", "player_id", "x", "y", "is_ball"]
    f = pd.DataFrame(rows, columns=cols)
    f["team_id"] = f["team_id"].astype("Int64")
    f["player_id"] = f["player_id"].astype("Int64")
    return f


QUERIES = [(1, 1.5, 7), (1, 3.4, 8), (2, 0.0, 7), (2, 9.0, 8), (1, 2.0, 9), (3, 1.0, 7)]


def _same(got, want) -> None:
    if want is None:
        assert got is None
    else:
        assert got is not None
        pd.testing.assert_frame_equal(got, want)


@pytest.mark.parametrize("query", QUERIES, ids=[f"p{p}-t{t}-team{k}" for p, t, k in QUERIES])
def test_nearest_equals_the_scan(query):
    """A tie (t 1.5), a far time, a team with no rows (9) and an empty period (3), with the ball rows present."""
    frames = _match()
    _same(FrameSnapshots(frames).nearest(*query), _scan(frames, *query))


def test_a_freeze_frame_input_without_ball_rows_or_z():
    """One frame per event, no ball row and no ``z`` (the SB360 freeze-frame shape)."""
    frames = _match()
    frames = frames[~frames["is_ball"]].drop(columns=["is_ball"]).reset_index(drop=True)
    for query in QUERIES:
        _same(FrameSnapshots(frames).nearest(*query), _scan(frames, *query))


def test_a_ball_row_is_in_no_snapshot_whatever_it_holds():
    """Fails when a ball row joins a team's snapshot (here it carries team 7) or when the lookup reads a ball row's
    period or time (text there is never read, as on 4.153.0)."""
    frames = _match().astype({"period_id": object, "time_seconds": object})
    frames.loc[frames["is_ball"].to_numpy(), ["team_id", "period_id", "time_seconds"]] = [7, "x", "t"]
    for query in QUERIES:
        _same(FrameSnapshots(frames).nearest(*query), _scan(frames, *query))


@pytest.mark.parametrize("dtype", ["int64", "Int64", "text", "category"])
@pytest.mark.parametrize("team", [7, "7"], ids=["int-arg", "text-arg"])
def test_a_team_spelled_two_ways_is_one_team(dtype, team):
    """The frames' ``team_id`` in four dtypes and the argument as an int and as its text give the scan's rows."""
    frames = _match()
    frames = frames[~frames["is_ball"]].reset_index(drop=True)
    ids = frames["team_id"].astype("int64")
    frames["team_id"] = {
        "int64": ids,
        "Int64": ids.astype("Int64"),
        "text": ids.astype(str),
        "category": ids.astype(str).astype("category"),
    }[dtype]
    want = _scan(frames, 1, 1.5, team)
    assert want is not None  # the scan through ids_match finds the team in every spelling
    _same(FrameSnapshots(frames).nearest(1, 1.5, team), want)
