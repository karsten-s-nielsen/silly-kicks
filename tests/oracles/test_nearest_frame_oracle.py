"""Oracle of the corner snapshot lookup (refit spec 5.8b and 9): ``_nearest_frame_xy`` over a per-match index
(the non-ball rows grouped by period and team once) equals the reference (a full-table scan per call) on every query of
the committed provider frames and of an edge fixture: each (period, team) at times before, between, on and after the
frames, a tie between two frames, a missing time, a team or period with no row, a ball row carrying the team's id, and
an id of another dtype. Production scale: every corner of every staged match (``scripts/oracles/nearest_frame.py``,
on the DGX).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.oracles.compare import first_difference
from silly_kicks.corners._encode import FrameSnapshots, _nearest_frame_xy
from tests.oracles._reference.nearest_frame import _nearest_frame_xy as _nearest_frame_xy_reference
from tests.tracking._provider_inputs import load_provider_frames


def _edge_frames() -> pd.DataFrame:
    """Two teams over two periods; frames 1 and 2 are 1 s apart (a query at 0.5 s ties); a ball row with the
    team's id; a frame of one team only."""
    rows = []
    for period, base in ((1, 0.0), (2, 2700.0)):
        for fid, t in ((1, base + 0.0), (2, base + 1.0), (3, base + 5.0)):
            for team, pids in (("tA", ("a1", "a2")), ("tB", ("b1",))):
                if fid == 3 and team == "tB":
                    continue
                for k, pid in enumerate(pids):
                    rows.append((fid, period, t, team, pid, 10.0 * fid + k, 5.0 * k, False))
            rows.append((fid, period, t, "tA", pd.NA, 50.0, 34.0, True))  # the ball, carrying tA's id
    return pd.DataFrame(
        rows, columns=["frame_id", "period_id", "time_seconds", "team_id", "player_id", "x", "y", "is_ball"]
    )


def _queries(frames: pd.DataFrame) -> list[tuple]:
    teams = [t for t in pd.unique(frames["team_id"].dropna())][:3]
    out = []
    for period in sorted(pd.unique(frames["period_id"]))[:2]:
        times = frames["time_seconds"][frames["period_id"] == period].to_numpy(dtype=float)
        lo, hi = float(np.nanmin(times)), float(np.nanmax(times))
        grid = [lo - 10.0, lo, lo + 0.5, (lo + hi) / 2.0, hi, hi + 10.0, float("nan")]
        out += [(int(period), t, team) for team in [*teams, "no-such-team", None] for t in grid]
    out += [(99, 1.0, teams[0])]  # a period with no row
    return out


def _assert_all_equal(frames: pd.DataFrame) -> None:
    snapshots = FrameSnapshots(frames)
    queries = _queries(frames)
    found = 0
    for period, t, team in queries:
        old = _nearest_frame_xy_reference(frames, period, t, team)
        new = _nearest_frame_xy(frames, period, t, team, snapshots=snapshots)
        alone = _nearest_frame_xy(frames, period, t, team)
        for got in (new, alone):
            if old is None:
                assert got is None, (period, t, team)
            else:
                assert got is not None, (period, t, team)
                assert first_difference(old, got) is None, ((period, t, team), first_difference(old, got))
        found += old is not None
    assert found, "a vacuous fixture: no query found a snapshot"


def test_edge_frames_equal_the_reference():
    _assert_all_equal(_edge_frames())


def test_an_id_of_another_dtype_matches_as_the_reference_does():
    frames = _edge_frames()
    frames["team_id"] = frames["team_id"].map({"tA": 1, "tB": 2}).astype("Int64")
    assert _nearest_frame_xy(frames, 1, 0.2, "1") is not None  # ADR-019: "1" names the Int64 team 1
    _assert_all_equal(frames)


@pytest.mark.parametrize("provider", ["sportec", "metrica", "skillcorner", "gradientsports"])
def test_provider_frames_equal_the_reference(provider):
    _assert_all_equal(load_provider_frames(provider))
