"""The H14 contacts speed-up (spec 3.3, 3.4): ``_attribute_xy`` against a brute-force scan written here, and the
structural guard that ``detect_ball_contacts`` builds no frame per candidate.

``_attribute_xy`` is the array core that the contact pass calls with the frame's player arrays, sliced by position
(``RowGroups.positions``), so no frame is built per candidate. Its answer is the position of the nearest playable
player within the attribution radius (or, with none there, within the existence radius) and its distance; a ball above
``contact_max_z_m`` (and not NaN) is overhead and gives no player (``main``'s overhead rule; F3 is not in this landing).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks import _frame_index
from silly_kicks.tracking import _ball_contact as bc

PARAMS = bc.BallContactParams()


def _scan(bx: float, by: float, bz: float, px: np.ndarray, py: np.ndarray):
    """The brute-force answer, one player at a time."""
    if not np.isnan(bz) and bz > PARAMS.contact_max_z_m:
        return None, None
    best, best_d = None, None
    for radius in (PARAMS.contact_radius_m, PARAMS.contact_exist_radius_m):
        for i in range(len(px)):
            d = float(np.hypot(px[i] - bx, py[i] - by))
            if np.isfinite(d) and d <= radius and (best_d is None or d < best_d):
                best, best_d = i, d
        if best is not None:
            return best, best_d
    return None, None


@pytest.mark.parametrize("seed", range(12))
def test_attribute_xy_equals_the_scan(seed):
    """Fails when the core picks another player than the scan (a changed radius rule, tie rule or overhead rule)."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(0, 6))
    px = rng.uniform(40.0, 44.0, n)
    py = rng.uniform(30.0, 34.0, n)
    if n:
        px[rng.integers(0, n)] = np.nan  # a player with no position is never picked
    bz = float(rng.choice([0.1, np.nan, PARAMS.contact_max_z_m + 1.0]))
    bx, by = 42.0, 32.0
    best, dist = bc._attribute_xy(0, np.array([bx]), np.array([by]), np.array([bz]), px, py, PARAMS)
    want, want_d = _scan(bx, by, bz, px, py)
    assert best == want
    if want is None:
        assert np.isnan(dist)  # no player: the distance is NaN (the core's docstring)
    else:
        assert dist == pytest.approx(want_d, abs=0.0)


def _zigzag(legs: int, fps: float = 25.0, n: int = 10) -> pd.DataFrame:
    """One period; the ball runs between two standing players and turns at each one: ``legs`` sharp turns."""
    ends = [(40.0, 34.0), (60.0, 34.0)]
    xs, ys = [], []
    for leg in range(legs):
        (x0, y0), (x1, y1) = ends[leg % 2], ends[(leg + 1) % 2]
        f = np.arange(n) / n
        xs += list(x0 + (x1 - x0) * f)
        ys += list(y0 + (y1 - y0) * f + 0.5 * np.sin(np.pi * f))
    rows = []
    for fid, (x, y) in enumerate(zip(xs, ys, strict=True)):
        t = fid / fps
        rows.append((1, fid, t, fps, pd.NA, "T1", True, x, y, 0.1))
        rows.append((1, fid, t, fps, 7, "T1", False, 40.0, 34.0, 0.0))
        rows.append((1, fid, t, fps, 9, "T2", False, 60.0, 34.0, 0.0))
    cols = ["period_id", "frame_id", "time_seconds", "frame_rate", "player_id", "team_id", "is_ball", "x", "y", "z"]
    f = pd.DataFrame(rows, columns=cols)
    f["game_id"] = 1
    f["player_id"] = f["player_id"].astype("Int64")
    f["z_source"] = "measured"
    return f


def test_detect_builds_no_frame_per_candidate(monkeypatch):
    """Fails when the contact pass builds a frame per candidate (4.153.0: ``RowGroups.get`` once per candidate, at
    ``_ball_contact.py:449``). The count is one per period (the ball read), whatever the number of candidates."""
    calls = {"n": 0}
    original = _frame_index.RowGroups.get

    def counted(self, *key):
        calls["n"] += 1
        return original(self, *key)

    monkeypatch.setattr(_frame_index.RowGroups, "get", counted)
    counts, candidates = [], []
    for legs in (4, 12):
        calls["n"] = 0
        candidates.append(len(bc.detect_ball_contacts(_zigzag(legs))))
        counts.append(calls["n"])
    assert candidates[0] < candidates[1]  # the precondition: the second input has more candidates
    assert counts[0] == counts[1] == 1


def test_a_text_coordinate_in_a_frame_never_used_is_refused():
    """Named (the CHANGELOG; the column is read once): a non-numeric x in a frame that is never a contact candidate is
    refused, where 4.153.0 read only the candidate frames. Fails when it passes."""
    frames = _zigzag(4)
    x = frames["x"].astype(object)
    x[(frames["frame_id"] == 6) & (frames["player_id"] == 7)] = "abc"  # frame 6: no contact candidate
    with pytest.raises(ValueError, match="abc"):
        bc.detect_ball_contacts(frames.assign(x=x))
