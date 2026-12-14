"""Task 8 gates: native get_xc reproduces accessible-space; D-XC-FRAME / D-XC-TEAM divergences."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from silly_kicks.tracking._das_engine import compute_xc
from silly_kicks.tracking._das_params import XC_PARAMS
from silly_kicks.tracking.schema import SPEED_SOURCE_UNAVAILABLE
from tests.tracking._das_golden import load_golden


def _xc_passes_and_frames():
    g = load_golden()
    passes = g.passes_for("X01").sort_values("pass_index").reset_index(drop=True)
    frames = g.frames_for("S01")  # X01 tracking is the S01 frames (see the generator)
    return g, passes, frames


def test_xc_reproduces_reference():
    g, passes, frames = _xc_passes_and_frames()
    got = compute_xc(passes, frames, params=XC_PARAMS)
    exp = g.xc.sort_values("pass_index")["xC"].to_numpy()
    assert np.array_equal(np.isfinite(got), np.isfinite(exp))
    np.testing.assert_allclose(got, exp, rtol=1e-12, atol=1e-12)


def test_xc_in_unit_interval():
    _g, passes, frames = _xc_passes_and_frames()
    got = compute_xc(passes, frames, params=XC_PARAMS)
    assert np.all((got[np.isfinite(got)] >= 0.0) & (got[np.isfinite(got)] <= 1.0))


def test_d_xc_frame_missing_is_nan_not_raise():
    g, passes, frames = _xc_passes_and_frames()
    bad = passes.iloc[[0]].copy()
    bad["frame_id"] = 999
    got = compute_xc(bad, frames, params=XC_PARAMS)
    assert np.isnan(got[0])
    # the reference RAISED here (golden recorded it)
    assert g.errors["V-XC-FRAME"]["type"] == "ValueError"


def test_d_xc_team_absent_is_nan_not_raise():
    g, passes, frames = _xc_passes_and_frames()
    bad = passes.iloc[[0]].copy()
    bad["team_id"] = 9  # team not in the tracking frame
    got = compute_xc(bad, frames, params=XC_PARAMS)
    assert np.isnan(got[0])
    assert g.errors["V-XC-TEAM"]["type"] == "ValueError"


def test_passer_absent_from_frame_is_computed():
    _g, passes, frames = _xc_passes_and_frames()
    bad = passes.iloc[[0]].copy()
    bad["player_id"] = 100000  # a passer not present -> nothing to exclude, still computed
    got = compute_xc(bad, frames, params=XC_PARAMS)
    assert np.isfinite(got[0])


# --- ADR-143 point 3 in xC: a placed row with no position or no velocity makes the pass's frame non-scoreable ----
# Pass 0 is made by player 100 at frame 0; player 101 is a placed teammate in that frame. Pass 1 (frame 0) is made by
# 101, so 101 is excluded there. Passes at other frames keep their values (the reason is per frame, not per call).


def _blank(frames: pd.DataFrame, pid: int, cols: tuple[str, ...]) -> pd.DataFrame:
    out = frames.copy()
    out.loc[(out["frame_id"] == 0) & (out["player_id"] == pid), list(cols)] = np.nan
    return out


def _frame0(passes: pd.DataFrame) -> np.ndarray:
    # the passes at frame 0 for which 101 is placed (pass 1 is made by 101, the excluded passer: still scored)
    return ((passes["frame_id"] == 0) & (passes["player_id"] != 101)).to_numpy()


def test_xc_a_placed_row_with_no_velocity_gives_nan_at_its_frame_only():
    _g, passes, frames = _xc_passes_and_frames()
    base = compute_xc(passes, frames, params=XC_PARAMS)
    assert np.isfinite(base).all()  # non-vacuity: every pass is scored on the complete frames
    got = compute_xc(passes, _blank(frames, 101, ("vx", "vy")), params=XC_PARAMS)
    f0 = _frame0(passes)
    assert np.isnan(got[f0]).all()  # D-XC-FRAME: NaN, never a value made without 101
    np.testing.assert_array_equal(got[~f0], base[~f0])


def test_xc_a_placed_row_with_no_position_gives_nan_at_its_frame_only():
    _g, passes, frames = _xc_passes_and_frames()
    base = compute_xc(passes, frames, params=XC_PARAMS)
    got = compute_xc(passes, _blank(frames, 101, ("x", "y")), params=XC_PARAMS)
    f0 = _frame0(passes)
    assert np.isnan(got[f0]).all()
    np.testing.assert_array_equal(got[~f0], base[~f0])


def test_xc_the_excluded_passer_with_no_velocity_is_still_scored():
    _g, passes, frames = _xc_passes_and_frames()
    assert XC_PARAMS.exclude_passer
    pass0 = passes.iloc[[0]]
    base = compute_xc(pass0, frames, params=XC_PARAMS)
    got = compute_xc(pass0, _blank(frames, 100, ("vx", "vy")), params=XC_PARAMS)
    assert np.isfinite(got[0])
    np.testing.assert_array_equal(got, base)  # the excluded passer is not read
    placed = dataclasses.replace(XC_PARAMS, exclude_passer=False)  # the other side: a placed passer
    assert np.isnan(compute_xc(pass0, _blank(frames, 100, ("vx", "vy")), params=placed)[0])


def test_xc_velocity_unavailable_by_design_keeps_its_released_path():
    _g, passes, frames = _xc_passes_and_frames()
    pass0 = passes.iloc[[0]]
    blank = _blank(frames, 101, ("vx", "vy"))
    assert np.isnan(compute_xc(pass0, blank, params=XC_PARAMS)[0])  # without the declaration: missing
    got = compute_xc(pass0, blank.assign(speed_source=SPEED_SOURCE_UNAVAILABLE), params=XC_PARAMS)
    assert np.isfinite(got[0])  # ADR-063: the velocity reason is not applied
