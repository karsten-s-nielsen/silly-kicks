"""ADR-143: the gap-edge velocity of a fitted segment and the ``velocity_source`` mark of ``derive_velocities``.

Each rule is tested from both sides: the row that gains a value and the row that keeps NaN, the mark that is written
and the row that carries none.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.tracking.preprocess import (
    VELOCITY_SOURCE_VALUES,
    PreprocessConfig,
    derive_velocities,
    smooth_frames,
)
from silly_kicks.tracking.preprocess._guard import PlausibilityWarning

HZ = 25.0
SPEED = 2.0  # m/s along x: a straight, steady run, so a one-sided fit of it is exact


def _window(cfg: PreprocessConfig) -> int:
    w = max(round(cfg.sg_window_seconds * HZ) | 1, cfg.sg_poly_order + 2)
    return w + 1 if w % 2 == 0 else w


def _track(frame_ids: np.ndarray, *, player_id: str = "p1", x0: float = 10.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "game_id": "g",
            "period_id": 1,
            "frame_id": frame_ids,
            "time_seconds": frame_ids / HZ,
            "frame_rate": HZ,
            "player_id": player_id,
            "is_ball": False,
            "x": x0 + SPEED * frame_ids / HZ,
            "y": 34.0,
        }
    )


def _derive(frames: pd.DataFrame, method: str = "savgol") -> pd.DataFrame:
    cfg = PreprocessConfig.default()
    return derive_velocities(smooth_frames(frames, method=method), config=cfg)


def _gapped(cfg: PreprocessConfig, *, run_b: int) -> tuple[pd.DataFrame, int, int]:
    """Run A (3 windows long), a gap longer than ``max_gap_seconds``, then run B of ``run_b`` frames."""
    w = _window(cfg)
    gap = round(cfg.max_gap_seconds * HZ) + 10
    a = np.arange(0, 3 * w)
    b = np.arange(a[-1] + 1 + gap, a[-1] + 1 + gap + run_b)
    return _track(np.concatenate([a, b])), int(a[-1]), int(b[0])


def test_domain_is_closed_and_categorical():
    cfg = PreprocessConfig.default()
    f, _, _ = _gapped(cfg, run_b=3 * _window(cfg))
    out = _derive(f)
    assert isinstance(out["velocity_source"].dtype, pd.CategoricalDtype)
    assert tuple(out["velocity_source"].cat.categories) == VELOCITY_SOURCE_VALUES


def test_fitted_gap_edge_gains_one_sided_value():
    cfg = PreprocessConfig.default()
    r = _window(cfg) // 2
    f, a_end, b_start = _gapped(cfg, run_b=3 * _window(cfg))
    out = _derive(f).set_index("frame_id")
    edge = out.loc[[*range(a_end - r + 1, a_end + 1), *range(b_start, b_start + r)]]
    assert (edge["velocity_source"] == "one_sided_fit").all()
    np.testing.assert_allclose(edge["vx"].to_numpy(dtype=float), SPEED, atol=1e-3)
    np.testing.assert_allclose(edge["vy"].to_numpy(dtype=float), 0.0, atol=1e-3)
    # acceleration at a gap edge stays missing (ADR-143 names velocity only)
    assert edge["accel_x"].isna().all()
    assert edge["accel"].isna().all()


def test_interior_row_is_centred_and_track_ends_one_sided():
    cfg = PreprocessConfig.default()
    r = _window(cfg) // 2
    f, a_end, _ = _gapped(cfg, run_b=3 * _window(cfg))
    out = _derive(f).set_index("frame_id")
    interior = out.loc[list(range(r, a_end - r + 1))]
    assert (interior["velocity_source"] == "savgol_centred").all()
    start = out.loc[list(range(0, r))]  # the natural start of the track: one-sided, as before, and now marked
    assert (start["velocity_source"] == "one_sided_fit").all()
    assert start["vx"].notna().all()
    assert start["accel"].notna().all()  # the natural start keeps its acceleration, as released


def test_short_segment_gap_edge_stays_missing():
    cfg = PreprocessConfig.default()
    w = _window(cfg)
    run_b = w - 2  # shorter than the window: a finite-difference segment
    f, _, b_start = _gapped(cfg, run_b=run_b)
    out = _derive(f).set_index("frame_id")
    seg = out.loc[list(range(b_start, b_start + run_b))]
    r = w // 2
    # the whole short segment lies within r of the gap edge: no measured error, so no value and no mark
    head = seg.loc[list(range(b_start, b_start + min(r, run_b)))]
    assert head["vx"].isna().all()
    assert head["velocity_source"].isna().all()
    # the rows of the short segment beyond r of the gap keep the released finite difference, now marked
    rest = seg.loc[list(range(b_start + r, b_start + run_b))]
    assert len(rest) > 0
    assert rest["vx"].notna().all()
    assert (rest["velocity_source"] == "finite_difference").all()


def test_short_segment_away_from_gap_is_finite_difference():
    cfg = PreprocessConfig.default()
    run = _window(cfg) - 2  # a lone short track with no gap: its rows keep the released finite difference
    out = _derive(_track(np.arange(run)))
    assert out["vx"].notna().all()
    assert (out["velocity_source"] == "finite_difference").all()


def test_butterworth_gap_edge_stays_missing():
    cfg = PreprocessConfig.default()
    r = _window(cfg) // 2
    f, a_end, b_start = _gapped(cfg, run_b=3 * _window(cfg))
    out = _derive(f, method="butterworth").set_index("frame_id")
    edge = out.loc[[*range(a_end - r + 1, a_end + 1), *range(b_start, b_start + r)]]  # r rows on each side
    assert edge["vx"].isna().all()
    assert edge["velocity_source"].isna().all()
    inner = out.loc[list(range(r, a_end - r + 1))]
    assert (inner["velocity_source"] == "finite_difference").all()


def test_kalman_rows_are_marked_kalman():
    cfg = PreprocessConfig.default()
    f, _, _ = _gapped(cfg, run_b=3 * _window(cfg))
    out = _derive(f, method="kalman")
    served = out["vx"].notna()
    assert served.any()
    assert (out.loc[served, "velocity_source"] == "kalman").all()
    assert out.loc[~served, "velocity_source"].isna().all()


def test_kalman_serves_a_row_with_no_position_and_savgol_does_not():
    """Under kalman a row present with no position gets the smoother's velocity and the mark, as released
    (ADR-143 keeps the kalman path). Under savgol the same row has no velocity and no mark."""
    cfg = PreprocessConfig.default()
    f, a_end, _ = _gapped(cfg, run_b=3 * _window(cfg))
    blank = (f["frame_id"] == a_end // 2).to_numpy()
    f.loc[blank, ["x", "y"]] = np.nan
    k = a_end // 2
    kal = _derive(f, method="kalman").set_index("frame_id")
    assert np.isfinite(kal.loc[[k], "vx"].to_numpy(dtype=float)[0])
    assert str(kal.at[k, "velocity_source"]) == "kalman"
    sav = _derive(f).set_index("frame_id")
    assert np.isnan(sav.loc[[k], "vx"].to_numpy(dtype=float)[0])
    assert pd.isna(sav.at[k, "velocity_source"])


def test_no_velocity_no_mark_after_the_guard():
    cfg = PreprocessConfig.default()
    fid = np.arange(3 * _window(cfg))
    fast = _track(fid, player_id="p2").assign(x=lambda d: 1.0 + 50.0 * d["frame_id"] / HZ)  # 50 m/s > the bound
    f = pd.concat([_track(fid), fast], ignore_index=True)
    with pytest.warns(PlausibilityWarning):
        out = _derive(f)
    guarded = out["player_id"] == "p2"
    assert out.loc[guarded, "vx"].isna().all()  # the guard NaNs the implausible velocity ...
    assert out.loc[guarded, "velocity_source"].isna().all()  # ... and the mark goes with it
    assert out.loc[~guarded, "vx"].notna().all()
    assert out.loc[~guarded, "velocity_source"].notna().all()


def test_mark_follows_its_row_when_input_is_shuffled():
    cfg = PreprocessConfig.default()
    f, _, _ = _gapped(cfg, run_b=3 * _window(cfg))
    f2 = pd.concat([f, _track(f["frame_id"].to_numpy(), player_id="p2", x0=40.0)], ignore_index=True)
    a = _derive(f2)
    b = _derive(f2.sample(frac=1.0, random_state=7).reset_index(drop=True))
    key = ["player_id", "frame_id"]
    a = a.sort_values(key).reset_index(drop=True)
    b = b.sort_values(key).reset_index(drop=True)
    assert a["velocity_source"].astype(object).equals(b["velocity_source"].astype(object))


@pytest.mark.parametrize(("run_b", "fitted"), [(0, True), (-1, False)])
def test_window_boundary_fitted_against_finite_difference(run_b, fitted):
    """A segment exactly one window long is fitted (its gap edge gains a one-sided value); one row shorter is
    a finite-difference segment (its gap edge stays missing)."""
    cfg = PreprocessConfig.default()
    w = _window(cfg)
    f, _, b_start = _gapped(cfg, run_b=w + run_b)
    out = _derive(f).set_index("frame_id")
    if fitted:
        assert np.isfinite(out.loc[[b_start], "vx"].to_numpy(dtype=float)[0])
        assert str(out.at[b_start, "velocity_source"]) == "one_sided_fit"
    else:
        assert np.isnan(out.loc[[b_start], "vx"].to_numpy(dtype=float)[0])
        assert pd.isna(out.at[b_start, "velocity_source"])
