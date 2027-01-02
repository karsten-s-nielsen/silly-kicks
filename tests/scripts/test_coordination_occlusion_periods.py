"""D1's occlusion leg on a TWO-period match (review A-04, round 2).

``time_seconds`` is period-relative (ADR-017). The noise floor, the bridged-position RMSE and the simulated broadcast
occlusion each ordered a player's rows by that clock with no period key, so the two halves interleaved sample by
sample (measured: a 35x noise floor). Every helper must work within (game, period, player); each is held here to
per-period ground truth on a match whose halves differ.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from _fake_corpus import make_loaded  # noqa: E402

from scripts import _coordination_derivation as d1  # noqa: E402
from scripts import _coordination_occlusion as occlusion  # noqa: E402
from scripts._coordination_bars import derive_bars, without_bars  # noqa: E402
from scripts._coordination_corpus import build_windows  # noqa: E402
from scripts._coordination_occlusion import (  # noqa: E402
    fov_mask,
    player_period_row_groups,
    simulate_broadcast_occlusion,
)
from silly_kicks.coordination import build_coordination_signals, score_coordination_signals  # noqa: E402
from tests.coordination._fixtures import make_coordination_actions, make_coordination_match  # noqa: E402

_WIDTH_M = 40.0


def _two_halves() -> pd.DataFrame:
    """A 25 Hz, two-period match whose halves differ: period 2's players sit 30 m further up the pitch."""
    f = make_coordination_match(seconds=120.0, hz=25.0, provider="sportec", periods=2, noise_m=0.3)
    up = (f["period_id"] == 2).to_numpy() & ~f["is_ball"].to_numpy(bool)
    f.loc[up, "x"] = f.loc[up, "x"] + 30.0
    return f.reset_index(drop=True)


def test_fixture_preconditions():
    # ADR-032: two periods on one period-relative clock (the trap), halves that differ, and masked runs to bridge
    f = _two_halves()
    assert sorted(pd.unique(f["period_id"])) == [1, 2]
    p1, p2 = (f[(f["period_id"] == p).to_numpy() & ~f["is_ball"].to_numpy(bool)] for p in (1, 2))
    assert p1["time_seconds"].min() == p2["time_seconds"].min()  # the same clock restarts each period
    assert p2["x"].mean() - p1["x"].mean() > 25.0
    mask = fov_mask(f, width_m=_WIDTH_M)
    assert 0.2 < (~mask[~f["is_ball"].to_numpy(bool)]).mean() < 0.9


def test_occlusion_interpolates_within_each_period():
    f = _two_halves()
    both = simulate_broadcast_occlusion(f, width_m=_WIDTH_M)
    per = pd.concat(
        [simulate_broadcast_occlusion(f[(f["period_id"] == p).to_numpy()], width_m=_WIDTH_M) for p in (1, 2)]
    ).loc[f.index]
    pd.testing.assert_frame_equal(both[["x", "y"]], per[["x", "y"]])
    assert not both[["x", "y"]].equals(f[["x", "y"]])  # non-vacuity: masked rows really were filled


def test_occlusion_preserves_float32_storage_dtype():
    # ADR-106 (F1b): pining tracking frames store coords as float32. simulate_broadcast_occlusion writes
    # linearly-interpolated (float64) positions back into the coord columns; under pandas 3.0 a float64 write
    # into a float32 column raises LossySetitemError. The sim must cast to the stored dtype. Fixtures build
    # float64 frames, so only the full-corpus DGX run surfaced this -- hence this float32 guard.
    f = _two_halves()
    f["x"] = f["x"].astype(np.float32)
    f["y"] = f["y"].astype(np.float32)
    out = simulate_broadcast_occlusion(f, width_m=_WIDTH_M)  # must not raise
    assert out["x"].dtype == np.float32 and out["y"].dtype == np.float32  # storage dtype preserved
    assert not out[["x", "y"]].equals(f[["x", "y"]])  # non-vacuity: masked rows were filled
    # the stored values are the float64 interpolation cast to the stored dtype
    ref = simulate_broadcast_occlusion(
        f.assign(x=f["x"].astype(np.float64), y=f["y"].astype(np.float64)), width_m=_WIDTH_M
    )
    for axis in ("x", "y"):
        np.testing.assert_array_equal(out[axis].to_numpy(), ref[axis].to_numpy(dtype=np.float64).astype(np.float32))


@pytest.mark.parametrize("missing", [["x", "y"], ["y"]])
def test_a_row_with_no_position_stays_empty_and_no_line_starts_there(missing):
    f = _two_halves()
    shown = fov_mask(f, width_m=_WIDTH_M)
    rows = next(r for _key, r in player_period_row_groups(f) if (np.diff(shown[r].astype(int)) < 0).any())
    last = np.flatnonzero(np.diff(shown[rows].astype(int)) < 0)[0]  # the last row before the camera loses the player
    f.loc[rows[last : last + 2], missing] = np.nan
    assert fov_mask(f, width_m=_WIDTH_M)[rows[last : last + 2]].all()  # the file is empty there: no camera hides it
    out = simulate_broadcast_occlusion(f, width_m=_WIDTH_M)
    pd.testing.assert_frame_equal(out[["x", "y"]].isna(), f[["x", "y"]].isna())


@pytest.fixture(scope="module")
def one_match():
    """One outfield player has no position in one frame, as in the files of the public matches (ADR-148)."""
    frames = make_coordination_match(seconds=90.0, hz=10.0, provider="sportec", periods=1)
    outfield = np.flatnonzero(frames["player_id"].notna() & ~frames["is_goalkeeper"])
    frames.loc[frames.index[outfield[len(outfield) // 2]], ["x", "y"]] = np.nan
    return make_loaded("sportec", "1", frames=frames, actions=make_coordination_actions(frames))


def _judged_rows(loaded, width_m: float) -> pd.DataFrame:
    return d1.occlusion_match(loaded, width_m, d1._interim_params())


@pytest.mark.filterwarnings("ignore::silly_kicks.coordination.CoordinationCoverageWarning")
def test_a_camera_that_hides_nobody_changes_no_value(one_match):
    rows = _judged_rows(one_match, 105.0)  # as wide as the pitch
    assert len(rows) and (rows["value_camera"] == rows["value"]).all() and (rows["share"].dropna() == 1.0).all()


@pytest.mark.filterwarnings("ignore::silly_kicks.coordination.CoordinationCoverageWarning")
def test_each_row_is_compared_with_itself_and_none_is_withheld(one_match):
    rows = _judged_rows(one_match, 25.0)
    params = without_bars(d1._interim_params())
    windows = build_windows(one_match.frames, one_match.actions, params)
    full = score_coordination_signals(build_coordination_signals(one_match.frames, windows=windows, params=params))
    column = "coord_rp_circ_sd_deg"
    dyads = full.pair.loc[full.pair["level"] == "dyad", column].dropna()
    mine = rows[(rows["column"] == column) & rows["construct"].str.contains("level=dyad")]
    assert len(dyads) > 100 and sorted(mine["value"]) == sorted(dyads)  # a join on the window alone gives many more
    low = mine[mine["share"] < 0.5]
    assert len(low) and low["value_camera"].notna().any()  # below the bar of today, and judged


@pytest.mark.filterwarnings("ignore::silly_kicks.coordination.CoordinationCoverageWarning")
def test_a_team_that_the_camera_never_sees_has_no_share(one_match, monkeypatch):
    gone = (one_match.frames["team_id"] == "2").to_numpy(dtype=bool, na_value=False)
    assert gone.any()
    for module in (d1, occlusion):
        monkeypatch.setattr(module, "fov_mask", lambda frames, *, width_m: ~gone)
    rows = _judged_rows(one_match, 25.0)
    both = rows[rows["family"].isin(["rsi", "team_sync"])]
    assert len(both) and (both["share"].fillna(0.0) == 0.0).all()  # a measure of two teams has no share
    matches = pd.concat([rows.assign(match_id=str(m)) for m in range(7)], ignore_index=True)
    bars = derive_bars(matches)
    assert bars and {own["bar"] for own in bars.values()} == {1.0}
