"""Oracle of the vectorized ghost-GK feature build (refit spec 5.3 and 9): the live `_extract_all_ghost_gk_features`
equals the per-frame reference, bit for bit (values, dtypes, index), on the SkillCorner, Gradient Sports and Sportec
fixtures, for both feature sets, with and without a frame restriction and with subsampling. A flipped value fails it.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from scripts.oracles.compare import first_difference
from silly_kicks.tracking._ball_carrier import infer_ball_carrier
from silly_kicks.tracking._ghost_gk import _extract_all_ghost_gk_features
from tests.oracles._reference.ghost_gk_features import extract_all_ghost_gk_features_reference
from tests.tracking._provider_inputs import load_provider_frames

PROVIDERS = ("skillcorner", "gradientsports", "sportec")


def _score(game_id, period_id, time_s) -> float:
    return float(int(time_s) % 3 - 1)


def _phase(game_id, period_id, time_s) -> int:
    return int(time_s) % 3


@pytest.fixture(scope="module", params=PROVIDERS)
def match(request):
    from silly_kicks.tracking.preprocess import derive_velocities, smooth_frames

    frames = load_provider_frames(request.param)
    if "vx" not in frames.columns or frames["vx"].isna().all():
        frames = derive_velocities(smooth_frames(frames))
    home = frames.loc[~frames["is_ball"].astype(bool), "team_id"].dropna().iloc[0]
    carrier = infer_ball_carrier(frames)[["game_id", "period_id", "frame_id", "ball_carrier_team_id"]]
    assert frames["is_goalkeeper"].astype(bool).any()  # non-vacuous: keepers to extract
    return request.param, frames, home, carrier


def _both(frames, home, carrier, **kw):
    args: dict[str, Any] = dict(home_team_id=home, carrier=carrier, score_at_time=_score, phase_at_time=_phase, **kw)
    return extract_all_ghost_gk_features_reference(frames, **args), _extract_all_ghost_gk_features(frames, **args)


@pytest.mark.parametrize("feature_set", ["faithful", "position_only"])
@pytest.mark.parametrize("restrict", [False, True])
def test_the_live_build_equals_the_reference(match, feature_set, restrict):
    _provider, frames, home, carrier = match
    link = set(frames["frame_id"].drop_duplicates().iloc[::3].tolist()) if restrict else None
    (f_old, m_old), (f_new, m_new) = _both(frames, home, carrier, feature_set=feature_set, link_frame_ids=link)
    assert len(f_old) > 0
    assert first_difference(f_old, f_new) is None
    assert first_difference(m_old, m_new) is None


def _float32_stored(frames):
    """The frames as the library stores them (``schema.FRAME_FLOAT_STORAGE_DTYPE``); the fixtures hold float64."""
    from silly_kicks.tracking.schema import FRAME_FLOAT_STORAGE_COLUMNS, FRAME_FLOAT_STORAGE_DTYPE

    columns = [c for c in sorted(FRAME_FLOAT_STORAGE_COLUMNS) if c in frames.columns]
    stored = frames.astype(dict.fromkeys(columns, np.dtype(FRAME_FLOAT_STORAGE_DTYPE)))
    assert {"x", "y"} <= set(columns) and stored["x"].dtype == np.float32  # non-vacuous: float32-stored input
    return stored


def test_the_live_build_equals_the_reference_on_float32_stored_frames(match):
    """Owner ruling 73: the ghost-GK build reads x/y in their STORED dtype, bit-identical to main's float32 Series
    arithmetic (the line width), by the upcast gate's function exemption. An upcast at the batch build's exempted
    reads moves the features and fails here."""
    _provider, frames, home, carrier = match
    (f_old, m_old), (f_new, m_new) = _both(_float32_stored(frames), home, carrier, feature_set="faithful")
    assert len(f_old) > 0
    assert first_difference(f_old, f_new) is None
    assert first_difference(m_old, m_new) is None


def test_the_per_frame_extractor_equals_the_reference_on_float32_stored_frames(match):
    """Owner rulings 73 and 80: the second exempted read, the public per-frame `extract_ghost_gk_features`, against
    the per-frame reference on float32-STORED frames, frame by frame for the first 200 frames with a keeper. An upcast
    at its x/y reads moves the line width and fails here."""
    from silly_kicks.tracking._ghost_gk import extract_ghost_gk_features
    from tests.oracles._reference.ghost_gk_features import extract_ghost_gk_features_reference

    _provider, frames, _home, _carrier = match
    stored = _float32_stored(frames)
    checked = 0
    for _key, frame in stored.groupby(["game_id", "period_id", "frame_id"], sort=False):
        keepers = frame.loc[frame["is_goalkeeper"].astype(bool) & ~frame["is_ball"].astype(bool), "team_id"]
        if keepers.empty:
            continue
        kw: dict[str, Any] = dict(gk_team_id=keepers.iloc[0], goal_x=0.0, feature_set="faithful")
        assert (
            first_difference(extract_ghost_gk_features_reference(frame, **kw), extract_ghost_gk_features(frame, **kw))
            is None
        )
        checked += 1
        if checked == 200:
            break
    assert checked > 0


def test_the_live_build_equals_the_reference_when_subsampled(match):
    _provider, frames, home, carrier = match
    (f_old, m_old), (f_new, m_new) = _both(frames, home, carrier, subsample_fps=5.0)
    assert first_difference(f_old, f_new) is None and first_difference(m_old, m_new) is None


def test_the_live_build_equals_the_reference_without_context(match):
    _provider, frames, home, _carrier = match
    old = extract_all_ghost_gk_features_reference(frames, home_team_id=home)
    new = _extract_all_ghost_gk_features(frames, home_team_id=home)
    assert first_difference(old[0], new[0]) is None and first_difference(old[1], new[1]) is None


def test_the_oracle_has_teeth(match):
    _provider, frames, home, carrier = match
    (f_old, _m_old), (f_new, _m_new) = _both(frames, home, carrier)
    flipped = f_new.copy()
    col = "defensive_line_x"
    row = int(np.flatnonzero(flipped[col].notna().to_numpy())[0])
    before = float(f_new[col].to_numpy(dtype=np.float64)[row])
    after = float(np.nextafter(before, np.inf))
    flipped.loc[row, col] = after
    assert first_difference(f_old, flipped) == f"column {col!r} row {row}: {before!r} != {after!r}"


def test_an_empty_frame_set_fails_as_the_reference_does():
    """No rows: both builds stop at the unchanged team-id step (no team to coerce the home id to)."""
    frames = load_provider_frames("skillcorner").iloc[:0]
    with pytest.raises(IndexError):
        extract_all_ghost_gk_features_reference(frames, home_team_id=1)
    with pytest.raises(IndexError):
        _extract_all_ghost_gk_features(frames, home_team_id=1)


def test_the_live_build_runs_through_the_array_core(match, monkeypatch):
    """The oracle compares the NEW path: the batch build and the single-frame extractor share one array core."""
    from silly_kicks.tracking import _ghost_gk

    def boom(**kwargs):
        raise NotImplementedError("the array core")

    monkeypatch.setattr(_ghost_gk, "_ghost_feature_row", boom)
    _provider, frames, home, carrier = match
    with pytest.raises(NotImplementedError, match="array core"):
        _extract_all_ghost_gk_features(frames, home_team_id=home, carrier=carrier)
    one = frames[frames["frame_id"] == frames["frame_id"].iloc[0]]
    with pytest.raises(NotImplementedError, match="array core"):
        _ghost_gk.extract_ghost_gk_features(one, gk_team_id=home)
