"""End-to-end test: tracking-converter preprocess kwarg round-trip.

PR-S24 / Loop 5 Step 5.4: verify ``convert_to_frames(..., preprocess=...)``
actually invokes the interp -> smooth -> velocity chain on a real converter,
not just resolves the config in isolation.

Uses the Metrica converter as the test bed (no kloppy dependency).
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from silly_kicks.tracking.preprocess import PreprocessConfig


def _toy_metrica_bronze(n: int = 60, hz: float = 25.0) -> pd.DataFrame:
    """Frame-level Metrica bronze: one player of each team runs along the pitch with noise, and the keepers stand."""
    rng = np.random.default_rng(42)
    x = 0.3 + 0.001 * np.arange(n)[:, None] + rng.normal(0, 0.0005, (n, 2))
    return pd.DataFrame(
        {
            "period": 1,
            "frame": range(n),
            "timestamp": np.arange(n) / hz,
            "ball_x": 0.5,
            "ball_y": 0.5,
            "home_players": [json.dumps({"1": {"x": 0.05, "y": 0.5}, "9": {"x": v, "y": 0.55}}) for v in x[:, 0]],
            "away_players": [json.dumps({"2": {"x": 0.95, "y": 0.5}, "8": {"x": v, "y": 0.45}}) for v in x[:, 1]],
            "gk_jersey_numbers": json.dumps(["1", "2"]),
            "frame_rate": hz,
        }
    )


def test_preprocess_none_zero_behaviour_change():
    """Backcompat: default kwarg None -> output has no preprocess columns."""
    from silly_kicks.tracking.metrica import convert_to_frames

    raw = _toy_metrica_bronze()
    frames, _ = convert_to_frames(raw)
    assert "vx" not in frames.columns
    assert "x_smoothed" not in frames.columns
    assert "_preprocessed_with" not in frames.columns


def test_preprocess_default_auto_promotes_to_metrica(monkeypatch):
    """PreprocessConfig.default() in the Metrica converter auto-promotes to for_provider('metrica')."""
    from silly_kicks.tracking.metrica import convert_to_frames

    raw = _toy_metrica_bronze()
    frames, _ = convert_to_frames(raw, preprocess=PreprocessConfig.default())
    assert "x_smoothed" in frames.columns
    assert "y_smoothed" in frames.columns
    assert "vx" in frames.columns
    assert "vy" in frames.columns
    assert "speed" in frames.columns
    assert "_preprocessed_with" in frames.columns
    assert "savgol" in frames["_preprocessed_with"].iloc[0]
    # The Metrica window is the universal one, so a window that only this provider has shows whose values are used.
    window = dataclasses.replace(PreprocessConfig.for_provider("metrica"), sg_window_seconds=0.6)
    monkeypatch.setattr("silly_kicks.tracking.preprocess._resolve.get_provider_defaults", lambda: {"metrica": window})
    frames, _ = convert_to_frames(raw, preprocess=PreprocessConfig.default())
    assert "0.6" in frames["_preprocessed_with"].iloc[0]


def test_preprocess_custom_config_passes_through():
    """Caller-built config (non-default) is NOT auto-promoted."""
    from silly_kicks.tracking.metrica import convert_to_frames

    cfg = PreprocessConfig(
        smoothing_method="ema",
        sg_window_seconds=1.0,
        sg_poly_order=3,
        ema_alpha=0.5,
        interpolation_method="linear",
        max_gap_seconds=2.0,
        derive_velocity=True,
    )
    raw = _toy_metrica_bronze()
    frames, _ = convert_to_frames(raw, preprocess=cfg)
    tag = frames["_preprocessed_with"].iloc[0]
    assert "ema" in tag


def test_preprocess_raw_x_y_preserved():
    """Hyrum-Law: raw x/y unchanged by smoothing inside the converter."""
    from silly_kicks.tracking.metrica import convert_to_frames

    raw = _toy_metrica_bronze()
    frames_no_pp, _ = convert_to_frames(raw)
    frames_pp, _ = convert_to_frames(raw, preprocess=PreprocessConfig.default())
    # Raw x/y identical regardless of preprocess.
    pd.testing.assert_series_equal(
        frames_no_pp["x"].reset_index(drop=True),
        frames_pp["x"].reset_index(drop=True),
        check_names=False,
    )
    pd.testing.assert_series_equal(
        frames_no_pp["y"].reset_index(drop=True),
        frames_pp["y"].reset_index(drop=True),
        check_names=False,
    )


def test_preprocess_skip_smoothing_skip_velocity():
    """Caller can disable smoothing AND velocity (config rejects derive_velocity=True+smoothing=None;
    must be derive_velocity=False to be valid)."""
    from silly_kicks.tracking.metrica import convert_to_frames

    cfg = PreprocessConfig(
        smoothing_method=None,
        sg_window_seconds=0.4,
        sg_poly_order=3,
        ema_alpha=0.3,
        interpolation_method="linear",
        max_gap_seconds=0.5,
        derive_velocity=False,
    )
    raw = _toy_metrica_bronze()
    frames, _ = convert_to_frames(raw, preprocess=cfg)
    # Interp ran (config.interpolation_method != None) but smooth/velocity skipped.
    assert "x_smoothed" not in frames.columns
    assert "vx" not in frames.columns


def test_preprocess_disallowed_combo_rejected_at_construction():
    """C1 fix: derive_velocity=True + smoothing_method=None must raise at construction
    BEFORE the converter sees it."""
    with pytest.raises(ValueError, match="derive_velocity=True requires smoothing_method"):
        PreprocessConfig(
            smoothing_method=None,
            sg_window_seconds=0.4,
            sg_poly_order=3,
            ema_alpha=0.3,
            interpolation_method="linear",
            max_gap_seconds=0.5,
            derive_velocity=True,
        )
