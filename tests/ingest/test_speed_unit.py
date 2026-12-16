"""The column ``speed`` is in metres per second for each provider that gives one (ADR-145)."""

from __future__ import annotations

import numpy as np
import pytest

from tests._typed_matches import tables


@pytest.mark.parametrize("provider", ["dfl", "gradientsports"])
def test_the_speed_of_a_player_is_the_speed_of_its_position(provider):
    """The distance over five frames gives the speed in m/s. A speed in km/h is 3.6 times as large."""
    rows = tables(provider)["tracking"].select(["period_id", "player_id", "frame_id", "timestamp", "x", "y", "speed"])
    rows = rows.to_pandas().query("player_id != 'ball'").sort_values(["period_id", "player_id", "frame_id"])
    later = rows.groupby(["period_id", "player_id"]).shift(-5)
    seconds = (later["timestamp"] - rows["timestamp"]).dt.total_seconds()
    moved = np.hypot(later["x"] - rows["x"], later["y"] - rows["y"]) / seconds
    ratio = (rows["speed"] / moved)[moved > 1].dropna()
    assert len(ratio) > 100
    assert 0.9 <= ratio.median() <= 1.1
