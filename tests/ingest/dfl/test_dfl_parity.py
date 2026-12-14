"""Optional parity: our DFL ``tracking`` against fast-forward-football's Sportec table (ADR-142).

The test runs only where the ``fastforward`` package is installed (it is no dependency of this library). On the slice it
compares each row, joined on ``(period_id, frame_id, player_id)``: both tables have the same rows, the same time and
the same position to within the float32 storage of fast-forward's coordinates.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from silly_kicks.ingest.dfl import read_dfl_match

fastforward = pytest.importorskip("fastforward")
pl = pytest.importorskip("polars")

SLICE = Path(__file__).resolve().parents[2] / "datasets" / "sportec" / "idsse_slice"
FLOAT32_M = 1e-4


def test_our_dfl_tracking_equals_fast_forward_on_the_slice():
    ours = pl.from_arrow(
        read_dfl_match(SLICE / "info.xml", SLICE / "events.xml", SLICE / "positions.xml").tables["tracking"]
    )
    dataset = fastforward.sportec.load_tracking(
        raw_data=str(SLICE / "positions.xml"), meta_data=str(SLICE / "info.xml"), only_alive=False
    )
    theirs = dataset.tracking
    if hasattr(theirs, "collect"):
        theirs = theirs.collect()
    theirs = theirs.with_columns(
        pl.col("period_id").cast(pl.Int64), pl.col("frame_id").cast(pl.Int64), pl.col("player_id").cast(pl.String)
    )
    key = ["period_id", "frame_id", "player_id"]
    joined = ours.join(theirs, on=key, how="full", coalesce=True, suffix="_ff")
    assert ours.height == theirs.height == joined.height
    assert (joined["x"] - joined["x_ff"].cast(pl.Float64)).abs().max() <= FLOAT32_M
    assert (joined["y"] - joined["y_ff"].cast(pl.Float64)).abs().max() <= FLOAT32_M
    assert (joined["timestamp"] - joined["timestamp_ff"].cast(pl.Duration("us"))).abs().max().total_seconds() == 0
