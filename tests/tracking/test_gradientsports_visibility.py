"""The Gradient Sports converter's required raw flags (refit spec 5.10).

``visibility_native`` (``VISIBLE`` / ``ESTIMATED``) becomes the boolean ``visibility``; ``confidence_native`` (``LOW`` /
``MEDIUM`` / ``HIGH``) becomes ``detection_confidence``; each row's ``z_source`` follows its own flag (``measured`` on
``VISIBLE``, ``estimated`` on ``ESTIMATED``). Both columns are required and closed: a missing column, a null or any
other value raises, named. The one exception (owner ruling 2026-11-22): the raw GS ball object carries no
``confidence`` (0 of 8,037,275 ball objects in the 64-match census), so a null ``confidence_native`` is accepted on a
ball row only and gives ``detection_confidence`` ``<NA>`` there.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from silly_kicks.tracking.gradientsports import (
    CONFIDENCE_NATIVE_VALUES,
    VISIBILITY_NATIVE_VALUES,
    convert_to_frames,
)
from silly_kicks.tracking.schema import DETECTION_CONFIDENCE_DTYPE, z_source_for

_TINY = Path(__file__).resolve().parents[1] / "datasets" / "tracking" / "gradientsports" / "tiny.parquet"


def _raw() -> pd.DataFrame:
    raw = pd.read_parquet(_TINY)
    rng = np.random.default_rng(3)
    vis = np.where(rng.random(len(raw)) < 0.6, "VISIBLE", "ESTIMATED")
    conf = np.where(vis == "ESTIMATED", "LOW", rng.choice(["LOW", "MEDIUM", "HIGH"], len(raw))).astype(object)
    conf[raw["is_ball"].to_numpy()] = None  # as the feed: a GS ball object carries no confidence
    keep = [c for c in raw.columns if c not in ("visibility", "confidence", "visibility_native", "confidence_native")]
    return raw[keep].assign(visibility_native=vis, confidence_native=conf)


def _player_row(raw: pd.DataFrame, k: int = 0):
    return raw.index[~raw["is_ball"]][k]


def _ball_row(raw: pd.DataFrame, k: int = 0):
    return raw.index[raw["is_ball"]][k]


def _convert(raw: pd.DataFrame) -> pd.DataFrame:
    return convert_to_frames(raw, home_team_id=100, home_team_start_left=True, output_convention="absolute_frame")[0]


def test_the_vocabularies():
    assert VISIBILITY_NATIVE_VALUES == {"VISIBLE": True, "ESTIMATED": False}
    assert CONFIDENCE_NATIVE_VALUES == ("LOW", "MEDIUM", "HIGH")


@pytest.mark.parametrize("column", ["visibility_native", "confidence_native"])
def test_a_missing_native_column_raises_naming_it(column):
    with pytest.raises(ValueError, match=column):
        _convert(_raw().drop(columns=[column]))


@pytest.mark.parametrize("bad", [None, "visible", "UNKNOWN"])
def test_visibility_native_closed_vocabulary(bad):
    raw = _raw()
    raw.loc[raw.index[5], "visibility_native"] = bad
    stored = raw.loc[raw.index[5], "visibility_native"]  # a None is stored as NaN in a pandas 3 `str` column
    with pytest.raises(ValueError, match=r"visibility_native") as exc:
        _convert(raw)
    assert repr(stored) in str(exc.value)


@pytest.mark.parametrize("bad", [None, "low", "VERY_HIGH"])
def test_confidence_native_closed_vocabulary(bad):
    raw = _raw()
    raw.loc[_player_row(raw, 7), "confidence_native"] = bad
    stored = raw.loc[_player_row(raw, 7), "confidence_native"]  # a None is stored as NaN in a pandas 3 `str` column
    with pytest.raises(ValueError, match=r"confidence_native") as exc:
        _convert(raw)
    assert repr(stored) in str(exc.value)


def test_visibility_is_boolean_from_the_native_flag():
    raw = _raw()
    frames = _convert(raw)
    by_key = frames.set_index(["frame_id", "player_id"])["visibility"]
    expected = raw.assign(v=raw["visibility_native"].map(VISIBILITY_NATIVE_VALUES)).set_index(["frame_id", "player_id"])
    joined = by_key.to_frame().join(expected["v"])
    assert all(type(v) is bool for v in joined["visibility"])
    assert (joined["visibility"] == joined["v"]).all()


def test_detection_confidence_comes_from_confidence_native():
    raw = _raw()
    frames = _convert(raw)
    assert frames["detection_confidence"].dtype == DETECTION_CONFIDENCE_DTYPE
    assert set(frames["detection_confidence"].astype(object).value_counts().index) == set(
        raw["confidence_native"].value_counts().index
    )
    assert frames.loc[~frames["is_ball"], "detection_confidence"].notna().all()


def test_a_ball_row_without_confidence_is_na():
    # the feed: no GS ball object carries `confidence` (owner ruling 2026-11-22)
    raw = _raw()
    frames = _convert(raw)
    ball = frames[frames["is_ball"]]
    assert len(ball) and ball["detection_confidence"].isna().all()
    assert all(type(v) is bool for v in ball["visibility"])  # the ball's own detection flag is still read


def test_a_ball_row_with_a_vocabulary_confidence_keeps_it():
    raw = _raw()
    raw.loc[_ball_row(raw, 2), "confidence_native"] = "MEDIUM"
    frames = _convert(raw)
    fid = raw.loc[_ball_row(raw, 2), "frame_id"]
    row = frames[frames["is_ball"] & (frames["frame_id"] == fid)].iloc[0]
    assert row["detection_confidence"] == "MEDIUM"


@pytest.mark.parametrize("bad", ["low", "VERY_HIGH"])
def test_a_ball_row_with_any_other_confidence_raises(bad):
    raw = _raw()
    raw.loc[_ball_row(raw, 2), "confidence_native"] = bad
    with pytest.raises(ValueError, match=r"confidence_native") as exc:
        _convert(raw)
    assert repr(bad) in str(exc.value)


def test_a_player_row_without_confidence_raises_naming_the_rule():
    raw = _raw()
    raw.loc[_player_row(raw, 3), "confidence_native"] = None
    stored = raw.loc[_player_row(raw, 3), "confidence_native"]  # None, or NaN in a pandas 3 `str` column
    with pytest.raises(ValueError, match=rf"confidence_native.*{re.escape(repr(stored))}"):
        _convert(raw)


def test_visibility_native_null_raises_on_a_ball_row_too():
    raw = _raw()
    raw.loc[_ball_row(raw, 1), "visibility_native"] = None
    with pytest.raises(ValueError, match=r"visibility_native"):
        _convert(raw)


def test_ball_z_source_is_per_row():
    raw = _raw()
    frames = _convert(raw)
    ball = frames[frames["is_ball"]]
    assert set(ball["z_source"].astype(object)) == {"measured", "estimated"}
    vis = ball["visibility"].astype(bool)
    assert (ball.loc[vis, "z_source"] == "measured").all()
    assert (ball.loc[~vis, "z_source"] == "estimated").all()


def test_the_z_source_rule_is_single_sourced():
    raw = _raw()
    frames = _convert(raw)
    assert frames["z_source"].astype(object).tolist() == z_source_for("gradientsports", frames).tolist()
    sc = pd.DataFrame({"is_ball": [True, False]})
    assert z_source_for("skillcorner", sc).tolist() == ["estimated", "estimated"]


def test_visible_ball_with_nan_z_is_measured_with_nan_z():
    raw = _raw()
    ball_rows = raw.index[raw["is_ball"]]
    raw.loc[ball_rows[0], ["visibility_native", "z"]] = ["VISIBLE", np.nan]
    frames = _convert(raw)
    fid = raw.loc[ball_rows[0], "frame_id"]
    row = frames[frames["is_ball"] & (frames["frame_id"] == fid)].iloc[0]
    assert row["z_source"] == "measured" and np.isnan(row["z"])


def test_no_ball_object_gives_no_ball_row():
    raw = _raw()
    fid = raw.loc[raw["is_ball"], "frame_id"].iloc[3]
    without = raw[~(raw["is_ball"] & (raw["frame_id"] == fid))]
    frames = _convert(without)
    assert len(frames) == len(without)
    assert not (frames["is_ball"] & (frames["frame_id"] == fid)).any()
