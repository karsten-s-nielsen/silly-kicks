"""``resolve_frame_ids_by_position`` holds at the declared pandas floor (pandas 2.1.1).

``frame_id`` is ``Int64`` with ``<NA>`` for an unlinked action. Before pandas 2.2, ``.to_numpy(dtype="float64")`` of
such a column raises ("cannot convert to 'float64'-dtype NumPy array with missing values"); the read passes
``na_value=np.nan``. Each test here is red on pandas 2.1.1 without that argument.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from silly_kicks.tracking._kernels import resolve_frame_ids_by_position


def _actions(times: list[float]) -> pd.DataFrame:
    n = len(times)
    return pd.DataFrame(
        {
            "game_id": [9] * n,
            "period_id": [1] * n,
            "action_id": np.arange(1, n + 1),
            "team_id": [1] * n,
            "type_id": [0] * n,
            "time_seconds": times,
            "start_x": [50.0] * n,
            "start_y": [30.0] * n,
            "end_x": [60.0] * n,
            "end_y": [30.0] * n,
        }
    )


def _frames() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "game_id": [9, 9],
            "period_id": [1, 1],
            "frame_id": [1250, 1250],
            "time_seconds": [50.0, 50.0],
            "team_id": [1, 0],
            "player_id": [10, -1],
            "is_goalkeeper": [False, False],
            "is_ball": [False, True],
            "x": [50.0, 52.0],
            "y": [30.0, 31.0],
            "source_provider": ["gradientsports", "gradientsports"],
        }
    )


def test_supplied_links_with_an_unlinked_action_give_nan():
    links = pd.DataFrame({"action_id": np.array([1, 2], dtype="int64"), "frame_id": pd.array([1250, None], "Int64")})
    got = resolve_frame_ids_by_position(_actions([50.0, 50.0, 50.0]), _frames(), links=links)
    np.testing.assert_array_equal(got, np.array([1250.0, np.nan, np.nan]))
    assert got.dtype == np.float64


def test_internal_links_with_an_unlinked_action_give_nan():
    got = resolve_frame_ids_by_position(_actions([50.0, 900.0]), _frames(), links=None)  # 900 s: no frame near
    assert got.dtype == np.float64
    assert got[0] == 1250.0
    assert np.isnan(got[1])
