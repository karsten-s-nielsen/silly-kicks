"""The player influence (spec 3.3): the result's keys are the player ids as 4.153.0's ``iterrows`` gave them.

``iterrows`` reads each row from the frame's mixed-dtype values, so an id comes back as a Python ``int`` (or ``float``),
in row order. The speed-up reads the ids from one ``to_numpy()`` of the frame, which holds the same objects. The test
fails when the ids are read from the ``player_id`` column alone (numpy scalars) or lose their row order.
"""

from __future__ import annotations

import pytest

from silly_kicks.tracking._player_influence import compute_player_influence
from tests.tracking.test_player_influence import _make_frame


@pytest.mark.parametrize(
    ("ids", "want"), [("int64", [("int", 10), ("int", 60)]), ("float64", [("float", 10.0), ("float", 60.0)])]
)
def test_the_keys_are_the_ids_as_iterrows_gave_them(fitted_xt, ids, want):
    frame = _make_frame(n_home_outfield=1, n_away_outfield=1)
    frame = frame.assign(player_id=frame["player_id"].astype(ids))
    result = compute_player_influence(frame, fitted_xt, attacking_team_id=1, attacks_rtl=False, tau_seconds=5.0)
    assert [(type(k).__name__, k) for k in result] == want
