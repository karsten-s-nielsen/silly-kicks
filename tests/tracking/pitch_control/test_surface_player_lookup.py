"""The player lookup of ``PitchControlSurface`` (data-repairs L1a, spec 3.3 and 3.4).

The relation: ``player_surface`` answers with the first position that a brute-force scan through ``ids_match``
(ADR-019) finds, or raises when the scan finds none, over the id dtypes, a missing id, and one id spelled twice
(9, "7", 7: the first position, 1, wins). It fails when the lookup keys differ from ``ids_match``'s or a later position
wins. The guard: many lookups on one surface canonicalize its ``player_ids`` once (the map that ``_player_index``
builds and caches on the instance), not once per lookup as 4.153.0's ``ids_match`` per call did; it fails when the map
is rebuilt per lookup or the lookup goes back to an ``ids_match`` per call.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.id_compat import ids_match
from silly_kicks.tracking.pitch_control import _surface
from tests._perf_structural import call_counter

IDS = {
    "int64": np.array([7, 9, 11]),
    "float-nan": np.array([7.0, np.nan, 11.0]),
    "text": np.array(["7", "9", "11"], dtype=object),
    "object-na": np.array([7, pd.NA, 11], dtype=object),
    "7-twice": np.array([9, "7", 7], dtype=object),
}
QUERIES = [7, "7", 7.0, np.int64(7), 9, "11", 12, None, np.nan, pd.NA]


def _surface_of(player_ids: np.ndarray) -> _surface.PitchControlSurface:
    """A decomposed surface whose player at position ``i`` has the constant influence ``i`` (2 x 2 grid)."""
    n, grid = len(player_ids), np.zeros(2)
    influence = np.arange(n, dtype=float)[:, None, None] * np.ones((n, 2, 2))
    return _surface.PitchControlSurface(grid, grid, np.zeros((2, 2)), "spearman", 1, influence, player_ids, None)


def test_many_lookups_canonicalize_the_ids_once(monkeypatch):
    names = [n for n in ("ids_match", "canonical_id_series") if hasattr(_surface, n)]
    counts = [call_counter(monkeypatch, _surface, n) for n in names]
    surface = _surface_of(np.array([7, 9, 11]))
    for player_id in [7, 9, 11] * 10:
        surface.player_surface(player_id)
    assert sum(c["n"] for c in counts) == 1  # 4.153.0: 30 (one ids_match per lookup)


@pytest.mark.parametrize("ids", IDS.values(), ids=IDS.keys())
def test_the_lookup_equals_the_ids_match_scan(ids):
    surface = _surface_of(ids)
    for query in QUERIES:
        hits = np.flatnonzero(ids_match(pd.Series(ids), query).to_numpy())
        if len(hits) == 0:
            with pytest.raises(ValueError, match="not found"):
                surface.player_surface(query)
        else:
            assert surface.player_surface(query)[0, 0] == hits[0]
