"""Two id reads that a pandas below 2.2 broke, held as behaviour on every leg (the floor leg runs pandas 2.3.3).

- A READ-ONLY object id array (``PitchControlSurface`` keeps its id arrays read-only) goes through every
  ``silly_kicks.id_compat`` compare, and the caller's array stays read-only.
- A nullable id column holding ``<NA>`` gives the same result as the same column as float64 holding NaN (the id
  reads go through ``id_compat._raw_ids``, ADR-019). The oracle of each such test is that float64 call.

The 2.1.1 floor and its version gate left with the floor cycle (4.151.0, ADR-057 amended)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.id_compat import canonical_id_series, ids_differ, ids_equal, ids_isin, ids_match


def _read_only(values: list[object]) -> np.ndarray:
    arr = np.array(values, dtype=object)
    arr.flags.writeable = False
    return arr


# --------------------------------------------------------------------------- the read-only object compare


@pytest.mark.parametrize(
    ("entry", "call"),
    [
        ("ids_match", lambda ro: ids_match(ro, "22")),
        ("ids_isin", lambda ro: ids_isin(ro, {"22"})),
        ("ids_equal", lambda ro: ids_equal(pd.Series(ro), pd.Series(ro))),
        ("ids_differ", lambda ro: ids_differ(pd.Series(ro), pd.Series(ro))),
        ("canonical_id_series", lambda ro: canonical_id_series(pd.Series(ro))),
    ],
)
def test_id_compat_accepts_read_only_object_ids(entry, call):
    ro = _read_only(["11", "22", "33"])
    got = call(ro)
    assert len(got) == 3, entry
    assert not ro.flags.writeable  # the caller's array is not touched


def test_surface_lookup_with_read_only_ids():
    from silly_kicks.tracking.pitch_control._surface import PitchControlSurface

    surface = PitchControlSurface(
        grid_x=np.linspace(0.0, 105.0, 4),
        grid_y=np.linspace(0.0, 68.0, 3),
        surface=np.full((3, 4), 0.5),
        method="spearman",
        attacking_team_id="home",
        per_player_influence=np.stack([np.full((3, 4), float(k + 1)) for k in range(3)]),
        player_ids=np.array(["11", "22", "33"], dtype=object),
        player_team_ids=np.array(["home", "home", "away"], dtype=object),
    )
    assert surface.player_ids is not None
    assert not surface.player_ids.flags.writeable  # the immutability contract holds
    assert surface.player_share("22") == pytest.approx(2.0 / 3.0)
    assert surface.player_surface("33").shape == (3, 4)
    assert not surface.player_ids.flags.writeable  # still read-only after the lookups
    assert surface.player_team_ids is not None and not surface.player_team_ids.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        surface.player_ids[0] = "99"  # the fence: the copy is taken inside id_compat, never on the surface


# --------------------------------------------------------------------------- add_possessions (team_id)


def _possession_rows() -> pd.DataFrame:
    from tests.spadl._gk_test_fixtures import _df, _make_action

    return _df(
        [
            _make_action(action_id=0, time_seconds=1.0, team_id=100),
            _make_action(action_id=1, time_seconds=2.0, team_id=100),
            _make_action(action_id=2, time_seconds=3.0, team_id=100, player_id=201),  # team set to <NA> below
            _make_action(action_id=3, time_seconds=4.0, team_id=200),
        ]
    )


def _with_na(frame: pd.DataFrame, col: str, row: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(the column as Int64 with <NA> at ``row``, the oracle: the column as float64 with NaN)."""
    nullable, oracle = frame.copy(), frame.copy()
    values = [None if i == row else v for i, v in enumerate(frame[col].tolist())]
    vals = pd.Series(pd.array(values, dtype="Int64"), index=frame.index)
    nullable[col] = vals
    oracle[col] = vals.astype("float64")
    return nullable, oracle


def test_add_possessions_with_a_nullable_team_id_holding_na():
    from silly_kicks.spadl.utils import add_possessions

    nullable, oracle = _with_na(_possession_rows(), "team_id", 2)
    got = add_possessions(nullable)["possession_id"].to_numpy()
    np.testing.assert_array_equal(got, add_possessions(oracle)["possession_id"].to_numpy())


def test_atomic_add_possessions_with_a_nullable_team_id_holding_na():
    from silly_kicks.atomic.spadl.utils import add_possessions
    from tests.atomic._atomic_test_fixtures import _df, _make_atomic_action

    frame = _df(
        [
            _make_atomic_action(action_id=0, time_seconds=1.0, team_id=100),
            _make_atomic_action(action_id=1, time_seconds=2.0, team_id=100),
            _make_atomic_action(action_id=2, time_seconds=3.0, team_id=100),
            _make_atomic_action(action_id=3, time_seconds=4.0, team_id=200),
        ]
    )
    nullable, oracle = _with_na(frame, "team_id", 2)
    got = add_possessions(nullable)["possession_id"].to_numpy()
    np.testing.assert_array_equal(got, add_possessions(oracle)["possession_id"].to_numpy())


# --------------------------------------------------------------------------- add_pre_shot_gk_context (4 sites)

_GK_OUT = ["gk_was_distributing", "gk_was_engaged", "gk_actions_in_possession", "defending_gk_player_id"]


def _spadl_team_na_rows() -> tuple[pd.DataFrame, int]:
    """A keeper action of an unknown team (``team_id`` <NA>) before a shot: the team read alone."""
    from tests.spadl._gk_test_fixtures import _df, _make_gk_action, _make_shot_action

    rows = [
        _make_gk_action(action_id=0, keeper_action="keeper_pick_up", time_seconds=1.0),
        _make_shot_action(action_id=1, time_seconds=2.0),
    ]
    return _df(rows), 0


def _spadl_player_na_rows() -> tuple[pd.DataFrame, int]:
    """A defending pass with no player (``player_id`` <NA>) after the keeper action: the player read alone."""
    from tests.spadl._gk_test_fixtures import _df, _make_gk_action, _make_pass_action, _make_shot_action

    rows = [
        _make_gk_action(action_id=0, keeper_action="keeper_pick_up", time_seconds=1.0),
        _make_pass_action(action_id=1, team_id=100, player_id=300, time_seconds=1.5),
        _make_shot_action(action_id=2, time_seconds=2.0),
    ]
    return _df(rows), 1


def _atomic_team_na_rows() -> tuple[pd.DataFrame, int]:
    from tests.atomic._atomic_test_fixtures import _df, _make_atomic_gk_action, _make_atomic_shot_action

    rows = [
        _make_atomic_gk_action(action_id=0, keeper_action="keeper_pick_up", time_seconds=1.0),
        _make_atomic_shot_action(action_id=1, time_seconds=2.0),
    ]
    return _df(rows), 0


def _atomic_player_na_rows() -> tuple[pd.DataFrame, int]:
    from tests.atomic._atomic_test_fixtures import (
        _df,
        _make_atomic_gk_action,
        _make_atomic_pass_action,
        _make_atomic_shot_action,
    )

    rows = [
        _make_atomic_gk_action(action_id=0, keeper_action="keeper_pick_up", time_seconds=1.0),
        _make_atomic_pass_action(action_id=1, team_id=100, player_id=300, time_seconds=1.5),
        _make_atomic_shot_action(action_id=2, time_seconds=2.0),
    ]
    return _df(rows), 1


@pytest.mark.parametrize(
    ("module", "rows", "col"),
    [
        ("silly_kicks.spadl.utils", _spadl_team_na_rows, "team_id"),
        ("silly_kicks.spadl.utils", _spadl_player_na_rows, "player_id"),
        ("silly_kicks.atomic.spadl.utils", _atomic_team_na_rows, "team_id"),
        ("silly_kicks.atomic.spadl.utils", _atomic_player_na_rows, "player_id"),
    ],
    ids=["spadl-team_id", "spadl-player_id", "atomic-team_id", "atomic-player_id"],
)
def test_add_pre_shot_gk_context_with_a_nullable_id_holding_na(module, rows, col):
    import importlib

    fn = importlib.import_module(module).add_pre_shot_gk_context
    frame, na_row = rows()
    nullable, oracle = _with_na(frame, col, na_row)
    got, want = fn(nullable)[_GK_OUT], fn(oracle)[_GK_OUT]
    pd.testing.assert_frame_equal(got.reset_index(drop=True), want.reset_index(drop=True))
    assert bool(want["gk_was_engaged"].any())  # non-vacuity: the window held the keeper
