"""The atomic packing and defensive-credit adapters: a missing game is never the same game, and team ids above
2**53 stay apart (ADR-019, ADR-003)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.spadl._id_spellings import _actions


# atomic packing / defensive credit: a missing game (pd.NA) is never the same game, not a raise
@pytest.mark.parametrize("adapter", ["_packing_atomic_adapter", "_defensive_credit_atomic_adapter"])
def test_atomic_adapters_take_a_missing_game(adapter):
    import silly_kicks.atomic.spadl.config as atomicconfig
    from silly_kicks.atomic.spadl.base import convert_to_atomic
    from silly_kicks.atomic.tracking import features as F
    from silly_kicks.tracking._packing import PackingParams
    from silly_kicks.tracking.defensive_credit import DefensiveCreditParams

    aa = convert_to_atomic(_actions()).reset_index(drop=True)
    aa["game_id"] = pd.array([str(g) for g in aa["game_id"]], dtype="string")
    t = aa["type_id"].to_numpy()
    at = atomicconfig.actiontype_id
    i = next(i for i in range(1, len(aa)) if t[i - 1] == at["pass"] and t[i] == at["receival"])
    params = PackingParams() if adapter == "_packing_atomic_adapter" else DefensiveCreditParams()
    run = getattr(F, adapter)
    base = run(aa, params)
    missing, own = aa.copy(), aa.copy()
    missing.loc[i, "game_id"] = pd.NA
    own.loc[i, "game_id"] = "a game of its own"
    got, want = run(missing, params), run(own, params)
    pd.testing.assert_frame_equal(got.drop(columns="game_id"), want.drop(columns="game_id"))
    assert (
        got["result_id"].to_numpy() != base["result_id"].to_numpy()
    ).any()  # non-vacuity: the pass loses its receiver


# the atomic adapters read the next row's team with no shift, so numpy integer team
# ids above 2**53 stay apart (a shift casts them to float64, where 2**53 and 2**53 + 1 are one value)
@pytest.mark.parametrize("adapter", ["_packing_atomic_adapter", "_defensive_credit_atomic_adapter"])
def test_atomic_adapters_keep_teams_above_2_53_apart(adapter):
    from silly_kicks.atomic.spadl.base import convert_to_atomic
    from silly_kicks.atomic.tracking import features as F
    from silly_kicks.tracking._packing import PackingParams
    from silly_kicks.tracking.defensive_credit import DefensiveCreditParams

    aa = convert_to_atomic(_actions()).reset_index(drop=True)
    teams = {t: i for i, t in enumerate(pd.unique(aa["team_id"]))}
    small = aa.assign(team_id=np.array([1000 + teams[t] for t in aa["team_id"]], dtype=np.int64))
    big = aa.assign(team_id=np.array([2**53 + teams[t] for t in aa["team_id"]], dtype=np.int64))
    params = PackingParams() if adapter == "_packing_atomic_adapter" else DefensiveCreditParams()
    run = getattr(F, adapter)
    got, want = run(big, params), run(small, params)
    pd.testing.assert_frame_equal(got.drop(columns="team_id"), want.drop(columns="team_id"))
