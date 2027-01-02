"""``value`` of both VAEP formulas: its two halves are the public functions, and each reads the team."""

from __future__ import annotations

import pandas as pd
import pytest

from silly_kicks.atomic.vaep import formula as atomic_formula
from silly_kicks.vaep import formula

_TEAMS = ["363", "363", "1", "363", "363", "1"]
_TYPES = ["pass", "shot", "pass", "pass", "pass", "pass"]
_FORMULAS = [(formula, _TYPES), (atomic_formula, ["pass", "receival", "pass", "receival", "goal", "pass"])]


def _actions(type_names: list[str]) -> pd.DataFrame:
    from silly_kicks.spadl import config as spc

    return pd.DataFrame(
        {
            "game_id": "1",
            "period_id": 1,
            "time_seconds": [float(i) for i in range(len(_TEAMS))],
            "team_id": _TEAMS,
            "type_name": type_names,
            "result_name": "success",
            "type_id": [spc.actiontype_id.get(t, 0) for t in type_names],
            "result_id": spc.result_id["success"],
        }
    )


_SCORES, _CONCEDES = pd.Series([0.1, 0.4, 0.2, 0.3, 0.5, 0.1]), pd.Series([0.05, 0.1, 0.3, 0.2, 0.1, 0.4])


@pytest.mark.parametrize(("mod", "types"), _FORMULAS)
def test_value_and_its_halves_agree_and_read_the_team(mod, types, monkeypatch) -> None:
    acts = _actions(types)
    v, by_place = mod.value(acts, _SCORES, _CONCEDES), mod._by_place
    halves = ("offensive_value", "defensive_value")
    for half in halves:
        pd.testing.assert_series_equal(v[half], getattr(mod, half)(acts, _SCORES, _CONCEDES), check_names=False)
    monkeypatch.setattr(mod, "_by_place", lambda *given: (*by_place(*given)[:2], ~by_place(*given)[2]))
    for half in halves:
        assert not getattr(mod, half)(acts, _SCORES, _CONCEDES).equals(v[half])
