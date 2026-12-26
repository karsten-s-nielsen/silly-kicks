"""A1 (refactor cycle 6): a team spelled two ways (363 and "363", ADR-019) is one team in the VAEP formula (standard
and atomic) and the atomic ``goalscore``. ``add_game_state`` and the standard ``goalscore`` are tested beside their
own readers (``tests/spadl/test_add_game_state.py``, ``tests/spadl/test_goalscore.py``)."""

from __future__ import annotations

import pandas as pd
import pytest

from silly_kicks.atomic.vaep import features as atomic_features
from silly_kicks.atomic.vaep import formula as atomic_formula
from silly_kicks.vaep import formula

_TEAMS = [363, 363, 1, 363, 363, 1]
_TYPES = ["pass", "shot", "pass", "pass", "pass", "pass"]
_FORMULAS = [(formula, _TYPES), (atomic_formula, ["pass", "receival", "pass", "receival", "goal", "pass"])]


def _actions(type_names: list[str]) -> pd.DataFrame:
    from silly_kicks.spadl import config as spc

    return pd.DataFrame(
        {
            "game_id": 1,
            "period_id": 1,
            "time_seconds": [float(i) for i in range(len(_TEAMS))],
            "team_id": _TEAMS,
            "type_name": type_names,
            "result_name": "success",
            "type_id": [spc.actiontype_id.get(t, 0) for t in type_names],
            "result_id": spc.result_id["success"],
        }
    )


def _two_ways(actions: pd.DataFrame) -> pd.DataFrame:
    """Every second row of team 363 spelled as the text "363"."""
    return actions.assign(team_id=pd.Series([str(t) if i % 2 else t for i, t in enumerate(_TEAMS)], dtype=object))


_SCORES, _CONCEDES = pd.Series([0.1, 0.4, 0.2, 0.3, 0.5, 0.1]), pd.Series([0.05, 0.1, 0.3, 0.2, 0.1, 0.4])


@pytest.mark.parametrize(("mod", "types"), _FORMULAS)
def test_value_and_its_halves_agree_and_key_a_team_spelled_two_ways_as_one(mod, types, monkeypatch) -> None:
    """``value``'s halves share one team-key scan: each equals its public function and reads the team."""
    acts = _actions(types)
    for fn in (mod.value, mod.offensive_value, mod.defensive_value):
        want, got = fn(acts, _SCORES, _CONCEDES), fn(_two_ways(acts), _SCORES, _CONCEDES)
        pd.testing.assert_frame_equal(pd.DataFrame(got), pd.DataFrame(want))  # a Series as its one-column frame
    v, same_team = mod.value(acts, _SCORES, _CONCEDES), mod._same_team
    halves = ("offensive_value", "defensive_value")
    for half in halves:
        pd.testing.assert_series_equal(v[half], getattr(mod, half)(acts, _SCORES, _CONCEDES), check_names=False)
    monkeypatch.setattr(mod, "_same_team", lambda actions: ~same_team(actions))
    for half in halves:
        assert not getattr(mod, half)(acts, _SCORES, _CONCEDES).equals(v[half])


def test_the_atomic_goalscore_keys_a_team_spelled_two_ways_as_one() -> None:
    acts = _actions(["pass", "goal", "pass", "receival", "pass", "pass"])
    want = atomic_features.goalscore([acts])
    pd.testing.assert_frame_equal(atomic_features.goalscore([_two_ways(acts)]), want)
    assert want["goalscore_team"].tolist() != [0] * len(acts)  # non-vacuous: a goal is counted
