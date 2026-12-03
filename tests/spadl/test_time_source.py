"""The ``time_source`` SPADL column, its vocabulary and predicates (action-time repair spec r15, sections 4.1 and 4.18).

The 4.144.0 action-time repair: one column that names the source of each
row's ``time_seconds``; every converter emits it; the two predicates and the restart-kind map read it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.atomic.spadl import convert_to_atomic
from silly_kicks.reflection import SPADL_REFLECTION_KINDS
from silly_kicks.spadl import config as spadlconfig
from silly_kicks.spadl import schema
from silly_kicks.spadl.base import _add_dribbles
from silly_kicks.spadl.utils import _finalize_output
from tests.spadl._converter_cases import CONVERTER_CASES

_TYPE = spadlconfig.actiontype_id


def _actions(sources: list[object]) -> pd.DataFrame:
    """A minimal three-column-complete SPADL table of passes, one row per entry of ``sources``."""
    n = len(sources)
    return pd.DataFrame(
        {
            "game_id": [9] * n,
            "original_event_id": [f"e{i}" for i in range(n)],
            "action_id": range(n),
            "period_id": [1] * n,
            "time_seconds": [2.0 * i for i in range(n)],
            "team_id": [3] * n,
            "player_id": [30 + i for i in range(n)],
            "start_x": [20.0 + 10 * i for i in range(n)],
            "start_y": [30.0] * n,
            "end_x": [25.0 + 10 * i for i in range(n)],
            "end_y": [30.0] * n,
            "type_id": [_TYPE["pass"]] * n,
            "result_id": [1] * n,
            "bodypart_id": [0] * n,
            "shot_blocked": pd.array([pd.NA] * n, dtype="boolean"),
            "cross_blocked": pd.array([pd.NA] * n, dtype="boolean"),
            "cross_native": pd.array([pd.NA] * n, dtype="boolean"),
            "time_source": sources,
        }
    )


def test_vocabulary_is_exact() -> None:
    assert schema.TIME_SOURCE_VALUES == ("event", "tracking", "elastic", "kick", "placeholder", "order_only", "derived")


@pytest.mark.parametrize(
    "cols",
    [
        schema.SPADL_COLUMNS,
        schema.KLOPPY_SPADL_COLUMNS,
        schema.SPORTEC_SPADL_COLUMNS,
        schema.GRADIENTSPORTS_SPADL_COLUMNS,
        schema.SKILLCORNER_SPADL_COLUMNS,
    ],
    ids=["spadl", "kloppy", "sportec", "gradientsports", "skillcorner"],
)
def test_time_source_is_an_object_column_after_cross_native(cols: dict[str, str]) -> None:
    assert cols["time_source"] == "object"
    order = list(cols)
    assert order.index("time_source") == order.index("cross_native") + 1


@pytest.mark.parametrize("bad", ["bogus", None])
def test_finalize_refuses_unknown_value(bad: object) -> None:
    with pytest.raises(ValueError, match="time_source"):
        _finalize_output(_actions(["event", bad, "event"]))


def test_finalize_keeps_valid_values() -> None:
    out = _finalize_output(_actions(["kick", "derived", "elastic"]))
    assert out["time_source"].tolist() == ["kick", "derived", "elastic"]
    assert out["time_source"].dtype == object


def test_is_order_only_absent_column_all_false() -> None:
    table = _actions(["event"] * 3).drop(columns="time_source")
    for predicate in (schema.is_order_only, schema.is_time_unmeasured):
        got = predicate(table)
        assert isinstance(got, np.ndarray) and got.dtype == bool
        assert not got.any() and len(got) == 3


def test_is_order_only_marks_only_order_only() -> None:
    got = schema.is_order_only(_actions(["order_only", "placeholder", "kick"]))
    assert isinstance(got, np.ndarray) and got.tolist() == [True, False, False]


def test_is_time_unmeasured_both_values() -> None:
    got = schema.is_time_unmeasured(_actions(["order_only", "placeholder", "kick", "event"]))
    assert got.tolist() == [True, True, False, False]


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("corner_crossed", "corner"),
        ("corner_short", "corner"),
        ("freekick_crossed", "free_kick"),
        ("freekick_short", "free_kick"),
        ("goalkick", "goal_kick"),
        ("throw_in", "throw_in"),
        ("shot_penalty", "penalty"),
        ("pass", "pass"),
        ("interception", "interception"),
    ],
)
def test_restart_kind_map(name: str, kind: str) -> None:
    assert schema.restart_kind(_TYPE[name]) == kind


def test_dribble_is_derived() -> None:
    table = _actions(["kick", "event"])
    table.loc[1, "start_x"] = float(table["end_x"].iloc[0]) + 12.0  # a gap that _add_dribbles fills with a carry
    out = _add_dribbles(table)
    is_dribble = out["type_id"] == _TYPE["dribble"]
    assert is_dribble.sum() == 1
    assert out.loc[is_dribble, "time_source"].tolist() == ["derived"]
    assert out.loc[~is_dribble, "time_source"].tolist() == ["kick", "event"]


def test_atomic_carries_time_source() -> None:
    actions = _finalize_output(_actions(["tracking", "event", "kick"]))
    carried = convert_to_atomic(actions, preserve_native=["time_source"])
    assert carried.loc[carried["original_event_id"] == "e0", "time_source"].iloc[0] == "tracking"
    assert "time_source" not in convert_to_atomic(actions).columns


def test_reflection_declares_time_source() -> None:
    assert SPADL_REFLECTION_KINDS["time_source"] == "invariant"


_NATIVE_SOURCE = {
    "statsbomb": "event",
    "opta": "event",
    "wyscout": "event",
    "sportec": "event",
    "metrica": "event",
    "kloppy": "event",
    "gradientsports": "tracking",
    "skillcorner": "tracking",
}


@pytest.mark.parametrize("name", sorted(CONVERTER_CASES))
def test_time_source_per_converter(name: str) -> None:
    case = CONVERTER_CASES[name]
    actions = case.run(case.build_input())
    synthetic_dribble = ((actions["type_id"] == _TYPE["dribble"]) & actions["original_event_id"].isna()).to_numpy()
    values = actions["time_source"].to_numpy()
    assert set(values[synthetic_dribble]) <= {"derived"}
    native = set(values[~synthetic_dribble])
    allowed = {_NATIVE_SOURCE[name]} | ({"placeholder", "order_only"} if name == "skillcorner" else set())
    assert native <= allowed, (name, native)
    assert _NATIVE_SOURCE[name] in native
