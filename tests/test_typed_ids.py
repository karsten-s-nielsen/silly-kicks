"""The adapter makes the one text form of an id from each spelling, and the check refuses each other form."""

from __future__ import annotations

import ast
import decimal
import importlib
import inspect
import pathlib
import re

import numpy as np
import pandas as pd
import pytest

from silly_kicks.typed_ids import TEXT_ID_ENDINGS, require_typed_ids, row_keys, to_typed_id, to_typed_ids
from tests.id_gate._population import (
    STRICT_PACKAGES,
    _entry,
    derive_population,
    derived_class,
    is_strict,
    library_aliases,
)
from tests.scripts.test_no_private_library_import import DECLARED

SPELLINGS = {
    "int64": (pd.Series([7, 8]), ["7", "8"]),
    "Int64, above 2**53": (pd.Series([2**60 + 1, pd.NA], dtype="Int64"), ["1152921504606846977", None]),
    "float64": (pd.Series([7.0, np.nan]), ["7", None]),
    "float64, no id": (pd.Series([np.nan, np.nan]), [None, None]),
    "NaT, no id": (pd.Series([pd.NaT, pd.NaT], dtype=object), [None, None]),
    "string": (pd.Series(["7", pd.NA], dtype="string"), ["7", None]),
    "a number and a text like it": (pd.Series([7, "007"], dtype=object), ["7", "007"]),
    "two spellings": (pd.Series([7, "7"], dtype=object), ["7", "7"]),
    "category of ints": (pd.Series([7, None], dtype="category"), ["7", None]),
}


@pytest.mark.parametrize(("ids", "expected"), SPELLINGS.values(), ids=SPELLINGS)
def test_the_adapter_makes_the_form_that_the_check_asks_for(ids, expected):
    table = pd.DataFrame({"team_id": ids, "action_id": [0, 1]})
    before = table.copy(deep=True)
    with pytest.raises(TypeError, match="f: team_id is not in the one text form"):
        require_typed_ids("f", table)
    typed = to_typed_ids(table)
    require_typed_ids("f", typed, typed.iloc[:0], pd.DataFrame({"player_id": [None, None]}), None)
    assert [None if pd.isna(v) else v for v in typed["team_id"]] == expected
    assert typed["action_id"].tolist() == [0, 1]
    pd.testing.assert_frame_equal(to_typed_ids(typed), typed)
    pd.testing.assert_frame_equal(table, before)


@pytest.mark.parametrize("mark", [None, np.nan, pd.NA, pd.NaT, decimal.Decimal("NaN")])
def test_one_missing_id_is_none_for_each_mark(mark):
    assert to_typed_id(mark) is None
    assert row_keys(pd.DataFrame({"game_id": pd.Series(["7", mark], dtype=object)}), ["game_id"]) == [("7",), (None,)]


@pytest.mark.parametrize("name", TEXT_ID_ENDINGS)
def test_a_number_is_refused_in_each_id_column_and_in_a_list_of_ids(name):
    with pytest.raises(TypeError, match=f"f: the_{name} is not in the one text form"):
        require_typed_ids("f", pd.DataFrame({f"the_{name}": [7]}))
    with pytest.raises(TypeError, match="f: ids is not text"):
        require_typed_ids("f", ids=["7", 9])


def test_a_row_label_that_stands_two_times_moves_no_id():
    """Two matches in one table, joined with no new row labels."""
    table = pd.DataFrame({"team_id": [7, 8, 9], "frame_id": ["1", "2", None]}, index=[0, 1, 0])
    typed = require_typed_ids("f", to_typed_ids(table))
    assert typed.index.tolist() == [0, 1, 0]
    assert row_keys(typed, ["team_id", "frame_id"]) == [("7", 1), ("8", 2), ("9", None)]


def test_the_check_gives_the_tables_back_with_one_mark_and_with_numbers():
    marks = pd.Series(["7", None, pd.NA, np.nan], dtype=object)
    table = pd.DataFrame({"team_id": marks, "period_id": ["1", "2", "1", "2"], "frame_id": ["3", None, "5", "6"]})
    before = table.copy(deep=True)
    typed, none, same = require_typed_ids("f", table, None, ok := pd.DataFrame({"team_id": ["7", np.nan]}))
    assert typed["team_id"].tolist()[0] == "7"
    assert typed["team_id"].dtype == object
    assert all(mark is np.nan for mark in typed["team_id"].tolist()[1:])
    assert typed["period_id"].tolist() == [1, 2, 1, 2]
    np.testing.assert_array_equal(typed["frame_id"].to_numpy(dtype="float64"), [3.0, np.nan, 5.0, 6.0])
    assert none is None
    assert same is ok
    pd.testing.assert_frame_equal(table, before)
    whole = to_typed_ids(pd.DataFrame({"team_id": [7, None], "period_id": [1, 2]}))
    assert require_typed_ids("f", whole) is whole
    for marked in (pd.array([3, None], dtype="Int64"), pd.Series([3, pd.NA], dtype=object)):
        numbers = require_typed_ids("f", pd.DataFrame({"frame_id": marked}))["frame_id"]
        np.testing.assert_array_equal(numbers.to_numpy(), [3.0, np.nan])
        assert numbers.dtype == "float64"  # a compare gives a bool for each row
    other = pd.DataFrame({"period_id": ["1", "first"]})  # the reader of the column refuses it (ADR-141)
    assert require_typed_ids("f", other) is other


#: The names with ``_id`` in the strict packages that no check reads: numbers, results that a package makes from ids
#: that it checked, names of its own code, and ``decision_id``, which groups the rows of its own table alone. An id that
#: a caller gives joins :data:`TEXT_ID_ENDINGS`.
NOT_READ = set(
    "action_id actiontype_id cluster_id corner_id end_frame_id entry_action_id entry_frame_id frame_id gk_id period_id "
    "possession_id result_id seg_id segment_id type_id window_id decision_id defender_id opponent_id "
    "player_a_id player_b_id team_a_id team_b_id _id".split()
)


@pytest.mark.repo_guard
def test_each_id_name_of_a_strict_package_is_read_or_is_no_id_of_a_caller():
    folders = [pathlib.Path(str(importlib.import_module(package).__file__)).parent for package in STRICT_PACKAGES]
    files = [path for folder in folders for path in folder.rglob("*.py")]
    names = {n for path in files for n in re.findall(r"\b\w*_id\b", path.read_text(encoding="utf-8"))}
    assert {n for n in names if not n.endswith(TEXT_ID_ENDINGS)} == NOT_READ


#: The functions of the strict packages that a caller can reach with a table, and that do not call the check, each with
#: its ground. A caller reaches the public functions, and a script reaches the private names that it imports.
NO_CHECK = {
    "they read no id": (
        "causal.matching.estimate_atnt causal.matching.estimate_att causal.matching.placebo_shift "
        "causal.power.att_power_curve causal.sensitivity.e_value causal.sensitivity.marginal_sensitivity "
        "causal.sensitivity.sensitivity_analysis corners._reflect.reflect_corners_to_canonical_side "
        "gk_decision._value.option_value gkdv._validate.behavioural_anchoring_verdict "
        "positioning._probe.discrimination_verdict positioning._probe.predictive_verdict "
        "territorial_defense._engine.remove_player_row territorial_defense._probe.impose_defender_dose "
        "territorial_defense._probe.layer1_responsiveness_verdict"
    ),
    "they give the table to a function that checks it": (
        "coordination._compute.compute_team_coordination gkdv._arms.delta_das "
        "positioning._objectives.CappedContribution.score positioning._objectives.WeightedSum.score "
        "restdefense._arms.rest_defense_gk_deterrent restdefense._arms.rest_defense_outfield_deterrent"
    ),
    "they are protocols with no code": (
        "positioning._constraints.Constraint.is_feasible positioning._objectives.Objective.score "
        "positioning._optimizer.Optimizer.optimize"
    ),
}


def reached_functions():
    """The name and the source of each function of a strict package that a caller reaches with a table."""
    entries = list(derive_population().entries)
    for module, name in {tuple(path.rsplit(".", 1)) for _, path in DECLARED if is_strict(path)}:
        reached = getattr(importlib.import_module(module), name, None)
        if inspect.isfunction(reached) and (entry := _entry(reached, None, "function", library_aliases())):
            entries.append(entry)
    for entry in entries:
        if is_strict(entry.key) and not derived_class(entry):
            module, *owner = entry.owner or (entry.module,)
            holder = getattr(importlib.import_module(module), owner[0]) if owner else importlib.import_module(module)
            yield entry.key.removeprefix("silly_kicks."), inspect.getsource(getattr(holder, entry.name))


@pytest.mark.repo_guard
def test_each_function_of_a_strict_package_that_a_caller_reaches_calls_the_check():
    """The id gate holds this for the public functions that it can call. This holds it for all of them."""
    without = {name for name, source in reached_functions() if "require_typed_ids(" not in source}
    assert without == {name for names in NO_CHECK.values() for name in names.split()}


@pytest.mark.repo_guard
def test_no_call_of_the_check_drops_the_tables_that_come_back():
    """A function that works on its own table again gives another answer for each mark of a missing id (ADR-155)."""
    root, drops = pathlib.Path(str(importlib.import_module("silly_kicks").__file__)).parent, []
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                if getattr(node.value.func, "id", "") == "require_typed_ids" and len(node.value.args) > 1:
                    drops.append(f"{path.name}:{node.lineno}")
    assert drops == []
