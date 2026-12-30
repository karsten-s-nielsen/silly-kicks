"""The adapter makes the one text form of an id from each spelling, and the check refuses each other form."""

from __future__ import annotations

import importlib
import pathlib
import re

import numpy as np
import pandas as pd
import pytest

from silly_kicks.typed_ids import TEXT_ID_ENDINGS, require_typed_ids, to_typed_ids
from tests.id_gate._population import STRICT_PACKAGES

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


#: The names with ``_id`` in a strict package that are numbers. A column of ids with another ending joins the rule.
NUMBERS = {"action_id", "actiontype_id", "cluster_id", "corner_id", "frame_id", "period_id", "type_id"}


@pytest.mark.repo_guard
@pytest.mark.parametrize("package", STRICT_PACKAGES)
def test_each_id_name_of_a_strict_package_is_read_or_is_a_number(package):
    folder = pathlib.Path(str(importlib.import_module(package).__file__)).parent
    names = {n for path in folder.rglob("*.py") for n in re.findall(r"\b\w*_id\b", path.read_text(encoding="utf-8"))}
    assert {n for n in names if not n.endswith(TEXT_ID_ENDINGS)} == NUMBERS
