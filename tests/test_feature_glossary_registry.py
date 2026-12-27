import importlib
import json
import pathlib
import re
from collections.abc import Collection

import pytest

import silly_kicks
from silly_kicks.feature_glossary import (
    FEATURE_GLOSSARY,
    GLOSSARY_SCHEMA_VERSION,
    FeatureColumn,
    dump_glossary,
    emitting_module_is_importable,
    glossary_to_json,
    undocumented_columns,
)

#: The lists ``<NAME>_SOURCE_VALUES`` whose columns have another name than ``<name>_source``.
_COLUMNS_OF_A_LIST = {
    "CONTACT": ("first_contact_source",),
    "CORNER_GK": ("gk_setup_source", "gk_touch_source"),
    "Z": ("first_contact_aerial_source",),
}
#: The lists with no column in the glossary, by the reason.
_NO_COLUMN = {
    "a mark in the table of a compute_* function, and the glossary holds the figures of that table": {
        *("COORD", "COORD_DETECTION", "COORD_STOPPAGE", "COORD_SURROGATE", "DUEL_WINNER", "OPTION_SET"),
        *("POSITIONING_GAP", "RD_ARM", "RD_GEOMETRY", "TD", "TERRITORY_HULL", "TERRITORY_TARGET"),
    },
    "a structural column of the corners and their windows": {"CORNER", "TARGET_SNAPSHOT"},
    "a companion of the visible area (ADR-077)": {"REGION_OBSERVATION"},
    "a column of the frames": {"VELOCITY"},
    "a mark beside a keeper id or a served position": {
        *("DEFENDING_GK", "GHOST_OUTFIELD", "KEEPER_APPEARANCE", "KEEPER_ID"),
    },
}


def _source_lists() -> dict[str, Collection[str]]:
    """Each closed list ``<NAME>_SOURCE_VALUES`` of the library, by its name."""
    package, lists = pathlib.Path(silly_kicks.__file__).parent, {}
    for path in package.rglob("*.py"):
        for name in re.findall(r"^([A-Z0-9_]+)_SOURCE_VALUES\b.*=", path.read_text(encoding="utf-8"), flags=re.M):
            module = ".".join(path.relative_to(package.parent).with_suffix("").parts)
            lists[name] = getattr(importlib.import_module(module), f"{name}_SOURCE_VALUES")
    return lists


def test_entry_shape_defaults():
    fc = FeatureColumn(name="x", definition="d", unit="metres", emitting_module="silly_kicks.tracking._packing")
    assert fc.attribution is None and fc.higher_is_better is None
    assert isinstance(FEATURE_GLOSSARY, dict)


def test_undocumented_columns():
    assert undocumented_columns(["definitely_not_a_real_column"]) == {"definitely_not_a_real_column"}


@pytest.mark.repo_guard
def test_the_text_of_a_source_column_names_each_value_that_the_code_can_write():
    """Fails when a list gets a value that the text of its column does not name, and for a new list that has no column
    in the glossary and no reason here."""
    lists = _source_lists()
    columns = {name: _COLUMNS_OF_A_LIST.get(name, (f"{name.lower()}_source",)) for name in lists}
    no_column = {name for name in lists if not set(columns[name]) <= FEATURE_GLOSSARY.keys()}
    assert no_column == set().union(*_NO_COLUMN.values())
    not_named = {
        column: sorted(set(lists[name]) - set(re.findall(r"\w+", FEATURE_GLOSSARY[column].definition)))
        for name in lists.keys() - no_column
        for column in columns[name]
    }
    assert {column: values for column, values in not_named.items() if values} == {}


def test_json_is_pure_and_versioned():
    payload = json.loads(glossary_to_json())
    assert payload["schema_version"] == GLOSSARY_SCHEMA_VERSION
    assert "columns" in payload


def test_dump_glossary_writes(tmp_path):
    p = tmp_path / "g.json"
    dump_glossary(p)
    assert json.loads(p.read_text())["schema_version"] == GLOSSARY_SCHEMA_VERSION


def test_emitting_module_is_importable():
    assert emitting_module_is_importable("silly_kicks.tracking._packing")
    assert not emitting_module_is_importable("silly_kicks.tracking._does_not_exist_xyz")
