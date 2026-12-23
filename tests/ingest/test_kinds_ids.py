"""T11: kinds and ids (ADR-142).

Types: over every declared schema, each field carries its kind, its type is its kind's type, and one column name
has one kind. Ids: each id value is written in its one form, and a value outside its column's form is found.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pyarrow as pa
import pytest

from silly_kicks.ingest import IdNotIntegerError, integer_id_text, integer_id_texts, table_id_violations
from silly_kicks.ingest._json_values import clock_us, count
from silly_kicks.ingest.ids import id_form_violations
from silly_kicks.ingest.schema import (
    KIND_TYPES,
    PROVIDER_ID_FORMS,
    TRACKING,
    IdForm,
    Kind,
    declared_schemas,
    field_id_form,
    field_kind,
)

# ---------------------------------------------------------------- types, over every declared schema


def _every_field():
    for table in declared_schemas():
        for field in table.schema:
            yield table.name, field


def test_every_field_carries_a_kind():
    assert [f"{t}.{f.name}" for t, f in _every_field() if field_kind(f) is None] == []


def test_every_field_has_the_type_of_its_kind():
    wrong = []
    for table, field in _every_field():
        kind = field_kind(field)
        assert kind is not None
        want = KIND_TYPES[kind]
        if field.type not in (want, pa.list_(want)):
            wrong.append(f"{table}.{field.name}: {field.type}, kind {kind.value}")
    assert wrong == []


def test_one_column_name_has_one_kind():
    kinds: dict[str, set[Kind]] = defaultdict(set)
    for _, field in _every_field():
        kind = field_kind(field)
        assert kind is not None
        kinds[field.name].add(kind)
    assert {name: k for name, k in kinds.items() if len(k) > 1} == {}


def test_every_id_field_declares_its_form_and_no_other_field_does():
    for table, field in _every_field():
        is_id = field_kind(field) is Kind.ID
        assert is_id == (field_id_form(field) is not None), f"{table}.{field.name}"


def test_each_provider_declares_the_form_of_each_by_provider_column():
    by_provider = {f.name for _, f in _every_field() if field_id_form(f) is IdForm.BY_PROVIDER}
    for provider, forms in PROVIDER_ID_FORMS.items():
        assert sorted(by_provider - set(forms)) == [], provider
        assert IdForm.BY_PROVIDER not in forms.values(), provider


# ---------------------------------------------------------------- the id writer


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (1, "1"),
        (1.0, "1"),
        ("1", "1"),
        ("1.0", "1"),
        (6543671.0, "6543671"),
        (6543671, "6543671"),
        ("8342", "8342"),
        (-3, "-3"),
        ("-3.00", "-3"),
        (-0.0, "0"),
        ("-0", "0"),
        (0, "0"),
        (np.int64(7), "7"),
        (np.float64(7.0), "7"),
        (2**63, "9223372036854775808"),
        (None, None),
        (float("nan"), None),
    ],
)
def test_each_spelling_of_an_integer_id_gives_one_text(value, text):
    assert integer_id_text(value) == text


def test_a_whole_float_is_an_integer_only_below_2_to_the_53():
    assert integer_id_text(2.0**53 - 1) == "9007199254740991"
    assert integer_id_text(-(2.0**53 - 1)) == "-9007199254740991"
    # 2**53 + 1 reads as the float 2**53, so the float 2**53 may not be its source's integer: never written.
    assert float(2**53 + 1) == 2.0**53
    for value in (2.0**53, -(2.0**53), 2.0**53 + 2, 1e301):
        with pytest.raises(IdNotIntegerError):
            integer_id_text(value)
    # A text holds its integer exactly, so the bound does not apply to it.
    assert integer_id_text("9007199254740993") == "9007199254740993"


@pytest.mark.parametrize("value", [7.5, "7.5", "007", "1e3", float("inf"), " 1", "", "1.", True, b"1", [1]])
def test_a_value_with_no_integer_form_is_never_rounded(value):
    with pytest.raises(IdNotIntegerError):
        integer_id_text(value)


def test_integer_id_texts_gives_the_positions_with_no_integer_form():
    texts, bad = integer_id_texts([1, 7.4, "2.0", 7.5, None])
    assert texts == ["1", None, "2", None, None]
    assert bad == [1, 3]


@pytest.mark.parametrize("value", [4, 8157.0, -0.0, "25", "25.0", "-3", 2.0**53 - 1, None])
def test_a_count_reads_each_spelling_that_an_id_reads_as_its_integer(value):
    """One rule for a whole number. A count is the integer of the id text form."""
    text = integer_id_text(value)
    assert count(value) == (None if text is None else int(text))


@pytest.mark.parametrize("value", [7.5, float("nan"), float("inf"), 2.0**53, "007", "2e3", " 25", True])
def test_a_count_refuses_each_value_with_no_integer_form_and_a_nan(value):
    with pytest.raises(ValueError, match="is not a whole number"):
        count(value)


# ---------------------------------------------------------------- the id check


def test_the_integer_form_refuses_every_other_spelling():
    values = pa.array(["1", "1.0", "007", "-0", "1e3", "-12", "0", None])
    assert id_form_violations(values, IdForm.INTEGER) == ["-0", "007", "1.0", "1e3"]


def test_the_text_form_keeps_provider_text_and_refuses_a_number_in_another_spelling():
    values = pa.array(["DFL-OBJ-0002DR", "8_0", "2a1b3c4d-0000-4000-8000-000000000000", "123", "123.0", "0123", "1e3"])
    assert id_form_violations(values, IdForm.TEXT) == ["0123", "123.0", "1e3"]


def test_the_text_form_refuses_infinity_nan_and_a_spaced_number():
    values = pa.array(["inf", "-Infinity", "NaN", "nan", " 1", "1 ", "DFL-OBJ-0002DR"])
    assert id_form_violations(values, IdForm.TEXT) == sorted(["inf", "-Infinity", "NaN", "nan", " 1", "1 "])


def test_a_numpy_float_is_an_integer_only_below_its_own_exact_bound():
    import numpy as np

    assert integer_id_text(np.float32(2**24 - 1)) == "16777215"
    with pytest.raises(IdNotIntegerError):
        integer_id_text(np.float32(2**24))  # 2**24 + 1 reads as the float32 2**24
    with pytest.raises(IdNotIntegerError):
        integer_id_text(np.float64(2**53))


def test_the_text_form_refuses_an_empty_text():
    assert id_form_violations(pa.array([""]), IdForm.TEXT) == [""]


def test_a_missing_value_turned_into_text_is_outside_the_text_form():
    values = pa.array(["DFL-OBJ-0002DR", "nan", "NaN", "None", "<NA>", "NaT", "null", "NULL", None])
    assert id_form_violations(values, IdForm.TEXT) == sorted(["nan", "NaN", "None", "<NA>", "NaT", "null", "NULL"])


def test_the_gs_event_form():
    values = pa.array(["6543671:12", "6543671:", "6543671", "6543671:12.0", ":12"])
    assert id_form_violations(values, IdForm.GS_EVENT) == ["6543671", "6543671:12.0", ":12"]


def test_a_sentinel_is_outside_the_form_but_allowed():
    assert id_form_violations(pa.array(["ball", "1"]), IdForm.INTEGER, sentinel="ball") == []
    assert id_form_violations(pa.array(["ball"]), IdForm.INTEGER) == ["ball"]


def test_a_by_provider_form_must_be_resolved():
    with pytest.raises(ValueError, match="resolve"):
        id_form_violations(pa.array(["1"]), IdForm.BY_PROVIDER)


def _tracking_rows(player_ids: list[str]) -> pa.Table:
    rows = [
        {
            "game_id": "DFL-MAT-J03WOH",
            "frame_id": 10_000,
            "period_id": 1,
            "timestamp": 0,
            "team_id": "ball" if p == "ball" else "DFL-CLU-000001",
            "player_id": p,
        }
        for p in player_ids
    ]
    return pa.Table.from_pylist(rows, schema=TRACKING.schema)


def test_table_id_violations_reads_the_provider_form_of_each_column():
    assert table_id_violations(_tracking_rows(["ball", "DFL-OBJ-0002DR"]), TRACKING, "dfl") == {}
    assert table_id_violations(_tracking_rows(["ball", "12.0"]), TRACKING, "dfl") == {"player_id": ["12.0"]}


def test_table_id_violations_refuses_a_provider_with_no_declared_forms():
    with pytest.raises(ValueError, match="declares no id form"):
        table_id_violations(_tracking_rows(["ball"]), TRACKING, "metrica")


@pytest.mark.parametrize(
    ("text", "micros"),
    [
        ("00:01:02.500", 62_500_000),  # StatsBomb event timestamp
        ("01:29:26", 5_366_000_000),  # SkillCorner start_time
        ("00:45:00.10", 2_700_100_000),  # SkillCorner tracking timestamp
        ("12:03.5", 723_500_000),  # minutes and seconds
        ("88:12", 5_292_000_000),  # StatsBomb card time
        ("107:17", 6_437_000_000),  # StatsBomb position time: minutes of 3 digits, no hours
        ("01:19:04.589", 4_744_589_000),  # StatsBomb position time with hours
        ("21:00:00.000", 75_600_000_000),  # StatsBomb kick_off: the time of day as given, from midnight
        ("00:00:00.123456", 123_456),  # 6 fraction digits
        (None, None),
    ],
)
def test_one_clock_reader_reads_each_held_form_exactly(text, micros):
    """One reader for each clock text of each JSON adapter; it reads each form that SkillCorner and StatsBomb give."""
    assert clock_us(text) == micros


@pytest.mark.parametrize(
    "value",
    [
        "1:2:3",
        "12:3",
        "00:00:00.1234567",
        "12:03:",
        "-01:00",
        "12h03",
        90,
        1.5,
        True,
        "00:75:00",
        "00:00:60",
        "1:99",
        "99:99:99",
    ],
)
def test_a_text_that_is_not_a_clock_does_not_read(value):
    with pytest.raises(ValueError, match="is not a clock text"):
        clock_us(value)
