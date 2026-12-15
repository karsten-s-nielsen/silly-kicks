"""The id text forms at ingestion (ADR-142): write each id in its one form, and check a table's ids.

An id given as a whole number in any spelling (a JSON integer ``1``, a float ``1.0``, a text ``"1"`` or
``"1.0"``) is written as the decimal text of that integer: ``"1"``. A value with no integer form (a float with a
fraction, a text with a leading zero, an exponent) is never rounded: :func:`integer_id_text` raises
:class:`IdNotIntegerError`, and the adapter sends the whole record to ``left_out`` (reason ``id_not_integer``).
"""

from __future__ import annotations

import math
import numbers
import re
from collections.abc import Iterable

import numpy as np
import pyarrow as pa

from silly_kicks.ingest.schema import (
    ID_FORM_PATTERNS,
    PROVIDER_ID_FORMS,
    IdForm,
    TableSchema,
    field_id_form,
    field_sentinel,
)

__all__ = [
    "IdNotIntegerError",
    "id_form_violations",
    "integer_id_text",
    "integer_id_texts",
    "table_id_violations",
]

_INTEGER_SPELLING = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.0+)?")

# From 2**53 up a float64 does not hold each integer, so a whole float there may not be the source's integer:
# 2**53 + 1 reads as the float 2**53. Only a whole float below 2**53 in size is surely the source's integer.
_FLOAT_EXACT_LIMIT = 2**53


class IdNotIntegerError(ValueError):
    """An id value declared in the integer form has no integer form.

    Examples:
        >>> try:
        ...     integer_id_text(7.5)
        ... except IdNotIntegerError as error:
        ...     print(error)
        id value 7.5 has no integer form
    """


def integer_id_text(value: object) -> str | None:
    """Return the integer-form text of an id value, or ``None`` for a missing value.

    A missing value is ``None`` or a float NaN. The value never changes: a float with a fraction, an infinite
    float, a whole float of 2**53 or more in size (2**53 + 1 reads as the float 2**53, so the float may not be the
    source's integer), a text that is not an integer spelling, a bool and any other type have no integer form.

    Raises:
        IdNotIntegerError: for a value with no integer form.

    Examples:
        >>> integer_id_text(6543671.0), integer_id_text("8342"), integer_id_text("1.0"), integer_id_text(-0.0)
        ('6543671', '8342', '1', '0')
    """
    if value is None:
        return None
    if isinstance(value, bool):
        raise IdNotIntegerError(f"id value {value!r} is a flag, not an integer")
    if isinstance(value, numbers.Integral):
        return str(int(value))
    if isinstance(value, numbers.Real):
        number = float(value)
        if math.isnan(number):
            return None
        limit = 2 ** (np.finfo(value).nmant + 1) if isinstance(value, np.floating) else _FLOAT_EXACT_LIMIT
        if math.isfinite(number) and number.is_integer() and abs(number) < limit:
            return str(int(number))
        raise IdNotIntegerError(f"id value {value!r} has no integer form")
    if isinstance(value, str):
        if _INTEGER_SPELLING.fullmatch(value):
            return str(int(value.split(".", 1)[0]))
        raise IdNotIntegerError(f"id value {value!r} has no integer form")
    raise IdNotIntegerError(f"id value {value!r} of type {type(value).__name__} has no integer form")


def integer_id_texts(values: Iterable[object]) -> tuple[list[str | None], list[int]]:
    """Return the integer-form text of each id value, and the positions of the values with no integer form.

    A value with no integer form gives ``None`` at its position, and its position is in the second list, so the
    adapter can send each such record to ``left_out``.

    Examples:
        >>> integer_id_texts([1, "2.0", 7.5, None])
        (['1', '2', None, None], [2])
    """
    texts: list[str | None] = []
    bad: list[int] = []
    for position, value in enumerate(values):
        try:
            texts.append(integer_id_text(value))
        except IdNotIntegerError:
            texts.append(None)
            bad.append(position)
    return texts, bad


# A decimal number in any spelling: sign, leading zeros, point, exponent. Not Python's float(), which also takes
# "8_0" (PEP 515 underscores) and so would read the SkillCorner event id "8_0" as the number 80.
_NUMBER_SPELLING = re.compile(
    r"[+-]?(?:(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|inf|infinity|nan)", re.IGNORECASE
)


def _is_number_spelling(text: str) -> bool:
    """Is the text a number in some spelling, with or without spaces around it (``" 1"``, ``"inf"``, ``"NaN"``)."""
    return _NUMBER_SPELLING.fullmatch(text.strip()) is not None


# The texts that a missing value becomes when code turns it into text (Python, pandas, numpy, JSON, SQL). A text id
# that equals one of them is a lost missing value, not a provider's id.
_MISSING_SPELLINGS = frozenset({"None", "<NA>", "NaT", "null", "NULL"})  # "nan" and "NaN" are number spellings


def _value_in_form(text: str, form: IdForm) -> bool:
    if form is IdForm.TEXT:
        # The provider's own text: never empty, never a missing value turned into text, and never a number in a
        # spelling other than the integer form.
        return (
            bool(text)
            and text not in _MISSING_SPELLINGS
            and (not _is_number_spelling(text) or ID_FORM_PATTERNS[IdForm.INTEGER].fullmatch(text) is not None)
        )
    return ID_FORM_PATTERNS[form].fullmatch(text) is not None


def id_form_violations(values: pa.Array | pa.ChunkedArray, form: IdForm, sentinel: str | None = None) -> list[str]:
    """Return the distinct values of an id column that are outside its form, sorted.

    Args:
        values: The id column (``string``); nulls are not checked.
        form: The column's resolved form (not :attr:`IdForm.BY_PROVIDER`).
        sentinel: One text that the column holds outside its form (``"ball"``).

    Examples:
        >>> import pyarrow as pa
        >>> id_form_violations(pa.array(["1", "1.0", "007", "ball"]), IdForm.INTEGER, sentinel="ball")
        ['007', '1.0']
    """
    if form is IdForm.BY_PROVIDER:
        raise ValueError("resolve a by-provider id form before the check")
    distinct = values.drop_null().unique().to_pylist()
    return sorted(v for v in distinct if v != sentinel and not _value_in_form(v, form))


def table_id_violations(table: pa.Table, declared: TableSchema, provider: str) -> dict[str, list[str]]:
    """Return, for each id column of a table, its values outside the column's form (empty columns left out).

    A list column of ids is checked value by value. A :attr:`IdForm.BY_PROVIDER` column takes the provider's
    form from :data:`~silly_kicks.ingest.schema.PROVIDER_ID_FORMS`.

    Raises:
        ValueError: for a by-provider id column that the provider does not declare.

    Examples:
        >>> import pyarrow as pa
        >>> from silly_kicks.ingest.schema import TEAMS
        >>> row = {"game_id": "DFL-MAT-J03WMX", "team_id": "DFL-CLU-000008", "name": "n", "ground": "home"}
        >>> table_id_violations(pa.Table.from_pylist([row], schema=TEAMS.schema), TEAMS, "dfl")
        {}
    """
    found: dict[str, list[str]] = {}
    provider_forms = PROVIDER_ID_FORMS.get(provider, {})
    for field in declared.schema:
        form = field_id_form(field)
        if form is None:
            continue
        if form is IdForm.BY_PROVIDER:
            if field.name not in provider_forms:
                raise ValueError(f"{declared.name}.{field.name}: provider {provider} declares no id form")
            form = provider_forms[field.name]
        values = table.column(field.name)
        if pa.types.is_list(values.type):
            values = pa.chunked_array([chunk.flatten() for chunk in values.chunks], type=values.type.value_type)
        bad = id_form_violations(values, form, field_sentinel(field))
        if bad:
            found[field.name] = bad
    return found
