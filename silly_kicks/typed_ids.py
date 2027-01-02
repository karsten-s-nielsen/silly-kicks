"""The one form of an id column: text, or missing (the form that ``silly_kicks.bridge`` gives).

A calculation that reads this form alone compares ids with plain ``==``. :func:`to_typed_ids` makes the form one time,
at the edge, from any other spelling of ADR-019 (``366``, ``366.0``, ``"366"``). :func:`require_typed_ids` refuses
another form and names the adapter. ``action_id``, ``frame_id`` and ``period_id`` are numbers in this form.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, TypeVar, overload

import numpy as np
import pandas as pd

from silly_kicks.id_compat import canonical_id, canonical_id_series

__all__ = ["TEXT_ID_ENDINGS", "require_typed_ids", "to_typed_id", "to_typed_ids"]

#: A column holds text ids if its name ends with one of these.
TEXT_ID_ENDINGS = (
    "game_id", "team_id", "player_id", "original_event_id", "possessor_id", "keeper_id", "possessing_team",
)  # fmt: skip
#: The ids that are numbers. The adapter does not read them. The check reads their numeric text as numbers, and a
#: missing one as ``nan``.
NUMBER_IDS = ("action_id", "frame_id", "period_id")

A = TypeVar("A", pd.DataFrame, pd.DataFrame | None)
B = TypeVar("B", pd.DataFrame, pd.DataFrame | None)
C = TypeVar("C", pd.DataFrame, pd.DataFrame | None)
D = TypeVar("D", pd.DataFrame, pd.DataFrame | None)


def _to_do(table: pd.DataFrame) -> list[str]:
    """The id columns of ``table`` that are not in the one form."""
    return [c for c in table.columns if str(c).endswith(TEXT_ID_ENDINGS) and not _is_typed(table[c])]


def _is_typed(ids: pd.Series) -> bool:
    read = ids.cat.categories if isinstance(ids.dtype, pd.CategoricalDtype) else ids
    text = pd.api.types.infer_dtype(read, skipna=True) in ("string", "empty")
    return text and getattr(ids.dtype, "na_value", None) is not pd.NA


def to_typed_id(value: Any) -> str | None:
    """One id in the one form: text, or ``None`` for a missing id.

    Examples
    --------
    >>> from silly_kicks.typed_ids import to_typed_id
    >>> to_typed_id(7.0), to_typed_id("7"), to_typed_id(float("nan"))
    ('7', '7', None)
    """
    return None if pd.isna(value) else str(canonical_id(value))


def to_typed_ids(table: pd.DataFrame) -> pd.DataFrame:
    """``table`` with each id column in the one form. PURE: a new table. A category column stays a category.

    Examples
    --------
    >>> import pandas as pd
    >>> from silly_kicks.typed_ids import to_typed_ids
    >>> to_typed_ids(pd.DataFrame({"game_id": [7.0], "team_id": ["9"], "x": [1.5]})).to_dict("records")
    [{'game_id': '7', 'team_id': '9', 'x': 1.5}]
    """
    out = {}
    for column in _to_do(table):
        rows, given = pd.factorize(table[column])  # each id one time: a table of frames has few ids and many rows
        texts = np.array([*canonical_id_series(pd.Series(given)), np.nan], dtype=object)  # row -1: missing
        ids = pd.Series(texts[rows], index=table.index, dtype=object)
        out[column] = ids.astype("category") if isinstance(table[column].dtype, pd.CategoricalDtype) else ids
    return table.assign(**out)


def row_keys(table: pd.DataFrame, columns: Sequence[str]) -> list[tuple]:
    """The key of each row of a table that the check gave back. A missing value is ``None``, for ``nan`` equals no key.

    Examples
    --------
    >>> import pandas as pd
    >>> from silly_kicks.typed_ids import row_keys
    >>> row_keys(pd.DataFrame({"game_id": ["7", pd.NA], "period_id": [1, 2]}), ["game_id", "period_id"])
    [('7', 1), (None, 2)]
    """
    read = [[None if lost else value for value, lost in zip(table[c], table[c].isna(), strict=True)] for c in columns]
    return list(zip(*read, strict=True))


def _one_reading(table: pd.DataFrame) -> pd.DataFrame:
    """``table`` with ``nan`` for each missing id, and with numbers for an id that is a number, where each present
    value is one or is its text (ADR-141). A nullable column of numbers that misses one becomes ``float64``: its compare
    gives ``pd.NA``. A category of texts becomes plain text: a group over a category has a row for an id with no row.
    The team of a table of frames stays one, for its size (ADR-106). It is ``table`` itself if nothing changes."""
    out = {}
    for column in table.columns:
        ids = table[column]
        is_id = str(column).endswith(TEXT_ID_ENDINGS)
        if is_id and isinstance(ids.dtype, pd.CategoricalDtype) and not (column == "team_id" and "is_ball" in table):
            out[column] = ids.astype(object)
        elif is_id and ids.dtype == object:
            values, missing = ids.to_numpy(), ids.isna().to_numpy()
            if any(mark is not np.nan for mark in values[missing]):
                values = values.copy()
                values[missing] = np.nan
                out[column] = pd.Series(values, index=ids.index, dtype=object)
        elif column in NUMBER_IDS and (ids.dtype == object or not isinstance(ids.dtype, np.dtype)):
            present = ids.notna()
            if not present.all() or _holds_text(ids):
                plain = np.where(present, ids.astype(object), np.nan)
                read = pd.to_numeric(pd.Series(plain, index=ids.index, dtype=object), errors="coerce")
                if read.notna().equals(present):  # another text stays: the reader of the column refuses it
                    out[column] = read
    if not out:
        return table
    new = table.copy(deep=False)
    for column, values in out.items():
        new[column] = values
    return new


def _holds_text(ids: pd.Series) -> bool:
    return not pd.api.types.is_numeric_dtype(ids.dtype) and any(isinstance(value, str) for value in pd.unique(ids))


@overload
def require_typed_ids(where: str, /, **ids: object) -> None: ...
@overload
def require_typed_ids(where: str, one: A, /, **ids: object) -> A: ...
@overload
def require_typed_ids(where: str, one: A, two: B, /, **ids: object) -> tuple[A, B]: ...
@overload
def require_typed_ids(where: str, one: A, two: B, three: C, /, **ids: object) -> tuple[A, B, C]: ...
@overload
def require_typed_ids(where: str, one: A, two: B, three: C, four: D, /, **ids: object) -> tuple[A, B, C, D]: ...
def require_typed_ids(where: str, /, *tables: pd.DataFrame | None, **ids: Any) -> object:
    """The tables, if each id in them and in ``ids`` is in the one form. Else a ``TypeError``. A keyword of ``ids`` is
    one id or a list of ids, and ``action_id``, ``frame_id`` or ``period_id`` may be numbers there too.

    A missing id is allowed: ``nan``, ``None`` or ``pd.NA``. **It is ``nan`` in the tables that come back,** so the
    answer of the caller cannot depend on the mark. Numeric text in ``action_id``, ``frame_id`` or ``period_id`` comes
    back as its number (ADR-141), and a missing one as ``nan``. PURE: a table that changes is a new table.

    A column with no id is a text column too: pandas merges no number and no time (``NaT``) with text. A dtype whose
    compare gives ``pd.NA`` (``Int64``, ``string``) is refused, because a plain compare then gives no bool. Two texts
    (``"7"`` and ``"7.0"``) are two ids, as in ADR-019.

    Examples
    --------
    >>> import pandas as pd
    >>> from silly_kicks.typed_ids import require_typed_ids
    >>> require_typed_ids("f", pd.DataFrame({"game_id": ["7", None]}), team_id="9")["game_id"].tolist()
    ['7', nan]
    >>> require_typed_ids("f", pd.DataFrame({"game_id": [7]}))  # doctest: +ELLIPSIS
    Traceback (most recent call last):
        ...
    TypeError: f: game_id is not in the one text form of an id. Give each table to ...to_typed_ids first.
    """
    for table in [t for t in tables if t is not None]:
        for column in _to_do(table):
            raise TypeError(
                f"{where}: {column} is not in the one text form of an id. Give each table to "
                "silly_kicks.typed_ids.to_typed_ids first."
            )
    for name, value in ids.items():
        given = list(value) if pd.api.types.is_list_like(value) else [value]
        if name not in NUMBER_IDS and not all(isinstance(one, str) or pd.isna(one) for one in given):
            raise TypeError(f"{where}: {name} is not text. Give each id to silly_kicks.typed_ids.to_typed_id first.")
    typed = tuple(None if table is None else _one_reading(table) for table in tables)
    return typed[0] if len(typed) == 1 else typed or None
