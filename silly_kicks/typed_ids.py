"""The one form of an id column: text, or missing (the form that ``silly_kicks.bridge`` gives).

A calculation that reads this form alone compares ids with plain ``==``. :func:`to_typed_ids` makes the form one time,
at the edge, from any other spelling of ADR-019 (``366``, ``366.0``, ``"366"``). :func:`require_typed_ids` refuses
another form and names the adapter. ``action_id``, ``frame_id`` and ``period_id`` are numbers in this form, so neither
function reads them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from silly_kicks.id_compat import canonical_id_series

__all__ = ["TEXT_ID_ENDINGS", "require_typed_ids", "to_typed_ids"]

#: A column holds text ids if its name ends with one of these.
TEXT_ID_ENDINGS = ("game_id", "team_id", "player_id", "original_event_id")


def _to_do(table: pd.DataFrame) -> list[str]:
    """The id columns of ``table`` that are not in the one form."""
    return [c for c in table.columns if str(c).endswith(TEXT_ID_ENDINGS) and not _is_typed(table[c])]


def _is_typed(ids: pd.Series) -> bool:
    read = ids.cat.categories if isinstance(ids.dtype, pd.CategoricalDtype) else ids
    text = pd.api.types.infer_dtype(read, skipna=True) in ("string", "empty")
    return text and getattr(ids.dtype, "na_value", None) is not pd.NA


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
        ids = canonical_id_series(table[column]).astype(object)
        ids = ids.where(ids.notna(), np.nan)
        out[column] = ids.astype("category") if isinstance(table[column].dtype, pd.CategoricalDtype) else ids
    return table.assign(**out)


def require_typed_ids(where: str, *tables: pd.DataFrame | None, **ids: object) -> None:
    """Raise a ``TypeError`` for an id that is not in the one form: in a table of ``tables``, or an id of ``ids``.

    A missing id is allowed: ``nan``, ``None`` or ``pd.NA``. A column with no id is a text column too: pandas merges no
    number and no time (``NaT``) with text. A dtype whose compare gives ``pd.NA`` (``Int64``, ``string``) is refused,
    because a plain compare then gives no bool. Two texts (``"7"`` and ``"7.0"``) are two ids, as in ADR-019.

    Examples
    --------
    >>> import pandas as pd
    >>> from silly_kicks.typed_ids import require_typed_ids
    >>> require_typed_ids("f", pd.DataFrame({"game_id": ["7", None]}), team_id="9")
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
        if not isinstance(value, str) and not pd.isna(value):  # type: ignore[call-overload]
            raise TypeError(
                f"{where}: {name} is not text. Give the text that silly_kicks.typed_ids.to_typed_ids makes of the id."
            )
