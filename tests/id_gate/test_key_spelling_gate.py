"""The key gate (ADR-019): a complete ``game_id`` or ``frame_id`` has one meaning in five spellings.

For every entry that the missing-value gate calls as built, and each of its table arguments with a complete
``game_id`` or ``frame_id`` column of a numeric dtype, the column is spelled in that table only as ``Int64``,
``float64``, ``object`` integers and ``object`` text (a whole number as its digits). The entry's other tables keep
their spelling, so a case of two tables joins two spellings of one key. An argument that is a list of game states is
spelled in its actions and built by ``gamestates``, as a caller builds it. A spelling equals the as-built call when
both raise the same exception class, or both return results that are equal by the id gate's value form (``V.norm``,
with a key field of a one-row result read as its canonical id), by index (a key level read as its canonical id), by
the dtype of every column but the spelled one, and by warning classes. A converter takes one native table: no second
table joins its key, so it has no case.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

import tests.id_gate.test_id_gate as G
import tests.id_gate.test_missing_value_gate as M
from silly_kicks.id_compat import canonical_id, canonical_id_series
from tests.id_gate import _variants as V
from tests.id_gate._population import is_strict

KEY_COLUMNS = ("game_id", "frame_id")
SPELLINGS = {
    "Int64": lambda s: s.astype("Int64"),
    "float64": lambda s: s.astype("float64"),
    "object-int": lambda s: s.astype("int64").astype(object),
    "object-text": lambda s: s.map(lambda v: str(int(v))).astype(object),
}
#: Key columns that are no case, because the schema says text for them. On the named pandas majors a schema validator
#: names a dtype that is not the schema's. ``test_a_declared_warning_follows_the_dtype`` holds each row.
DTYPE_WARNINGS = {
    ("silly_kicks.spadl.utils.validate_spadl", "df", "game_id"): (2, 3),
    ("silly_kicks.atomic.spadl.utils.validate_atomic_spadl", "df", "game_id"): (2, 3),
}
KEYS = [k for k in M.KEYS if k not in M.CONVERTERS]
#: The cases (an entry, a table argument and a key column), and the entries that have none: no table of theirs holds a
#: complete key column of a numeric dtype, so their test compares nothing.
CASE_COUNT, NO_CASE_COUNT = 563, 96
#: The tolerant entries with a table that holds its ids as text alone, each with its ground. It can only get shorter.
TEXT_ALONE = {
    "silly_kicks.spadl.utils.validate_spadl": "the schema says text for an id",
    "silly_kicks.atomic.spadl.utils.validate_atomic_spadl": "the schema says text for an id",
    # these five are older than the text ids of the converters
    "silly_kicks.bridge.to_actions": "frames that the bridge made",
    "silly_kicks.bridge.to_visible_area": "actions with the ids of the typed events",
    "silly_kicks.spadl.skillcorner.convert_to_actions": "the events of the converter case",
    "silly_kicks.spadl.sportec.convert_to_actions": "DFL writes an id as text",
    "silly_kicks.spadl.sportec.use_tackle_winner_as_actor": "the actions of the sportec converter",
}


def _cases(key: str) -> list[tuple[str, str]]:
    """(table argument, key column) for each case of one entry."""
    return [
        (name, col)
        for name, arg in M._call_of(key)[1].items()
        for table in [arg[0] if isinstance(arg, list) and arg else arg]  # game states: the actions
        if isinstance(table, pd.DataFrame)
        for col in KEY_COLUMNS
        if col in table.columns and pd.api.types.is_numeric_dtype(table[col]) and bool(table[col].notna().all())
    ]


def _canonical_keys(x: Any) -> Any:
    """A one-row result with each key field read as its canonical id; a NamedTuple with each field read so."""
    if isinstance(x, tuple) and hasattr(x, "_fields"):
        return type(x)(*map(_canonical_keys, x))
    if isinstance(x, pd.Series) and x.dtype == object and not V.is_id(x.name):
        return pd.Series(
            [str(canonical_id(v)) if V.is_id(k) and not M._is_missing(v) else v for k, v in x.items()],
            index=x.index,
            dtype=object,
        )
    return x


def _form(x: Any) -> Any:
    """The missing-value gate's form, with a key field of a one-row result read as its canonical id."""
    return M._norm(_canonical_keys(x))


def _same_index(a: pd.Index, b: pd.Index) -> bool:
    """Equal, or equal level by level with a key level read as its canonical id."""
    if a.equals(b):
        return True
    fa, fb = a.to_frame(index=False), b.to_frame(index=False)
    if len(fa) != len(fb) or list(fa.columns) != list(fb.columns):
        return False
    return all(
        canonical_id_series(fa[c]).equals(canonical_id_series(fb[c])) if V.is_id(c) else fa[c].equals(fb[c])
        for c in fa.columns
    )


def _difference(ref: M._Outcome, got: M._Outcome, col: str, with_warnings: bool = True) -> str | None:
    """None when a spelling equals the as-built call."""
    if ref.raised or got.raised:
        return None if ref.raised == got.raised else f"raises {got.raised}, the as-built call {ref.raised}"
    if _form(got.value) != _form(ref.value):
        return "the values differ"
    for a, b in zip(M._tables(ref.value), M._tables(got.value), strict=True):
        if not _same_index(a.index, b.index):
            return "the index differs"
        if isinstance(a, pd.DataFrame) and isinstance(b, pd.DataFrame):
            if [t for c, t in a.dtypes.items() if c != col] != [t for c, t in b.dtypes.items() if c != col]:
                return "a dtype differs"
    if with_warnings and ref.warned != got.warned:
        return f"warns {got.warned}, the as-built call {ref.warned}"
    return None


def _spelled(table: pd.DataFrame, col: str, how: str) -> pd.DataFrame:
    return table.assign(**{col: SPELLINGS[how](table[col])})


@pytest.mark.parametrize("key", [pytest.param(k, marks=pytest.mark.slow) if k in G.SLOW else k for k in KEYS])
def test_a_key_has_one_meaning(key: str) -> None:
    fn, complete = M._call_of(key)
    red = []
    for name, col in _cases(key):
        call, table = (
            (fn, complete[name])
            if isinstance(complete[name], pd.DataFrame)
            else M._through_builder(key, fn, name, complete[name])
        )
        ref = M._outcome(call, complete | {name: table})
        for how in SPELLINGS:
            got = M._outcome(call, complete | {name: _spelled(table, col, how)})
            if why := _difference(ref, got, col):
                red.append(f"{name}.{col} {how}: {why}")
    assert not red, "\n".join(red)


def test_the_count_of_cases_is_pinned() -> None:
    """A lost case fails here: a test of an entry with no case compares nothing (the flag gate's ``PICKED_COUNT``)."""
    counts = [len(_cases(key)) for key in KEYS]
    assert (sum(counts), counts.count(0)) == (CASE_COUNT, NO_CASE_COUNT)


def _holds_text_alone(key: str) -> bool:
    """A table of the entry names a game, a team or a player, and never by a number."""
    tables = [arg[0] if isinstance(arg, list) and arg else arg for arg in M._call_of(key)[1].values()]
    ids = [[t[c] for c in t.columns if V.is_txt_id(c)] for t in tables if isinstance(t, pd.DataFrame)]
    return any(cols and all(isinstance(v, str) for s in cols for v in s.dropna().unique()) for cols in ids)


def test_each_tolerant_function_reads_a_number_id_in_each_table() -> None:
    """An input that turns to text leaves the gates with no red: a tolerant function then has no case for a number."""
    assert {key for key in M.KEYS if not is_strict(key) and _holds_text_alone(key)} == set(TEXT_ALONE)


DECLARED = [k for k, majors in DTYPE_WARNINGS.items() if M.PANDAS_MAJOR in majors]


@pytest.mark.parametrize(("key", "name", "col"), DECLARED)
def test_a_declared_warning_follows_the_dtype(key: str, name: str, col: str) -> None:
    """The row is needed (a spelling warns another class than the as-built call), and each spelling's values equal
    the as-built call's."""
    fn, kw = M._call_of(key)
    ref = M._outcome(fn, kw)
    runs = [M._outcome(fn, kw | {name: _spelled(kw[name], col, how)}) for how in SPELLINGS]
    assert any(run.warned != ref.warned for run in runs)
    assert [_difference(ref, run, col, with_warnings=False) for run in runs] == [None] * len(SPELLINGS)


def test_each_spelling_keeps_the_key_in_its_own_dtype() -> None:
    """The precondition: each spelling of an ``int64`` key keeps every value and has the dtype it names."""
    key = pd.Series([3, 105, 2**40], dtype="int64", name="frame_id")
    spelled = {how: spell(key) for how, spell in SPELLINGS.items()}
    assert [str(s.dtype) for s in spelled.values()] == ["Int64", "float64", "object", "object"]
    assert [type(spelled[how].iloc[1]) for how in ("object-int", "object-text")] == [int, str]
    assert all(canonical_id_series(s).equals(canonical_id_series(key)) for s in spelled.values())


def _by_text_key(events: pd.DataFrame, frames: pd.DataFrame) -> pd.Series:
    """A plant: a lookup keyed by ``str`` on both sides (the frozen score lookup before its repair)."""
    lookup = {str(f): x for f, x in zip(frames["frame_id"], frames["x"], strict=True)}
    return events["frame_id"].map(lambda f: lookup.get(str(f), float("nan"))).rename("x")


def test_the_compare_catches_a_key_that_meets_no_row() -> None:
    """The plant meets no frame of a ``float64`` key ("2.0" against "2"), and the compare says so; the as-built call
    equals itself."""
    events = pd.DataFrame({"frame_id": [2, 10]})
    frames = pd.DataFrame({"frame_id": [1, 2, 10], "x": [0.0, 1.0, 2.0]})
    ref = M._outcome(_by_text_key, {"events": events, "frames": frames})
    assert _difference(ref, M._outcome(_by_text_key, {"events": events, "frames": frames}), "frame_id") is None
    spelled = M._outcome(_by_text_key, {"events": events, "frames": _spelled(frames, "frame_id", "float64")})
    assert _difference(ref, spelled, "frame_id") == "the values differ"


def test_a_key_in_the_row_of_a_named_result_reads_as_its_canonical_id() -> None:
    """Two key spellings of one row in a field of a NamedTuple read equal; a row with another key reads different."""
    row = pd.Series({"game_id": 1, "frame_id": 250, "time_seconds": 10.0, "kind": "rdp"}, dtype=object)
    spelled = pd.Series({"game_id": "1", "frame_id": 250.0, "time_seconds": 10.0, "kind": "rdp"}, dtype=object)
    other = row.copy()
    other["frame_id"] = 251
    assert M._norm(M._Named("contact", row)) != M._norm(M._Named("contact", spelled))  # non-vacuity: a text key
    assert _form(M._Named("contact", row)) == _form(M._Named("contact", spelled))
    assert _form(M._Named("contact", row)) != _form(M._Named("contact", other))
