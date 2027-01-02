"""The missing-value gate (ADR-141): a missing ``period_id`` or ``time_seconds`` has one meaning in five spellings.

For every entry of the id gate's population that can be called as built, and each of its table arguments with one of
the two columns, the value is made missing in one row and, in a second variant, in every row. The reference spelling
is NaN in a float64 column, the schema's own spelling. The four others are None, NaN and ``pd.NA`` in an object column,
and ``pd.NA`` in the column's extension dtype. Each converter runs through its converter case, on its native sort-key
columns. An argument that is a list of game states is varied in its actions and built by ``gamestates``, as a caller
builds it. An optional table that holds one of the columns is a case of its own, built as a caller builds it. A
spelling equals the reference when both raise the same exception class, or both return results that are equal by the
id gate's value form (``V.norm``), by index, by the dtype of every column but the varied one, and by warning classes.
One chain runs beside the single calls: the ghost frames, whose keys a caller joins to the frames again.
A further test checks line B of the rule (``_line_b``): each output of the missing value's own row that differs
between two completions of the value is missing; ``missing_value_line_b.txt`` declares the cases that keep one.
``missing_value_not_called.txt`` lists the entries that the gate cannot call as built; that list only shrinks
(ADR-056).
"""

from __future__ import annotations

import ast
import dataclasses
import functools
import inspect
import pickle
import re
import traceback
import warnings
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import pytest
from xgboost.sklearn import XGBClassifier

import silly_kicks
import tests.id_gate.test_id_gate as G
from silly_kicks.atomic.vaep.features import gamestates as atomic_gamestates
from silly_kicks.coordination import period_windows
from silly_kicks.gkdv import (
    build_ghost_frames,
    delta_das_batch,
    delta_threat_suppression_batch,
    select_gkdv_scored_frames,
)
from silly_kicks.id_compat import canonical_id_series
from silly_kicks.spadl import config as spadlconfig
from silly_kicks.tracking import infer_ball_carrier, resolve_defended_goals
from silly_kicks.typed_ids import to_typed_ids
from silly_kicks.vaep.features import gamestates
from tests.id_gate import _inputs as I
from tests.id_gate import _line_b as LB
from tests.id_gate import _row_control as RC
from tests.id_gate import _variants as V
from tests.invariants import test_action_with_no_time as NO_TIME
from tests.spadl._converter_cases import CONVERTER_CASES

COLUMNS = ("period_id", "time_seconds")
FRAME_KEYS = ["game_id", "period_id", "frame_id"]
REFERENCE = "float-nan"
MISSING = {REFERENCE: np.nan, "object-none": None, "object-nan": np.nan, "object-na": pd.NA, "extension-na": pd.NA}
#: Each converter runs through its converter case. kloppy takes a dataset object, not a frame: not applicable.
CONVERTERS = {f"silly_kicks.spadl.{n}.convert_to_actions": c for n, c in CONVERTER_CASES.items() if n != "kloppy"}
SPORTEC_TACKLES = "silly_kicks.spadl.sportec.use_tackle_winner_as_actor"
NOT_CALLED = {row[0]: row[1] for row in G._read("missing_value_not_called.txt")}
KEYS = [e.key for e in G.POPULATION.entries if e.key not in NOT_CALLED]
#: Cases whose warning classes follow the column's DTYPE, not the missing value, on the named pandas majors: a schema
#: validator names a dtype that is not the schema's. ``test_a_declared_warning_follows_the_dtype`` holds each row.
DTYPE_WARNINGS = {
    ("silly_kicks.spadl.utils.validate_spadl", "df", "time_seconds"): (2, 3),
    ("silly_kicks.atomic.spadl.utils.validate_atomic_spadl", "df", "time_seconds"): (2, 3),
}
PANDAS_MAJOR = int(pd.__version__.split(".")[0])
#: The cases (an entry, a table argument and a column), and the entries that have none: no table of theirs holds one
#: of the columns, so their two tests compare nothing.
CASE_COUNT, NO_CASE_COUNT = 962, 16
# xgboost logs one UserWarning per process, at its first fit on an empty table. It is spent here, so that no spelling
# of a case gets it alone.
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    XGBClassifier(n_estimators=1).fit(np.empty((0, 1)), np.empty(0, dtype=int))


def _spelled(table: pd.DataFrame, col: str, how: str, every: bool, missing: bool = True) -> pd.DataFrame:
    s = table[col]
    text = bool(s.dropna().map(lambda v: isinstance(v, str)).any())  # by its values: pandas 3 types text as ``str``
    if how == REFERENCE:
        s = s.copy() if text else s.astype("float64")
    elif how == "extension-na":
        s = s.astype("string" if text else "Int64" if pd.api.types.is_integer_dtype(s) else "Float64")
    else:
        s = s.astype(object)
    if missing:
        s.iloc[slice(None) if every else [len(s) // 3]] = MISSING[how]
    return table.assign(**{col: s})


@dataclasses.dataclass(frozen=True)
class _Outcome:
    raised: str | None
    value: Any
    warned: tuple[str, ...]
    counts: tuple[int, ...] = ()  # the count of each counted mark (``_marks``)


def _outcome(fn: Any, kw: dict[str, Any]) -> _Outcome:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            value = fn(**{k: V._fresh(v) for k, v in kw.items()})
        except Exception as exc:
            traceback.print_exc()  # shown for a red test alone
            return _Outcome(type(exc).__name__, None, ())
    return _Outcome(None, value, tuple(sorted({type(w.message).__name__ for w in caught})), _marks(caught, value))


def _is_missing(v: Any) -> bool:
    return not isinstance(v, (list, tuple, dict, np.ndarray, pd.Series, pd.DataFrame)) and pd.isna(v) is True


def _one_missing(x: Any, col: str, name: Any = None, depth: int = 0) -> Any:
    """Step 1's pre-read: wherever the result holds the varied column (a frame's column, a series, a field or a key
    of that name), its missing spellings are one NaN (``V.norm`` takes ``period_id`` as an id by its name and prints
    ``Int64``'s missing value as ``<NA>``). A dataclass is read as the dict of its fields."""
    if isinstance(x, pd.DataFrame):
        return x.assign(**{col: _one_missing(x[col], col)}) if col in x.columns else x
    if isinstance(x, pd.Series):
        return x.astype(object).where(x.notna(), np.nan) if x.name == col else x
    if depth > 6:
        return x
    if isinstance(x, tuple) and hasattr(x, "_fields"):
        fields = getattr(x, "_fields")  # noqa: B009 - a NamedTuple, which the type checker sees as a tuple
        return type(x)(*(_one_missing(v, col, f, depth + 1) for f, v in zip(fields, x, strict=True)))
    if isinstance(x, (tuple, list)):
        return type(x)(_one_missing(v, col, None, depth + 1) for v in x)
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        x = {f.name: getattr(x, f.name) for f in dataclasses.fields(x)}
    if isinstance(x, dict):
        return {k: _one_missing(v, col, k, depth + 1) for k, v in x.items()}
    return np.nan if name == col and _is_missing(x) else x


def _norm(x: Any) -> Any:
    if isinstance(x, tuple) and hasattr(x, "_fields"):
        # a NamedTuple: a Series field reads as a one-row result; each other field as ``V.norm`` reads it
        fields = getattr(x, "_fields")  # noqa: B009 - a NamedTuple, which the type checker sees as a tuple
        return (
            "nt",
            type(x).__name__,
            tuple(
                (f, _norm(v) if isinstance(v, pd.Series) else V._id_or_norm(f, v, 0))
                for f, v in zip(fields, x, strict=True)
            ),
        )
    if isinstance(x, pd.Series) and x.dtype == object and not V.is_id(x.name):
        # a one-row result as a Series of mixed types: each number as a float, not as text
        numbers = (int, float, np.integer, np.floating)
        return tuple("nan" if _is_missing(v) else V._num(float(v)) if isinstance(v, numbers) else str(v) for v in x)
    return V.norm(x)


class _Named(NamedTuple):
    """A result of named fields, with a one-row Series in one field (as ``first_contact_in_window`` gives)."""

    state: str
    row: pd.Series | None


def _same_numbers(ref: _Outcome, got: _Outcome) -> bool:
    """The two results are one table of numbers: equal labels, dtypes, index and values. Their value forms are then
    equal, so the form is computed once for both (a wide table of feature columns is most of the compare's time)."""
    a, b = ref.value, got.value
    if not (isinstance(a, pd.DataFrame) and isinstance(b, pd.DataFrame)):
        return False
    numbers = all(map(pd.api.types.is_numeric_dtype, a.dtypes))
    return numbers and list(map(str, a.columns)) == list(map(str, b.columns)) and a.equals(b)


def _tables(x: Any, depth: int = 0) -> list[pd.DataFrame | pd.Series]:
    """Every frame or series that the result holds, in the order of ``V.norm``'s walk."""
    if isinstance(x, (pd.DataFrame, pd.Series)):
        return [x]
    if isinstance(x, dict):
        x = list(x.values())
    elif dataclasses.is_dataclass(x) and not isinstance(x, type):
        x = [getattr(x, f.name) for f in dataclasses.fields(x)]
    return [t for v in x for t in _tables(v, depth + 1)] if isinstance(x, (list, tuple)) and depth < 7 else []


def _difference(ref: _Outcome, got: _Outcome, same: bool, col: str, with_warnings: bool = True) -> str | None:
    """Steps 1 to 5 of the compare. None when the spelling equals the reference. ``same``: step 1's verdict."""
    if ref.raised or got.raised:
        return None if ref.raised == got.raised else f"raises {got.raised}, the reference {ref.raised}"
    if not same:
        return "the values differ"
    for a, b in zip(_tables(ref.value), _tables(got.value), strict=True):
        if not a.index.equals(b.index):
            return "the index differs"
        if isinstance(a, pd.DataFrame) and isinstance(b, pd.DataFrame):
            if [t for c, t in a.dtypes.items() if c != col] != [t for c, t in b.dtypes.items() if c != col]:
                return "a dtype differs"
    if with_warnings and ref.warned != got.warned:
        return f"warns {got.warned}, the reference {ref.warned}"
    return None


def _appearances(fn: Any, kw: dict[str, Any]) -> dict[str, Any]:
    """A keeper-appearances table for the actions: one keeper for each (game, period, team), for the whole period."""
    keys = kw["actions"][["game_id", "period_id", "team_id"]].dropna().drop_duplicates()
    whole = {"player_id": "keeper", "start_time_seconds": 0.0, "end_time_seconds": np.inf, "source": "starting_xi"}
    return {"appearances": keys.assign(**whole)}


def _interruptions(fn: Any, kw: dict[str, Any]) -> dict[str, Any]:
    """SkillCorner's first-possession tokens for ``identify_corners``: one for each corner, none a reception."""
    corners = fn(**kw | {"provider": "skillcorner"}).rename(columns={"t_kick": "time_seconds"})
    tokens = corners[["game_id", "period_id", "time_seconds"]].assign(game_interruption_before="corner_for")
    return {"provider": "skillcorner", "gi": tokens.assign(start_type="pass")}


def _possession_starts(fn: Any, kw: dict[str, Any]) -> dict[str, Any]:
    """The restart rows of the made SkillCorner match for ``identify_corners``, and the starts of its possessions. The
    corner has a kick: with a limit in its row the function would not read the starts."""
    from silly_kicks.bridge import to_possession_starts
    from tests.spadl.test_restart_kicks import _GAP, _actions, _frames, _tables

    actions = _actions(_GAP, _frames({(150, 180): (104.6, 0.4)}, undetected=range(150, 181)))
    return {"actions": actions, "provider": "skillcorner", "possessions": to_possession_starts(_tables(_GAP))}


#: An optional table that holds one of the columns, by its argument name: the argument that it is built from, and
#: the keyword arguments that pass it, built from the entry's complete inputs as a caller builds them. Each is a case
#: of its own; an entry's other cases keep the default. An entry that does not take the source argument has no such
#: case (``ghost_gk_xfns`` takes ``carrier`` and no frames). ``links`` and ``visible_area`` hold neither column.
OPTIONAL_TABLES = {
    "actions_for_context": ("actions", lambda fn, kw: {"actions_for_context": kw["actions"]}),
    "appearances": ("actions", _appearances),
    "carrier": ("frames", lambda fn, kw: {"carrier": infer_ball_carrier(kw["frames"])}),
    "gi": ("actions", _interruptions),
    "possessions": ("actions", _possession_starts),
    "scored_frame_keys": ("frames", lambda fn, kw: {"scored_frame_keys": select_gkdv_scored_frames(kw["frames"])}),
    "windows": ("frames", lambda fn, kw: {"windows": period_windows(kw["frames"])}),
}


@functools.cache
def _call_of(key: str) -> tuple[Any, dict[str, Any]]:
    """(the callable, its complete inputs). It raises when the gate cannot call the entry with them."""
    if key not in CONVERTERS and key != SPORTEC_TACKLES:
        fn = I.target(G.BY_KEY[key])
        kw, fam = I.resolve(I.call_shape(G.BY_KEY[key], fn))
        return fn, V._as_built(fn, kw, fam)[1]
    case = CONVERTERS.get(key, CONVERTER_CASES["sportec"])
    if key in CONVERTERS:
        fn, kw = (lambda native: case.run(native)), {"native": case.build_input()}
    else:  # its id-gate input does not build: the sportec converter's own output
        fn, kw = I.target(G.BY_KEY[key]), {"actions": case.run(case.build_input())}
    V.call(fn, kw)  # the complete input runs: a call that raises here is no case
    return fn, kw


@functools.cache
def _optional(key: str) -> dict[str, dict[str, Any]]:
    """For each optional table of one entry that the as-built call does not pass: the keyword arguments of its case."""
    fn, kw = _call_of(key)
    names = () if key in CONVERTERS else OPTIONAL_TABLES.keys() & inspect.signature(fn).parameters.keys() - kw.keys()
    passed = {n: OPTIONAL_TABLES[n][1](fn, kw) for n in sorted(names) if OPTIONAL_TABLES[n][0] in kw}
    for extra in passed.values():
        V.call(fn, kw | extra)  # the complete input runs: a call that raises here is no case
    return passed


def _cases(key: str) -> list[tuple[str, str]]:
    """(table argument, column) for each case of one entry."""
    names = CONVERTERS[key].sort_key_columns if key in CONVERTERS else COLUMNS
    return [
        (name, col)
        for name, arg in (_call_of(key)[1] | {n: extra[n] for n, extra in _optional(key).items()}).items()
        for table in [arg[0] if isinstance(arg, list) and arg else arg]  # game states: the actions
        if isinstance(table, pd.DataFrame)
        for col in names
        if col in table.columns and bool(table[col].notna().any())
    ]


_BUILDS: dict[tuple[Any, int, bytes], tuple[Any, list[Warning | str]]] = {}


def _states(build: Any, actions: pd.DataFrame, n: int) -> list[pd.DataFrame]:
    """``build(actions, n)``, built once for all the functions that take the game states of the same actions (the
    key holds the table's bytes). Its raise and its warnings come again for each caller, and each caller gets copies
    of its own."""
    key = (build, n, pickle.dumps(actions))
    if key not in _BUILDS:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                built = build(actions, n)
            except Exception as exc:
                built = exc
            _BUILDS[key] = (built, [w.message for w in caught])
    built, warned = _BUILDS[key]
    for message in warned:
        warnings.warn(message, stacklevel=2)
    if isinstance(built, Exception):
        raise built
    return [state.copy() for state in built]


def _through_builder(key: str, fn: Any, name: str, states: list[pd.DataFrame]) -> tuple[Any, pd.DataFrame]:
    """(``fn`` behind the public builder of its game states, the actions that the case varies)."""
    build = atomic_gamestates if ".atomic." in key else gamestates
    return (lambda **kw: fn(**kw | {name: _states(build, kw[name], len(states))})), states[0]


@pytest.mark.parametrize("key", sorted(NOT_CALLED))
def test_a_listed_entry_cannot_be_called_as_built(key: str) -> None:
    assert key in G.BY_KEY, f"{key} left the population: remove it from missing_value_not_called.txt"
    with pytest.raises(Exception) as raised:  # the class is compared with the list's below
        _call_of(key)
    got = type(raised.value).__name__
    assert got == NOT_CALLED[key], f"{key} raises {got}, not {NOT_CALLED[key]}: correct its row in the list"


@pytest.mark.parametrize("every", [False, True], ids=["one-row", "every-row"])
@pytest.mark.parametrize("key", [pytest.param(k, marks=pytest.mark.slow) if k in G.SLOW else k for k in KEYS])
def test_a_missing_value_has_one_meaning(key: str, every: bool) -> None:
    fn, complete = _call_of(key)
    red = []
    for name, col in _cases(key):
        kw = complete | _optional(key).get(name, {})
        call, table = (
            (fn, kw[name]) if isinstance(kw[name], pd.DataFrame) else _through_builder(key, fn, name, kw[name])
        )
        runs = {how: _outcome(call, kw | {name: _spelled(table, col, how, every)}) for how in MISSING}
        ref = runs[REFERENCE]
        whole = ref.raised or _norm(_one_missing(ref.value, col))  # each form once; an equal table of numbers: once
        form = {
            how: whole if _same_numbers(ref, run) else run.raised or _norm(_one_missing(run.value, col))
            for how, run in runs.items()
        }
        declared = PANDAS_MAJOR in DTYPE_WARNINGS.get((key, name, col), ())
        for how in MISSING:
            same = form[how] == form[REFERENCE]
            if how != REFERENCE and (why := _difference(runs[REFERENCE], runs[how], same, col, not declared)):
                red.append(f"{name}.{col} {how}: {why}")
        counts = runs[REFERENCE].counts
        if every and len(table) > 1 and any(n < 2 or n > len(table) for n in counts):
            red.append(f"{name}.{col}: the every-row call counts {list(counts)} of {len(table)} rows, not a count")
    assert not red, "\n".join(red)


def _ghost_arms(frames: pd.DataFrame, team: Any, xt: Any, **build: Any) -> list[pd.Series]:
    """The ghost-frames chain as ``build_ghost_frames`` tells a caller to run it: both legs keep the scored frames
    only (the provenance's keys, joined to the caller's own frames), and the two batch arms score them."""
    ghost, provenance, _ = build_ghost_frames(frames, **build)
    scored = provenance.loc[provenance["drop_reason"].isna(), FRAME_KEYS].drop_duplicates()
    actual, scored_ghost = frames.merge(scored, on=FRAME_KEYS), ghost.merge(scored, on=FRAME_KEYS)
    goal_map = resolve_defended_goals(frames)
    return [
        delta_das_batch(actual, scored_ghost, attacking_team_id_by_frame=team),
        delta_threat_suppression_batch(actual, scored_ghost, attacking_team_id_by_frame=team, xt=xt, goal_map=goal_map),
    ]


@pytest.mark.parametrize("every", [False, True], ids=["one-row", "every-row"])
def test_a_missing_period_has_one_meaning_through_the_ghost_frames(every: bool) -> None:
    """No single call runs this chain. Fails when the builder's keys do not join the caller's frames in a spelling
    (the prototype before its repair: both arms were empty for the three object spellings)."""
    build = _call_of("silly_kicks.gkdv._engine.build_ghost_frames")[1]
    team = _call_of("silly_kicks.gkdv._arms.delta_das")[1]["attacking_team_id"]
    xt = _call_of("silly_kicks.gkdv._arms.delta_threat_suppression")[1]["xt"]
    frames = build["frames"].assign(team_in_possession=team)  # the possession column of the DAS arm
    kw = build | {"team": team, "xt": xt}
    runs = {how: _outcome(_ghost_arms, kw | {"frames": _spelled(frames, "period_id", how, every)}) for how in MISSING}
    assert every or all(len(arm) for arm in runs[REFERENCE].value)  # the one-row case scores a frame in each arm
    form = {how: run.raised or _norm(run.value) for how, run in runs.items()}
    assert not [how for how in MISSING if form[how] != form[REFERENCE]]


def test_the_count_of_cases_is_pinned() -> None:
    """A lost case fails here: a test of an entry with no case compares nothing (the flag gate's ``PICKED_COUNT``)."""
    counts = [len(_cases(key)) for key in KEYS]
    assert (sum(counts), counts.count(0)) == (CASE_COUNT, NO_CASE_COUNT)


@pytest.mark.parametrize(("key", "name", "col"), [k for k, majors in DTYPE_WARNINGS.items() if PANDAS_MAJOR in majors])
def test_a_declared_warning_follows_the_dtype(key: str, name: str, col: str) -> None:
    """The row is needed (a spelling's warning classes differ from the reference's), and each spelling warns the
    same with no missing value in its dtype as with one."""
    fn, kw = _call_of(key)
    with_value = {how: _outcome(fn, kw | {name: _spelled(kw[name], col, how, False)}).warned for how in MISSING}
    assert len(set(with_value.values())) > 1
    for how in MISSING:
        assert _outcome(fn, kw | {name: _spelled(kw[name], col, how, False, missing=False)}).warned == with_value[how]


#: The consumers of the linker that 4.154.0 refused when no frames row has a time.
LINK_CONSUMERS = (
    "silly_kicks.tracking._run_features.run_tracking_features",
    "silly_kicks.tracking.features.add_defensive_credit",
    "silly_kicks.tracking.features.add_off_ball_run_values",
)


@pytest.mark.parametrize("how", sorted(MISSING))
@pytest.mark.parametrize("key", LINK_CONSUMERS)
def test_frames_with_no_time_are_refused_by_name(key: str, how: str) -> None:
    """Fails when a consumer of the linker answers with values when no frames row has a time: no action can link to a
    frame, and 4.154.0 refused (ADR-141, refusal i). The refusal names the function."""
    fn, kw = _call_of(key)
    assert _outcome(fn, kw).raised is None  # non-vacuity: the complete input runs
    kw = {**kw, "frames": _spelled(kw["frames"], "time_seconds", how, every=True)}
    with pytest.raises(ValueError, match=f"{key.rsplit('.', 1)[1]}: no frames row has a time_seconds"):
        fn(**{k: V._fresh(v) for k, v in kw.items()})


#: The declared list of the control (7.6): (entry, table, column) -> its class, for each case of the one-row variant
#: whose class is not in ``RC.HOLDS``. A fifth field names the one pandas major of a row.
OTHER_ROWS = {
    (row[0], row[1], row[2]): row[3]
    for row in G._read("missing_value_other_rows.txt")
    if row[4:] in ([], [str(PANDAS_MAJOR)])
}


#: The text of a counted mark, the one home of the counted warnings (4.3): "<where>: <n> row(s) have no <columns>, ...".
_COUNTED = " row(s) have no "


def _counted(fn: Any, kw: dict[str, Any]) -> tuple[str | None, Any, tuple[int, ...]]:
    """As ``_outcome``, with the count of each counted mark that the call emits (``_marks``)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            value = fn(**{k: V._fresh(v) for k, v in kw.items()})
        except Exception as exc:
            traceback.print_exc()  # shown for a red test alone
            return type(exc).__name__, None, ()
    return None, value, _marks(caught, value)


def _marks(caught: list[warnings.WarningMessage], value: Any) -> tuple[int, ...]:
    """The count of each counted mark of a call: each counted warning, then each nonzero count of the rows left out
    that a report of the value holds (``RC.LEFT_OUT``; the mark, ADR-141)."""
    heads = [str(w.message).split(_COUNTED)[0] for w in caught if _COUNTED in str(w.message)]
    marks = tuple(int(h.rsplit(" ", 1)[-1]) for h in heads if h.rsplit(" ", 1)[-1].isdigit())
    return marks + tuple(n for n in RC.left_out_counts(value) if n)


def _control_cases(key: str) -> dict[tuple[str, str], tuple[str, tuple[int, ...], tuple[int, ...]]]:
    """For each case of one entry (each table argument of the as-built call with the column): the control's class,
    and the counts of the counted marks of the call with the missing value and of the complete call."""
    fn, complete = _call_of(key)
    out = {}
    for name, col in _cases(key):
        table = complete.get(name)
        if not isinstance(table, pd.DataFrame):
            continue
        missing = _spelled(table, col, REFERENCE, every=False)
        counts: dict[str, tuple[int, ...]] = {}

        def call(
            t: pd.DataFrame,
            name: str = name,
            table: pd.DataFrame = table,
            missing: pd.DataFrame = missing,
            counts: dict[str, tuple[int, ...]] = counts,
        ) -> tuple[str | None, Any]:
            raised, value, n = _counted(fn, complete | {name: t})
            if t is missing:
                counts["ref"] = n
            elif t is table:
                counts["full"] = n
            return raised, value

        cls = RC.classify(call, table, missing, col)
        out[(name, col)] = (cls, counts.get("ref", ()), counts.get("full", ()))
    return out


def _control_classes(key: str) -> dict[tuple[str, str], str]:
    """The control's class of each case of one entry."""
    return {case: found[0] for case, found in _control_cases(key).items()}


def _holds(key: str, name: str, col: str, cls: str) -> bool:
    """Whether a class holds the rule for the other rows. An action with no time can take a value of another row away,
    where its place decides it. The registry of such actions holds the rule there: a value is the one of each place."""
    lost = cls in ("lose only", "to read") and name in I.ACTIONS_PARAMS and col == "time_seconds"
    return cls in RC.HOLDS or (lost and key in NO_TIME.HELD | NO_TIME.THROUGH.keys())


@pytest.mark.parametrize("key", [pytest.param(k, marks=pytest.mark.slow) if k in G.SLOW else k for k in KEYS])
def test_a_missing_value_changes_no_other_row(key: str) -> None:
    """The control of the rule (ADR-141): one row with a missing value changes no other row, or the case is a
    row of the declared list with its class; and each counted mark counts that one row. Fails when a case leaves the
    classes that hold the rule and is not declared, when a declared case holds the rule (remove its row: the list only
    shrinks), when a counted mark of the call counts other than one row, when the complete call emits one, or when one
    action with no time changes another row of a function that the registry of such actions does not know."""
    red = []
    for (name, col), (cls, ref_counts, full_counts) in _control_cases(key).items():
        declared = OTHER_ROWS.get((key, name, col))
        if _holds(key, name, col, cls) and declared:
            red.append(f"{name}.{col}: {cls}; its row in missing_value_other_rows.txt ({declared}) is to be removed")
        elif not _holds(key, name, col, cls) and cls != declared:
            red.append(f"{name}.{col}: {cls}; " + (f"declared {declared}" if declared else "not declared"))
        if any(n != 1 for n in ref_counts):
            red.append(f"{name}.{col}: the counted marks count {list(ref_counts)} rows, not the one row")
        if full_counts:
            red.append(f"{name}.{col}: the complete call emits counted marks {list(full_counts)}")
        if (name in I.ACTIONS_PARAMS, col) == (True, "time_seconds") and cls not in ("equal", "row only"):
            if key not in NO_TIME.KNOWN:
                red.append(f"{name}.{col}: {cls}; no entry of {NO_TIME.__name__} holds it")
    assert not red, "\n".join(red)


def _action_that_the_end_of_its_period_would_show(table: pd.DataFrame) -> int | None:
    """An action between two others, of the team that does not act last in the period, so that it would start a
    possession at the end of it. A table of one team gives its middle action."""
    periods = [rows for rows in table.groupby("period_id", sort=False).indices.values() if len(rows) > 2]
    teams = canonical_id_series(table["team_id"]).to_numpy(dtype=object)
    for rows in periods:
        other = rows[1:-1][teams[rows[1:-1]] != teams[rows[-1]]]
        if len(other):
            return int(other[len(other) // 2])
    return int(periods[0][len(periods[0]) // 2]) if periods else None


@functools.cache
def _order_cases(key: str) -> dict[str, tuple[str, list[int]]]:
    """For each actions table of one entry: the control's class of one action with no time, and for each result table
    that gives the complete table's actions back in their order, the count of rows that then stand at another place."""
    fn, complete = _call_of(key)
    out = {}
    for name, col in _cases(key):
        table = complete.get(name)
        if col != "time_seconds" or not isinstance(table, pd.DataFrame):
            continue
        if not {"action_id", "period_id", "team_id"} <= set(table.columns):
            continue
        r = _action_that_the_end_of_its_period_would_show(table)
        if r is None:
            continue
        missing = table.assign(**{col: table[col].astype("float64").where(np.arange(len(table)) != r)})
        results: list[Any] = []

        def call(t: pd.DataFrame, name: str = name, results: list[Any] = results) -> tuple[str | None, Any]:
            results.append(_outcome(fn, complete | {name: t}))
            return results[-1].raised, results[-1].value

        cls = RC.classify(call, table, missing, col, r)
        ids = table["action_id"].tolist()
        whole, got = ([t for t in _tables(x.value) if "action_id" in getattr(t, "columns", ())] for x in results[:2])
        back = [g for w, g in zip(whole, got, strict=False) if w["action_id"].tolist() == ids]
        out[name] = (cls, [sum(a != b for a, b in zip(g["action_id"], ids, strict=False)) for g in back])
    return out


@pytest.mark.parametrize("key", [pytest.param(k, marks=pytest.mark.slow) if k in G.SLOW else k for k in KEYS])
def test_an_action_with_no_time_keeps_its_place(key: str) -> None:
    """ADR-141 for the rows that a converter makes with no time: each function that gives the caller's actions back
    leaves the action at its place, and each other row is as in the table without it or as the registry holds it. The
    action is one that starts a possession at the end of its period, where a sort by time puts it."""
    red = []
    for name, (cls, moved) in _order_cases(key).items():
        if any(moved):
            red.append(f"{name}: {moved} rows stand at another place")
        if not _holds(key, name, "time_seconds", cls) and (key, name, "time_seconds") not in OTHER_ROWS:
            red.append(f"{name}: {cls}")
    assert not red, "\n".join(red)


def test_the_order_gate_reads_the_functions_that_give_the_actions_back() -> None:
    """Non-vacuity: the cases hold the functions whose own sort the rule is about."""
    names = ("add_possessions", "add_gk_role", "add_gk_distribution_metrics", "add_pre_shot_gk_context")
    both = [f"silly_kicks.{m}spadl.utils.{n}" for m in ("", "atomic.") for n in names]
    for key in (*both, "silly_kicks.spadl.utils.add_restart_coordinates"):
        assert [len(moved) for _, moved in _order_cases(key).values()] == [1], key


@pytest.mark.parametrize("key", [k for k in KEYS if ".spadl.utils.add_" in k])
def test_an_action_with_no_time_is_a_previous_action_of_the_next_rows(key: str) -> None:
    """Five throw-ins that have no time stand before EACH action. A lookback over the rows (at most five) counts them,
    so each action has the values of the table in which they have its time. The number of a possession is a name, and it
    is missing where one of the five can start it: the actions that have one stand together as in that table."""
    fn, complete = _call_of(key)
    matches = _call_of(key.rsplit(".", 1)[0] + ".add_possessions")[1]["actions"]  # whole matches, for each function
    table = to_typed_ids(matches).reset_index(drop=True)  # a strict function is a case too (ADR-155)
    restart = {"time_seconds": np.nan, "player_id": np.nan, "type_id": spadlconfig.actiontype_id["throw_in"]}
    both = pd.concat([*[table.assign(**restart)] * 5, table]).sort_index(kind="stable").reset_index(drop=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        both = both.assign(action_id=both.index)
        timed = both.assign(time_seconds=both["time_seconds"].bfill())
        got, true = (fn(**complete | {"actions": t}) for t in (both, timed))
    got, true = (t[t["action_id"] % 6 == 5].reset_index(drop=True) for t in (got, true))
    if key.endswith(".add_possessions"):
        names = true[["game_id"]].assign(got=got.pop("possession_id"), true=true.pop("possession_id")).dropna()
        names = names.drop_duplicates()
        assert len(names) > 1
        assert not any(names.duplicated(["game_id", name]).any() for name in ("got", "true"))
    pd.testing.assert_frame_equal(got, true, check_dtype=False, check_categorical=False)


def test_each_declared_other_row_names_a_case() -> None:
    """Each row of missing_value_other_rows.txt names an entry that the gate calls (ADR-056: the list does not rot)."""
    assert {key for key, _, _ in OTHER_ROWS} <= set(KEYS)


@pytest.mark.repo_guard
def test_the_counted_report_fields_are_the_library_fields() -> None:
    """``RC.LEFT_OUT`` names each class field of the library that counts the rows left out (``*_left_out``), and no
    other field: a new count field is read as a mark, and a name that no report holds fails."""
    found = set()
    for path in sorted(Path(silly_kicks.__file__).parent.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ClassDef):
                found |= {
                    s.target.id
                    for s in node.body
                    if isinstance(s, ast.AnnAssign)
                    and isinstance(s.target, ast.Name)
                    and s.target.id.endswith("_left_out")
                }
    assert found == set(RC.LEFT_OUT)


# --- Line B (ADR-141): an output of R's own that needs R's value is missing ------------------------

#: The declared cases of line B: (key, table, column, pick) -> (class, reason). The list only shrinks (ADR-056).
LINE_B = {
    (row[0], row[1], row[2], row[3]): (row[4], row[5])
    for row in G._read("missing_value_line_b.txt")
    if row[6:] in ([], [str(PANDAS_MAJOR)])
}
#: The entries of the line-B test: every entry that the gate calls, but the converters (their cases vary the native
#: sort-key columns, not the period and the time of a SPADL table).
LINE_B_KEYS = [k for k in KEYS if k not in CONVERTERS]


def _line_b_cases(key: str) -> dict[tuple[str, str, str], tuple[str, list[str], bool]]:
    """For each case of one entry (each table argument with the column, built as the first test builds it, and each
    pick of R): the class of line B, the outputs of R's own that R keeps, and whether R's row was read by the row order
    of an output of the map ``LB.POSITIONAL`` (``LB.check``; a call of a map entry that loses the order raises)."""
    fn, complete = _call_of(key)
    out: dict[tuple[str, str, str], tuple[str, list[str], bool]] = {}
    for name, col in _cases(key):
        kw = complete | _optional(key).get(name, {})
        call, table = (
            (fn, kw[name]) if isinstance(kw[name], pd.DataFrame) else _through_builder(key, fn, name, kw[name])
        )

        def run(t: pd.DataFrame, call: Any = call, kw: dict[str, Any] = kw, name: str = name) -> tuple[str | None, Any]:
            got = _outcome(call, kw | {name: t})
            return got.raised, got.value

        for pick, r in LB.picks(table).items():
            out[(name, col, pick)] = LB.check(run, table, col, r, key=key, arg=name)
    return out


@pytest.mark.parametrize("key", [pytest.param(k, marks=pytest.mark.slow) if k in G.SLOW else k for k in LINE_B_KEYS])
def test_an_output_that_needs_the_missing_value_is_missing(key: str) -> None:
    """Line B of the rule (ADR-141): each output of R's own row that differs between two completions
    of R's missing value is missing in the call with the missing value; where no output has an identity of R, each
    cell of the whole output that differs is. Otherwise the case is a row of the declared list with its class and its
    reason. Fails when a case leaves the classes that hold line B and is not declared, or when a declared case holds
    line B (remove its row: the list only shrinks), or when an entry of the map ``LB.POSITIONAL`` loses the input's
    row order in a call or reads no case by that order (the map does not rot)."""
    red = []
    cases = _line_b_cases(key)
    if key in LB.POSITIONAL and not any(by_position for _, _, by_position in cases.values()):
        red.append(f"the map POSITIONAL names {key}, and no case of it reads R's row by the row order: remove it")
    for (name, col, pick), (cls, keeps, _) in cases.items():
        declared = LINE_B.get((key, name, col, pick))
        where = f"{name}.{col} at {pick}"
        if cls in LB.HOLDS and declared:
            red.append(f"{where}: {cls}; its row in missing_value_line_b.txt ({declared[0]}) is to be removed")
        elif cls not in LB.HOLDS and (declared is None or cls != declared[0]):
            red.append(f"{where}: {cls} {keeps}; " + (f"declared {declared[0]}" if declared else "not declared"))
    assert not red, "\n".join(red)


def test_each_keyed_entry_names_a_case() -> None:
    """Each entry of the map ``LB.KEYED`` is an entry that the line-B test calls, with a key, a line and a case
    (ADR-056: the map does not rot)."""
    assert set(LB.KEYED) <= set(LINE_B_KEYS), sorted(set(LB.KEYED) - set(LINE_B_KEYS))
    for key, (columns, line) in LB.KEYED.items():
        assert columns and line.strip(), key
        assert _line_b_cases(key), key


_KEY = ("game_id", "period_id", "frame_id")
_KEYED_INPUT = pd.DataFrame({"game_id": [1, 1, 1], "period_id": [1.0, 1.0, np.nan], "frame_id": [5, 5, 6]})


@pytest.mark.parametrize(
    ("output", "message"),
    [
        pytest.param(_KEYED_INPUT.iloc[:1], r"holds R's key .* 0 times, not once", id="absent"),
        pytest.param(_KEYED_INPUT.iloc[[0, 2, 2]], r"holds a key .* more than once", id="twice"),
        pytest.param(_KEYED_INPUT.drop(columns="frame_id"), r"has no key column \['frame_id'\]", id="no-column"),
        pytest.param(3.0, r"holds no table", id="no-table"),
    ],
)
def test_a_keyed_output_that_does_not_hold_the_key_once_fails(output: Any, message: str) -> None:
    """A ``KEYED`` case whose output does not hold R's key exactly once fails with a message; it never passes by
    another identity or by the text form. The other side: the output with the key once gives R's row, also where
    R's period is missing (a missing value equals a missing value)."""
    with pytest.raises(LB.KeyedRowError, match=message):
        LB.own_outputs(output, _KEYED_INPUT, 2, None, _KEY)
    assert LB.own_outputs(_KEYED_INPUT.iloc[1:], _KEYED_INPUT, 2, None, _KEY)[0][("", "frame_id")] == (6,)


def test_each_declared_line_b_row_names_a_case() -> None:
    """Each row of missing_value_line_b.txt names an entry that the line-B test calls, a pick that it makes, and a
    reason (ADR-056: the list does not rot); and each entry of the map ``LB.POSITIONAL`` is an entry that it calls."""
    assert set(LB.POSITIONAL) <= set(LINE_B_KEYS), sorted(set(LB.POSITIONAL) - set(LINE_B_KEYS))
    assert all(order.line.strip() for order in LB.POSITIONAL.values())
    assert {key for key, _, _, _ in LINE_B} <= set(LINE_B_KEYS)
    assert {pick for _, _, _, pick in LINE_B} <= {"third", "goal", "card"}
    assert all(reason.strip() for _, reason in LINE_B.values())


@pytest.mark.parametrize("name", ["missing_value_line_b.txt", "missing_value_other_rows.txt"])
def test_no_declared_reason_names_a_cycle(name: str) -> None:
    """A declared case stands on a reason of its own. Fails when a row waits for a cycle ("L2", "owes"): a cycle ends,
    and the row stays."""
    rows = G._read(name)
    assert rows  # non-vacuity: the file declares cases
    waits = [row for row in rows if re.search(r"\bL\d\b|\bowes?\b", " ".join(row[3:]))]
    assert not waits, f"{len(waits)} rows of {name}: {waits}"


def test_a_first_contact_that_is_not_known_is_the_one_state_with_no_value() -> None:
    """``not_known`` says that the window of an action with no time gives no sure contact. The two other states are
    answers, and the same word in another column is no mark."""
    states = ("contact", "no_contact", "not_known")
    assert [LB._is_mark("first_contact_state", (state,), "time_seconds") for state in states] == [False, False, True]
    assert not LB._is_mark("first_contact_state", ("not_known", "contact"), "time_seconds")
    assert not LB._is_mark("state", ("not_known",), "time_seconds")


def test_a_row_in_a_named_result_reads_by_the_one_row_rule() -> None:
    """Two spellings of one row in a field of a NamedTuple read equal; another row or another state reads different."""
    row = pd.Series({"game_id": 1, "period_id": 1, "time_seconds": 10.0, "kind": "rdp"}, dtype=object)
    spelled = pd.Series({"game_id": 1.0, "period_id": 1.0, "time_seconds": 10.0, "kind": "rdp"}, dtype=object)
    other = spelled.copy()
    other["time_seconds"] = 18.6
    assert V.norm(row) != V.norm(spelled)  # non-vacuity: read raw, the two spellings differ
    assert _norm(_Named("contact", row)) == _norm(_Named("contact", spelled))
    assert _norm(_Named("contact", row)) != _norm(_Named("contact", other))
    assert _norm(_Named("contact", row)) != _norm(_Named("not_known", row))
    assert _norm(_Named("no_contact", None)) == V.norm(_Named("no_contact", None))  # a field with no row: as before
