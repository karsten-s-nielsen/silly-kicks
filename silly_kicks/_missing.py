"""One reading of a missing value (ADR-141): the library's reader of a numeric column as float64 (a ``period_id`` or
``time_seconds`` column, or a ghost-GK coordinate or velocity).

A missing value has one meaning in every spelling: NaN in a float64 column; None, NaN or ``pd.NA`` in an ``object``
column; ``pd.NA`` in a nullable extension column (``Int64``, ``Float64``). Each reads as NaN. A present numeric value
reads as its float, and so does numeric text (``"1"``, ``"98.0"``): ``pd.to_numeric`` decides which text is numeric,
and Python's ``float`` reads it, exactly (under pandas 2, ``pd.to_numeric`` alone can miss the last place). A present
value that is not numeric raises ``ValueError``, as pandas' own numeric read does.

Three paths keep the clean path cheap: a float64 column returns its values; another numpy numeric or bool column, or
a nullable numeric extension column, converts in one numpy step; only ``object``, text and other columns take the
object conversion.

The rule holds, from this module's first release, at the corner lookup's places (``FrameSnapshots``,
``compute_corner_run_encoding`` and ``identify_corners``) and at the ghost-GK build's reads of ``x``, ``y``, ``vx``
and ``vy`` (``extract_ghost_gk_features`` and its batch build). It holds across the library from the next landing on.
"""

from __future__ import annotations

import inspect
import os
import warnings
from collections.abc import Iterable

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from silly_kicks._flags import _flag
from silly_kicks.id_compat import canonical_id_series


def float_values(values: pd.Series) -> np.ndarray:
    """A numeric column (period, time, coordinate) as float64, each missing spelling (NaN, None, ``pd.NA``) as NaN.

    Parameters
    ----------
    values : pd.Series
        The column, in any dtype.

    Returns
    -------
    np.ndarray
        The values as float64, in the column's order. The array is read-only on every path and on both pandas
        majors: a caller that writes copies first. On the float64 path it is a view of the column's
        memory, and the column keeps its own write flag.

    Raises
    ------
    ValueError
        When a present value is not numeric.
    """
    dtype = values.dtype
    if dtype == np.float64:
        return _read_only(_in_domain(values.to_numpy(), values.name))
    if isinstance(dtype, np.dtype) and dtype.kind in "biuf":
        return _read_only(_in_domain(values.to_numpy(dtype=np.float64), values.name))
    if isinstance(dtype, pd.api.extensions.ExtensionDtype) and pd.api.types.is_numeric_dtype(dtype):
        return _read_only(_in_domain(values.to_numpy(dtype=np.float64, na_value=np.nan), values.name))
    present = values.astype(object)
    read = pd.to_numeric(present.where(present.notna(), np.nan), errors="raise").to_numpy(dtype=np.float64, copy=True)
    raw = present.to_numpy()
    text = np.fromiter((isinstance(v, str) for v in raw), dtype=bool, count=len(raw)) & ~np.isnan(read)
    read[text] = raw[text].astype(np.float64)  # each accepted text as Python's float reads it: exactly
    return _read_only(_in_domain(read, values.name))


# The declared domain of the time column. A time outside it is refused by name before a caller builds a grid, a
# window or an index from it (the memory incident of 2026-12-08). A missing value passes; a period is not checked.
DOMAIN: dict[str, tuple[float, float]] = {"time_seconds": (-86_400.0, 86_400.0)}


def _in_domain(read: np.ndarray, name: object) -> np.ndarray:
    """``read`` when each present value of the column ``name`` is in :data:`DOMAIN`; else a ``ValueError`` that names
    the column, the first value outside, its row and the domain. A column of another name is not checked."""
    bounds = DOMAIN.get(name) if isinstance(name, str) else None
    if bounds is None or not len(read):
        return read
    lo, hi = bounds
    present = ~np.isnan(read)
    outside = present & ((read < lo) | (read > hi))
    if outside.any():
        row = int(np.flatnonzero(outside)[0])
        raise ValueError(
            f"{name} holds {float(read[row])!r} at row {row}, outside its declared domain {lo:g} to {hi:g}"
            + " s"
            + " (ADR-141)"
        )
    return read


def _read_only(values: np.ndarray) -> np.ndarray:
    """A read-only view of ``values``: the owner of the memory keeps its own write flag."""
    view = values.view()
    view.flags.writeable = False
    return view


def measured_times(actions: pd.DataFrame) -> pd.Series:
    """``time_seconds`` of each action as float64, missing where ``time_source`` says ``"reception"``: the time of such
    a restart is a limit, not the moment when the ball left (ADR-146). Without that column, each time is measured."""
    times = pd.Series(float_values(actions["time_seconds"]), index=actions.index)
    if "time_source" not in actions.columns:
        return times
    return times.mask(actions["time_source"].eq("reception").fillna(False).to_numpy(dtype=bool))


def float_value(value: object) -> float:
    """One value by the rule of :func:`float_values`: each missing spelling (NaN, None, ``pd.NA``) as NaN, a present
    numeric value or numeric text as its float. A present value that is not numeric raises ``ValueError``, as
    :func:`float_values` raises it. It builds no Series: the form for a function that reads one scalar."""
    if pd.isna(value):  # type: ignore[arg-type]
        return np.nan
    read = float(pd.to_numeric(value, errors="raise"))  # type: ignore[arg-type]
    return float(value) if isinstance(value, str) and not np.isnan(read) else read  # the text's exact float


def whole_micros(seconds: ArrayLike) -> np.ndarray:
    """Seconds as whole microseconds, so that two times compare exactly: a float64 holds each whole number up to 2**53.

    A time in seconds has an error in its last bit, and so has a window edge (``t - 0.5``). NaN stays NaN."""
    return np.round(np.asarray(seconds, dtype=np.float64) * 1e6)


def numeric_key(values: pd.Series) -> pd.Series:
    """The values that a sort, a grid or a key reads for a numbered column (a frame, a period): the column itself when
    its dtype is numeric, else its numbers by :func:`float_values` (numeric text is a spelling of its number). A numeric
    column keeps its own values, so its order and its ties stay as built. The index and the name stay.

    On the numeric path the result is the caller's own Series, and on the other path a new Series over the read-only
    array of :func:`float_values`: a caller writes into neither."""
    if pd.api.types.is_numeric_dtype(values):
        return values
    return pd.Series(float_values(values), index=values.index, name=values.name)


_NUMBERED = frozenset({"frame_id", "period_id", "time_seconds"})


def by_number(values: pd.Series) -> pd.Series:
    """The key of a sort by a numbered column (``sort_values(..., key=by_number)``): ``frame_id``, ``period_id`` and
    ``time_seconds`` by their numbers (:func:`numeric_key`; numeric text sorts as its number, ADR-141), each other
    column as it is."""
    return numeric_key(values) if values.name in _NUMBERED else values


def id_set(ids: Iterable[object]) -> set[object]:
    """The canonical values of a collection of ids (ADR-019), with no missing id."""
    return set(canonical_id_series(pd.Series(list(ids))).dropna())


def float_columns(table: pd.DataFrame, *columns: str) -> pd.DataFrame:
    """``table`` with each of ``columns`` that holds a missing value read by :func:`float_values`.

    A column with no missing value keeps its dtype, and so does a column that the table does not hold: a complete
    table comes back as it is. This is the entrance form. A function whose table goes on to many reads calls it
    once, and each later read then finds the missing value in its one spelling.
    """
    read = {c: float_values(table[c]) for c in columns if c in table.columns and table[c].isna().any()}
    return table.assign(**read) if read else table


def missing_rows(table: pd.DataFrame, *columns: str) -> np.ndarray:
    """The rows of ``table`` with a missing value, in any spelling, in one of ``columns``, as a boolean array.

    Column by column, never a sub-frame: the per-frame callers (pitch control, the lane race) call it once per frame,
    and the sub-frame ``table[list(columns)].isna().any(axis=1)`` form cost about 1 ms a call. Each column is read by
    its own ``Series.isna``, which is what that form did column by column, so the reading of each dtype stays: a
    masked float column (``Float64``) reads only its mask, so a NaN that is not ``pd.NA`` reads as present (on each
    pandas major; pandas 2 keeps a 0/0 as such a NaN, and pandas 3 stores it as ``pd.NA``); a label
    held by more than one column reads each of them. A numpy float column (the tracking coordinates) is read by
    ``np.isnan``, which is what ``Series.isna`` gives for that dtype, at a fraction of the cost.
    """
    lost = np.zeros(len(table), dtype=bool)
    for column in columns:
        part: pd.Series | pd.DataFrame = table[column]
        if isinstance(part, pd.DataFrame):  # a label held by more than one column
            lost |= part.isna().to_numpy(dtype=bool).any(axis=1)
        elif isinstance(part.dtype, np.dtype) and part.dtype.kind == "f":
            lost |= np.isnan(part.to_numpy())
        else:
            lost |= part.isna().to_numpy(dtype=bool)
    return lost


def in_incomplete_group(table: pd.DataFrame, keys: list[str], *columns: str) -> np.ndarray:
    """Whether each row's group is incomplete: a row of the same group (equal values in ``keys``) has a missing value,
    in any spelling, in one of ``columns``. A boolean array in row order.

    The selectors of a frame (the back line, the team shape, the collective variables, the outfield of a frame) read
    this mask: a frame (or frame and team) that holds a needed row with no position is incomplete, and a selector gives
    no value for it, never a value from the other rows (ADR-143 point 7). A missing key value forms its
    own group, as a ``groupby(dropna=False)`` reads it. A table with no missing value in ``columns`` gives all False.
    """
    lost = missing_rows(table, *columns) if len(table) else np.zeros(0, dtype=bool)
    if not lost.any():
        return np.zeros(len(table), dtype=bool)
    group = table.groupby(keys, sort=False, dropna=False, observed=True).ngroup().to_numpy()
    bad = np.zeros(int(group.max()) + 1, dtype=bool)
    bad[group[lost]] = True
    return bad[group]


def frame_is_incomplete(
    frame: pd.DataFrame,
    *,
    reads_velocity: bool,
    reads_ball: bool,
    ball_position: tuple[float, float] | None,
) -> bool:
    """Whether ``frame`` (one frame's rows) holds a needed row with no position or no velocity (ADR-143 point 7).

    The per-frame form of the rule of a complete frame. The Fernandez-Bornn and Voronoi backends and the
    territorial-defence threat read it; the Spearman batch reads its batch form, the ``incomplete`` and
    ``ball_blank`` arrays of ``tracking/pitch_control/_index.py``.
    A frame is complete when no player row lacks a position, and, for a method that reads velocity, no player row
    lacks a velocity. A method that reads the ball also needs the first ball row's position when the frame has a ball
    row and the caller gave no ball position.

    ``reads_velocity``: the method reads each player's ``vx`` / ``vy`` (a frame with no ``vx`` column is outside this
    rule: the dispatcher refuses it or the provider has zero velocity, ADR-063). ``reads_ball``: the method reads the
    ball, so a ball row with no position counts when ``ball_position`` is ``None``.
    """
    # Masks over the whole frame, never a sub-frame: this runs once per frame (a sub-frame copy cost more than the
    # Voronoi surface itself).
    is_ball = _flag(frame["is_ball"]).to_numpy()
    player = ~is_ball
    position_lost = missing_rows(frame, "x", "y")
    if (position_lost & player).any():
        return True
    if reads_velocity and "vx" in frame.columns and (missing_rows(frame, "vx", "vy") & player).any():
        return True
    if reads_ball and ball_position is None:
        first_ball = np.flatnonzero(is_ball)[:1]
        if position_lost[first_ball].any():
            return True
    return False


_LIBRARY = os.path.dirname(os.path.abspath(__file__)) + os.sep


def _outside_stacklevel() -> int:
    """The ``stacklevel`` that names the first frame outside the library, for a warning given in this module.

    A count warning then names the caller's own line however deep in the library the call was made (as pandas'
    ``find_stack_level``; Python 3.10 has no ``skip_file_prefixes``). This frame counts as the warning's own frame.
    """
    frame = inspect.currentframe()
    level = 0
    try:
        while frame is not None and frame.f_code.co_filename.startswith(_LIBRARY):
            frame = frame.f_back
            level += 1
    finally:
        del frame
    return level


def with_values(table: pd.DataFrame, *columns: str, where: str, category: type[Warning] = UserWarning) -> pd.DataFrame:
    """The rows of ``table`` that hold a value in each of ``columns``.

    A row with a missing value in one of them is in no frame, or it is no sample: it is left out, and one warning
    of ``category`` tells the caller of ``where`` how many rows that is; it names the first line outside the
    library. A complete table comes back as it is.
    """
    lost = missing_rows(table, *columns)
    if not lost.any():
        return table
    warn_left_out(lost, *columns, where=where, category=category)
    return table[~lost]


def warn_left_out(
    lost: np.ndarray | pd.Series | int,
    *columns: str,
    where: str,
    category: type[Warning] = UserWarning,
    what: str = "row(s)",
) -> int:
    """Tell the caller of ``where`` how many rows it leaves out, and return that count.

    ``lost`` marks the rows that ``where`` leaves out because one of ``columns`` has no value, or it is their count.
    When it is more than 0, one warning of ``category`` gives the count of ``what``; it names the first line outside
    the library, however deep the call (:func:`_outside_stacklevel`). A place that only needs the kept rows calls
    :func:`with_values`; a place that leaves the rows out in its own code (a kernel, a grouping) calls this.
    """
    n = lost if isinstance(lost, int) else int(np.count_nonzero(np.asarray(lost, dtype=bool)))
    if n:
        names = " or no ".join(columns)
        warnings.warn(
            f"{where}: {n} {what} have no {names}, so they are left out.", category, stacklevel=_outside_stacklevel()
        )
    return n


def _one_raw_value(values: pd.Series) -> tuple[object, bool]:
    """The first present value of ``values`` as a Python scalar (``None`` when none is present), and whether every
    present value is that same raw value."""
    cells = values.to_numpy(dtype=object)
    cells = cells[~pd.isna(cells)]
    if not len(cells):
        return None, True
    return cells[0], bool((cells == cells[0]).all())


def frame_key(frame: pd.DataFrame, where: str) -> tuple[object, object]:
    """``(game_id, period_id)`` of ONE frame, each read from any row that holds it (ADR-141).

    A per-frame function keys a lookup (the goal map, a window of the same game and period) by the frame's game and
    period. A row with a missing value does not take the frame's value away. When no row holds a value, the value is
    ``None`` and the lookup finds nothing. Each value is the Python scalar of the first row that holds one. One game or
    period spelled two ways (``366`` and ``"366"``) is one (ADR-019; numeric text, ADR-141). More than one game or
    period is a caller error, so this raises rather than answer for whichever row comes first; the message names
    ``where``.
    """
    if not len(frame):
        return (None, None)
    game, one_game = _one_raw_value(frame["game_id"])
    period, one_period = _one_raw_value(frame["period_id"])
    if one_game and one_period:  # each column holds one raw value (or none): one game and one period
        return (game, period)
    games, periods = frame["game_id"].dropna(), frame["period_id"].dropna()
    gids = canonical_id_series(games).dropna().unique().tolist()
    pids = canonical_id_series(periods).dropna().unique().tolist()
    # the period is a number: "1" and "1.0" are one period (the message keeps the canonical text)
    if len(gids) > 1 or numeric_key(periods).dropna().nunique() > 1:
        raise ValueError(
            f"{where} expects ONE frame; got game_ids={gids} period_ids={pids}. A lookup on a mixed slice would answer "
            "for whichever sorted first."
        )
    return (games.head(1).tolist()[0] if len(games) else None, periods.head(1).tolist()[0] if len(periods) else None)


def frame_time(times: np.ndarray) -> float:
    """The frame's one time, from any of its rows (ADR-141): the first time a row holds, NaN when no row holds one.
    ``times`` is the frame's ``time_seconds`` as :func:`float_values` reads it."""
    timed = times[~np.isnan(times)]
    return float(timed[0]) if len(timed) else float("nan")


def frame_times(table: pd.DataFrame, keys: list[str], times: np.ndarray) -> np.ndarray:
    """Each row's frame time, from any row of its frame (ADR-141): the table form of :func:`frame_time`.

    ``times`` is the table's ``time_seconds`` as :func:`float_values` reads it, in row order; ``keys`` are the columns
    that name one frame. A row with no time takes the first time that a row of its frame holds, so a frame whose first
    row misses its time keeps the time of its other rows. A frame in which no row holds a time stays NaN. Returns a
    new float64 array in row order; ``table`` does not change.
    """
    out = np.array(times, dtype="float64")
    missing = np.isnan(out)
    if not missing.any() or missing.all():
        return out
    frame = table.groupby(keys, sort=False, dropna=False, observed=True).ngroup().to_numpy()
    return pd.Series(out).groupby(frame, sort=False).transform("first").to_numpy(dtype="float64")
