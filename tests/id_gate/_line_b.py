"""The check of line B (ADR-141's amendment): each output of R's own row that needs R's value is missing.

One case is a callable, its complete inputs, a table argument, a column (``period_id`` or ``time_seconds``) and a row
R of that table: the row at a third of the table, and in an actions table also the first goal and the first card
(``picks``). The value of R is made missing (``ref``, NaN in a float64 column) and, in each completion, set to a value
that R can take (``value_set``): for a period, each period that holds a row of R's game other than R (R's own
period too, when another row of R's game is in it) and one period that no row of R's game has; for the time of an
action, both ends of the range between its neighbours in the order of the actions (``_missing.time_range``): its place
in that order is known. For the time of a row of another table, both ends of six ranges between the other times of R's
period (the first, the last, R's own, and those at a quarter, a half and three quarters). An end is 1 ms inside. A case
with fewer than two values takes more: another period that no row of R's game has, or both ends of the range from 0 s
to 600 s after the last time of R's period. R keeps its row place in each completion.

R's own outputs (line B): the rows that the function derives from R's input row, found by identity
(``own_outputs``): by ``action_id`` (with ``game_id`` where both tables hold it), or by (``game_id``, ``frame_id``,
``player_id``), where the input holds the key once for each row and the output holds the key. Only an output that the
map ``POSITIONAL`` names is read by its row order: the entry's output keeps the input's row order, so a row position
names R's row (by the function's (period, time) order in an ``anchors`` table). The order is read in each call
(``ref`` and each completion): the input rows carry the labels 1000 + i and the output keeps them (``INDEX``), or the
output's key columns follow the input's row by row, or the ``anchors`` follow the input's (period, time) order. A call
whose order read fails fails the case (``OrderLostError``). An entry where no read can run is read by position on the
line of the map alone, with its reason. An output with no such identity has no row that the check can name as R's
own. An output of R's own whose value differs between two completions needs R's value; in ``ref`` it is missing, or a
mark (a ``*_source`` column, or ``n_candidate_frames`` 0 for a missing period), or R's row is not there. Where no
output has such an identity, the text form holds: each cell of the whole output (each table by column and row
position, each other value whole) that differs between two completions is missing in ``ref``, or a mark, or not there.

The class of a case:
  ``holds``            each output of R's own that needs R's value is missing in ``ref``
  ``refuses``          ``ref`` raises
  ``no identity``      no output holds a row of R's own, and each cell of the whole output that differs between two
                       completions is missing in ``ref``, a mark, or not there
  ``keeps``            an output of R's own that needs R's value is present in ``ref`` (the outputs are listed)
  ``keeps whole``      no output holds a row of R's own, and a cell of the whole output that differs between two
                       completions is present in ``ref`` (the cells are listed)
  ``one completion``   fewer than two completions return
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from silly_kicks._missing import time_range
from silly_kicks.id_compat import ids_match
from tests.id_gate import _row_control as RC

#: The classes that hold line B.
HOLDS = ("holds", "refuses", "no identity")
#: The end of the last range of a time: this many seconds after the last time of R's period.
AFTER_LAST_S = 600.0
#: The keys that find R's row in an output, in this order: the first that both tables hold, unique in the input.
IDENTITY = (("game_id", "action_id"), ("action_id",), ("game_id", "frame_id", "player_id"))
ABSENT = ("<absent>",)
Call = Callable[[pd.DataFrame], tuple[str | None, Any]]

#: The order reads: the input rows carry the labels ``LABEL0`` + i and the output's index equals them, or the
#: ``anchors`` follow the input's (period, time) order. A tuple of column names reads those columns row by row.
INDEX = "index"
ANCHORS = "anchors"
LABEL0 = 1000


class Order(NamedTuple):
    """One entry of ``POSITIONAL``: the table argument whose row order the output keeps, the output, how each call
    reads that order (``INDEX``, ``ANCHORS``, a tuple of key columns, or None where no read can run), and the line that
    keeps it. A case of another table argument of the entry is not read by position."""

    table: str
    path: str
    read: str | tuple[str, ...] | None
    line: str


#: The entries whose output holds one row for each key of the input, where the input holds a key many times
#: (a row of each frame of frame rows): R's own output row is the row of R's key, with the line that says so.
KEYED: dict[str, tuple[tuple[str, ...], str]] = {
    "silly_kicks.tracking._elastic_sync.extract_ball_features": (
        ("game_id", "period_id", "frame_id"),
        "tracking/_elastic_sync.py extract_ball_features: one row for each (game, period, frame) of the frames",
    ),
}


class OrderLostError(AssertionError):
    """An output that ``POSITIONAL`` reads by its row order did not keep the input's order in one call."""


class KeyedRowError(AssertionError):
    """An output of a ``KEYED`` entry did not hold R's key exactly once in one call: the case fails, it never
    passes by another identity or by the text form."""


_STD_FEATURE = "vaep/feature_framework.py gamestates: actions.shift(i), no sort; simple: pd.concat(X, axis=1)"
_ATOMIC_FEATURE = "atomic/vaep/features.py on vaep/feature_framework.py gamestates (actions.shift(i), no sort)"
_STD_LABEL = "vaep/labels.py: the labels on actions.index (_possession_labels, _in_each_window, a shift)"
_ATOMIC_LABEL = "atomic/vaep/labels.py: the labels from actions' own columns, no sort"
_FEATURES = (
    "actiontype.actiontype actiontype.actiontype_onehot bodypart.bodypart bodypart.bodypart_detailed "
    "bodypart.bodypart_detailed_onehot bodypart.bodypart_onehot context.goalscore context.player_possession_time "
    "context.team result.actiontype_result_onehot result.actiontype_result_onehot_prev_only result.result "
    "result.result_onehot result.result_onehot_prev_only spatial.endlocation spatial.endpolar spatial.movement "
    "spatial.space_delta spatial.startlocation spatial.startpolar specialty.assist_type specialty.cross_zone "
    "temporal.speed temporal.time temporal.time_delta"
).split()
_ATOMIC_FEATURES = "actiontype actiontype_onehot direction goalscore location movement_polar polar".split()
_LABELS = "claim_from_cross concedes goal_from_shot save_from_shot scores".split()
#: The tracking features that return one value for each action, as a Series on ``actions.index`` (atomic: the first 20).
_TRACKING_FEATURES = (
    "actor_arc_length_pre_window actor_displacement_pre_window actor_speed defenders_in_triangle_to_goal "
    "nearest_defender_distance pitch_control_at_target pre_shot_gk_angle_off_goal_line "
    "pre_shot_gk_angle_to_shot_trajectory pre_shot_gk_distance_to_goal pre_shot_gk_distance_to_shot "
    "pre_shot_gk_reads_estimate pre_shot_gk_x pre_shot_gk_y pressure_on_actor receiver_zone_density shot_crossing_y "
    "shot_crossing_z shot_on_target_derived "
    "shot_speed shot_time_to_goal_line"
).split()
_TRACKING_ONLY_FEATURES = (
    "actor_reachable_area_m2 back_line_high_x back_n_count ball_carrier_at_action compactness_x das_at_action "
    "defensive_line_x gk_closing_time_mean_s gk_closing_time_min_s gk_influence_reads_estimate "
    "gk_pitch_control_share_weighted "
    "gk_reachable_area_m2 lateral_width max_lateral_gap obso_actual obso_optimal obso_peak off_ball_xt_opponent "
    "off_ball_xt_team "
    "reachable_area_opponent reachable_area_team"
).split()
#: Other entries that return a Series on ``actions.index``.
_SERIES_ON_INDEX = (
    "silly_kicks.spadl.utils.resolve_next_touch_receiver",
    "silly_kicks.tracking._gk_resolve.acting_gk_from_frames",
    "silly_kicks.tracking._gk_resolve.defending_gk_from_frames",
    "silly_kicks.tracking._gk_resolve.gk_distribution_mask",
    "silly_kicks.win_probability._compute.goal_leverage",
    "silly_kicks.xtgk._retention_labels.retains",
)
_SERIES = "a Series on the input's index, one value for each action"
_FORMULA = (
    "no read can run: the score inputs are Series on the actions' own labels, so new labels raise. {}: no sort;"
    " _prev is shift(1); the values are element-wise on the input's rows"
)

#: The entries whose output keeps the input's row order, so a row position names R's row there. Only
#: these entries read R by position; every other output with no identity of R goes to the whole-output form.
POSITIONAL: dict[str, Order] = {
    **{f"silly_kicks.vaep.features.{f}": Order("gamestates", "", INDEX, _STD_FEATURE) for f in _FEATURES},
    **{
        f"silly_kicks.atomic.vaep.features.{f}": Order("gamestates", "", INDEX, _ATOMIC_FEATURE)
        for f in _ATOMIC_FEATURES
    },
    **{f"silly_kicks.vaep.labels.{f}": Order("actions", "", INDEX, _STD_LABEL) for f in _LABELS},
    **{f"silly_kicks.atomic.vaep.labels.{f}": Order("actions", "", INDEX, _ATOMIC_LABEL) for f in _LABELS},
    **{
        f"silly_kicks.tracking.features.{f}": Order("actions", "", INDEX, f"tracking/features.py: {_SERIES}")
        for f in _TRACKING_FEATURES + _TRACKING_ONLY_FEATURES
    },
    **{
        f"silly_kicks.atomic.tracking.features.{f}": Order(
            "actions", "", INDEX, f"atomic/tracking/features.py: {_SERIES}"
        )
        for f in _TRACKING_FEATURES
    },
    **{k: Order("actions", "", INDEX, _SERIES) for k in _SERIES_ON_INDEX},
    **{
        f"silly_kicks.{m}.formula.{f}": Order("actions", "", None, _FORMULA.format(f"{m.replace('.', '/')}/formula.py"))
        for m in ("vaep", "atomic.vaep")
        for f in ("offensive_value", "defensive_value")
    },
    "silly_kicks.vaep.base.VAEP.compute_labels": Order(
        "game_actions",
        "",
        INDEX,
        "vaep/base.py compute_labels: pd.concat of the label functions, axis=1, on the input's index",
    ),
    "silly_kicks.xtgk._retention_features.extract_retention_features": Order(
        "actions", "", INDEX, "xtgk/_retention_features.py _coord_derived: pd.DataFrame(..., index=actions.index)"
    ),
    "silly_kicks.tracking._gk_geometry.resolve_restart_geometry": Order(
        "actions",
        "",
        INDEX,
        "tracking/_gk_geometry.py resolve_restart_geometry: out = pd.DataFrame(index=actions.index)",
    ),
    "silly_kicks.tracking._line_breaking.detect_line_breaking": Order(
        "actions", "", INDEX, "tracking/_line_breaking.py detect_line_breaking: _result(..., actions.index)"
    ),
    "silly_kicks.tracking._shot_goalmouth.compute_shot_goalmouth": Order(
        "actions",
        "",
        INDEX,
        "tracking/_shot_goalmouth.py compute_shot_goalmouth: out = pd.DataFrame(index=actions.index)",
    ),
    "silly_kicks.corners._effectiveness.compute_corner_chance_quality": Order(
        "corners",
        "",
        ("game_id", "corner_id"),
        "corners/_effectiveness.py: one row for each corner, in corners.iterrows() order",
    ),
    "silly_kicks.tracking._stoppages.event_stoppage_spans": Order(
        "actions",
        ".anchors",
        ANCHORS,
        "tracking/_stoppages.py event_stoppage_spans: anchors in the (period, time) mergesort order",
    ),
    "silly_kicks.vaep.formula.value": Order(
        "actions",
        "",
        None,
        "no read can run: the score inputs are Series on the actions' own labels, so new labels raise. vaep/formula.py:"
        " no sort; _prev is shift(1); the values are element-wise on the input's rows and join on its index",
    ),
    "silly_kicks.atomic.vaep.formula.value": Order(
        "actions",
        "",
        None,
        "no read can run (as vaep.formula.value). atomic/vaep/formula.py: no sort; _prev is shift(1); the values"
        " are element-wise on the input's rows and join on its index",
    ),
}


def _numbers(s: pd.Series) -> np.ndarray:
    return pd.to_numeric(s, errors="coerce").to_numpy(dtype="float64", na_value=np.nan)


def _game_mask(table: pd.DataFrame, r: int) -> np.ndarray:
    if "game_id" not in table.columns:
        return np.ones(len(table), dtype=bool)
    return ids_match(table["game_id"], table["game_id"].iloc[r]).to_numpy(dtype=bool)


def picks(table: pd.DataFrame) -> dict[str, int]:
    """R's rows: ``third`` in every table; ``goal`` and ``card`` in an actions table (a table with ``type_id``)."""
    out = {"third": len(table) // 3}
    if "type_id" not in table.columns:
        return out
    types = _numbers(table["type_id"])
    try:
        if "result_id" in table.columns:
            from silly_kicks.spadl import config as spadl
            from silly_kicks.spadl._goals import goal_mask

            goal = goal_mask(table).to_numpy(dtype=bool)
            res = _numbers(table["result_id"])
            cards = [spadl.result_id["yellow_card"], spadl.result_id["red_card"]]
            card = (types == spadl.actiontype_id["foul"]) & np.isin(res, cards)
        else:
            from silly_kicks.atomic.spadl import config as atomic

            goal = types == atomic.actiontype_id["goal"]
            card = np.isin(types, [atomic.actiontype_id["yellow_card"], atomic.actiontype_id["red_card"]])
    except (KeyError, ValueError, TypeError):  # a table that the goal rule cannot read has no goal pick
        return out
    for name, mask in (("goal", goal), ("card", card)):
        hits = np.flatnonzero(mask)
        if len(hits):
            out[name] = int(hits[0])
    return out


def _ends(a: float, b: float) -> list[float]:
    """Both ends of the open range (a, b): 1 ms inside, or a quarter of the range when it is shorter."""
    if not b > a:
        return [a]
    eps = min(0.001, (b - a) / 4)
    return [a + eps, b - eps]


def value_set(table: pd.DataFrame, col: str, r: int) -> list[float]:
    """The values that R's ``col`` takes in the completions, at least two."""
    game = _game_mask(table, r)
    per = _numbers(table["period_id"])
    if col == "period_id":
        others = game.copy()
        others[r] = False
        present = {float(p) for p in per[others] if p == p}  # r3 2.2: each period that holds a row of R's game
        fresh = [float(k) for k in range(1, 8) if float(k) not in present and float(k) != per[r]]
        values = sorted(present) + fresh[:1]
        return values + fresh[1 : 1 + max(0, 2 - len(values))]
    if "type_id" in table.columns:
        first, last = (float(end[r]) for end in time_range(missing_at(table, col, r)))
        return _ends(first, last if np.isfinite(last) else first + AFTER_LAST_S)
    tim = _numbers(table["time_seconds"])
    block = game & (per == per[r]) & ~np.isnan(tim)
    block[r] = False
    ts = np.unique(tim[block])
    if not len(ts):
        return _ends(0.0, AFTER_LAST_S)
    bounds = [0.0, *ts.tolist(), float(ts[-1]) + AFTER_LAST_S]  # range j is (bounds[j], bounds[j + 1])
    n = len(bounds) - 1
    own = int(np.searchsorted(ts, tim[r], side="right"))  # R's own range
    chosen = {0, n - 1, own, *(min(n - 1, round(q * (n - 1))) for q in (0.25, 0.5, 0.75))}
    values = [v for j in sorted(chosen) for v in _ends(bounds[j], bounds[j + 1])]
    values = [v for v in dict.fromkeys(values) if v != tim[r]]
    if len(values) < 2:
        values += [v for v in _ends(0.0, bounds[-1]) if v not in values and v != tim[r]]
    return values


def completed(table: pd.DataFrame, col: str, r: int, value: float) -> pd.DataFrame:
    """The complete table with R's ``col`` set to ``value``, R at its row."""
    s = table[col].copy()
    if pd.api.types.is_integer_dtype(s.dtype) and float(value).is_integer():
        s.iloc[r] = int(value)
    else:
        if not pd.api.types.is_float_dtype(s.dtype):
            s = s.astype("float64")
        s.iloc[r] = value
    return table.assign(**{col: s})


def missing_at(table: pd.DataFrame, col: str, r: int) -> pd.DataFrame:
    """The complete table with R's ``col`` missing: NaN in a float64 column (the gate's reference spelling)."""
    s = table[col].astype("float64").copy()
    s.iloc[r] = np.nan
    return table.assign(**{col: s})


def _labelled(table: pd.DataFrame, order: Order | None) -> pd.DataFrame:
    """The input of one call: with the row labels ``LABEL0`` + i where the entry's order is read by ``INDEX``."""
    if order is None or order.read != INDEX:
        return table
    return table.set_axis(pd.RangeIndex(LABEL0, LABEL0 + len(table)))


def _anchor_order(table: pd.DataFrame) -> np.ndarray:
    """The input's row positions in the function's (period, time) order (a stable sort, a missing value last)."""
    keys = table.reset_index(drop=True)[["period_id", "time_seconds"]]
    return keys.sort_values(["period_id", "time_seconds"], kind="mergesort").index.to_numpy()


def _cells(s: pd.Series) -> list[Any]:
    return [RC._cell(x) for x in s.tolist()]


def read_order(key: str, order: Order, table: pd.DataFrame, value: Any) -> None:
    """The order read of one call of a ``POSITIONAL`` entry: its output keeps the input's rows in the input's order.
    Raises ``OrderLostError`` with what the call broke. An entry with no read is checked only for its length."""
    found = [t for path, kind, t in RC._leaves(value) if kind == "table" and path == order.path]
    if not found or not isinstance(found[0], (pd.DataFrame, pd.Series)):
        raise OrderLostError(f"{key}: no table at {order.path or '.'!r}")
    out = found[0]
    if len(out) != len(table):
        raise OrderLostError(f"{key}: {len(out)} rows at {order.path or '.'!r} for {len(table)} input rows")
    if order.read == INDEX and not out.index.equals(table.index):
        raise OrderLostError(f"{key}: the output's index is not the input's labels {LABEL0} + i, in their order")
    if order.read == ANCHORS:
        src = table.reset_index(drop=True).iloc[_anchor_order(table)]
        for a, b in (("period_id", "period_id"), ("start", "time_seconds")):
            if not np.array_equal(_numbers(out[a]), _numbers(src[b]), equal_nan=True):
                raise OrderLostError(f"{key}: the anchors' {a} is not the input's {b} in (period, time) order")
    if isinstance(order.read, tuple):
        for k in order.read:
            if k not in out.columns or k not in table.columns or _cells(out[k]) != _cells(table[k]):
                raise OrderLostError(f"{key}: the output's {k} does not follow the input's, row by row")


def _rows_of_r(
    t: Any, path: str, table: pd.DataFrame, r: int, order: Order | None, keyed: tuple[str, ...] | None = None
) -> tuple[np.ndarray | None, bool]:
    """(the positions of R's rows in the output table ``t`` (line B), or None when ``t`` holds no identity of R;
    True where they come from the row order of a ``POSITIONAL`` output). With ``keyed`` (``KEYED``), R's row is the
    row of R's key in an output that holds the key once for each row; a missing value equals a missing value."""
    if keyed is not None:
        lost = [k for k in keyed if not isinstance(t, pd.DataFrame) or k not in t.columns]
        if lost:
            raise KeyedRowError(f"the output {path or '.'!r} has no key column {lost}")
        if t.duplicated(list(keyed)).any():
            raise KeyedRowError(f"the output {path or '.'!r} holds a key {keyed} more than once")
        hit = np.ones(len(t), dtype=bool)
        for k in keyed:
            v = table[k].iloc[r]
            hit &= t[k].isna().to_numpy() if pd.isna(v) else ids_match(t[k], v).to_numpy(dtype=bool)
        if hit.sum() != 1:
            at = tuple(table[k].iloc[r] for k in keyed)
            raise KeyedRowError(f"the output {path or '.'!r} holds R's key {at} {int(hit.sum())} times, not once")
        return np.flatnonzero(hit), False
    if isinstance(t, pd.DataFrame):
        for keys in IDENTITY:
            if all(k in t.columns and k in table.columns for k in keys) and not table.duplicated(list(keys)).any():
                hit = np.ones(len(t), dtype=bool)
                for k in keys:
                    hit &= ids_match(t[k], table[k].iloc[r]).to_numpy(dtype=bool)
                return np.flatnonzero(hit), False
    if order is None or path != order.path:
        return None, False
    if order.read == ANCHORS:
        return np.flatnonzero(_anchor_order(table) == r), True
    return np.array([r]), True


def own_outputs(
    value: Any, table: pd.DataFrame, r: int, order: Order | None, keyed: tuple[str, ...] | None = None
) -> tuple[dict[tuple[str, str], tuple], bool]:
    """({(path, column): the cells of R's rows} for each output table that holds a row of R's own, True where a row
    of R's own was found by the row order of a ``POSITIONAL`` output)."""
    out: dict[tuple[str, str], tuple] = {}
    by_position = False
    leaves = RC._leaves(value)
    if keyed is not None and not any(kind == "table" for _, kind, _ in leaves):
        raise KeyedRowError("the output holds no table, so no row of R's key")
    for path, kind, t in leaves:
        if kind != "table":
            continue
        at, positional = _rows_of_r(t, path, table, r, order, keyed)
        if at is None or not len(at):
            continue
        by_position |= positional
        norm = RC._norm_table(t)
        for c in norm.columns:
            out[(path, str(c))] = tuple(RC._cell(norm[c].iloc[int(i)]) for i in at)
    return out, by_position


def _is_mark(out: str, cells: tuple, col: str) -> bool:
    """True where ``cells`` of the output column ``out`` say that R has no value in ``col``."""
    no_candidate = out == "n_candidate_frames" and all(c == 0 for c in cells)
    not_known = out == "first_contact_state" and all(c == "not_known" for c in cells)
    return out.endswith("_source") or not_known or (no_candidate and col == "period_id")


def whole_outputs(value: Any) -> dict[tuple[str, str, int], Any]:
    """{(path, column, row position): cell} for every cell of every output table, and {(path, "", -1): value} for
    every scalar: the whole output, the text form for an output with no identity."""
    out: dict[tuple[str, str, int], Any] = {}
    for path, kind, t in RC._leaves(value):
        if kind != "table":
            out[(path, "", -1)] = t
            continue
        norm = RC._norm_table(t)
        for c in norm.columns:
            for i, x in enumerate(norm[c].tolist()):
                out[(path, str(c), i)] = RC._cell(x)
    return out


def text_keeps(
    runs: list[dict[tuple[str, str, int], Any]], ref: dict[tuple[str, str, int], Any], col: str
) -> list[str]:
    """The text form of a "no identity" case: each cell of the whole output that differs between two completions is
    missing in ``ref``, or a mark, or not there in ``ref``. The cells that ``ref`` keeps present (the first 3 listed
    in the class file by the caller)."""
    keeps = []
    for k in sorted(set().union(*runs)):
        if len({run.get(k, ABSENT) for run in runs}) < 2 or k not in ref:
            continue
        cell = ref[k]
        if cell == RC.MISSING or _is_mark(k[1], (cell,), col):
            continue
        keeps.append(f"{k[0] or '.'}.{k[1]}[{k[2]}]={cell}")
    return keeps


def check(call: Call, table: pd.DataFrame, col: str, r: int, *, key: str, arg: str) -> tuple[str, list[str], bool]:
    """(the class of one case, the outputs or cells that R keeps, True where R's row was read by the row order of a
    ``POSITIONAL`` output) for row ``r`` of ``table`` (the table argument ``arg``) and the column ``col`` of the entry
    ``key``: by identity, and by the whole output where no output has an identity of R (the text form)."""
    cls, keeps, text, kept, by_position = judge(call, table, col, r, key=key, arg=arg, text=True)
    if cls == "no identity" and text == "keeps":
        return "keeps whole", kept, by_position
    return cls, keeps, by_position


def judge(
    call: Call, table: pd.DataFrame, col: str, r: int, *, key: str, arg: str, text: bool = False
) -> tuple[str, list[str], str, list[str], bool]:
    """(the class, the outputs that R keeps, the class of the text form, the cells that it keeps, True where R's row
    was read by the row order of a ``POSITIONAL`` output). The text form is measured only with ``text`` and only for a
    "no identity" case ("" otherwise): "holds" or "keeps". Each call of a ``POSITIONAL`` entry's own table argument
    reads its order first (``read_order``)."""
    order = POSITIONAL.get(key)
    if order is not None and order.table != arg:
        order = None
    missing = _labelled(missing_at(table, col, r), order)
    raised, ref = call(missing)
    if raised:
        return "refuses", [], "", [], False
    if order is not None:
        read_order(key, order, missing, ref)
    tables, gots = [], []
    for v in value_set(table, col, r):
        t = _labelled(completed(table, col, r, v), order)
        raised, got = call(t)
        if not raised:
            if order is not None:
                read_order(key, order, t, got)
            tables.append(t)
            gots.append(got)
    if len(gots) < 2:
        return "one completion", [], "", [], False
    keyed = KEYED[key][0] if key in KEYED else None
    owns = [own_outputs(got, t, r, order, keyed) for t, got in zip(tables, gots, strict=True)]
    runs = [own for own, _ in owns]
    own_ref, ref_by_position = own_outputs(ref, missing, r, order, keyed)
    by_position = ref_by_position or any(pos for _, pos in owns)
    found = set().union(*runs)
    if not found and not own_ref:
        if not text:
            return "no identity", [], "", [], by_position
        kept = text_keeps([whole_outputs(g) for g in gots], whole_outputs(ref), col)
        return "no identity", [], ("keeps" if kept else "holds"), kept, by_position
    keeps = []
    for k in sorted(found):
        if len({run.get(k, ABSENT) for run in runs}) < 2 or k not in own_ref:
            continue  # the same in every completion, or R's row is not there in ref
        cells = own_ref[k]
        if all(c == RC.MISSING for c in cells) or _is_mark(k[1], cells, col):
            continue
        keeps.append(f"{k[0] or '.'}.{k[1]}={list(cells)[:3]}")
    return ("keeps", keeps, "", [], by_position) if keeps else ("holds", [], "", [], by_position)
