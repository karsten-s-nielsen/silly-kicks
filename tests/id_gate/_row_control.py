"""The row control of the missing-value rule (ADR-141): what one missing value does to the other rows.

For one case (a callable, its complete inputs, a table argument and a column), three calls: ``full`` with the complete
input; ``ref`` with the value of row ``r = len // 3`` missing (NaN in a float64 column); ``ctl`` with row ``r``
removed. Each result is opened into its parts in a stable walk order: every table (frame, series, array or long
scalar list) and the scalar leaves that are left. A table is read as a sequence of row digests (numbers rounded to 9
decimals, one token for a missing value, the index not read); two sequences are aligned by ``difflib``, so a row with
another place is one row that moved, not a block of shifted rows.

The class of a case:
  ``equal``       every part of ``ref`` equals ``full``
  ``row only``    one row differs from ``full``, and it is the row of the missing value (at its place, moved or dropped)
  ``as absent``   every table of ``ref`` equals ``ctl``'s, or equals it with one more row (the kept row)
  ``lose only``   other rows only lose values
  ``refuses``     ``ref`` raises
  ``to read``     none of these
``action_id`` is a row numbering where a function numbers its output, and ``action_row`` is one of the caller's rows: a
compare that fails is made again without them.
"""

from __future__ import annotations

import dataclasses
import difflib
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

MISSING = "<missing>"
NUMBERING = ("action_id", "action_row")
CONTAINERS = (list, tuple, dict, set, np.ndarray, pd.Series, pd.DataFrame)
#: The classes that hold the rule for the other rows until L2 (line C1 and the kept row; ADR-141).
HOLDS = ("equal", "row only", "as absent")
#: The report fields that count the rows a function leaves out for a missing value (the mark, ADR-141). The control
#: reads each as a counted mark (``left_out_counts``), never as a scalar of the compare: a count of R is the mark.
LEFT_OUT = ("n_actions_left_out", "n_frame_rows_left_out")


def _cell(x: Any) -> Any:
    if isinstance(x, CONTAINERS):
        return "C:" + str(x)[:160]
    if x is None or x is pd.NA or x is pd.NaT:
        return MISSING
    if isinstance(x, (bool, np.bool_, int, float, np.integer, np.floating)):
        f = float(x)
        return MISSING if f != f else round(f, 9) + 0.0
    return str(x)


def _norm_col(s: pd.Series) -> np.ndarray:
    """One column in the control's value form: float64 for a column of numbers, else an object array of cells."""
    if isinstance(s.dtype, pd.CategoricalDtype):
        s = s.astype(object)
    if pd.api.types.is_bool_dtype(s.dtype) or pd.api.types.is_numeric_dtype(s.dtype):
        a = pd.to_numeric(s, errors="coerce").to_numpy(dtype="float64", na_value=np.nan).copy()
        a = np.round(a, 9) + 0.0
        a[np.isnan(a)] = np.nan
        return a
    cells = [_cell(v) for v in s.astype(object).to_numpy()]
    if all(c is MISSING or isinstance(c, float) for c in cells):
        return np.array([np.nan if c is MISSING else c for c in cells], dtype="float64")
    return np.array(cells, dtype=object)


def left_out_counts(x: Any, depth: int = 0) -> list[int]:
    """The value of each ``LEFT_OUT`` field of each report that ``x`` holds, in the walk order of ``_leaves``."""
    if depth > 6 or isinstance(x, (pd.DataFrame, pd.Series, np.ndarray)):
        return []
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        out: list[int] = []
        for fld in dataclasses.fields(x):
            v = getattr(x, fld.name)
            out += [int(v)] if fld.name in LEFT_OUT else left_out_counts(v, depth + 1)
        return out
    if isinstance(x, dict):
        x = list(x.values())
    if isinstance(x, (list, tuple)):
        return [n for v in x for n in left_out_counts(v, depth + 1)]
    return []


def _norm_table(t: Any) -> pd.DataFrame:
    if isinstance(t, np.ndarray):
        t = pd.DataFrame(t.reshape(len(t), -1))
    if isinstance(t, pd.Series):
        t = t.to_frame(name="value" if t.name is None else t.name)
    cols: dict[str, np.ndarray] = {}
    for i in range(t.shape[1]):
        name = str(t.columns[i])
        while name in cols:
            name += "'"
        cols[name] = _norm_col(t.iloc[:, i])
    return pd.DataFrame(cols, index=range(len(t)))


def _digests(n: pd.DataFrame, cols: list[str]) -> list[int]:
    if not cols:
        return [0] * len(n)
    return pd.util.hash_pandas_object(n[cols], index=False).to_numpy().tolist()


def _leaves(x: Any, path: str = "", depth: int = 0, out: list | None = None) -> list:
    """(path, kind, object) for every table and every scalar leaf, in a stable order."""
    out = [] if out is None else out
    if isinstance(x, (pd.DataFrame, pd.Series)) or (isinstance(x, np.ndarray) and x.ndim >= 1 and x.size > 1):
        out.append((path, "table", x))
    elif depth > 6:
        out.append((path, "scalar", _cell(x)))
    elif isinstance(x, (list, tuple)) and not hasattr(x, "_fields"):
        if len(x) > 8 and not any(isinstance(v, CONTAINERS) or dataclasses.is_dataclass(v) for v in x):
            out.append((path, "table", np.array([_cell(v) for v in x], dtype=object)))
        else:
            for i, v in enumerate(x):
                _leaves(v, f"{path}[{i}]", depth + 1, out)
    elif isinstance(x, tuple):
        for f, v in zip(getattr(x, "_fields"), x, strict=True):  # noqa: B009 - a NamedTuple
            _leaves(v, f"{path}.{f}", depth + 1, out)
    elif isinstance(x, dict):
        for k, v in x.items():
            _leaves(v, f"{path}.{k}", depth + 1, out)
    elif dataclasses.is_dataclass(x) and not isinstance(x, type):
        for fld in dataclasses.fields(x):
            if fld.name not in LEFT_OUT:  # a counted mark (left_out_counts), not a scalar of the compare
                _leaves(getattr(x, fld.name), f"{path}.{fld.name}", depth + 1, out)
    elif hasattr(x, "__dict__") and depth < 3 and not isinstance(x, type) and not callable(x):
        for k, v in sorted(vars(x).items()):
            if not k.startswith("_"):
                _leaves(v, f"{path}.{k}", depth + 1, out)
    else:
        out.append((path, "scalar", _cell(x)))
    return out


def _is_missing(a: np.ndarray) -> np.ndarray:
    if a.dtype == object:
        return np.array([v is MISSING or v == MISSING for v in a], dtype=bool)
    return np.isnan(a)


def _cell_facts(a: np.ndarray, b: np.ndarray) -> dict[str, int]:
    """Cells of paired rows: lost (a value, then none), gained, changed."""
    ma, mb = _is_missing(a), _is_missing(b)
    if a.dtype != object and b.dtype != object:
        eq = (a == b) | (ma & mb)
    else:
        eq = np.array([x == y for x, y in zip(a.astype(object), b.astype(object), strict=True)], dtype=bool) | (ma & mb)
    out = {
        "lost": int((~eq & ~ma & mb).sum()),
        "gained": int((~eq & ma & ~mb).sum()),
        "changed": int((~eq & ~ma & ~mb).sum()),
    }
    return {k: v for k, v in out.items() if v}


def _align(nx: pd.DataFrame, ny: pd.DataFrame, col: str, drop: tuple = ()) -> dict[str, Any]:
    """Row alignment of two tables in the control's value form. x is the baseline, y the call with the missing value."""
    common = [c for c in nx.columns if c in ny.columns and c not in drop]
    rec: dict[str, Any] = {}
    if [c for c in nx.columns if c not in drop] != [c for c in ny.columns if c not in drop]:
        rec["columns"] = True
    hx, hy = _digests(nx, common), _digests(ny, common)
    if hx == hy:
        return rec | {"pairs": 0, "dels": 0, "ins": 0, "the_row": None, "others": 0, "cols": {}}
    pairs: list[tuple[int, int]] = []
    dels: list[int] = []
    ins: list[int] = []
    # the common head and tail are equal rows; the matcher reads only the rows between them
    head, n_x, n_y = 0, len(hx), len(hy)
    while head < min(n_x, n_y) and hx[head] == hy[head]:
        head += 1
    tail = 0
    while tail < min(n_x, n_y) - head and hx[n_x - 1 - tail] == hy[n_y - 1 - tail]:
        tail += 1
    middle = difflib.SequenceMatcher(None, hx[head : n_x - tail], hy[head : n_y - tail], autojunk=False)
    for tag, i1, i2, j1, j2 in ((t, a + head, b + head, c + head, d + head) for t, a, b, c, d in middle.get_opcodes()):
        if tag == "equal":
            continue
        n = min(i2 - i1, j2 - j1)
        pairs += [(i1 + k, j1 + k) for k in range(n)]
        dels += range(i1 + n, i2)
        ins += range(j1 + n, j2)
    moved = False
    if len(dels) == 1 and len(ins) == 1:  # one row has another place
        pairs.append((dels[0], ins[0]))
        dels, ins, moved = [], [], True
    the_row = None
    if col in common and pairs:  # the row of the missing value: the varied column has a value in x and none in y
        mx, my = _is_missing(nx[col].to_numpy()), _is_missing(ny[col].to_numpy())
        hits = [k for k, (i, j) in enumerate(pairs) if not mx[i] and my[j]]
        if len(hits) == 1:
            the_row = hits[0]
    elif col not in common and len(pairs) == 1:
        the_row = 0  # the result does not carry the column: one differing row is taken as the row
    other = [p for k, p in enumerate(pairs) if k != the_row]
    cols: dict[str, dict[str, int]] = {}
    if other:
        xi, yj = [i for i, _ in other], [j for _, j in other]
        for c in common:
            if f := _cell_facts(nx[c].to_numpy()[xi], ny[c].to_numpy()[yj]):
                cols[c] = f
    return rec | {
        "pairs": len(pairs),
        "dels": len(dels),
        "ins": len(ins),
        "the_row": None if the_row is None else ("moved" if moved and the_row == len(pairs) - 1 else "same place"),
        "others": len(other),
        "cols": cols,
    }


def _compare(x: Any, y: Any, col: str, kind: str, drop: tuple = ()) -> dict[str, Any]:
    """y = the call with the missing value. kind 'full': x is the complete call; 'ctl': x is the call with the row
    removed."""
    lx, ly = _leaves(x), _leaves(y)
    if [(p, k) for p, k, _ in lx] != [(p, k) for p, k, _ in ly]:
        return {"verdict": "structure differs", "parts": [], "tables": 0, "n_scalars": 0}
    parts, n_tables = [], 0
    n_scalars = sum(1 for (_, k, a), (_, _, b) in zip(lx, ly, strict=True) if k == "scalar" and a != b)
    for (_, k, a), (_, _, b) in zip(lx, ly, strict=True):
        if k == "table":
            n_tables += 1
            parts.append(_align(_norm_table(a), _norm_table(b), col, drop))
    diff = [r for r in parts if r["pairs"] or r["dels"] or r["ins"] or "columns" in r]
    out: dict[str, Any] = {"tables": n_tables, "n_scalars": n_scalars, "parts": diff}
    if kind == "full":
        if not diff:
            out["verdict"] = "equal" if not n_scalars else "equal tables"
        elif all(
            "columns" not in r
            and r["others"] == 0
            and r["ins"] == 0
            and ((r["pairs"] == 1 and r["dels"] == 0 and r["the_row"]) or (r["pairs"] == 0 and r["dels"] == 1))
            for r in diff
        ):
            out["verdict"] = "row only"
        else:
            out["verdict"] = "others"
    else:
        ok = all("columns" not in r and r["pairs"] == 0 and r["dels"] == 0 and r["ins"] <= 1 for r in diff)
        out["verdict"] = "as absent" if ok else "differs"
    return out


def _lose_only(v: dict) -> bool:
    return bool(v["parts"]) and all(
        "columns" not in r
        and r["dels"] == 0
        and r["ins"] == 0
        and r["the_row"] is not None
        and not any(f.get("gained") or f.get("changed") for f in r["cols"].values())
        for r in v["parts"]
    )


def _size(v: dict) -> int:
    """The count of rows that a compare reports as differing."""
    return sum(r["pairs"] + r["dels"] + r["ins"] for r in v.get("parts", []))


def removed(table: pd.DataFrame, r: int) -> pd.DataFrame:
    """``table`` without its row at position ``r``; a 0..n-1 index is renumbered, as a caller's table would be."""
    out = table.drop(table.index[r])
    if isinstance(table.index, pd.RangeIndex) and table.index.start == 0 and table.index.step == 1:
        out = out.reset_index(drop=True)
    return out


def classify(
    call: Callable[[pd.DataFrame], tuple[str | None, Any]],
    table: pd.DataFrame,
    missing: pd.DataFrame,
    col: str,
    r: int | None = None,
) -> str:
    """The class of one case. ``call(t)`` runs the case's callable with ``t`` as the varied table and returns (the
    exception class name or None, the value). ``missing`` is ``table`` with the value of ``col`` missing at the row
    ``r``, without one ``len(table) // 3``."""
    r = len(table) // 3 if r is None else r
    if len(table) < 2:
        return "one-row table"
    full, ref, ctl = call(table), call(missing), call(removed(table, r))
    if full[0]:
        return "complete input raises"
    if ref[0]:
        return "refuses"
    vf = _compare(full[1], ref[1], col, "full")
    if vf["verdict"] == "others":
        alt = _compare(full[1], ref[1], col, "full", NUMBERING)
        if alt["verdict"] != "others" or _size(alt) < _size(vf):
            vf = alt
    vc: dict[str, Any] = {"verdict": "ctl raises"}
    if not ctl[0]:
        vc = _compare(ctl[1], ref[1], col, "ctl")
        if vc["verdict"] == "differs":
            alt = _compare(ctl[1], ref[1], col, "ctl", NUMBERING)
            if alt["verdict"] == "as absent" or _size(alt) < _size(vc):
                vc = alt
    if vf["verdict"] == "equal":
        return "equal"
    if vf["verdict"] == "equal tables":
        if vf["tables"]:
            return "equal tables, scalars differ"
        return "as absent" if vc["verdict"] == "as absent" and not vc.get("n_scalars") else "no table: differs"
    if vf["verdict"] == "row only":
        return "row only"
    if vc["verdict"] == "as absent":
        return "as absent"
    if vf["verdict"] == "others" and _lose_only(vf):
        return "lose only"
    return "to read"
