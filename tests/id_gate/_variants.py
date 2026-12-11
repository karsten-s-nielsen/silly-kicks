"""The id gate's variants (G4), its normalisation, its exercise check (G5) and the run of one entry.

Outcomes of a case: ``=`` (equal), ``D`` (differs) or ``R:<Error>@<file:line>`` (raises). A ``nan-*`` or ``pdna-*``
case only checks that the call does not raise (ADR-003). "Equal" compares after one normalisation: ids canonical
(ADR-019) in tables, in scalars under an id name and inside nested results (a dict key or value, a dataclass or
NamedTuple field, under an id name); tables sorted by their keys; floats exact to 9 decimals.
"""

from __future__ import annotations

import dataclasses
import math
import pathlib
import traceback
import warnings
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from silly_kicks.id_compat import canonical_id, canonical_id_series
from tests.id_gate import _inputs as I
from tests.id_gate._population import Entry

IDS = ("game_id", "team_id", "player_id")
NAN_IDS = ("game_id", "team_id", "player_id", "period_id", "action_id")
ID_SCALARS = ("home_team_id", "away_team_id", "team_id", "attacking_team_id", "player_id", "gk_player_id", "game_id")
VARIANTS = (
    "2g1g", "str", "txt", "x-game", "x-team", "2-game", "2-team", "2-player",
    "nan-game", "nan-team", "nan-player", "nan-period", "nan-action", "pdna-game", "pdna-team", "pdna-player",
    "cat-game", "cat-team", "cat-player",
)  # fmt: skip
NAME_COLS = ("type_name", "result_name", "bodypart_name")
# txt (A7): the ids it maps, the text it writes, and the column its compare leaves out (a hash of the id values).
TXT = "TXT-"
TXT_SUFFIXES = ("game_id", "team_id", "player_id", "game_ids", "team_ids", "player_ids")
TXT_NAMES = frozenset(
    {
        "team_in_possession",
        "tackle_winner",
        "tackle_loser",
        "goalkeeper_ids",
        "keeper_ids",
        "gk_id",
        "exclude_match_ids",
    }
)
TXT_NOT_COMPARED = ("action_fingerprint",)


def is_id(name: Any) -> bool:
    n = str(name)
    return n in IDS or n.endswith(("_id", "_ids"))


# ----------------------------------------------------------------------------------------------------- normalisation
def _num(v: float) -> Any:
    return "nan" if math.isnan(v) else round(v, 9)


def _col(s: pd.Series) -> tuple:
    try:
        numbers = pd.to_numeric(s, errors="raise")
        if numbers.dtype.kind == "c":
            raise TypeError("a complex column keeps its text form")
        cells = numbers.to_numpy(dtype="float64", na_value=np.nan).tolist()  # one conversion for the column
        return tuple("nan" if v != v else v if v.is_integer() else round(v, 9) for v in cells)
    except (ValueError, TypeError):
        return tuple("nan" if (not isinstance(v, (list, np.ndarray)) and pd.isna(v)) else str(v) for v in s)


def _id_or_norm(name: Any, v: Any, depth: int) -> Any:
    """A scalar under an id name, canonical; anything else, normalised."""
    integral = isinstance(v, float) and float(v).is_integer()
    if is_id(name) and (isinstance(v, (str, int, np.integer)) or integral):
        return ("id", str(canonical_id(v)))
    return norm(v, depth + 1)


def norm(x: Any, depth: int = 0) -> Any:
    """A comparable form of a result."""
    if depth > 6:
        return repr(type(x))
    if isinstance(x, pd.DataFrame):
        df = x.reset_index(drop=True).copy()
        for c in df.columns:
            if is_id(c):
                df[c] = canonical_id_series(df[c]).astype(str)
        keys = [c for c in ("game_id", "period_id", "frame_id", "action_id", "team_id", "player_id") if c in df.columns]
        if keys:
            df = df.sort_values(keys, kind="mergesort").reset_index(drop=True)
        return ("df", tuple(map(str, df.columns)), tuple(_col(df[c]) for c in df.columns))
    if isinstance(x, pd.Series):
        return ("s", _col(canonical_id_series(x).astype(str) if is_id(x.name) else x.reset_index(drop=True)))
    if isinstance(x, np.ndarray):
        return ("a", _col(pd.Series(x.ravel())) if x.dtype != object or x.size < 100_000 else repr(x.shape))
    if isinstance(x, dict):
        items = ((k if isinstance(k, str) else str(canonical_id(k)), _id_or_norm(k, v, depth)) for k, v in x.items())
        return ("d", tuple(sorted(items)))
    if isinstance(x, Mapping):  # a read-only mapping (mappingproxy): by content, as a dict
        return norm(dict(x), depth)
    if isinstance(x, (set, frozenset)):  # by content, in a stable order
        return ("set", tuple(sorted(repr(norm(v, depth + 1)) for v in x)))
    if isinstance(x, tuple) and hasattr(x, "_fields"):
        fields = getattr(x, "_fields")  # noqa: B009 - a NamedTuple, which the type checker sees as a tuple
        return ("nt", type(x).__name__, tuple((f, _id_or_norm(f, v, depth)) for f, v in zip(fields, x, strict=True)))
    if isinstance(x, (list, tuple)):
        return ("l", tuple(norm(v, depth + 1) for v in x))
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        fields = dataclasses.fields(x)
        return ("dc", type(x).__name__, tuple((f.name, _id_or_norm(f.name, getattr(x, f.name), depth)) for f in fields))
    if isinstance(x, (bool, np.bool_)):
        return ("b", bool(x))
    if isinstance(x, (int, float, np.integer, np.floating)):
        return ("f", _num(float(x)))
    if x is None or isinstance(x, str):
        return x
    if hasattr(x, "__dict__") and depth < 3:
        attrs = ((k, norm(v, depth + 1)) for k, v in vars(x).items() if not k.startswith("_"))
        return ("o", type(x).__name__, tuple(sorted(attrs)))
    return ("r", type(x).__name__)


def hidden(n: Any) -> set[str]:
    """The type names a normalized result holds as ``("r", name)`` leaves: content the compare cannot see."""
    if isinstance(n, tuple):
        if len(n) == 2 and n[0] == "r" and isinstance(n[1], str):
            return {n[1]}
        return set().union(*(hidden(x) for x in n))
    return set()


# ----------------------------------------------------------------------------------------------------- variants
def tables(kw: dict[str, Any]) -> list[str]:
    return [k for k, v in kw.items() if isinstance(v, pd.DataFrame) and any(c in v.columns for c in NAN_IDS)]


def primary(kw: dict[str, Any]) -> str | None:
    t = tables(kw)
    return next(
        (
            k
            for k in ("actions", "game_actions", "atomic_actions", "base_actions", "frames", "frame", "links")
            if k in t
        ),
        t[0] if t else None,
    )


def as_str(df: pd.DataFrame, cols: tuple[str, ...] = IDS) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c in out.columns:
            key = canonical_id_series(out[c])
            out[c] = pd.Series([k if isinstance(k, str) else np.nan for k in key], index=out.index, dtype=object)
    return out


def two_ways(df: pd.DataFrame, col: str) -> pd.DataFrame | None:
    """Every second row of the first id spelled the other way (``366`` and ``"366"``)."""
    if col not in df.columns:
        return None
    out = df.copy()
    s = out[col].astype(object)
    first = next((v for v in s if not pd.isna(v)), None)
    if first is None:
        return None
    hit = [i for i, v in enumerate(s) if not pd.isna(v) and v == first][1::2]
    if isinstance(first, str):
        other = int(first) if first.lstrip("-").isdigit() else first + " "
    else:
        other = str(int(first))
    for i in hit:
        s.iloc[i] = other
    out[col] = s
    return out if hit else None


def with_pd_na(df: pd.DataFrame, col: str) -> pd.DataFrame | None:
    """One missing id as pd.NA in a ``string`` column: ``to_numpy()`` keeps pd.NA on every pandas version."""
    if col not in df.columns or len(df) < 2:
        return None
    out = df.copy()
    s = out[col].astype("string")
    s.iloc[len(s) // 4] = None  # a string column stores it as pd.NA
    out[col] = s
    return out


def with_category(df: pd.DataFrame, col: str) -> pd.DataFrame | None:
    """One id column as ``category`` (frames store ``team_id`` so, ADR-106); the result must equal the one-type run."""
    if col not in df.columns:
        return None
    return df.assign(**{col: df[col].astype("category")})


def with_nan(df: pd.DataFrame, col: str) -> pd.DataFrame | None:
    if col not in df.columns or len(df) < 2:
        return None
    out = df.copy()
    s = out[col].astype("float64") if out[col].dtype.kind in "iuf" else out[col].astype(object)
    s.iloc[len(s) // 4] = np.nan
    out[col] = s
    return out


def is_txt_id(name: Any) -> bool:
    return str(name).endswith(TXT_SUFFIXES) or str(name) in TXT_NAMES


def to_txt(v: Any) -> Any:
    """One id as a text that is no number, the same for every spelling of the id; a collection element-wise."""
    if isinstance(v, (list, tuple, set, frozenset)):
        return type(v)(to_txt(x) for x in v)
    if isinstance(v, dict):  # jersey_to_player_id: the values are player ids
        return {k: to_txt(x) for k, x in v.items()}
    if isinstance(v, np.ndarray):
        return np.array([to_txt(x) for x in v], dtype=object)
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return v
    return TXT + str(canonical_id(v))


def as_txt(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if is_txt_id(c):
            s = pd.Series([to_txt(v) for v in out[c]], index=out.index, dtype=object)
            out[c] = s.astype("category") if isinstance(out[c].dtype, pd.CategoricalDtype) else s
    return out


def _txt_variant(kw: dict[str, Any]) -> dict[str, Any]:
    tx = dict(kw)
    for k, v in kw.items():
        if isinstance(v, pd.DataFrame) and any(is_txt_id(c) for c in v.columns):
            tx[k] = as_txt(v)
        elif isinstance(v, pd.Series) and is_txt_id(k):
            tx[k] = v.astype(object).map(to_txt)
        elif is_txt_id(k) and v is not None and not isinstance(v, (bool, pd.DataFrame)):
            tx[k] = to_txt(v)
    if "goal_map" in kw:  # keyed by canonical (game, period, team) ids: rebuilt from the mapped frames
        import silly_kicks.tracking as T

        tx["goal_map"] = T.resolve_defended_goals(as_txt(I.fixture("TF")))
    if isinstance(kw.get("keeper_map"), dict):
        tx["keeper_map"] = {
            (to_txt(g), p, to_txt(t)): ki._replace(gk_id=to_txt(ki.gk_id)) for (g, p, t), ki in kw["keeper_map"].items()
        }
    if isinstance(kw.get("game"), pd.Series):
        tx["game"] = as_txt(kw["game"].to_frame().T).iloc[0]
    if isinstance(kw.get("action_row"), pd.Series):  # one action, in the same id spelling as its frame
        tx["action_row"] = as_txt(kw["action_row"].to_frame().T).iloc[0]
    return tx


def _untxt1(v: Any, key: bool = False) -> Any:
    """The inverse map: a value back to the fixture's (integer) id, a key back to its canonical text."""
    if isinstance(v, str) and v.startswith(TXT):
        rest = v[len(TXT) :]
        return rest if key or not rest.lstrip("-").isdigit() else int(rest)
    return v


def untxt(x: Any, depth: int = 0) -> Any:
    """The inverse map over a result, before :func:`norm`."""
    if depth > 6:
        return x
    textual = (pd.CategoricalDtype, pd.StringDtype)
    if isinstance(x, pd.DataFrame):
        out = x.drop(columns=list(TXT_NOT_COMPARED), errors="ignore").copy()
        for c in out.columns:
            if out[c].dtype == object or isinstance(out[c].dtype, textual):
                out[c] = out[c].astype(object).map(lambda v: untxt(v, depth + 1))
        return out
    if isinstance(x, pd.Series):
        is_text = x.dtype == object or isinstance(x.dtype, textual)
        return x.astype(object).map(lambda v: untxt(v, depth + 1)) if is_text else x
    if isinstance(x, dict):
        return {
            (tuple(_untxt1(e, key=True) for e in k) if isinstance(k, tuple) else _untxt1(k, key=True)): untxt(
                v, depth + 1
            )
            for k, v in x.items()
        }
    if isinstance(x, Mapping):  # a read-only mapping (mappingproxy): by content, as a dict
        return untxt(dict(x), depth)
    if isinstance(x, tuple) and hasattr(x, "_fields"):
        return type(x)(*[untxt(v, depth + 1) for v in x])
    if isinstance(x, (list, tuple, set, frozenset)):
        return type(x)(untxt(v, depth + 1) for v in x)
    if isinstance(x, np.ndarray) and x.dtype == object:
        return np.array([untxt(v, depth + 1) for v in x.ravel()], dtype=object).reshape(x.shape)
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        try:
            changes = {f.name: untxt(getattr(x, f.name), depth + 1) for f in dataclasses.fields(x) if f.init}
            return dataclasses.replace(x, **changes)
        except Exception:
            return x
    return _untxt1(x)


def _txt_equal(got: Any, ref: Any) -> bool:
    """The ``txt`` compare (``untxt`` drops the hash column).

    A bare TXT text is a scalar id result, with no column name to say that it is an id. It compares as a canonical id,
    as an id column does in :func:`norm`: a returned ``canonical_id`` (``"TXT-7"`` from text ids, ``"7"`` from the
    fixture's) is the same id.
    """
    if isinstance(got, str) and got.startswith(TXT) and isinstance(ref, (str, int, np.integer)):
        return _untxt1(got, key=True) == canonical_id(ref)
    return norm(untxt(got)) == norm(untxt(ref))


def _paired(new: dict[str, Any]) -> dict[str, Any]:
    """The inputs paired with a variant's tables, rebuilt from them: the links (or the same table under the
    link-identity seam's name, ``pointers``); a ghost frame from its actual frame."""
    out = dict(new)
    if isinstance(out.get("actual_frame"), pd.DataFrame) and "ghost_frame" in out:
        out["ghost_frame"] = out["actual_frame"].copy()  # the builder builds both from the same frame
    link_key = next((k for k in ("links", "pointers") if isinstance(out.get(k), pd.DataFrame)), None)
    if link_key is None:
        return out
    a = next(
        (out[k] for k in ("actions", "game_actions", "atomic_actions") if isinstance(out.get(k), pd.DataFrame)), None
    )
    f = out.get("frames")
    if not isinstance(f, pd.DataFrame) and a is not None and "game_id" in a.columns:
        # the function takes links but no frames (add_sync_score): the links come from the fixture frames of its games
        tf = I.fixture("TF")
        if a["game_id"].astype(str).str.startswith(TXT).any():
            tf = as_txt(tf)
        keep = canonical_id_series(tf["game_id"]).isin(set(canonical_id_series(a["game_id"].dropna())))
        f = tf[keep.to_numpy()].reset_index(drop=True)
    if a is None or not isinstance(f, pd.DataFrame):
        return out
    import silly_kicks.tracking as T

    try:
        return {**out, link_key: T.link_actions_to_frames(a, f)[0]}
    except Exception:
        return out


def variants(kw: dict[str, Any], fam: str) -> dict[str, dict[str, Any]]:
    """Each variant's keyword arguments (all but ``2g1g``, which :func:`run_entry` builds)."""
    if isinstance(kw.get("gamestates"), list) and kw["gamestates"]:
        # VAEP features: each variant of the actions, through the family's own gamestates (as a caller builds them)
        if fam.startswith("atomic"):
            from silly_kicks.atomic.vaep.features import gamestates as gs
        else:
            from silly_kicks.vaep.features import gamestates as gs
        n = len(kw["gamestates"])
        scalars = {k: v for k, v in kw.items() if k in ID_SCALARS}
        inner = variants({"actions": kw["gamestates"][0], **scalars}, fam)
        return {
            label: {**kw, **{k: v[k] for k in scalars}, "gamestates": gs(v["actions"], n)} for label, v in inner.items()
        }
    p = primary(kw)
    if p is None:
        return {}
    out: dict[str, dict[str, Any]] = {}
    s = dict(kw)
    for k in tables(kw):
        s[k] = as_str(kw[k])
    for k in ID_SCALARS:
        if k in kw and kw[k] is not None and not isinstance(kw[k], (str, pd.DataFrame)):
            s[k] = str(canonical_id(kw[k]))
    out["str"] = s
    out["txt"] = _txt_variant(kw)
    team_scalar = any(
        k in kw and kw[k] is not None and not isinstance(kw[k], (str, pd.DataFrame))
        for k in ("home_team_id", "away_team_id", "team_id", "attacking_team_id")
    )
    game_scalar = "game_id" in kw and not isinstance(kw["game_id"], (str, pd.DataFrame))
    if len(tables(kw)) >= 2 or game_scalar:
        out["x-game"] = {**kw, p: as_str(kw[p], ("game_id",))}
    if len(tables(kw)) >= 2 or team_scalar:
        out["x-team"] = {**kw, p: as_str(kw[p], ("team_id",))}
    for label, col in (("2-game", "game_id"), ("2-team", "team_id"), ("2-player", "player_id")):
        t = two_ways(kw[p], col)
        if t is not None:
            out[label] = {**kw, p: t}
    for col in NAN_IDS:
        t = with_nan(kw[p], col)
        if t is not None:
            out["nan-" + col.split("_")[0]] = {**kw, p: t}
    for col in IDS:
        t = with_pd_na(kw[p], col)
        if t is not None:
            out["pdna-" + col.split("_")[0]] = {**kw, p: t}
    for col in IDS:
        t = with_category(kw[p], col)
        if t is not None:
            out["cat-" + col.split("_")[0]] = {**kw, p: t}
    return {label: _paired(v) for label, v in out.items()}


def one_game(kw: dict[str, Any]) -> dict[str, Any] | None:
    """Every table cut to its first game (for the 2g1g check); None when the primary table has no game id."""
    p = primary(kw)
    if p is None or "game_id" not in kw[p].columns:
        return None
    g1 = kw[p]["game_id"].dropna().iloc[0]  # the fixtures hold one id type, so a raw compare cuts them
    keep = (kw[p]["game_id"] == g1).to_numpy()
    out: dict[str, Any] = {}
    for k, v in kw.items():
        if isinstance(v, pd.DataFrame) and "game_id" in v.columns:
            out[k] = v[v["game_id"] == g1].reset_index(drop=True)
        elif isinstance(v, list) and v and isinstance(v[0], pd.DataFrame) and "game_id" in v[0].columns:
            out[k] = [x[x["game_id"] == g1].reset_index(drop=True) for x in v]
        elif isinstance(v, (pd.Series, np.ndarray)) and len(v) == len(keep):
            # a per-action series aligned with the primary table (VAEP scores and concedes): cut with it
            out[k] = v[keep].reset_index(drop=True) if isinstance(v, pd.Series) else v[keep]
        else:
            out[k] = v
    return _paired(out)


def _game1_part(result: Any, g1: Any) -> pd.DataFrame | None:
    if isinstance(result, pd.DataFrame) and "game_id" in result.columns:
        return result[canonical_id_series(result["game_id"]).astype(str) == str(canonical_id(g1))].reset_index(
            drop=True
        )
    return None


# ----------------------------------------------------------------------------------------------------- run
def raise_site(exc: BaseException) -> str:
    tb = traceback.extract_tb(exc.__traceback__)
    ours = [fr for fr in tb if "silly_kicks" in fr.filename.replace("\\", "/")]
    fr = ours[-1] if ours else (tb[-1] if tb else None)
    if fr is None:
        return "?"
    return f"{pathlib.Path(fr.filename).as_posix().split('silly_kicks/')[-1]}:{fr.lineno}"


def _fresh(v: Any) -> Any:
    if isinstance(v, pd.DataFrame):
        return v.copy()
    if isinstance(v, list) and v and all(isinstance(x, pd.DataFrame) for x in v):
        return [x.copy() for x in v]
    return v


def call(fn: Any, kw: dict[str, Any]) -> Any:
    """One call, on copies of every input (a function may mutate its input in place by contract). A warning is not the
    gate's subject (the project's pytest settings turn three kinds into errors), so the call ignores them."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(**{k: _fresh(v) for k, v in kw.items()})


def _live_values(s: pd.Series, name: Any) -> bool:
    """An id column is live with any value; any other column with at least two distinct values."""
    try:
        v = s.dropna()
    except TypeError:
        return True
    if not len(v):
        return False
    if is_id(name):
        return True
    try:
        return v.astype(str).nunique() >= 2
    except TypeError:
        return True


def live(result: Any, kw: dict[str, Any]) -> tuple[bool, str]:
    """G5: an added or changed column, or the returned value, holds a non-trivial value."""
    if result is None:
        return False, "None"
    if isinstance(result, tuple) and result:
        return live(result[0], kw)
    if isinstance(result, list) and result and isinstance(result[0], pd.DataFrame):
        return live(result[0], kw)
    if isinstance(result, pd.DataFrame):
        if result.empty:
            return False, "empty frame"
        p = primary(kw)
        base = kw[p] if p else None
        new = [c for c in result.columns if base is None or c not in base.columns]
        changed = []
        if base is not None and len(base) == len(result):
            for c in result.columns:
                if c in base.columns and not is_id(c) and norm(result[c]) != norm(base[c].reset_index(drop=True)):
                    changed.append(c)
        for c in new + changed or [c for c in result.columns if not is_id(c)]:
            if _live_values(result[c], c):
                return True, f"live column {c}"
        return False, "every new or changed column constant or empty"
    if isinstance(result, pd.Series):
        return _live_values(result, result.name), "series"
    if isinstance(result, np.ndarray):
        return _live_values(pd.Series(result.ravel()), None), "array"
    if isinstance(result, (int, float, np.integer, np.floating)) and not isinstance(result, (bool, np.bool_)):
        return not (isinstance(result, float) and math.isnan(result)), "scalar"
    if isinstance(result, dict):
        return len(result) > 0, "dict"
    return True, type(result).__name__


def _with_names(kw: dict[str, Any], fam: str) -> dict[str, Any]:
    if fam.startswith("atomic"):
        from silly_kicks.atomic.spadl import add_names
    else:
        from silly_kicks.spadl import add_names
    out = dict(kw)
    for k in tables(kw):
        if "type_id" in kw[k].columns and "type_name" not in kw[k].columns:
            out[k] = add_names(kw[k])
    return out


def _with_possession_team(kw: dict[str, Any]) -> dict[str, Any]:
    out = dict(kw)
    for k in tables(kw):
        if "is_ball" in kw[k].columns and "team_in_possession" not in kw[k].columns:
            f = kw[k].copy()
            f["team_in_possession"] = f["team_id"].dropna().iloc[0]  # as the catalogue's add_das case
            out[k] = f
    return out


@dataclasses.dataclass
class Run:
    """The outcome of one entry: ``ran`` (with its cases), ``needs-input``, ``base-raises`` or ``not-exercised``."""

    status: str
    why: str = ""
    cases: dict[str, str] = dataclasses.field(default_factory=dict)
    hidden: tuple[str, ...] = ()


def _as_built(fn: Any, kw: dict[str, Any], fam: str) -> tuple[Any, dict[str, Any]]:
    """The as-built result; a missing name column or possession team is added once, as a caller adds it."""
    fixes: set[str] = set()
    for _ in range(3):
        try:
            return call(fn, kw), kw
        except Exception as exc:
            missing_names = (isinstance(exc, KeyError) and str(exc).strip("'\"") in NAME_COLS) or (
                isinstance(exc, AttributeError) and any(c in str(exc) for c in NAME_COLS)
            )
            if missing_names and "names" not in fixes:
                kw, _ = _with_names(kw, fam), fixes.add("names")
            elif "team_in_possession" in str(exc) and "team" not in fixes:
                kw, _ = _with_possession_team(kw), fixes.add("team")
            else:
                raise
    raise AssertionError("unreachable")


def run_entry(entry: Entry, fn: Any = None, only: tuple[str, ...] = VARIANTS) -> Run:
    """Run one entry as built and under each variant of ``only``."""
    try:
        fn = fn if fn is not None else I.target(entry)
        kw, fam = I.resolve(I.call_shape(entry, fn))
    except I.NeedInput as exc:
        return Run("needs-input", str(exc))
    except Exception as exc:
        return Run("needs-input", f"setup {type(exc).__name__}: {str(exc)[:100]}")
    try:
        ref, kw = _as_built(fn, kw, fam)
    except Exception as exc:
        return Run("base-raises", f"{type(exc).__name__}@{raise_site(exc)}: {str(exc)[:100]}")
    ok, how = live(ref, kw)
    if not ok:
        return Run("not-exercised", how)
    run = Run("ran", how)
    nref = norm(ref)
    run.hidden = tuple(sorted(hidden(nref)))
    if "2g1g" in only and (one := one_game(kw)) is not None:
        try:
            r1 = call(fn, one)
            g1 = kw[primary(kw) or ""]["game_id"].dropna().iloc[0]
            part = _game1_part(ref[0] if isinstance(ref, tuple) else ref, g1)
            if part is not None:
                run.cases["2g1g"] = "=" if norm(part) == norm(r1[0] if isinstance(r1, tuple) else r1) else "D"
        except Exception as exc:
            run.cases["2g1g"] = f"R:{type(exc).__name__}@{raise_site(exc)}"
    for label, vkw in variants(kw, fam).items():
        if label not in only:
            continue
        try:
            got = call(fn, vkw)
        except Exception as exc:
            run.cases[label] = f"R:{type(exc).__name__}@{raise_site(exc)}"
            continue
        if label.startswith(("nan-", "pdna-")):
            run.cases[label] = "="  # no raise: ADR-003
        elif label == "txt":
            run.cases[label] = "=" if _txt_equal(got, ref) else "D"
        else:
            run.cases[label] = "=" if norm(got) == nref else "D"
    return run
