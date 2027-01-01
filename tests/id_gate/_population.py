"""The id gate's population (G1) and its two derived classes (G2).

- A **public module** is a module under ``silly_kicks`` with no dotted part that starts with ``_``. Its public names are
  its ``__all__``, else the names it defines without a leading ``_``.
- A **public callable** is a public name bound to a function, or a method (plain, class or static) of a public class,
  defined in ``silly_kicks``, with no leading ``_``; ``__init__`` counts. ``self`` and ``cls`` are not parameters.
- It **takes a table** when a parameter (not ``*args`` or ``**kwargs``) takes one: its annotation's text (the string,
  else the ``repr``) names ``DataFrame`` or a **table alias** as a whole word; nothing is evaluated. A table alias is
  a module-level name of the library (``if TYPE_CHECKING:`` and other module-level blocks included) bound to a value
  that names ``DataFrame`` or another alias (not in a string), or renaming one in an import. A parameter with no
  annotation takes a table unless its name is on :data:`NON_TABLE_NAMES`. Not seen (none occurs in the library): a
  subclass of ``DataFrame``, an alias built at run time, a string alias.
- One entry per defining object: a re-export is the same entry. A public module that does not import fails loud.
"""

from __future__ import annotations

import ast
import dataclasses
import functools
import importlib
import inspect
import pathlib
import pkgutil
import re
import types
from typing import Any

import silly_kicks

#: The names of the base whose parameters carry no annotation and never hold a table (G1). Shrink-only (rule 3).
NON_TABLE_NAMES: frozenset[str] = frozenset(
    {
        "Y", "Z", "a", "acting_team_id", "alpha", "alpha_z", "attacking_team_id", "attacking_team_id_by_frame", "b",
        "base_strength", "candidates", "clusters", "directory", "frame_id", "game_id", "gammas", "gk_med", "goal_map",
        "groups", "home", "injection", "is_public", "man_advantage", "minutes_remaining", "model", "n_boot",
        "n_domain", "n_intervals", "n_replicates", "nd_med", "negative_subsample", "opponent_team_id", "origin_x",
        "origin_y", "params", "params_for", "path", "period_id", "pitch_control_cache", "placebo_p95", "polygon",
        "providers", "ps", "realistic_abs", "reg_adjust", "region", "rng", "rng_seed", "saturating_abs", "scalar",
        "scalars", "score_diff", "seed", "series", "sizes", "slices", "source_dtype", "target", "target_x",
        "target_y", "team_id", "values", "x", "xt", "y", "y_te", "y_tr", "z",
    }
)  # fmt: skip

_PROVIDER_CONVERTERS = ("convert_to_actions", "convert_to_frames")

#: The packages that read the one text form of an id and refuse another (ADR-155).
STRICT_PACKAGES = tuple(
    f"silly_kicks.{name}"
    for name in "causal coordination corners gk_decision gkdv positioning restdefense territorial_defense".split()
)
#: A function of another package that does the same.
STRICT_FUNCTIONS = ("silly_kicks.bridge.on_pitch_view",)


def is_strict(key: str) -> bool:
    return key in STRICT_FUNCTIONS or key.startswith(tuple(f"{package}." for package in STRICT_PACKAGES))


@dataclasses.dataclass(frozen=True)
class Entry:
    """One public callable that takes a table."""

    key: str
    name: str
    owner: tuple[str, str] | None  # (module, qualname) of the class that holds a method
    kind: str  # function, method, classmethod, staticmethod or init
    module: str
    params: tuple[str, ...]
    required: tuple[str, ...]
    tables: tuple[str, ...]


class PopulationImportError(RuntimeError):
    """A public module does not import, so the population would change in silence (G1, the environment)."""


_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _aliases(sources: list[str], known: frozenset[str] = frozenset({"DataFrame"})) -> frozenset[str]:
    """``known`` and the table aliases that ``sources`` bind (the module docstring's rule), to a fixpoint."""
    assigns = []
    for source in sources:
        stack: list[ast.AST] = list(ast.parse(source).body)
        while stack:
            node = stack.pop()
            if isinstance(node, ast.ImportFrom):
                assigns += [(a.asname, {a.name}) for a in node.names if a.asname]
            elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                used = {getattr(n, "id", None) or getattr(n, "attr", None) for n in ast.walk(node.value)}
                assigns += [(t.id, used) for t in targets if isinstance(t, ast.Name)]
            elif isinstance(node, (ast.stmt, ast.excepthandler)) and not isinstance(node, _SCOPES):
                stack += ast.iter_child_nodes(node)
    found = set(known)
    while new := {name for name, used in assigns if name not in found and used & found}:
        found |= new
    return frozenset(found)


@functools.cache
def library_aliases() -> frozenset[str]:
    """``DataFrame`` and the library's table aliases (``Actions``, ``GameStates``, ...)."""
    root = pathlib.Path(silly_kicks.__file__).parent
    return _aliases([p.read_text(encoding="utf-8") for p in sorted(root.rglob("*.py"))])


def takes_table(
    param: inspect.Parameter, aliases: frozenset[str], non_table_names: frozenset[str] = NON_TABLE_NAMES
) -> bool:
    """G1's rule for one parameter (the module docstring states it)."""
    if param.annotation is inspect.Parameter.empty:
        return param.name not in non_table_names
    text = param.annotation if isinstance(param.annotation, str) else repr(param.annotation)
    return re.search(r"\b(?:" + "|".join(map(re.escape, sorted(aliases))) + r")\b", text) is not None


def _entry(func: Any, owner: tuple[str, str] | None, kind: str, aliases: frozenset[str]) -> Entry | None:
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return None
    params = [
        p
        for p in sig.parameters.values()
        if p.name not in ("self", "cls") and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
    ]
    tables = tuple(p.name for p in params if takes_table(p, aliases))
    if not tables:
        return None
    return Entry(
        key=f"{func.__module__}.{func.__qualname__}",
        name=func.__name__,
        owner=owner,
        kind=kind,
        module=func.__module__,
        params=tuple(p.name for p in params),
        required=tuple(p.name for p in params if p.default is inspect.Parameter.empty),
        tables=tables,
    )


def _callables(obj: Any, root: str) -> list[tuple[Any, tuple[str, str] | None, str]]:
    """The public functions and methods behind one public name: (function, owner class, kind)."""
    if inspect.isfunction(obj):
        return [(obj, None, "function")]
    if not (inspect.isclass(obj) and getattr(obj, "__module__", "").startswith(root)):
        return []
    out = []
    for mname, _ in inspect.getmembers(obj):
        if mname.startswith("_") and mname != "__init__":
            continue
        raw = inspect.getattr_static(obj, mname, None)
        func = raw.__func__ if isinstance(raw, (classmethod, staticmethod)) else raw
        if not inspect.isfunction(func) or not getattr(func, "__module__", "").startswith(root):
            continue
        kind = "method"
        if mname == "__init__":
            kind = "init"
        elif isinstance(raw, (classmethod, staticmethod)):
            kind = type(raw).__name__
        out.append((func, (obj.__module__, obj.__qualname__), kind))
    return out


def _unannotated(func: Any) -> set[str]:
    try:
        ps = inspect.signature(func).parameters.values()
    except (TypeError, ValueError):
        return set()
    return {
        p.name
        for p in ps
        if p.annotation is inspect.Parameter.empty
        and p.name not in ("self", "cls")
        and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
    }


def module_entries(module: types.ModuleType, root: str = "silly_kicks") -> tuple[list[Entry], set[str]]:
    """The entries of one public module, and the names of its public callables' unannotated parameters (the
    self-tests apply the rule to a planted module this way, with the planted module's own aliases)."""
    aliases = library_aliases()
    if root != "silly_kicks":
        aliases = _aliases([inspect.getsource(module)], aliases)
    names = getattr(module, "__all__", None)
    if names is None:
        names = [
            n
            for n, o in vars(module).items()
            if not n.startswith("_") and getattr(o, "__module__", None) == module.__name__
        ]
    entries, unannotated = [], set()
    for name in names:
        for func, owner, kind in _callables(getattr(module, name, None), root):
            unannotated |= _unannotated(func)
            e = _entry(func, owner, kind, aliases)
            if e is not None:
                entries.append(e)
    return entries, unannotated


@dataclasses.dataclass(frozen=True)
class Population:
    entries: tuple[Entry, ...]
    unannotated: frozenset[str]  # every name of a public callable's unannotated parameter (rule 3's name check)


def derive_population() -> Population:
    """Every public callable of ``silly_kicks`` that takes a table, one entry per defining object."""
    failures: list[str] = []
    entries: dict[str, Entry] = {}
    unannotated: set[str] = set()
    for info in pkgutil.walk_packages(silly_kicks.__path__, "silly_kicks.", onerror=failures.append):
        if any(part.startswith("_") for part in info.name.split(".")):
            continue
        try:
            module = importlib.import_module(info.name)
        except Exception as exc:
            failures.append(f"{info.name}: {type(exc).__name__}: {exc}")
            continue
        found, names = module_entries(module)
        unannotated |= names
        for e in found:
            entries.setdefault(e.key, e)
    if failures:
        raise PopulationImportError(
            "public modules that do not import (install the CI test extras `.[kloppy,xgboost,test]`): "
            + "; ".join(failures)
        )
    return Population(tuple(sorted(entries.values(), key=lambda e: e.key)), frozenset(unannotated))


def owner_class(entry: Entry) -> Any:
    """The class that holds a method entry."""
    assert entry.owner is not None, entry.key
    module, qualname = entry.owner
    obj: Any = importlib.import_module(module)
    for part in qualname.split("."):
        obj = getattr(obj, part)
    return obj


def derived_class(entry: Entry) -> str | None:
    """G2's two derived classes: a provider module's callable, or a record (a generated ``__init__``)."""
    if entry.module.startswith("silly_kicks.providers") or (
        entry.name in _PROVIDER_CONVERTERS and entry.module.startswith(("silly_kicks.spadl.", "silly_kicks.tracking."))
    ):
        return "provider"
    if entry.kind == "init":
        cls = owner_class(entry)
        if dataclasses.is_dataclass(cls) and not hasattr(cls, "__post_init__"):
            return "record"
    return None
