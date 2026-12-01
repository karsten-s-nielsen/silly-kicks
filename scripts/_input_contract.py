"""Declared input contracts for research-artifact drivers (Cycle B).

A driver declares WHICH SYMBOLS its numbers depend on, never what those symbols currently contain.
When ``SHOT_ARM_CONFOUNDERS`` gains a column or ``GEOMETRY_VERSION`` bumps, the digest moves without
anyone editing the driver. That is the difference between this and "a human writes a list": the
residual failure mode is "forgot to reference a symbol at all" -- narrow and visible -- rather than
"typed a list that later went stale", which is what a literal declaration would ship.

Deliberately the same shape as ADR-050's ``feature_contract``, because that pattern is already
built, reviewed and trusted here.

KNOWN LIMIT, declared rather than discovered: this catches code drift, not under-declaration. A
driver that never references ``theta`` digests stably forever. Two alternatives were considered and
rejected in the spec (S1.4): deriving the declaration from imports re-creates the caller-sweep blind
spot IN CODE, and a runtime column-coverage check would make the cycle's central mechanism depend on
new per-shard instrumentation rather than a proven pattern. The stated trigger for revisiting is an
invalidation that PR 6 or PR 7 turns up and this mechanism missed.
"""

from __future__ import annotations

import ast
import functools
import hashlib
import json
import pathlib
from collections.abc import Callable, Mapping
from typing import Any

CONTRACT_VERSION = 1


def _canonical(value: Any) -> Any:
    """Reduce ``value`` to a JSON-serializable form with a deterministic ordering.

    Sets are sorted by ``repr`` so iteration order cannot move the digest. Dict KEYS are sorted the
    same way rather than naturally: ``sorted({1: "a", "b": "c"})`` raises
    ``TypeError: '<' not supported between instances of 'str' and 'int'``, and ``covariates`` is
    caller-supplied, so that crash would land at driver-run time rather than at gate time.
    """
    if isinstance(value, dict):
        return {str(k): _canonical(value[k]) for k in sorted(value, key=repr)}
    if isinstance(value, (list, tuple, set, frozenset)):
        items = [_canonical(v) for v in value]
        return sorted(items, key=repr) if isinstance(value, (set, frozenset)) else items
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def contract_digest(parts: dict) -> str:
    """SHA256 over the canonical JSON of everything except the digest itself."""
    body = {k: _canonical(v) for k, v in sorted(parts.items()) if k != "digest"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def declare_inputs(**parts: Any) -> dict:
    """Build a driver's input contract, written into its artifact beside ``run_commit``.

    Every caller must pass ``driver="<script stem>"`` so a committed artifact can be keyed back to
    the driver that produced it.
    """
    out: dict[str, Any] = {"version": CONTRACT_VERSION}
    out.update({k: _canonical(v) for k, v in parts.items()})
    out["digest"] = contract_digest(out)
    return out


# ---- the code a cross-commit stage can run (refit spec 5.9) ------------------------------------------------
#
# A stage with a ``cross_commit_version`` keeps its identity across commits, so the commit no longer stands in for
# its code. ``code_declaration`` puts the code back into the identity, at the grain that matters: the source of
# every repo module the trainer can run, and ``uv.lock`` for the third-party versions. A commit that changes
# neither keeps the identity (the stage's units are reused); one that changes either moves it (no stale reuse).
# This digests CODE, beside the symbol-level declarations above; it does not replace them. The closure is static
# (every import statement, at module and at function level, with each package's ``__init__``), and two gates check
# it against what really runs (tests/scripts/test_cross_commit_identity.py: the trainer's import trace and a toy
# run's), so a module the closure misses fails a gate instead of being reused stale.

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
#: The repo's import roots: the closure follows these and stops at third-party and standard-library imports.
LOCAL_ROOTS = ("scripts", "silly_kicks")


def module_path(name: str) -> str | None:
    """The repo-relative POSIX path of module ``name`` (its ``.py`` file or its package ``__init__.py``), or None
    for a module outside :data:`LOCAL_ROOTS` or one with no source file."""
    parts = name.split(".")
    if not parts or parts[0] not in LOCAL_ROOTS:
        return None
    base = REPO_ROOT.joinpath(*parts)
    for f in (base.with_suffix(".py"), base / "__init__.py"):
        if f.is_file():
            return f.relative_to(REPO_ROOT).as_posix()
    return None


def _module_name(rel: str) -> str:
    stem = rel[: -len(".py")].split("/")
    return ".".join(stem[:-1] if stem[-1] == "__init__" else stem)


def _imports(rel: str) -> set[str]:
    """Every module that file ``rel`` names in an import statement (module or function level; relative imports
    resolved; for ``from M import n`` both M and M.n, since n may be a submodule) and in a literal
    ``importlib.import_module("...")`` call."""
    tree = ast.parse((REPO_ROOT / rel).read_bytes(), filename=rel)
    mod = _module_name(rel)
    package = mod if rel.endswith("/__init__.py") else mod.rpartition(".")[0]
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                anchor = package.split(".")[: len(package.split(".")) - (node.level - 1)]
                base = ".".join([*anchor, *([node.module] if node.module else [])])
            else:
                base = node.module or ""
            out.add(base)
            out.update(f"{base}.{alias.name}" for alias in node.names if alias.name != "*")
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "import_module"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            out.add(node.args[0].value)
    return {m for m in out if m}


@functools.cache
def code_closure(*roots: str) -> tuple[str, ...]:
    """The repo-relative POSIX paths, sorted, of every repo module that modules ``roots`` can run: the transitive
    closure of :func:`_imports`, with the ``__init__`` of every package on each module's path."""
    seen: set[str] = set()
    todo = list(roots)
    while todo:
        parts = todo.pop().split(".")
        for i in range(1, len(parts) + 1):  # importing a.b.c runs a/__init__ and a/b/__init__ first
            rel = module_path(".".join(parts[:i]))
            if rel is not None and rel not in seen:
                seen.add(rel)
                todo.extend(_imports(rel))
    return tuple(sorted(seen))


@functools.cache
def _file_sha(rel: str) -> str:
    """The sha256 of a repo file's bytes with CRLF read as LF: a Windows checkout and a Linux job agree."""
    return hashlib.sha256((REPO_ROOT / rel).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _lock_bytes() -> bytes:
    return (REPO_ROOT / "uv.lock").read_bytes().replace(b"\r\n", b"\n")


@functools.cache
def code_digest(*roots: str) -> str:
    """The sha256 over ``(path, file sha)`` of :func:`code_closure` of ``roots``."""
    h = hashlib.sha256()
    for rel in code_closure(*roots):
        h.update(f"{rel}\0{_file_sha(rel)}\n".encode())
    return h.hexdigest()


@functools.cache
def lock_digest() -> str:
    """The sha256 of ``uv.lock``, CRLF read as LF: the third-party versions a stage's numbers depend on."""
    return hashlib.sha256(_lock_bytes()).hexdigest()


def clear_digest_cache() -> None:
    """Forget the code and lock digests (the closure and the per-file hashes stay): a test seam."""
    code_digest.cache_clear()
    lock_digest.cache_clear()


def code_declaration(module: str) -> Callable[[Mapping[str, Any]], dict]:
    """A ``Stage.declare`` for a cross-commit stage of trainer ``module`` (refit spec 5.9): the digest of every repo
    module the trainer can run and of ``uv.lock``, as a :func:`declare_inputs` contract."""
    driver = module.rpartition(".")[2]

    def declare(_params: Mapping[str, Any]) -> dict:
        return declare_inputs(driver=driver, code=code_digest(module), lock=lock_digest())

    return declare
