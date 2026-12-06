"""Reduce-memory architecture guards (rev 3): the categorical combine stays categorical-safe + actually shrinks.

- Task 2b (anti-rot): EVERY ``.groupby`` / ``.pivot_table`` in a reduce module passes ``observed=`` -- under a
  categorical group key the ``observed=`` default flips (pd2 False -> empty groups / pd3 True) and diverges.
  ``observed=True`` is a no-op on object dtype, so the invariant is safe everywhere. A new un-``observed=`` groupby
  fails here. (merge / sort_values / set_index / astype(str) categorical-safety is covered dynamically by the D-5
  byte-identity harness, which drives the full ``build_report`` object-vs-sorted-categorical.)
- Task 5 (reduce-memory guard): a categorical sort key orders by CATEGORY order -- the planted hazard below. (The
  worker combine these guards first covered retired in refit 4.144.0, group E: the stage runner replaced it.)
"""

from __future__ import annotations

import ast
import pathlib
import sys

import pandas as pd
import pytest

pytestmark = pytest.mark.repo_guard

_SCRIPTS = pathlib.Path(__file__).resolve().parents[2] / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))


def _coordination_scripts() -> list[pathlib.Path]:
    # DERIVED population (ADR-056 anti-rot): every coordination script, globbed -- NOT a hand-kept tuple, so a
    # NEW coordination reduce module is auto-gated rather than silently escaping (re-review A RM-IMPL-04).
    return sorted(_SCRIPTS.glob("*coordination*.py"))


def _groupby_pivot_calls(tree: ast.AST):
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"groupby", "pivot_table"}
        ):
            yield node


def _observed_is_true(node: ast.Call) -> bool:
    # assert the VALUE is True, not mere presence: an explicit observed=False must fail (re-review B RM-IMPL-03).
    for kw in node.keywords:
        if kw.arg == "observed":
            return isinstance(kw.value, ast.Constant) and kw.value.value is True
    return False


def test_every_coordination_groupby_pivot_sets_observed_true():
    mods = _coordination_scripts()
    assert len(mods) >= 5, f"derived coordination-script set looks wrong: {[p.name for p in mods]}"
    bad: list[str] = []
    for p in mods:
        for node in _groupby_pivot_calls(ast.parse(p.read_text(encoding="utf-8"))):
            if not _observed_is_true(node):
                bad.append(f"{p.name}:{node.lineno}")
    assert not bad, f"groupby/pivot_table without observed=True (categorical-unsafe under the rev-3 combine): {bad}"


def test_the_observed_gate_can_fail():
    # not vacuous: a MISSING observed= AND an explicit observed=False are both rejected; only =True passes.
    for src in ("x = df.groupby('a').sum()", "x = df.groupby('a', observed=False).sum()"):
        assert not _observed_is_true(next(_groupby_pivot_calls(ast.parse(src))))
    assert _observed_is_true(next(_groupby_pivot_calls(ast.parse("x = df.groupby('a', observed=True).sum()"))))


# --- Task 5 non-groupby categorical-op safety. The ORDER risk for a reduce's `sort_values`/`set_index` on
# a categorical key is that a categorical sorts by CATEGORY order; the plant below proves that hazard is real (the
# categorical identity tests prove the reduces equal main's combine, category order included). The OTHER ops are NOT
# covered by the sort-order invariant: `merge` on categorical keys can reorder even with sorted categories
# (pd 2.3.3), and `astype(str)`/`isin`/`map` are elementwise. All of those -- merge `_window_join:102`,
# astype(str) `_team_key:110`, isin/map -- are backstopped by the byte-identity harness, which runs the ACTUAL op on the
# real reduce object-vs-sorted- categorical and asserts identical output (the merge feeds order-insensitive aggregates,
# so its reorder is benign and that harness confirms it). An AST gate can do none of this -- it can't see a column's
# runtime dtype.


def test_sorted_categories_are_load_bearing_for_sort_order():
    # the invariant above is not cosmetic: a categorical sort key orders by CATEGORY order, not value. Sorted
    # categories match the object order; `union_categoricals`' default append-order would NOT. Plant it:
    # same values, two category orders -> sorted matches the object order, append-order DIVERGES.
    vals = ["skillcorner", "gradientsports", "idsse", "gradientsports", "skillcorner"]
    obj_order = pd.Series(vals).sort_values(kind="mergesort").tolist()
    sorted_cat = pd.Series(vals, dtype=pd.CategoricalDtype(sorted(set(vals)), ordered=False))
    append_cat = pd.Series(vals, dtype=pd.CategoricalDtype(["skillcorner", "gradientsports", "idsse"], ordered=False))
    assert sorted_cat.sort_values(kind="mergesort").tolist() == obj_order  # sorted categories == object order
    assert append_cat.sort_values(kind="mergesort").tolist() != obj_order  # append-order categories DIVERGE (hazard)
