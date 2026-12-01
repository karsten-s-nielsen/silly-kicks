"""Spec 6's mutation test for the Group E read projections (refit 4.144.0;
docs/superpowers/specs/2026-11-23-group-e-map-side-projection-design.md section 6): each declared Tier B column, then
each allowed value of each row predicate, dropped in turn from one read of a `PROJECTIONS` consumer."""

from __future__ import annotations

from collections.abc import Callable, Iterator

import pytest

from scripts import _coordination_projection as cp


def _mutations(reads) -> Iterator[tuple[tuple[str, str], dict]]:
    for table, (rows, columns) in reads.items():
        for c in columns:
            yield (table, c), {**reads, table: (rows, tuple(x for x in columns if x != c))}
        predicate = dict(rows or {})
        for col, allowed in predicate.items():
            for v in allowed:
                fewer = {**predicate, col: tuple(x for x in allowed if x != v)}
                yield (table, f"{col}!={v}"), {**reads, table: (fewer, columns)}


def invisible_drops(consumer: str, run: Callable[[], str], expected: str) -> set[tuple[str, str, str]]:
    """The drops of ``consumer``'s reads that leave ``run()`` equal to ``expected`` -- a read or a consumer that fails
    is a failing oracle. Unmutated, ``run()`` equals ``expected`` (the projection is exact)."""
    assert run() == expected, consumer
    invisible = set()
    for label, mutated in _mutations(cp.PROJECTIONS[consumer]):
        with pytest.MonkeyPatch.context() as mp:
            mp.setitem(cp.PROJECTIONS, consumer, mutated)
            try:
                same = run() == expected
            except Exception:
                same = False
        if same:
            invisible.add((consumer, *label))
    return invisible
