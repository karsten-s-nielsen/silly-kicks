"""The action-time oracle (refit spec 9): every unit of the staged tracking dataset, its
actions and frames given to ``sync_action_times`` of the old branch (``d6bb375b``, run from its whole checkout outside
the tree, in a process of its own) and of the library. These are optimizations of approved behaviour, so the old
branch's implementation is the oracle; there is no fixture-scale copy of it in the tree.
"""

from __future__ import annotations

from scripts.oracles.tracking_families import refs


def load(ref, ctx) -> tuple:
    """``(unit, actions, frames)``: the unit's actions and frames as staged."""
    from scripts._driver_sources import read_dataset_parquet
    from scripts.train_ghost_gk import _root

    root = _root(ctx)
    return ref.stem, read_dataset_parquet(root / ref.files[1]), read_dataset_parquet(root / ref.files[0])


def new(unit, actions, frames):
    from silly_kicks.tracking import sync_action_times

    return sync_action_times(actions, frames)


__all__ = ["load", "new", "refs"]
