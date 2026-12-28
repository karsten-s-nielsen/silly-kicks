"""The time sources that a trainer names (``TrainerAdapter.time_sources``).

A SkillCorner or DFL action says in ``time_source`` where its time comes from. A trainer names the marks that it learns
from. An action with another mark loses its time here, before the trainer reads it, so one rule holds for it and for an
action that never had a time.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping

import pandas as pd

#: The providers whose actions have the column: SkillCorner, and DFL by the name of its staged files and of its frames.
MARKED_PROVIDERS = frozenset({"skillcorner", "idsse", "sportec"})


def actions_by_mark(actions: pd.DataFrame) -> dict[str, int]:
    """The number of actions by ``time_source``. Empty for a table with no such column."""
    if "time_source" not in actions.columns:
        return {}
    return {str(mark): int(n) for mark, n in actions["time_source"].value_counts().sort_index().items()}


def only_named_times(
    actions: pd.DataFrame, time_sources: Collection[str], *, provider: str
) -> tuple[pd.DataFrame, dict[str, int]]:
    """``actions`` with a missing ``time_seconds`` where the mark is not one of ``time_sources``, and the number of
    actions by mark. An action with no mark keeps its time.

    Raises ``ValueError`` for a SkillCorner or DFL table with no column ``time_source``: no source would be left out."""
    if "time_source" not in actions.columns:
        if provider in MARKED_PROVIDERS:
            raise ValueError(f"the {provider} actions have no column 'time_source': stage the data set again")
        return actions, {}
    marks = actions["time_source"]
    unnamed = marks.notna() & ~marks.isin(list(time_sources))
    return actions.assign(time_seconds=actions["time_seconds"].mask(unnamed)), actions_by_mark(actions)


#: What the unit in work read and left out. A worker does one unit at a time, and the ``counters`` of the stage read
#: this after the unit, as ``train_ghost_gk`` reads its bias sums.
_UNIT: dict[str, dict[str, int]] = {}


def record_unit(by_mark: dict[str, int], left_out: dict[str, int]) -> None:
    """Keep the two counts of one unit for :func:`unit_counts`."""
    _UNIT.clear()
    _UNIT.update(actions_by_time_source=dict(by_mark), rows_left_out=dict(left_out))


def unit_counts() -> dict[str, dict[str, int]]:
    """The counts of the last unit, in the form of a stage's ``counters``."""
    return {name: dict(counts) for name, counts in _UNIT.items()}


def time_source_metrics(
    ctx,
    stage: str,
    time_sources: Collection[str],
    estimated_positions: Mapping[str, str],
    *,
    left_out_key: str = "n_rows_left_out",
) -> dict[str, object]:
    """What a trainer writes into its ``metrics.json``: the marks that it names, what it does with an estimated position
    (``TrainerAdapter.estimated_positions``), the actions by mark, and by cause the rows left out because an action has
    no time. The two counts are sums over the units of ``stage``."""
    from scripts._stages import item_counters

    totals, _unrecorded = item_counters(ctx, stage)
    return {
        "time_sources": list(time_sources),
        "estimated_positions": dict(estimated_positions),
        "n_actions_by_time_source": dict(sorted(totals.get("actions_by_time_source", {}).items())),
        left_out_key: dict(sorted(totals.get("rows_left_out", {}).items())),
    }
