"""The keeper anchor of ADR-035 at ingestion: one check of each period's direction, shared by each tracking adapter.

The provider gives each period's direction (the GS flags, the DFL kickoff side, the SkillCorner side), and the adapter
orients the rows by it (:func:`oriented`); a period with no provider direction keeps its positions as given. Then this
check reads the keepers' median ``x`` over the period's own ``tracking`` rows (first
copies only; no repeat, no official), as the released ``tracking.direction.orient_frames_to_ltr_by_geometry`` does
(ADR-035). In the oriented frame the home team attacks +x, so its keeper sits at negative ``x`` and the away keeper at
positive ``x``. The home keepers decide; in a period with no home keeper row, the away keepers decide. Where the
keeper stands in the half that his team attacks, the period is mirrored: its direction is then the reverse, and each
row of the period is reflected, (x, y) → (0 - x, 0 - y), in each table that holds a position in the period's
direction.

``periods.direction_source`` states the source of each period's direction (:data:`DIRECTION_SOURCES`):

- ``provider``: the provider's direction, checked by a keeper, and the check agrees;
- ``keeper_anchor``: the provider's direction was mirrored, and the anchor corrected it;
- ``provider_unchecked``: the provider's direction, which nothing checked: a period with no keeper row of either
  team, a match with no home player row (the released guard warns or raises for these), period 5 (the shoot-out),
  and a read with no ``tracking`` rows. :func:`count_unchecked` counts these periods for the ``IngestReport``;
- ``keeper_only``: the provider gives no direction, and the keeper check alone gave it (the owner's decision of
  2026-12-12 23:29 EST, option A; it replaces the ADR-010 error at ingestion). The same keeper order holds: the home
  keepers' median, then the away keepers' median;
- null: the provider gives no direction and nothing can check the period (a case of ``provider_unchecked`` above),
  or the keeper check disagrees with the provider's direction and nothing settles it (a GS period whose team-list
  swap test cannot decide; C-402). Its positions are null in each positioned table; :func:`count_unoriented` counts
  these periods.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import numpy as np
import pyarrow as pa

__all__ = [
    "ANCHORED_PERIODS",
    "DIRECTION_SOURCES",
    "anchor_periods",
    "count_unchecked",
    "count_unoriented",
    "keeper_mirrored",
    "oriented",
]

#: The periods that the anchor checks: a shoot-out has no direction to check (ADR-035).
ANCHORED_PERIODS = (1, 2, 3, 4)
#: The domain of ``periods.direction_source``.
DIRECTION_SOURCES = ("provider", "keeper_anchor", "provider_unchecked", "keeper_only")
UNCHECKED = "provider_unchecked"
KEEPER_ONLY = "keeper_only"


def oriented(x: float | None, y: float | None, home_attacks_right: bool | None) -> tuple[float | None, float | None]:
    """A position in the frame where the home team attacks +x: reflected through the centre where the home team plays
    right to left, as given otherwise (also where the provider gives no direction: :func:`anchor_periods` then orients
    the period by its keepers, or makes its positions null).

    Examples:
        >>> oriented(10.0, 2.0, False), oriented(10.0, 2.0, True), oriented(10.0, 2.0, None), oriented(0.0, 0.0, False)
        ((-10.0, -2.0), (10.0, 2.0), (10.0, 2.0), (0.0, 0.0))
    """
    if home_attacks_right is False and x is not None and y is not None:
        return 0.0 - x, 0.0 - y  # a reflection through the centre; 0.0 - 0.0 is 0.0, never -0.0
    return x, y


def count_unchecked(periods: pa.Table) -> int:
    """The periods whose provider direction no keeper checked (``direction_source`` ``provider_unchecked``).

    Examples:
        >>> count_unchecked(pa.table({"direction_source": ["provider", "provider_unchecked", None]}))
        1
    """
    return sum(source == UNCHECKED for source in periods["direction_source"].to_pylist())


def count_unoriented(periods: pa.Table) -> int:
    """The periods with no direction: no provider direction and nothing to check (``home_attacks_right`` null).

    Examples:
        >>> count_unoriented(pa.table({"home_attacks_right": [True, None, False]}))
        1
    """
    return periods["home_attacks_right"].null_count


def _keeper_median_x(period_ids: np.ndarray, is_keeper: np.ndarray, x: np.ndarray, period: int) -> float | None:
    values = x[(period_ids == period) & is_keeper]
    values = values[~np.isnan(values)]  # a null position is skipped, as pandas reads it (the ADR-035 net)
    # The median: the middle value, or the mean of the two middle values; only its sign is read.
    return float(np.median(values)) if values.size else None


def _float_values(column: pa.ChunkedArray) -> np.ndarray:
    return column.to_numpy().astype(np.float64)  # a null is NaN


def _reflected(table: pa.Table, columns: Sequence[str], periods: set[int]) -> pa.Table:
    mask = np.isin(table["period_id"].to_numpy(), sorted(periods))
    for name in columns:
        column = table[name]
        values = _float_values(column)
        nulls = np.isnan(values) if column.null_count else None
        flipped = pa.array(np.where(mask, 0.0 - values, values), type=column.type, mask=nulls)
        table = table.set_column(table.schema.get_field_index(name), table.schema.field(name), flipped)
    return table


def _nulled(table: pa.Table, columns: Sequence[str], periods: set[int]) -> pa.Table:
    mask = np.isin(table["period_id"].to_numpy(), sorted(periods))
    for name in columns:
        column = table[name]
        values = _float_values(column)
        nulls = np.isnan(values) | mask
        table = table.set_column(
            table.schema.get_field_index(name), table.schema.field(name), pa.array(values, type=column.type, mask=nulls)
        )
    return table


def keeper_mirrored(tables: Mapping[str, pa.Table], *, home_team_id: str) -> dict[int, bool | None]:
    """The keeper check of each period of ``tables["periods"]``, read and not applied: ``True`` where the period is
    mirrored against the direction in which ``tracking`` is oriented, ``False`` where the check agrees, ``None`` where
    nothing checks it (period 5, no keeper row of either team, no home player row in the match).

    Examples:
        >>> import pyarrow as pa
        >>> periods = pa.table({"period_id": [1, 2, 5]})
        >>> players = pa.table({"player_id": ["7", "8"], "team_id": ["h", "a"], "is_goalkeeper": [True, True]})
        >>> tracking = pa.table({"period_id": [1, 2], "player_id": ["7", "7"], "x": [-40.0, 40.0]})
        >>> keeper_mirrored({"periods": periods, "players": players, "tracking": tracking}, home_team_id="h")
        {1: False, 2: True, 5: None}
    """
    players, tracking = tables["players"], tables["tracking"]
    roster = players.select(["player_id", "team_id", "is_goalkeeper"]).to_pylist()
    home = [p["player_id"] for p in roster if p["team_id"] == home_team_id]
    home_keepers = [p["player_id"] for p in roster if p["is_goalkeeper"] and p["team_id"] == home_team_id]
    away_keepers = [p["player_id"] for p in roster if p["is_goalkeeper"] and p["team_id"] != home_team_id]
    period_ids = tracking["period_id"].to_numpy()
    player_ids = tracking["player_id"].to_numpy()

    def rows_of(ids: list[str]) -> np.ndarray:
        return np.isin(player_ids, ids) if ids else np.zeros(len(player_ids), bool)

    # A match with no home player row: the released guard raises or warns; here each period stays unchecked.
    home_rows = bool(rows_of(home).any())
    is_home_keeper, is_away_keeper = rows_of(home_keepers), rows_of(away_keepers)
    x = _float_values(tracking["x"])
    verdicts: dict[int, bool | None] = {}
    for period in tables["periods"]["period_id"].to_pylist():
        mirrored = None
        if period in ANCHORED_PERIODS and home_rows:
            home_x = _keeper_median_x(period_ids, is_home_keeper, x, period)
            if home_x is not None:
                mirrored = home_x > 0  # the home keeper in the half that home attacks
            else:
                away_x = _keeper_median_x(period_ids, is_away_keeper, x, period)
                mirrored = None if away_x is None else away_x < 0  # the away keeper in the half that away attacks
        verdicts[period] = mirrored
    return verdicts


def anchor_periods(
    tables: Mapping[str, pa.Table],
    *,
    home_team_id: str,
    positioned: Mapping[str, Sequence[str]],
    unsettled: Iterable[int] = (),
) -> dict[str, pa.Table]:
    """Check each period's provider direction by the home keepers' median ``x``; correct a mirrored period.

    ``tables`` holds ``periods`` (with ``home_attacks_right`` from the provider), ``players`` and ``tracking``, each
    oriented by the provider direction. ``positioned`` names each table and its position columns in the period's
    direction (``tracking``, ``tracking_repeats``, a provider's smoothed rows, ``officials_tracking``, ``events``).
    Returns the tables with ``periods.home_attacks_right`` and ``periods.direction_source`` set, each row of a
    corrected period reflected, and each position of a period with no direction null. A period with no provider
    direction (its rows as given) takes the keepers' direction (``keeper_only``) where the keepers can be read. A
    period in ``unsettled`` has no certain direction: the keeper check disagrees with the provider and nothing settles
    it (the GS team-list swap test cannot decide, C-402); it takes the form of a period with no direction. Pure: the
    input tables are not changed.

    Examples:
        >>> import pyarrow as pa
        >>> periods = pa.table({"period_id": [1, 2], "home_attacks_right": [True, False],
        ...                     "direction_source": pa.array([None, None], pa.string())})
        >>> players = pa.table({"player_id": ["7", "8"], "team_id": ["h", "a"], "is_goalkeeper": [True, True]})
        >>> tracking = pa.table({"period_id": [1, 1, 2, 2], "player_id": ["7", "8", "7", "8"],
        ...                      "x": [-40.0, 40.0, 40.0, -40.0], "y": [1.0, 2.0, 3.0, 4.0]})
        >>> out = anchor_periods({"periods": periods, "players": players, "tracking": tracking},
        ...                      home_team_id="h", positioned={"tracking": ("x", "y")})
        >>> out["periods"].to_pylist()[1]
        {'period_id': 2, 'home_attacks_right': True, 'direction_source': 'keeper_anchor'}
        >>> out["tracking"]["x"].to_pylist()
        [-40.0, 40.0, -40.0, 40.0]
    """
    periods = tables["periods"]
    verdicts = keeper_mirrored(tables, home_team_id=home_team_id)
    no_direction = set(unsettled)
    corrected: set[int] = set()
    unoriented: set[int] = set()
    directions: list[bool | None] = []
    sources: list[str | None] = []
    for period, given in zip(periods["period_id"].to_pylist(), periods["home_attacks_right"].to_pylist(), strict=True):
        mirrored = verdicts.get(period)
        if (given is None and mirrored is None) or period in no_direction:  # no direction, or none that is certain
            unoriented.add(period)
            directions.append(None)
            sources.append(None)
            continue
        if mirrored:
            corrected.add(period)
        if given is None:  # the rows are as given, read as home attacking +x; the keepers alone give the direction
            directions.append(not mirrored)
            sources.append(KEEPER_ONLY)
            continue
        directions.append(not given if mirrored else given)
        sources.append(UNCHECKED if mirrored is None else "keeper_anchor" if mirrored else "provider")
    out = dict(tables)
    schema = periods.schema
    out["periods"] = periods.set_column(
        schema.get_field_index("home_attacks_right"),
        schema.field("home_attacks_right"),
        pa.array(directions, pa.bool_()),
    ).set_column(
        schema.get_field_index("direction_source"), schema.field("direction_source"), pa.array(sources, pa.string())
    )
    for name, columns in positioned.items():
        if corrected:
            out[name] = _reflected(out[name], columns, corrected)
        if unoriented:
            out[name] = _nulled(out[name], columns, unoriented)
    return out
