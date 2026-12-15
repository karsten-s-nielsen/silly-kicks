"""The DFL codes of the off-pitch mark (ADR-144): each player's coded changes, from the match's own tables.

- Lineup: ``players.is_starter`` (``Player@Starting`` of the match information).
- A ``Substitution`` event: ``Substitution@PlayerIn`` is on from the event's instant; ``Substitution@PlayerOut`` is off.
- A ``Caution`` event whose ``Caution@CardColor`` sends the player off (:data:`SENT_OFF_COLORS`, the colours that the
  released Sportec converter reads as a red card): ``Caution@Player`` is off from its instant.
- The instant of a code is its event's ``(period_id, timestamp)``: the period clock of ``tracking`` (T8).
- An own action: an ``events`` row of the player whose type is not ``Substitution`` or ``Caution``.

The band is :data:`silly_kicks.ingest._on_pitch.TOLERANCE_US` (1 s).
"""

from __future__ import annotations

from collections.abc import Mapping

import pyarrow as pa

from silly_kicks.ingest._on_pitch import Instant, Key, PlayerCodes, codes_from_changes

__all__ = ["SENT_OFF_COLORS", "on_pitch_codes"]

SENT_OFF_COLORS = frozenset({"red", "directRed", "secondYellow"})
"""``Caution@CardColor`` values that send a player off: those that ``spadl.sportec`` reads as a red card."""


def on_pitch_codes(tables: Mapping[str, pa.Table]) -> dict[str, PlayerCodes]:
    """Each player's codes from the ``players``, ``events`` and ``events_dfl`` tables of one match."""
    players = tables["players"]
    lineup = list(
        zip(
            players.column("player_id").to_pylist(),
            players.column("team_id").to_pylist(),
            players.column("is_starter").to_pylist(),
            strict=True,
        )
    )
    events = tables["events"]
    provider = tables["events_dfl"]
    by_key = {
        (e, c): i
        for i, (e, c) in enumerate(
            zip(provider.column("event_id").to_pylist(), provider.column("copy_index").to_pylist(), strict=True)
        )
    }
    p_in = provider.column("Substitution@PlayerIn").to_pylist()
    p_out = provider.column("Substitution@PlayerOut").to_pylist()
    color = provider.column("Caution@CardColor").to_pylist()
    booked = provider.column("Caution@Player").to_pylist()
    changes: list[tuple[str, Instant, bool | None]] = []
    actions: list[tuple[str, Key]] = []
    ts = events.column("timestamp").cast(pa.int64()).to_pylist()
    for event_id, copy_index, period, t, kind, player in zip(
        events.column("event_id").to_pylist(),
        events.column("copy_index").to_pylist(),
        events.column("period_id").to_pylist(),
        ts,
        events.column("type").to_pylist(),
        events.column("player_id").to_pylist(),
        strict=True,
    ):
        i = by_key[(event_id, copy_index)]
        instant = Instant(period, t)
        if kind == "Substitution":
            if p_out[i] is not None:
                changes.append((p_out[i], instant, False))
            if p_in[i] is not None:
                changes.append((p_in[i], instant, True))
        elif kind == "Caution":
            if color[i] in SENT_OFF_COLORS and booked[i] is not None:
                changes.append((booked[i], instant, False))
        elif player is not None:
            actions.append((player, instant.at))
    return codes_from_changes(lineup, changes, actions)
