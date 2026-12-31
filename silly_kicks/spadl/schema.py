"""SPADL output schema — plain Python constants.

These constants define the guaranteed output contract of convert_to_actions().
They replace the pandera DataFrameModel that previously served this role.
"""

import dataclasses

SPADL_COLUMNS: dict[str, str] = {
    # An id is text or missing (ADR-155); ``action_id`` and ``period_id`` are numbers.
    "game_id": "object",
    "original_event_id": "object",
    "action_id": "int64",
    "period_id": "int64",
    # PERIOD-RELATIVE: seconds since the start of the period, resets to 0 each period (ADR-017)
    "time_seconds": "float64",
    "team_id": "object",
    "player_id": "object",
    "start_x": "float64",
    "start_y": "float64",
    "end_x": "float64",
    "end_y": "float64",
    "type_id": "int64",
    "result_id": "int64",
    "bodypart_id": "int64",
    # Block-detection columns (TF-51 prereq). Nullable "boolean": True/False on shot/cross rows
    # where the provider encodes a block, pd.NA on non-shot/non-cross rows AND on providers that
    # cannot encode the signal (Opta, SkillCorner). See the block-detection spec.
    "shot_blocked": "boolean",
    "cross_blocked": "boolean",
    # The provider's own "crossed" label (ADR-133). The open-play SPADL type is set by one geometric rule for every
    # provider (spadl.base.classify_deliveries); this keeps the native signal. True/False on open-play
    # pass-class rows and on corner/free-kick rows where the provider labels deliveries (there it equals the
    # type, which the rule does not re-type), pd.NA elsewhere and on providers with no native label (SkillCorner).
    "cross_native": "boolean",
}

SPADL_NAME_COLUMNS: dict[str, str] = {
    "type_name": "object",
    "result_name": "object",
    "bodypart_name": "object",
}

SPADL_CONSTRAINTS: dict[str, tuple[float, float]] = {
    "period_id": (1, 5),
    "time_seconds": (0, float("inf")),
    "start_x": (0, 105.0),
    "start_y": (0, 68.0),
    "end_x": (0, 105.0),
    "end_y": (0, 68.0),
}

KLOPPY_SPADL_COLUMNS: dict[str, str] = SPADL_COLUMNS

SPORTEC_SPADL_COLUMNS: dict[str, str] = {
    **KLOPPY_SPADL_COLUMNS,
    "tackle_winner_player_id": "object",
    "tackle_winner_team_id": "object",
    "tackle_loser_player_id": "object",
    "tackle_loser_team_id": "object",
    "time_source": "object",
}
"""Sportec SPADL output schema: KLOPPY_SPADL_COLUMNS + 4 sportec-specific
qualifier passthrough columns surfacing DFL ``tackle_winner`` /
``tackle_winner_team`` / ``tackle_loser`` / ``tackle_loser_team`` qualifier
values verbatim. NaN on rows where the qualifier is absent in the source;
always NaN on non-tackle rows. See ADR-001 for the contract rationale.
``time_source`` says where the time of a row comes from: ``"event"`` (the DFL
event clock), ``"elastic"`` (the frame that ELASTIC aligns it to, when
:func:`silly_kicks.bridge.to_actions` gets the frames of the match),
``"derived"`` (a dribble between two rows; ADR-147)."""

GRADIENTSPORTS_SPADL_COLUMNS: dict[str, str] = {
    **SPADL_COLUMNS,
    "tackle_winner_player_id": "object",
    "tackle_winner_team_id": "object",
    "tackle_loser_player_id": "object",
    "tackle_loser_team_id": "object",
    "is_synthetic": "bool",
}
"""Gradient Sports (formerly PFF FC) SPADL output schema: SPADL_COLUMNS + 4 tackle-actor passthrough columns. They are
missing on rows where no challenge winner/loser is identifiable (i.e., everywhere except CH events). ``team_id`` /
``player_id`` are missing on the null-actor duel/foul events (OTB+CH challenges, FOUL+FO fouls): the canonical
gameEvents actor is absent there, and ADR-001 forbids a back-fill from the duel/foul qualifiers.

Identifier-conventions rationale (ADR-001) shared with SPORTEC_SPADL_COLUMNS."""


SKILLCORNER_SPADL_COLUMNS: dict[str, str] = {
    **KLOPPY_SPADL_COLUMNS,
    "action_provenance": "object",
    "result_source": "object",
    "time_source": "object",
}
"""SkillCorner SPADL output schema: SPADL_COLUMNS +
``action_provenance`` column (``"native"`` or ``"derived"``) + ``result_source``
(``"native"`` / ``"inferred"`` / ``"stopgap"``: the pass-completion-label tier behind
``result_id``; native = SkillCorner ``pass_outcome``, inferred = ``received==True``,
stopgap = ``same_team_next`` residual. D-S8/G1: only ``native`` trains the GK-completion
model). Derived actions include ``start_type``-based interceptions/recoveries, OBE-enriched
tackles, keeper saves, and synthetic dribbles. See spec §6. ``time_source`` says where the time of a row comes
from: ``"event"`` (the event of the provider), ``"kick"`` (a restart whose kick the detected ball shows),
``"kick_estimated"`` (a corner, a free kick or a throw-in whose kick only the provider's estimate of the ball shows),
``"reception"`` (a restart whose kick is not seen: its time is the limit that the first touch sets), ``"derived"`` (a
dribble between two rows).
A row with no time has none (ADR-146)."""


@dataclasses.dataclass(frozen=True)
class ConversionReport:
    """Audit trail for convert_to_actions().

    Every converter returns this alongside the actions DataFrame, enabling
    callers to detect silent event drops and new event types.

    Attributes:
        provider: Name of the data provider (e.g. "StatsBomb", "Wyscout").
        total_events: Number of input events before conversion.
        total_actions: Number of output SPADL actions produced.
        mapped_counts: Per-type counts of events successfully mapped to SPADL.
        excluded_counts: Per-type counts of events intentionally excluded
            (e.g. "Half Start", "Referee Ball-Drop").
        unrecognized_counts: Per-type counts of events not in the mapped or
            excluded registries.  Keys are provider-specific: ``str`` for
            StatsBomb (event type names), ``int`` for Wyscout (type IDs).

    Example::

        actions, report = statsbomb.convert_to_actions(events, home_team_id=100)
        if report.has_unrecognized:
            logger.warning("Unrecognized events: %s", report.unrecognized_counts)
        logger.info("Converted %d events -> %d actions", report.total_events, report.total_actions)
    """

    provider: str
    total_events: int
    total_actions: int
    mapped_counts: dict[str, int]
    excluded_counts: dict[str, int]
    unrecognized_counts: dict[str, int]

    @property
    def has_unrecognized(self) -> bool:
        """Return True if any unrecognized event types were encountered."""
        return len(self.unrecognized_counts) > 0
