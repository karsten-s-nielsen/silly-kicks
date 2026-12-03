"""Sportec (DFL) DataFrame SPADL converter.

Converts already-normalized DFL event DataFrames (e.g., luxury-lakehouse
``bronze.idsse_events`` shape, Bassek 2025 DFL parse output) to SPADL actions.

Consumers with raw DFL XML files should use ``silly_kicks.spadl.kloppy`` after
``kloppy.sportec.load_event(...)``.

DFL ``event_type`` vocabulary (recognized as input)
---------------------------------------------------

The dispatch consumes the following DFL event_type values (case-sensitive):

================== ======================================================
``event_type``     SPADL mapping
================== ======================================================
``Play``           Pass-class by default; refined by qualifier (see below)
``ShotAtGoal``     ``shot`` / ``shot_freekick`` / ``shot_penalty``
``TacklingGame``   ``tackle``
``Foul``           ``foul`` (with optional ``Caution`` pairing for cards)
``FreeKick``       ``freekick_short`` / ``freekick_crossed``
``Corner``         ``corner_short`` / ``corner_crossed``
``ThrowIn``        ``throw_in``
``GoalKick``       ``goalkick``
================== ======================================================

DFL ``play_goal_keeper_action`` qualifier vocabulary
----------------------------------------------------

For ``Play`` events, the ``play_goal_keeper_action`` qualifier disambiguates
between pass-class and GK-class semantics:

================== ============================== ============================
Qualifier value    SPADL mapping                  Notes
================== ============================== ============================
``""`` (empty)     ``pass`` / ``cross``           Pass-class default
``save``           ``keeper_save``
``claim``          ``keeper_claim``
``punch``          ``keeper_punch``
``pickUp``         ``keeper_pick_up``
``throwOut``       ``keeper_pick_up`` + ``pass``  GK distribution by hand
``punt``           ``keeper_pick_up`` + ``goalkick``  GK distribution by foot
unrecognized       ``non_action`` (filtered)      Defensive
================== ============================== ============================

The ``throwOut`` and ``punt`` rows synthesize TWO SPADL actions per source
event: a ``keeper_pick_up`` representing the GK's reception of the ball,
followed by a ``pass`` (for ``throwOut``) or ``goalkick`` (for ``punt``)
representing the GK's distribution. Action_ids are renumbered dense after
synthesis. ``preserve_native`` columns propagate to both rows.

Bug history
-----------

Pre-1.10.0:

- ``is_pass = et == "Pass"`` silently dropped ALL DFL ``Play`` events
  (the actual pass-class event_type) to ``non_action``. Net effect: all
  IDSSE matches in production lost ALL pass-class events for ~3 release
  cycles. Fixed in 1.10.0 by restructuring the dispatch around
  ``et == "Play"``.
- ``play_goal_keeper_action`` qualifier vocabulary was incomplete (only
  ``save`` / ``claim`` / ``punch`` / ``pickUp``); ``throwOut`` and ``punt``
  silently dropped to ``non_action``. Fixed in 1.10.0 by adding the
  2-action synthesis.

See ``docs/superpowers/specs/2026-04-29-gk-converter-coverage-parity-design.md``
for the full design rationale.

ADR-001: identifier conventions are sacred (silly-kicks 2.0.0)
---------------------------------------------------------------

The converter never overrides ``team_id`` / ``player_id`` from DFL
qualifier columns. Caller-supplied ``team`` / ``player_id`` values
mirror verbatim into the output. DFL ``tackle_winner`` /
``tackle_winner_team`` / ``tackle_loser`` / ``tackle_loser_team``
qualifier values surface via dedicated output columns:

==========================  ============================  ============================
Output column               DFL qualifier source          NaN when
==========================  ============================  ============================
``tackle_winner_player_id`` ``tackle_winner``             qualifier absent OR non-tackle row
``tackle_winner_team_id``   ``tackle_winner_team``        qualifier absent OR non-tackle row
``tackle_loser_player_id``  ``tackle_loser``              qualifier absent OR non-tackle row
``tackle_loser_team_id``    ``tackle_loser_team``         qualifier absent OR non-tackle row
==========================  ============================  ============================

The output schema is :data:`silly_kicks.spadl.SPORTEC_SPADL_COLUMNS`
(extends :data:`silly_kicks.spadl.KLOPPY_SPADL_COLUMNS` with the 4
tackle columns).

Pre-2.0.0 callers relying on the SPADL "tackle.actor = winner" semantic —
specifically those whose upstream-supplied ``team`` / ``player_id``
columns happened to be in the same identifier convention as DFL's
``tackle_winner_team`` / ``tackle_winner`` qualifiers (raw
``DFL-CLU-...`` / ``DFL-OBJ-...``) — restore the prior behavior with the
:func:`silly_kicks.spadl.use_tackle_winner_as_actor` helper:

.. code-block:: python

    from silly_kicks.spadl import sportec, use_tackle_winner_as_actor
    actions, _ = sportec.convert_to_actions(
        events, home_team_id="DFL-CLU-XXX", home_team_start_left=True,
    )
    actions = use_tackle_winner_as_actor(actions)

See ``docs/superpowers/adrs/ADR-001-converter-identifier-conventions.md``
for the contract rationale and audit findings.
"""

import warnings
from collections import Counter
from collections.abc import Mapping

import numpy as np
import pandas as pd

from ..tracking import direction
from . import config as spadlconfig
from .base import (
    _add_dribbles,
    _derive_end_coordinates,
    _native_cross_flag,
    _synthesized_rows,
    classify_deliveries,
    sort_actions_chronologically,
)
from .orientation import PER_PERIOD_ABSOLUTE, to_spadl_ltr, validate_input_convention
from .schema import KLOPPY_SPADL_COLUMNS, SPORTEC_SPADL_COLUMNS, ConversionReport
from .utils import _blocked_flag, _finalize_output, _validate_input_columns, _validate_preserve_native

# ---------------------------------------------------------------------------
# Required input columns (raise ValueError if any are missing)
# ---------------------------------------------------------------------------
EXPECTED_INPUT_COLUMNS: set[str] = {
    "match_id",
    "event_id",
    "event_type",
    "period",
    "timestamp_seconds",
    "player_id",
    "team",
    "x",
    "y",
}

# ---------------------------------------------------------------------------
# DFL event_type -> SPADL action dispatch
# ---------------------------------------------------------------------------
_MAPPED_EVENT_TYPES: frozenset[str] = frozenset(
    {
        # NOTE: "Pass" was in this set pre-1.10.0 but DFL bronze never emits
        # it — the actual pass-class event_type is "Play". Removing "Pass"
        # makes legacy callers' rows surface in unrecognized_counts (loud)
        # rather than silently mapping to non_action.
        "ShotAtGoal",
        "Penalty",  # typed shot_penalty when it carries a nested shot with an outcome (ADR-135)
        "TacklingGame",
        "Foul",
        "FreeKick",
        "Corner",
        "ThrowIn",
        "GoalKick",
        "Play",
        "OtherBallAction",
    }
)

# DFL XML tag aliases: the XML first-child tag name may differ from the
# normalized form used in the dispatch logic below. Callers passing raw
# XML tag names (e.g., lakehouse ingestion) need these aliases resolved
# before the whitelist check. See Bug 3 (3.10.1).
_EVENT_TYPE_ALIASES: dict[str, str] = {
    "CornerKick": "Corner",
}

_EXCLUDED_EVENT_TYPES: frozenset[str] = frozenset(
    {
        "Substitution",
        "Caution",
        "Whistle",
        "Offside",
        "KickOff",
        "OtherBallContact",
        "OtherPlayerAction",
        "Delete",
        "RefereeBall",
        "FairPlay",
        "PlayerOff",
        "PlayerOn",
    }
)

# ---------------------------------------------------------------------------
# Recognized DFL qualifier columns (optional — converter accepts these silently)
# ---------------------------------------------------------------------------
# Sourced from luxury-lakehouse's ``bronze.idsse_events`` schema (the most
# comprehensive normalized DFL shape currently in production). Any subset may
# appear on the input DataFrame; the converter consults a subset of these
# (see ``_CONSULTED_QUALIFIER_COLUMNS``) and silently ignores the rest.
# Unknown columns NOT in this set are also ignored unless listed in
# ``preserve_native``, in which case they pass through to the output.
_RECOGNIZED_QUALIFIER_COLUMNS: frozenset[str] = frozenset(
    {
        # Pass qualifiers
        "pass_direction",
        "pass_free_kick_layup",
        "pass_one_two",
        # Shot qualifiers (DFL has very rich shot annotation)
        "shot_team",
        "shot_player",
        "shot_pressure",
        "shot_inside_box",
        "shot_distance_to_goal",
        "shot_angle_to_goal",
        "shot_type_of_shot",
        "shot_extended_type_of_shot",
        "shot_outcome_type",
        "shot_outcome_current_result",
        "shot_outcome_save_result",
        "shot_outcome_save_evaluation",
        "shot_outcome_save_type",
        "shot_outcome_goal_keeper",
        "shot_outcome_assist",
        "shot_outcome_assist_type",
        "shot_outcome_solo",
        "shot_outcome_goal_zone",
        "shot_outcome_placing",
        "shot_outcome_pitch_marking",
        "shot_outcome_player",
        "shot_outcome_goal_prevented",
        "shot_outcome_location",
        "shot_outcome_blocked_by_own_team",
        "shot_outcome_error",
        "shot_outcome_deflection_keeper",
        "shot_outcome_deflection_player",
        "shot_outcome_assist_contribution",
        "shot_outcome_assist_fouled_player",
        "shot_outcome_ref_decision_evaluation",
        "shot_after_free_kick",
        "shot_assist_action",
        "shot_assist_shot_at_goal",
        "shot_assist_type_shot_at_goal",
        "shot_amount_of_defenders",
        "shot_ball_possession_phase",
        "shot_build_up",
        "shot_chance_evaluation",
        "shot_counter_attack",
        "shot_direct_free_kick_intention",
        "shot_goal_distance_goalkeeper",
        "shot_player_speed",
        "shot_setup_origin",
        "shot_taker_setup",
        "shot_taker_ball_control",
        "shot_significance_evaluation",
        "shot_shot_origin",
        "shot_shot_condition",
        "shot_shot_contribution",
        "shot_shot_assist_fouled_player",
        "shot_sitter_contribution",
        "shot_x_g",
        "shot_rotation",
        "shot_penalty_direction",
        "shot_penalty_execution",
        # Tackle qualifiers
        "tackle_winner",
        "tackle_winner_team",
        "tackle_winner_role",
        "tackle_winner_action",
        "tackle_winner_result",
        "tackle_loser",
        "tackle_loser_team",
        "tackle_loser_role",
        "tackle_type",
        "tackle_possession_change",
        "tackle_goal_keeper_involved",
        "tackle_ball_possession_phase",
        "tackle_dribble_evaluation",
        "tackle_dribbling_side",
        "tackle_dribbling_type",
        # Foul / set-piece anchors
        "foul_team_fouler",
        "foul_fouler",
        "foul_fouled",
        "foul_team_fouled",
        "foul_foul_type",
        "foul_committing_player_action",
        "freekick_team",
        "freekick_decision_timestamp",
        "freekick_execution_mode",
        "corner_team",
        "corner_side",
        "corner_placing",
        "corner_decision_timestamp",
        "corner_rotation",
        "corner_post_marking",
        "corner_target_area",
        "throwin_team",
        "throwin_side",
        "throwin_decision_timestamp",
        "goalkick_team",
        "goalkick_decision_timestamp",
        # Play / general action context
        "play_player",
        "play_team",
        "play_play_origin",
        "play_play_angle",
        "play_recipient",
        "play_ball_possession_phase",
        "play_evaluation",
        "play_goal_keeper_action",
        "play_height",
        "play_distance",
        "play_from_open_play",
        "play_penalty_box",
        "play_flat_cross",
        "play_rotation",
        "play_semi_field",
        "otherball_player",
        "otherball_team",
        "otherball_ball_possession_phase",
        "otherball_defensive_clearance",
        # Lakehouse-prefixed variants (lakehouse uses event_type prefix)
        "other_ball_action_defensive_clearance",
        "other_ball_action_ball_possession_phase",
        "other_ball_action_player",
        "other_ball_action_team",
        "cross_side",
        "cross_goal_keeper",
        "cross_goal_keeper_interference",
        # Cards / discipline
        "caution_player",
        "caution_team",
        "caution_card_color",
        "caution_official_card_color",
        "caution_reason",
        "caution_other_reason",
        "caution_card_rating",
        "caution_official_team",
        "caution_official_person_sent_off",
        "caution_ref_decision_evaluation",
        # Substitution / player flow
        "sub_player_in",
        "sub_player_out",
        "sub_team",
        "sub_playing_position",
        "other_action_player",
        "other_action_team",
        "other_action_player_becomes_goalkeeper",
        "other_action_change_of_captain",
        "other_action_change_contingent_exhausted",
        # Penalty / VAR / chance / specialised
        "penalty_team",
        "penalty_causing_player",
        "penalty_decision_timestamp",
        "penalty_prospective_taker",
        "penalty_fouled_player",
        "penalty_players_in_box",
        "penalty_goalkeeper_behaviour",
        "penalty_goalkeeper_movement",
        "penalty_retaken_penalty",
        "penalty_ref_decision_evaluation",
        "penalty_not_team",
        "penalty_not_causing_player",
        "penalty_not_player_to_be_awarded",
        "penalty_not_reason",
        "penalty_not_ref_decision_evaluation",
        "not_sent_off_player",
        "not_sent_off_team",
        "not_sent_off_reason",
        "not_sent_off_type",
        "not_sent_off_ref_decision_evaluation",
        "chance_player",
        "chance_team",
        "chance_situation",
        "chance_sitter",
        "chance_setup_origin",
        "chance_taker_setup",
        "chance_chance_assist",
        "chance_chance_assist_type",
        "chance_assist_action",
        "chance_counter_attack",
        "chance_prevention_goalkeeper",
        "goaldis_player",
        "goaldis_team",
        "goaldis_reason",
        "goaldis_ref_decision_evaluation",
        "run_player",
        "run_team",
        "spectacular_player",
        "spectacular_team",
        "spectacular_type",
        "possloss_player",
        "possloss_team",
        "possloss_type_of_possession_loss",
        "possloss_possession_loss_origin",
        "sitter_prev_player",
        "sitter_prev_team",
        "sitter_prev_reason",
        "sitter_prev_ref_decision_evaluation",
        "deflection_player",
        "deflection_team",
        "deflection_type",
        "claim_player",
        "claim_team",
        "claim_type",
        "claim_ball_possession_phase",
        "fault_execution_player",
        "fault_execution_team",
        "fault_execution_ball_possession_phase",
        "nutmeg_player",
        "nutmeg_team",
        "nutmeg_affected_player",
        "nutmeg_affected_team",
        "fairplay_player",
        "fairplay_team",
        "fairplay_ball_possession_phase",
        "offside_player",
        "offside_team",
        "delete_reason",
        "var_team_challenged",
        "var_proofed_event",
        "var_referee",
        "var_video_assistant",
        "var_linesman1",
        "var_linesman2",
        "var_refereein_rra",
        "var_opponent_team",
        "var_ref_decision",
        "var_ref_decision_evaluation",
        "var_final_decision",
        "var_timestamp_start_action",
        "var_timestamp_end_action",
        "whistle_game_section",
        "whistle_final_result",
        "whistle_breaking_off",
        # Tracking-derived position fields
        "x_source_position",
        "y_source_position",
        "x_position_from_tracking",
        "y_position_from_tracking",
        "calculated_frame",
        "calculated_timestamp",
        "start_frame",
        "end_frame",
    }
)

# Subset of recognized qualifiers that the converter actually consults to
# refine SPADL action type / result / bodypart. Documented separately so
# downstream consumers can see at a glance which DFL qualifiers actually
# influence the SPADL output (vs which are merely tolerated as input).
_CONSULTED_QUALIFIER_COLUMNS: frozenset[str] = frozenset(
    {
        "play_height",
        "play_flat_cross",
        "freekick_execution_mode",
        "corner_target_area",
        "corner_placing",
        "shot_after_free_kick",
        "shot_outcome_type",
        "penalty_team",
        "penalty_causing_player",
        "tackle_winner",
        "tackle_winner_team",
        "foul_fouler",
        "caution_player",
        "caution_card_color",
        "play_goal_keeper_action",
    }
)


_MIGRATION_3_0_1_MESSAGE_SPORTEC = (
    "silly_kicks.spadl.sportec.convert_to_actions requires explicit per-period "
    "direction info as of silly-kicks 3.0.1. Sportec/DFL bronze events ship "
    "per-period-absolute (teams switch ends after halftime). Pass "
    "`home_team_start_left=True/False` from DFL MatchInformation.xml "
    "(Environment.HomeTeamStartLeftSide), OR pass "
    "`home_attacks_right_per_period={1: bool, 2: bool, ...}` directly. "
    "See ADR-006 erratum + CHANGELOG 3.0.1 for the migration snippet."
)


def _resolve_per_period_flips_sportec(
    *,
    events: pd.DataFrame,
    home_team_start_left: bool | None,
    home_team_start_left_extratime: bool | None,
    home_attacks_right_per_period: Mapping[int, bool] | None,
) -> dict[int, bool]:
    """Resolve the bool-pair-OR-mapping kwargs to a concrete per-period flip dict.

    Mutual exclusion + loud failure on missing-input. Mirrors Gradient Sports
    events-side and tracking-side Sportec API exactly.
    """
    if home_attacks_right_per_period is not None and (
        home_team_start_left is not None or home_team_start_left_extratime is not None
    ):
        raise ValueError(
            "sportec.convert_to_actions: pass home_team_start_left[+_extratime] OR "
            "home_attacks_right_per_period, not both."
        )

    if home_attacks_right_per_period is not None:
        return dict(home_attacks_right_per_period)

    if home_team_start_left is None and home_team_start_left_extratime is not None:
        raise ValueError(
            "sportec.convert_to_actions: home_team_start_left_extratime supplied without "
            "home_team_start_left. ET flag is meaningful only as a refinement of the "
            "regular-time flag."
        )

    if home_team_start_left is None:
        raise ValueError(_MIGRATION_3_0_1_MESSAGE_SPORTEC)

    period_col = "period" if "period" in events.columns else "period_id"
    if period_col in events.columns:
        direction.require_et_direction(
            events[period_col], home_team_start_left_extratime, source="sportec convert_to_actions"
        )

    return direction.home_attacks_right_per_period(
        home_team_start_left=home_team_start_left,
        home_team_start_left_extratime=home_team_start_left_extratime,
    )


def _present(events: pd.DataFrame, col: str) -> pd.Series:
    """True where ``col`` holds a non-empty value (False everywhere when the column is absent).

    Plain ``bool``, never the nullable ``boolean``: the mask indexes numpy arrays, and under pandas 2.1 (the declared
    floor) a nullable mask becomes an object array, which numpy refuses as an index."""
    if col not in events.columns:
        return pd.Series(False, index=events.index)
    return (events[col].notna() & events[col].astype("string").str.len().fillna(0).gt(0)).astype(bool)


def _keep_penalties_with_a_shot(events: pd.DataFrame) -> pd.DataFrame:
    """Keep a DFL ``Penalty`` only when it carries a nested shot with an outcome (ADR-135).

    - A ``Penalty`` with no nested shot (no ``shot_player`` / ``shot_team``) is excluded by name, with no warning.
    - A ``Penalty`` with a nested shot but no ``shot_outcome_type`` cannot be typed: its bronze comes from a parser
      of silly-kicks 4.145.0 or earlier, which did not read the outcome, or the provider file has no outcome tag. It
      is excluded with a ``UserWarning`` that names its event ids and the repair (parse the raw file again with
      ``parse_dfl_events``).
    - A kept ``Penalty`` with an empty ``player_id`` takes the nested shooter (``shot_player``); a non-empty
      ``player_id`` is never overridden (ADR-001).

    Returns ``events`` itself when it has no ``Penalty`` row, else a filtered copy (the input is never mutated).
    """
    is_penalty = events["event_type"].eq("Penalty")
    if not is_penalty.any():
        return events
    nested = _present(events, "shot_player") | _present(events, "shot_team")
    outcome = _present(events, "shot_outcome_type")
    untyped = is_penalty & nested & ~outcome
    if untyped.any():
        ids = events.loc[untyped, "event_id"].astype(str).tolist() if "event_id" in events.columns else []
        warnings.warn(
            f"Sportec: {int(untyped.sum())} Penalty row(s) with a nested shot but no shot_outcome_type excluded "
            f"(event ids {ids}). Either the bronze comes from a parser of silly-kicks 4.145.0 or earlier, which did "
            "not read the nested outcome, or the provider file has no outcome tag. Repair: parse the raw DFL event "
            "file again with parse_dfl_events.",
            UserWarning,
            stacklevel=3,
        )
    kept = events.loc[~is_penalty | (nested & outcome)].copy()
    fill = kept["event_type"].eq("Penalty") & ~_present(kept, "player_id") & _present(kept, "shot_player")
    if fill.any():
        kept.loc[fill, "player_id"] = kept.loc[fill, "shot_player"]
    return kept


def _fill_free_kick_shooter(events: pd.DataFrame) -> pd.DataFrame:
    """A direct free kick holds its shot as a nested ``ShotAtGoal``, and DFL's ``FreeKick`` element names no player:
    a ``FreeKick`` row with a nested shooter (``shot_player``) and an empty ``player_id`` takes it, as a kept
    ``Penalty`` does. A non-empty ``player_id`` is never overridden (ADR-001). Returns ``events`` itself when no row
    needs it, else a filled copy (the input is never mutated)."""
    fill = events["event_type"].eq("FreeKick") & ~_present(events, "player_id") & _present(events, "shot_player")
    if not fill.any():
        return events
    out = events.copy()
    out.loc[fill, "player_id"] = out.loc[fill, "shot_player"]
    return out


def convert_to_actions(
    events: pd.DataFrame,
    home_team_id: str,
    *,
    home_team_start_left: bool | None = None,
    home_team_start_left_extratime: bool | None = None,
    home_attacks_right_per_period: Mapping[int, bool] | None = None,
    preserve_native: list[str] | None = None,
    goalkeeper_ids: set[str] | None = None,
) -> tuple[pd.DataFrame, ConversionReport]:
    """Convert normalized Sportec/DFL event DataFrame to SPADL actions.

    Parameters
    ----------
    events : pd.DataFrame
        Normalized DFL event data with columns per ``EXPECTED_INPUT_COLUMNS``
        plus any subset of optional qualifier columns.
    home_team_id : str
        Identifier of the home team (used to route per-period coord flips for
        canonical SPADL "all-actions-LTR" orientation).
    home_team_start_left : bool or None, default ``None``
        From DFL ``MatchInformation.xml`` (``Environment.HomeTeamStartLeftSide``
        attribute). When True, the home team starts on the left side of the
        pitch in period 1 (its goal is on the left, so it shoots toward the
        right goal). silly-kicks 3.0.1 introduced this kwarg to fix the
        per-period-absolute direction-of-play bug; pass exactly one of
        ``home_team_start_left`` or ``home_attacks_right_per_period``.
    home_team_start_left_extratime : bool or None, default ``None``
        Same flag for ET periods 3/4 (DFL ``HomeTeamStartLeftSideExtraTime``
        equivalent). Required only when the input contains ``period_id`` 3 or 4.
    home_attacks_right_per_period : Mapping[int, bool] or None, default ``None``
        Escape hatch: pass the per-period flip mapping directly (e.g.
        ``{1: True, 2: False}``). Useful for non-canonical period structures
        (futsal halves, friendly-match formats) or when the caller has
        pre-derived the mapping. Pass exactly one of ``home_team_start_left``
        or ``home_attacks_right_per_period``.
    preserve_native : list[str], optional
        Caller-attached columns to preserve through to the output. Synthetic
        dribble rows get NaN in preserved columns.
    goalkeeper_ids : set[str] or None, default ``None``
        Optional set of DFL player_ids known to be goalkeepers. When
        provided, Play events whose ``player_id`` is in this set and which
        have NO explicit ``play_goal_keeper_action`` qualifier are routed
        to the keeper_pick_up + pass 2-action synthesis (matching the
        ``throwOut`` qualifier shape). Use this to surface GK distribution
        events that DFL didn't natively annotate. The qualifier-driven
        mapping (save / claim / punch / pickUp / throwOut / punt) remains
        the primary contract and takes precedence when both signals are
        present. An empty set is equivalent to ``None``.

    Returns
    -------
    actions : pd.DataFrame
        SPADL actions with ``KLOPPY_SPADL_COLUMNS`` schema plus preserved extras.
    report : ConversionReport
        Audit trail with mapped/excluded/unrecognized event-type counts.

    Notes
    -----
    Deliveries follow :func:`silly_kicks.spadl.base.classify_deliveries` and its event-only limits (ADR-133).
    The DFL label (``play_height``, ``play_flat_cross``, the free-kick execution mode and the ADR-127 corner
    discriminator) is kept in ``cross_native``.

    Examples
    --------
    Convert a Sportec/IDSSE bronze events DataFrame to SPADL -- preferred path::

        from silly_kicks.spadl import sportec

        actions, report = sportec.convert_to_actions(
            events,
            home_team_id="DFL-CLU-XXXXX",
            home_team_start_left=True,    # from DFL MatchInformation.xml
            goalkeeper_ids={"DFL-OBJ-..."},  # optional supplementary GK ids
        )
        # report.mapped_counts gives per-event-type counts; output schema is
        # SPORTEC_SPADL_COLUMNS (KLOPPY_SPADL_COLUMNS + 4 tackle qualifier columns).

    Same conversion via the explicit-mapping escape hatch::

        actions, report = sportec.convert_to_actions(
            events,
            home_team_id="DFL-CLU-XXXXX",
            home_attacks_right_per_period={1: False, 2: True},
        )
    """
    _validate_input_columns(events, EXPECTED_INPUT_COLUMNS, provider="Sportec")
    _validate_preserve_native(events, preserve_native, provider="Sportec", schema=KLOPPY_SPADL_COLUMNS)

    # Normalize DFL XML tag aliases before dispatch (e.g. "CornerKick" → "Corner").
    if events["event_type"].isin(_EVENT_TYPE_ALIASES).any():
        events = events.copy()
        events["event_type"] = events["event_type"].replace(_EVENT_TYPE_ALIASES)

    event_type_counts = Counter(events["event_type"])
    n_events = sum(event_type_counts.values())
    n_penalties = int(events["event_type"].eq("Penalty").sum())
    events = _keep_penalties_with_a_shot(events)
    # a Penalty the filter drops is no action: the report counts it as excluded, not as mapped
    n_penalties_excluded = n_penalties - int(events["event_type"].eq("Penalty").sum())
    if n_penalties_excluded:
        event_type_counts["Penalty"] -= n_penalties_excluded
        event_type_counts += Counter()  # drops a zero count
    events = _fill_free_kick_shooter(events)

    # PR-S23 / silly-kicks 3.0.1: native Sportec/DFL bronze events ship
    # PER_PERIOD_ABSOLUTE (teams switch ends after halftime; verified
    # empirically via lakehouse SK3-MIG probe). The kloppy gateway path
    # (silly_kicks.spadl.kloppy) remains ABSOLUTE_FRAME_HOME_RIGHT --
    # kloppy normalises via Orientation.HOME_AWAY upstream. See ADR-006
    # erratum.
    flips = _resolve_per_period_flips_sportec(
        events=events,
        home_team_start_left=home_team_start_left,
        home_team_start_left_extratime=home_team_start_left_extratime,
        home_attacks_right_per_period=home_attacks_right_per_period,
    )

    # Convention sanity check: declared PER_PERIOD_ABSOLUTE; validator
    # surfaces upstream loader regressions (e.g. caller accidentally feeds
    # absolute-frame data). Strict mode under SILLY_KICKS_ASSERT_INVARIANTS=1.
    _detector_input = events.assign(
        _sk_match_id=events["match_id"] if "match_id" in events.columns else 0,
        # a kept Penalty carries its shot; a direct free kick's shot is nested in its FreeKick event
        _sk_is_shot=events["event_type"].isin(("ShotAtGoal", "Penalty"))
        | (events["event_type"].eq("FreeKick") & _present(events, "shot_outcome_type")),
    )
    _x_col = "x_source_position" if "x_source_position" in events.columns else "x_position_from_tracking"
    _period_col = "period" if "period" in events.columns else "period_id"
    if _x_col in events.columns and "team" in events.columns and _period_col in events.columns:
        validate_input_convention(
            _detector_input,
            declared=PER_PERIOD_ABSOLUTE,
            match_col="_sk_match_id",
            x_col=_x_col,
            team_col="team",
            period_col=_period_col,
            is_shot_col="_sk_is_shot",
            x_max=105.0,
        )

    raw_actions = _build_raw_actions(events, preserve_native, goalkeeper_ids=goalkeeper_ids)

    # Chronological-action_id invariant: sort the raw actions into
    # (game_id, period_id, time_seconds) order at the TOP of the frame -- before
    # any positional (.shift()-based) derivation (_derive_end_coordinates /
    # _add_dribbles) -- so action_id becomes a chronological index and every
    # time-neighbour lookup resolves the true neighbour. Native DFL bronze can
    # ship events out of time order (a genuine ..., 28.806, 26.370 inversion in
    # the IDSSE slice). Empty frame passes through unchanged. See
    # sort_actions_chronologically in .base.
    raw_actions = sort_actions_chronologically(raw_actions)

    if len(raw_actions) > 0:
        actions = _derive_end_coordinates(raw_actions)
        actions = to_spadl_ltr(
            actions,
            input_convention=PER_PERIOD_ABSOLUTE,
            home_team_id=home_team_id,
            home_attacks_right_per_period=flips,
        )
        # One delivery rule for every provider (ADR-133): play_height / play_flat_cross and the ADR-127 corner
        # discriminator move to cross_native; the SPADL type comes from the geometry.
        actions["cross_native"] = _native_cross_flag(actions["type_id"])
        actions.loc[_synthesized_rows(actions), "cross_native"] = pd.NA  # a synthesized GK row has no DFL label
        actions = classify_deliveries(actions)
        actions["time_source"] = "event"  # the provider's event clock (ADR-135)
        actions["action_id"] = range(len(actions))
        actions = _add_dribbles(actions)

        # Clamp coords to SPADL pitch frame (consistent with 1.6.0 kloppy converter).
        actions["start_x"] = actions["start_x"].clip(0, spadlconfig.field_length)
        actions["start_y"] = actions["start_y"].clip(0, spadlconfig.field_width)
        actions["end_x"] = actions["end_x"].clip(0, spadlconfig.field_length)
        actions["end_y"] = actions["end_y"].clip(0, spadlconfig.field_width)
    else:
        actions = raw_actions

    if "time_source" not in actions.columns:
        actions["time_source"] = "event"  # the empty-input path (ADR-135)
    extras = list(preserve_native) if preserve_native else None
    actions = _finalize_output(actions, schema=SPORTEC_SPADL_COLUMNS, extra_columns=extras)

    mapped_counts: dict[str, int] = {}
    excluded_counts: dict[str, int] = {}
    unrecognized_counts: dict[str, int] = {}
    for et, count in event_type_counts.items():
        label = str(et)
        if et in _MAPPED_EVENT_TYPES:
            mapped_counts[label] = count
        elif et in _EXCLUDED_EVENT_TYPES:
            excluded_counts[label] = count
        else:
            unrecognized_counts[label] = count
    if n_penalties_excluded:
        excluded_counts["Penalty"] = excluded_counts.get("Penalty", 0) + n_penalties_excluded
    if unrecognized_counts:
        warnings.warn(
            f"Sportec: {sum(unrecognized_counts.values())} unrecognized event types "
            f"dropped: {dict(unrecognized_counts)}",
            stacklevel=2,
        )
    report = ConversionReport(
        provider="Sportec",
        total_events=n_events,
        total_actions=len(actions),
        mapped_counts=mapped_counts,
        excluded_counts=excluded_counts,
        unrecognized_counts=unrecognized_counts,
    )
    return actions, report


def _empty_raw_actions(preserve_native: list[str] | None, events: pd.DataFrame) -> pd.DataFrame:
    """Return an empty DataFrame with the canonical SPADL schema plus extras."""
    cols = {col: pd.Series(dtype=dtype) for col, dtype in SPORTEC_SPADL_COLUMNS.items()}
    if preserve_native:
        for col in preserve_native:
            cols[col] = pd.Series(dtype=events[col].dtype if col in events.columns else "object")
    return pd.DataFrame(cols)


def _find_caution_pairs(
    events: pd.DataFrame,
    rows: pd.DataFrame,
    is_foul: np.ndarray,
) -> dict[int, str]:
    """Find Foul rows paired with subsequent Caution rows (same fouler, ≤ 3s)."""
    pairs: dict[int, str] = {}
    if "caution_card_color" not in events.columns:
        return pairs
    foul_indices = np.where(is_foul)[0]
    # int(): np.where yields np.intp, and `pairs` is a dict[int, str]. Casting at the loop
    # boundary keeps every downstream use (dict key, .iloc) plainly typed.
    for idx in (int(_i) for _i in foul_indices):
        foul_row = rows.iloc[idx]
        candidates = events[
            (events["event_type"] == "Caution")
            & (events["period"] == foul_row["period"])
            & (events["timestamp_seconds"] >= foul_row["timestamp_seconds"])
            & (events["timestamp_seconds"] <= foul_row["timestamp_seconds"] + 3.0)
        ]
        if candidates.empty:
            continue
        foul_fouler = rows.get("foul_fouler", pd.Series([None])).iloc[idx] if "foul_fouler" in rows.columns else None
        if foul_fouler is not None and not pd.isna(foul_fouler) and "caution_player" in candidates.columns:
            matched = candidates[candidates["caution_player"] == foul_fouler]
        else:
            matched = candidates[candidates["player_id"] == foul_row["player_id"]]
        if not matched.empty:
            pairs[idx] = str(matched["caution_card_color"].iloc[0])
    return pairs


_SUCCESS_EVAL: tuple[str, str] = ("successfullyCompleted", "successful")
# Everything we expect on a DFL pass/set-piece Evaluation; anything else is surfaced by the warn.
_KNOWN_EVAL: frozenset[str] = frozenset(_SUCCESS_EVAL) | {"unsuccessful", ""}


def _extract_play_eval(df: pd.DataFrame) -> np.ndarray:
    """Normalize the optional DFL ``play_evaluation`` column to a clean str array.

    Absent column / NaN / null -> ``""`` so a missing column never mass-fails non-DFL sportec-like
    data. Single source of the extraction both completion sites share (no per-site ``fillna`` drift).
    """
    if "play_evaluation" in df.columns:
        return df["play_evaluation"].fillna("").astype(str).to_numpy()
    return np.full(len(df), "", dtype=object)


def _play_evaluation_is_fail(play_eval: np.ndarray) -> np.ndarray:
    """Success-allowlist completion: non-empty, non-success DFL Evaluation -> fail (kloppy-aligned).

    Empty / absent / null -> not-fail (the conservative success default). Any unseen reason-coded
    failure token (e.g. ``unsuccessfulBecauseOfFoul``) -> fail by construction. Exact camelCase match
    (DFL is consistent camelCase; a case-variant fails+warns by design -- deliberately NOT
    ``.str.lower()`` like sibling qualifiers). Mirrors kloppy ``sportec/deserializer.py`` (the
    reference DFL parser): ``Evaluation in {successfullyCompleted, successful}`` is the success set.
    """
    return (play_eval != "") & ~np.isin(play_eval, _SUCCESS_EVAL)


def _warn_unexpected_play_eval(play_eval: np.ndarray) -> None:
    """Surface any token that is neither a known success nor the known ``unsuccessful`` failure.

    Makes a genuinely-new or benign DFL token visible (so it can be added to ``_SUCCESS_EVAL``)
    instead of silently classified as fail. Called at BOTH completion sites over each site's relevant
    rows -- punt-Play synth parents are excluded from ``is_pass``, so one warn cannot cover both.
    """
    unexpected = set(np.unique(play_eval)) - _KNOWN_EVAL
    if unexpected:
        warnings.warn(
            f"sportec: unexpected play_evaluation token(s) {sorted(unexpected)} treated as fail "
            f"(not in the success allowlist {_SUCCESS_EVAL}); verify against the DFL spec.",
            stacklevel=2,
        )


def _build_raw_actions(
    events: pd.DataFrame,
    preserve_native: list[str] | None,
    *,
    goalkeeper_ids: set[str] | None = None,
) -> pd.DataFrame:
    """Build raw SPADL actions DataFrame from DFL event rows.

    For each row, dispatches on ``event_type`` to determine SPADL
    type/result/bodypart. Drops rows whose ``event_type`` is in
    ``_EXCLUDED_EVENT_TYPES`` or not in ``_MAPPED_EVENT_TYPES``.
    Direction-of-play flipping happens later in ``convert_to_actions``;
    this function emits source-orientation coords.
    """
    mask = events["event_type"].isin(_MAPPED_EVENT_TYPES)
    rows = events.loc[mask].copy().reset_index(drop=True)
    n = len(rows)

    if n == 0:
        return _empty_raw_actions(preserve_native, events)

    type_ids = np.zeros(n, dtype=np.int64)
    result_ids = np.zeros(n, dtype=np.int64)
    bodypart_ids = np.full(n, spadlconfig.bodypart_id["foot"], dtype=np.int64)

    et = rows["event_type"].to_numpy()

    def _opt(col: str, default):
        """Return rows[col] if present, else a Series of `default` of length n."""
        if col in rows.columns:
            return rows[col]
        return pd.Series([default] * n, index=rows.index)

    # --- DFL "Play" events: pass-class by default; GK action when qualifier present ---
    # DFL bronze never emits "Pass" — the event_type for pass-class events is "Play".
    # Pre-1.10.0 the dispatch checked et == "Pass", silently dropping every IDSSE
    # pass to non_action. Post-1.10.0:
    #   - Play with empty/null qualifier   → pass-class (pass / cross / head bodypart)
    #   - Play with save/claim/punch/pickUp → keeper_save / keeper_claim / keeper_punch / keeper_pick_up
    #   - Play with throwOut → keeper_pick_up + synthesized "pass"  (distribution by hand)
    #   - Play with punt → keeper_pick_up + synthesized "goalkick"  (distribution by foot)
    #   - Play with unrecognized non-empty qualifier → non_action (defensive)
    is_play = et == "Play"
    play_gk = _opt("play_goal_keeper_action", "").fillna("").astype(str).to_numpy()
    play_gk_save = is_play & (play_gk == "save")
    play_gk_claim = is_play & (play_gk == "claim")
    play_gk_punch = is_play & (play_gk == "punch")
    play_gk_pickup = is_play & (play_gk == "pickUp")
    play_gk_throwout = is_play & (play_gk == "throwOut")
    play_gk_punt = is_play & (play_gk == "punt")
    play_gk_distribution = play_gk_throwout | play_gk_punt
    is_play_known_qualifier = play_gk_save | play_gk_claim | play_gk_punch | play_gk_pickup | play_gk_distribution

    # Supplementary signal: when goalkeeper_ids is provided, Play events
    # with player_id in the set AND no native GK qualifier route to the
    # keeper_pick_up + pass synthesis. The qualifier-driven path takes
    # precedence (no overlap by construction — supplementary fires only
    # when play_gk == "").
    play_gk_supplementary = np.zeros(n, dtype=bool)
    if goalkeeper_ids:
        gk_str_set = {str(g) for g in goalkeeper_ids}
        is_known_gk_player = rows["player_id"].astype(str).isin(gk_str_set).to_numpy()
        play_gk_supplementary = is_play & (play_gk == "") & is_known_gk_player

    is_play_gk_any = is_play_known_qualifier | play_gk_supplementary

    # Pass-class: Play with empty qualifier AND not in supplementary path.
    is_pass = is_play & (play_gk == "") & ~play_gk_supplementary
    is_cross_by_height = is_pass & _opt("play_height", None).eq("cross").to_numpy()
    # DFL bronze emits play_flat_cross as the native string "true"/"false" (NOT a bool).
    # .astype(bool) maps any non-empty string — including "false" — to True, which would
    # mislabel ~99% of passes as crosses. Parse the string explicitly, matching the
    # shot_after_free_kick / *_defensive_clearance siblings below. str(True).lower()=="true"
    # so this also handles a native-bool column correctly.
    is_cross_by_flag = is_pass & _opt("play_flat_cross", "").fillna("").astype(str).str.lower().eq("true").to_numpy()
    is_cross = is_cross_by_height | is_cross_by_flag
    is_pass_plain = is_pass & ~is_cross
    type_ids[is_pass_plain] = spadlconfig.actiontype_id["pass"]
    type_ids[is_cross] = spadlconfig.actiontype_id["cross"]
    result_ids[is_pass] = spadlconfig.result_id["success"]

    # Pass head bodypart
    is_head = is_pass & _opt("play_height", None).eq("head").to_numpy()
    bodypart_ids[is_head] = spadlconfig.bodypart_id["head"]

    # --- Set pieces ---
    # A direct free kick's shot is nested in its FreeKick event (`<FreeKick><ShotAtGoal AfterFreeKick="true">`): the row
    # carries the shot's player and outcome, and it is a shot (below), never a completed free-kick pass.
    fk_nested = (et == "FreeKick") & (_present(rows, "shot_player") | _present(rows, "shot_team")).to_numpy()
    is_fk_shot = fk_nested & _present(rows, "shot_outcome_type").to_numpy()
    untyped = fk_nested & ~is_fk_shot
    if untyped.any():
        ids = rows["event_id"].astype(str).to_numpy()[untyped].tolist() if "event_id" in rows.columns else []
        warnings.warn(
            f"Sportec: {int(untyped.sum())} FreeKick row(s) with a nested shot but no shot_outcome_type stay free "
            f"kicks (event ids {ids}): the bronze comes from a parser of silly-kicks 4.145.0 or earlier, which did not "
            "read a free kick's shot outcome. Parse the raw file again with parse_dfl_events.",
            stacklevel=2,
        )
    is_freekick = (et == "FreeKick") & ~is_fk_shot
    fk_exec = _opt("freekick_execution_mode", "").fillna("").to_numpy()
    is_fk_crossed = is_freekick & np.isin(fk_exec, ["cross", "long", "longBall", "highPass"])
    type_ids[is_freekick & ~is_fk_crossed] = spadlconfig.actiontype_id["freekick_short"]
    type_ids[is_fk_crossed] = spadlconfig.actiontype_id["freekick_crossed"]
    result_ids[is_freekick] = spadlconfig.result_id["success"]

    is_corner = et == "Corner"
    corner_target = _opt("corner_target_area", "").fillna("").to_numpy()
    corner_placing = _opt("corner_placing", "").fillna("").to_numpy()
    corner_height = _opt("play_height", "").fillna("").to_numpy()
    # A corner is CROSSED when delivered aerially into the box, else corner_short. The primary
    # discriminator is the DFL ``play_height`` qualifier on the corner's Play: on CornerKick events it
    # takes {high, flat} (distinct from the {cross, head} vocabulary it carries on open-play passes).
    # Measured across the 7 IDSSE matches (57 corners): play_height=="high" ⟺ corner_target_area in
    # {center, nearPost, farPost, centerOutsideBox, outOfPlay} (53 crossed); play_height=="flat" ⟺
    # corner_target_area=="short" (4 short) -- a clean partition. The older
    # {box, penaltyBox, sixYardBox}/{aerial, high} tokens matched NO real DFL value (they came from a
    # self-referential unit fixture), so every DFL corner was silently mistyped corner_short; they are
    # kept in the union only for backward-compatibility with any pre-normalized bronze input.
    is_corner_crossed = is_corner & (
        (corner_height == "high")
        | np.isin(corner_target, ["box", "penaltyBox", "sixYardBox"])
        | np.isin(corner_placing, ["aerial", "high"])
    )
    type_ids[is_corner & ~is_corner_crossed] = spadlconfig.actiontype_id["corner_short"]
    type_ids[is_corner_crossed] = spadlconfig.actiontype_id["corner_crossed"]
    result_ids[is_corner] = spadlconfig.result_id["success"]

    is_throwin = et == "ThrowIn"
    type_ids[is_throwin] = spadlconfig.actiontype_id["throw_in"]
    bodypart_ids[is_throwin] = spadlconfig.bodypart_id["other"]
    result_ids[is_throwin] = spadlconfig.result_id["success"]

    is_goalkick = et == "GoalKick"
    type_ids[is_goalkick] = spadlconfig.actiontype_id["goalkick"]
    result_ids[is_goalkick] = spadlconfig.result_id["success"]

    # Pass-class + set-piece completion from the native DFL `play_evaluation` (carried on Play AND on
    # GoalKick/FreeKick/Corner/ThrowIn via their nested Play). Success-ALLOWLIST (kloppy-aligned, 4.21.3):
    # `fail` iff the Evaluation is non-empty AND not in {successfullyCompleted, successful} -- so any
    # unseen reason-coded failure token (e.g. `unsuccessfulBecauseOfFoul`) fails by construction, while
    # empty/absent/NULL stays success (conservative; never mass-fails a missing column). Byte-identical
    # on observed DFL data (the only non-success token across the 7 IDSSE matches is `unsuccessful`).
    play_eval = _extract_play_eval(rows)
    is_pass_or_setpiece = is_pass | is_freekick | is_corner | is_throwin | is_goalkick
    result_ids[is_pass_or_setpiece & _play_evaluation_is_fail(play_eval)] = spadlconfig.result_id["fail"]
    _warn_unexpected_play_eval(play_eval[is_pass_or_setpiece])

    # --- Shot ---
    # A Penalty that reaches here carries a nested shot with an outcome (_keep_penalties_with_a_shot); its
    # penalty_team makes it shot_penalty below.
    is_shot = (et == "ShotAtGoal") | (et == "Penalty") | is_fk_shot
    after_fk = _opt("shot_after_free_kick", "").fillna("").astype(str).str.lower().eq("true").to_numpy()
    has_penalty = (_opt("penalty_team", None).notna() | _opt("penalty_causing_player", None).notna()).to_numpy()
    is_shot_penalty = is_shot & has_penalty
    is_shot_freekick = is_shot & (after_fk | is_fk_shot) & ~is_shot_penalty
    is_shot_plain = is_shot & ~is_shot_penalty & ~is_shot_freekick
    # Shot head bodypart: DFL's TypeOfShot names a header ("head"); every other shot keeps the default foot.
    is_shot_head = is_shot & _opt("shot_type_of_shot", "").fillna("").astype(str).eq("head").to_numpy()
    bodypart_ids[is_shot_head] = spadlconfig.bodypart_id["head"]
    type_ids[is_shot_plain] = spadlconfig.actiontype_id["shot"]
    type_ids[is_shot_freekick] = spadlconfig.actiontype_id["shot_freekick"]
    type_ids[is_shot_penalty] = spadlconfig.actiontype_id["shot_penalty"]

    shot_outcome = _opt("shot_outcome_type", "").fillna("").astype(str).to_numpy()
    # DFL/IDSSE uses "successful" for goals; legacy format uses "goal".
    is_goal = is_shot & np.isin(shot_outcome, ["goal", "successful"])
    is_owngoal = is_shot & (shot_outcome == "ownGoal")
    result_ids[is_shot] = spadlconfig.result_id["fail"]
    result_ids[is_goal] = spadlconfig.result_id["success"]
    # Owngoals: emit as bad_touch + result=owngoal per existing converter precedent.
    type_ids[is_owngoal] = spadlconfig.actiontype_id["bad_touch"]
    result_ids[is_owngoal] = spadlconfig.result_id["owngoal"]

    # --- TacklingGame ---
    # Per ADR-001: caller's team / player_id mirror verbatim; the converter
    # never overrides them from DFL qualifier columns. Winner / loser ids
    # surface as dedicated tackle_*_player_id / tackle_*_team_id output
    # columns below. Callers wanting the SPADL-canonical "actor = winner"
    # semantic apply silly_kicks.spadl.use_tackle_winner_as_actor() post-conversion.
    is_tackle = et == "TacklingGame"
    type_ids[is_tackle] = spadlconfig.actiontype_id["tackle"]
    result_ids[is_tackle] = spadlconfig.result_id["success"]

    # --- Foul (with Caution pairing for card upgrade) ---
    is_foul = et == "Foul"
    type_ids[is_foul] = spadlconfig.actiontype_id["foul"]
    result_ids[is_foul] = spadlconfig.result_id["fail"]

    if is_foul.any():
        pairs = _find_caution_pairs(events, rows, is_foul)
        for idx, paired_color in pairs.items():
            if paired_color == "yellow":
                result_ids[idx] = spadlconfig.result_id["yellow_card"]
            elif paired_color == "secondYellow":
                result_ids[idx] = spadlconfig.result_id["red_card"]
            elif paired_color in ("red", "directRed"):
                result_ids[idx] = spadlconfig.result_id["red_card"]

    # --- GK action assignment (Play events with recognized qualifier) ---
    # is_play / play_gk / play_gk_* masks computed in the consolidated Play
    # dispatch block above. Distribution rows (throwOut/punt) and the
    # supplementary path get keeper_pick_up here; the synthesis helper
    # below adds their second half (pass / goalkick).
    type_ids[play_gk_save] = spadlconfig.actiontype_id["keeper_save"]
    type_ids[play_gk_claim] = spadlconfig.actiontype_id["keeper_claim"]
    type_ids[play_gk_punch] = spadlconfig.actiontype_id["keeper_punch"]
    type_ids[play_gk_pickup] = spadlconfig.actiontype_id["keeper_pick_up"]
    type_ids[play_gk_distribution] = spadlconfig.actiontype_id["keeper_pick_up"]
    type_ids[play_gk_supplementary] = spadlconfig.actiontype_id["keeper_pick_up"]
    bodypart_ids[is_play_gk_any] = spadlconfig.bodypart_id["other"]
    result_ids[is_play_gk_any] = spadlconfig.result_id["success"]

    # Play events with UNRECOGNIZED non-empty qualifier value → non_action
    # (defensive: avoids silently emitting pass for future qualifier values
    # we haven't analyzed). Empty-qualifier rows are pass-class above.
    is_play_unrecognized_gk = is_play & (play_gk != "") & ~is_play_known_qualifier
    type_ids[is_play_unrecognized_gk] = spadlconfig.actiontype_id["non_action"]

    # --- OtherBallAction (DFL XML tag) ---
    # DefensiveClearance=true → clearance; otherwise → non_action (preserves
    # the event in the action stream for VAEP game-state context).
    # Column name varies by caller: "otherball_defensive_clearance" (recognized
    # qualifier list) or "other_ball_action_defensive_clearance" (lakehouse).
    is_other_ball = et == "OtherBallAction"
    _dc_short = _opt("otherball_defensive_clearance", "").fillna("").astype(str).str.lower().eq("true").to_numpy()
    _dc_long = (
        _opt("other_ball_action_defensive_clearance", "").fillna("").astype(str).str.lower().eq("true").to_numpy()
    )
    is_other_ball_clearance = is_other_ball & (_dc_short | _dc_long)
    type_ids[is_other_ball_clearance] = spadlconfig.actiontype_id["clearance"]
    result_ids[is_other_ball_clearance] = spadlconfig.result_id["success"]
    type_ids[is_other_ball & ~is_other_ball_clearance] = spadlconfig.actiontype_id["non_action"]

    # --- ADR-001 qualifier passthrough columns for TacklingGame rows ---
    # Surface DFL tackle_winner / tackle_winner_team / tackle_loser /
    # tackle_loser_team verbatim, NaN on non-tackle rows. The np.where
    # masks out qualifier values from non-tackle rows defensively (in
    # case caller leaves these columns populated on unrelated events).
    tackle_winner_player_arr = np.where(is_tackle, _opt("tackle_winner", np.nan).to_numpy(dtype=object), np.nan).astype(
        object
    )
    tackle_winner_team_arr = np.where(
        is_tackle, _opt("tackle_winner_team", np.nan).to_numpy(dtype=object), np.nan
    ).astype(object)
    tackle_loser_player_arr = np.where(is_tackle, _opt("tackle_loser", np.nan).to_numpy(dtype=object), np.nan).astype(
        object
    )
    tackle_loser_team_arr = np.where(
        is_tackle, _opt("tackle_loser_team", np.nan).to_numpy(dtype=object), np.nan
    ).astype(object)

    # --- Block detection (TF-51 prereq) ---
    # shot_blocked: True on a shot with shot_outcome=="blocked", EXCEPT an own-team
    # deflection (shot_outcome_blocked_by_own_team truthy), which is not an opponent
    # block. cross_blocked: pd.NA -- DFL has no blocked-cross field.
    _own_team_block = (
        _opt("shot_outcome_blocked_by_own_team", "").fillna("").astype(str).str.lower().eq("true").to_numpy()
    )
    _shot_blocked_mask = (shot_outcome == "blocked") & ~_own_team_block

    # Assemble main actions DataFrame (1:1 with rows).
    actions = pd.DataFrame(
        {
            "game_id": rows["match_id"].astype("object"),
            "original_event_id": rows["event_id"].astype("object"),
            "period_id": rows["period"].astype(np.int64),
            "time_seconds": rows["timestamp_seconds"].astype(np.float64),
            "team_id": rows["team"].astype("object"),
            "player_id": rows["player_id"].astype("object"),
            "start_x": rows["x"].astype(np.float64),
            "start_y": rows["y"].astype(np.float64),
            "end_x": rows["x"].astype(np.float64),
            "end_y": rows["y"].astype(np.float64),
            "type_id": type_ids,
            "result_id": result_ids,
            "bodypart_id": bodypart_ids,
            "shot_blocked": _blocked_flag(n, applicable=is_shot, blocked=_shot_blocked_mask),
            "cross_blocked": _blocked_flag(n),
            "cross_native": _blocked_flag(n),
            "tackle_winner_player_id": tackle_winner_player_arr,
            "tackle_winner_team_id": tackle_winner_team_arr,
            "tackle_loser_player_id": tackle_loser_player_arr,
            "tackle_loser_team_id": tackle_loser_team_arr,
        }
    )

    # Carry preserve_native columns onto main actions BEFORE synthesis so
    # synthetic rows can pick them up via the helper.
    if preserve_native:
        for col in preserve_native:
            if col in rows.columns:
                actions[col] = rows[col].to_numpy()
            else:
                actions[col] = np.nan

    # Synthesize keeper-distribution second-action rows (throwOut/punt
    # and supplementary goalkeeper_ids path; the latter is zeros until
    # Task 5 lights it up).
    synth = _synthesize_gk_distribution_actions(
        rows,
        play_gk_throwout=play_gk_throwout,
        play_gk_punt=play_gk_punt,
        play_gk_supplementary=play_gk_supplementary,
        preserve_native=preserve_native,
    )
    if len(synth) > 0:
        actions["_row_order"] = np.arange(len(actions), dtype=np.int64) * 2
        combined = pd.concat([actions, synth], ignore_index=True, sort=False)
        actions = (
            combined.sort_values("_row_order", kind="mergesort").drop(columns=["_row_order"]).reset_index(drop=True)
        )

    # Drop non_action rows.
    actions = actions[actions["type_id"] != spadlconfig.actiontype_id["non_action"]].reset_index(drop=True)

    if len(actions) == 0:
        return _empty_raw_actions(preserve_native, events)

    return actions


def _synthesize_gk_distribution_actions(
    rows: pd.DataFrame,
    play_gk_throwout: np.ndarray,
    play_gk_punt: np.ndarray,
    play_gk_supplementary: np.ndarray,
    preserve_native: list[str] | None,
) -> pd.DataFrame:
    """Build the synthetic second-action DataFrame for GK distribution events.

    For each row in ``rows`` matching one of the distribution masks, emit a
    synthetic SPADL action immediately after the corresponding keeper_pick_up
    row (which is assigned in the main ``_build_raw_actions`` dispatch).

    Routing:

    - ``throwOut`` qualifier → ``pass`` (bodypart=other; GK distributed by hand)
    - ``punt`` qualifier → ``goalkick`` (bodypart=foot; GK distributed by foot)
    - ``goalkeeper_ids`` supplementary path (no native qualifier present
      but player_id is a known GK): → ``pass`` (bodypart=other; defaults
      to the throwOut shape)

    All synthetic rows inherit the source row's ``(match_id, event_id,
    period, timestamp_seconds, player_id, team, x, y)``. ``original_event_id``
    is the source's ``event_id`` suffixed with ``"_synth_pass"`` /
    ``"_synth_goalkick"`` to keep IDs unique.

    Returns an empty DataFrame when no distribution / supplementary rows
    exist; otherwise returns a synthetic-rows DataFrame with a ``_row_order``
    column used by the caller to interleave synthetic rows after their
    source rows.
    """
    is_distribution = play_gk_throwout | play_gk_punt | play_gk_supplementary
    if not is_distribution.any():
        return pd.DataFrame()

    src_indices = np.where(is_distribution)[0]
    src = rows.iloc[src_indices].copy().reset_index(drop=True)

    n_synth = len(src)
    type_ids_synth = np.full(n_synth, spadlconfig.actiontype_id["pass"], dtype=np.int64)
    bodypart_ids_synth = np.full(n_synth, spadlconfig.bodypart_id["other"], dtype=np.int64)
    suffix = np.full(n_synth, "_synth_pass", dtype=object)

    # punt → goalkick + foot
    is_punt_synth = play_gk_punt[src_indices]
    type_ids_synth[is_punt_synth] = spadlconfig.actiontype_id["goalkick"]
    bodypart_ids_synth[is_punt_synth] = spadlconfig.bodypart_id["foot"]
    suffix[is_punt_synth] = "_synth_goalkick"

    # The synthesized distribution (throwOut->pass / punt->goalkick) inherits the parent Play's
    # native completion via the SAME success-allowlist as the main path (single-sourced helpers);
    # empty/absent -> success. Mirrors the open-play / set-piece rule above.
    synth_eval = _extract_play_eval(src)
    result_ids_synth = np.where(
        _play_evaluation_is_fail(synth_eval),
        spadlconfig.result_id["fail"],
        spadlconfig.result_id["success"],
    ).astype(np.int64)
    _warn_unexpected_play_eval(synth_eval)

    synth = pd.DataFrame(
        {
            "game_id": src["match_id"].astype("object"),
            "original_event_id": (
                src["event_id"].astype(str) + pd.Series(suffix, index=src.index, dtype="object")
            ).astype("object"),
            "period_id": src["period"].astype(np.int64),
            "time_seconds": src["timestamp_seconds"].astype(np.float64),
            "team_id": src["team"].astype("object"),
            "player_id": src["player_id"].astype("object"),
            "start_x": src["x"].astype(np.float64),
            "start_y": src["y"].astype(np.float64),
            "end_x": src["x"].astype(np.float64),
            "end_y": src["y"].astype(np.float64),
            "type_id": type_ids_synth,
            "result_id": result_ids_synth,
            "bodypart_id": bodypart_ids_synth,
            # Synthetic GK-distribution rows are never shots/crosses -> pd.NA (TF-51 prereq).
            "shot_blocked": _blocked_flag(n_synth),
            "cross_blocked": _blocked_flag(n_synth),
            "cross_native": _blocked_flag(n_synth),
        }
    )

    # _row_order: interleave key. Source rows get index*2; synth rows
    # get the source's index*2 + 1 so synth sorts immediately after.
    synth["_row_order"] = src_indices.astype(np.int64) * 2 + 1

    if preserve_native:
        for col in preserve_native:
            if col in src.columns:
                synth[col] = src[col].to_numpy()
            else:
                synth[col] = np.nan

    return synth


_USE_TACKLE_WINNER_AS_ACTOR_REQUIRED_COLUMNS: tuple[str, ...] = (
    "team_id",
    "player_id",
    "tackle_winner_player_id",
    "tackle_winner_team_id",
)


def use_tackle_winner_as_actor(actions: pd.DataFrame) -> pd.DataFrame:
    """Re-attribute SPADL tackle rows to the winning duelist (pre-2.0.0 semantic).

    Sportec converter output emits ``team_id`` / ``player_id`` mirroring the
    caller's input verbatim per ADR-001. For tackle rows where DFL recorded
    a winner via ``tackle_winner`` / ``tackle_winner_team`` qualifiers, the
    winner ids are surfaced as ``tackle_winner_player_id`` /
    ``tackle_winner_team_id`` columns alongside.

    This helper applies the SPADL-canonical "tackle.actor = winner" semantic
    by overwriting ``player_id`` / ``team_id`` from the winner columns where
    those columns are non-null. Pre-2.0.0 sportec consumers can call it
    post-conversion to restore the prior behavior — but ONLY if their
    upstream-supplied ``team`` column is already in the same identifier
    convention as DFL's ``tackle_winner_team`` qualifier (raw
    ``DFL-CLU-...``). Mismatched conventions are the bug ADR-001 fixes;
    this helper does NOT resolve identifier formats.

    Parameters
    ----------
    actions : pd.DataFrame
        Sportec converter output. Must contain ``team_id``, ``player_id``,
        ``tackle_winner_player_id``, ``tackle_winner_team_id``.

    Returns
    -------
    pd.DataFrame
        A copy of ``actions`` with ``team_id`` and ``player_id`` overwritten
        from the winner columns on rows where those columns are non-null.
        All other columns unchanged.

    Raises
    ------
    ValueError
        If a required column is missing.

    Examples
    --------
    Restore SPADL "actor = winner" semantic on sportec output::

        from silly_kicks.spadl import sportec, use_tackle_winner_as_actor
        actions, _ = sportec.convert_to_actions(events, home_team_id="DFL-CLU-XXX")
        actions = use_tackle_winner_as_actor(actions)
    """
    missing = [c for c in _USE_TACKLE_WINNER_AS_ACTOR_REQUIRED_COLUMNS if c not in actions.columns]
    if missing:
        raise ValueError(
            f"use_tackle_winner_as_actor: actions missing required columns: {sorted(missing)}. "
            f"Got: {sorted(actions.columns)}"
        )

    result = actions.copy()
    if len(result) == 0:
        return result

    winner_player = result["tackle_winner_player_id"]
    winner_team = result["tackle_winner_team_id"]
    # Atomic per-row: only overwrite when BOTH winner columns are non-null
    # (matches DFL's qualifier pairing — both populated together or both
    # absent). Rows with mismatched NaN status (a possibility only with
    # pathological hand-crafted fixtures) are conservatively left unchanged.
    overwrite_mask = winner_player.notna() & winner_team.notna()
    if overwrite_mask.any():
        result.loc[overwrite_mask, "player_id"] = winner_player[overwrite_mask].to_numpy()
        result.loc[overwrite_mask, "team_id"] = winner_team[overwrite_mask].to_numpy()

    return result
