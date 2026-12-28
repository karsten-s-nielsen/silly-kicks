"""Corner metric output columns (TF-46 Arm 1). Single source for the schema every gate iterates.

Grain for every corner table is ``(game_id, corner_id)``. The run-encoding and routine-feature
outputs are DATA-DRIVEN width (``n_initial x n_target`` run columns; ``r`` routine-feature columns),
so they are NOT committed as a fixed ``*_METRIC_COLUMNS`` constant and are deliberately excluded from
``metric_contracts`` (cf. the ``xsuccess`` exemption) -- their liveness/documentation is carried by the
corners liveness gate + the ``feature_glossary`` ``_corners_columns()`` leg, not the schema-drift
parity guard. The one registered mart is the fixed-width per-routine CHANCE-QUALITY mart.
"""

from __future__ import annotations

#: Grain: one row per (game_id, corner_id). game_id is SPADL-native; corner_id is a per-game
#: chronological positional index (NOT a cross-table FK). Inside one build, ``(game_id, action_id)`` joins a corner to
#: its action row. Across builds, ``(game_id, original_event_id, action_provenance)`` names it among the corner rows
#: alone: ``action_id`` moves when a converter adds rows (ADR-065), and a corner with no seen kick has no ``t_kick``.
CORNER_KEYS = ["game_id", "corner_id"]

# --- identification table (identify_corners) -------------------------------------------------
CORNER_SIDE = "corner_side"
CORNER_KIND = "corner_kind"
CORNER_SOURCE = "corner_source"

#: Closed vocabularies (validated by tests/corners/test_columns.py).
CORNER_SIDE_VALUES = frozenset({"left", "right"})
CORNER_KIND_VALUES = frozenset({"direct", "short", "unclear"})
#: The two SkillCorner sources are two tables (ADR-145): ``skillcorner_restart_marker`` has the time of the kick, and
#: ``skillcorner_gi`` (from the actions) has the time of the end of the first possession.
CORNER_SOURCE_VALUES = frozenset({"skillcorner_gi", "skillcorner_restart_marker", "spadl_corner", "sb360_event"})

#: Full identification-table column order + dtype.
CORNER_IDENTIFY_COLUMNS: dict[str, str] = {
    "game_id": "object",
    "corner_id": "int64",
    "period_id": "int64",
    "t_kick": "float64",
    "attacking_team_id": "object",
    "kicker_player_id": "object",  # missing for SkillCorner, whose files do not name the kicker
    CORNER_SIDE: "category",
    "kick_x": "float64",
    "kick_y": "float64",
    CORNER_KIND: "category",
    CORNER_SOURCE: "category",
    # where t_kick comes from (the action's ``time_source``), and the bounds of a kick that no detected ball shows
    "kick_time_source": "object",
    "t_kick_earliest": "float64",
    "t_kick_latest": "float64",
    # where the first possession after a SkillCorner corner starts, in the direction of the corner's team
    "touch_x": "float64",
    "touch_y": "float64",
    # the action row of the corner
    "action_id": "Int64",
    "original_event_id": "object",
    "action_provenance": "object",
    "source_provider": "object",
}

# --- window columns (add_corner_windows, additive onto the identification table) -------------
TARGET_SNAPSHOT_SOURCE = "target_snapshot_source"
TARGET_SNAPSHOT_SOURCE_VALUES = frozenset({"first_contact", "first_contact_not_known", "kick_plus_2s", "sb360_event"})

#: The columns add_corner_windows appends (names only; dtypes in CORNER_WINDOW_COLUMNS).
CORNER_WINDOW_COLUMNS: dict[str, str] = {
    "t_init": "float64",
    "t_target": "float64",
    "t_outcome": "float64",
    "first_contact_time": "float64",
    "t_kick_ball": "float64",
    "first_possession_time": "float64",
    "winner_team_id": "object",
    "winner_player_id": "object",
    TARGET_SNAPSHOT_SOURCE: "category",
}

# --- run encoding (compute_corner_run_encoding): what the frames show of the two places of each run ---
#: The time of the frame that gives the start, and the share of the team's players there and at the end whom the camera
#: detected. The run columns after them have the width of the model.
CORNER_ENCODING_MARKS = ["init_frame_time", "init_detected_share", "target_detected_share"]

# --- the defending keeper (add_corner_gk, additive) -------------------------------------------
GK_INTERVENTION_VALUES = frozenset({"claim", "punch", "pick_up", "none"})
CORNER_GK_SOURCE_VALUES = frozenset(
    {
        "computed",
        "computed_off_line",
        "keeper_undetected",
        "keeper_absent",
        "keeper_ambiguous",
        "keeper_clamped",
        "moment_not_known",
        "direction_unresolved",
        "no_tracking",
    }
)

#: The columns add_corner_gk appends: one reading at the kick (setup), one at the first touch, and the change.
CORNER_GK_COLUMNS: dict[str, str] = {
    **{
        f"gk_{moment}_{name}": dtype
        for moment in ("setup", "touch")
        for name, dtype in (
            ("depth_m", "float64"),
            ("lateral_m", "float64"),
            ("n_attackers_within_2m", "Int64"),
            ("n_attackers_within_2m_max", "Int64"),
            ("nearest_attacker_m", "float64"),
            ("to_contact_m", "float64"),
            ("reads_estimate", "boolean"),
            ("source", "category"),
        )
    },
    "gk_change_depth_m": "float64",
    "gk_change_lateral_m": "float64",
    "gk_displacement_m": "float64",
    "gk_detected_fraction": "float64",
    "gk_intervention": "boolean",
    "gk_intervention_type": "category",
}

# --- how well the camera shows the keeper in a match (compute_corner_gk_coverage) -- a registered mart -------
CORNER_GK_COVERAGE_KEYS = ["game_id"]
CORNER_GK_COVERAGE_METRIC_COLUMNS = [
    "n_corners",
    "n_corners_with_fraction",
    "gk_detected_fraction_median",
    "gk_detected_corner_share",
]
CORNER_GK_COVERAGE_COLUMNS: dict[str, str] = {
    "game_id": "object",
    "n_corners": "int64",
    "n_corners_with_fraction": "int64",
    "gk_detected_fraction_median": "float64",
    "gk_detected_corner_share": "float64",
}

# --- per-routine chance quality (compute_corner_chance_quality) -- the registered mart -------
CC_N_SHOTS = "n_shots"
CC_N_GOALS = "n_goals"
CC_SUM_XG = "sum_xg"
CC_SOURCE = "chance_quality_source"

#: The derived metric columns (documented in feature_glossary; keys are structural).
CORNER_CHANCE_METRIC_COLUMNS = [
    CC_N_SHOTS,
    CC_N_GOALS,
    CC_SUM_XG,
]

#: Full chance-quality mart column order + dtype (counts nullable Int64; xG float64).
CORNER_CHANCE_COLUMNS: dict[str, str] = {
    "game_id": "object",
    "corner_id": "int64",
    CC_N_SHOTS: "Int64",
    CC_N_GOALS: "Int64",
    CC_SUM_XG: "float64",
    CC_SOURCE: "category",
}
