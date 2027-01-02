"""SB360 verdicts -- gk family.

Observations and applicability classes are TRANSCRIBED FROM EXECUTION; only a
human writes an adjudication or a rationale.
"""

from __future__ import annotations

import silly_kicks.tracking as T
from tests.sb360 import _calls as C
from tests.sb360._registry import ADAPTERS, AxisVerdict, _entry

#: The ghost-position SB360 unlock (ADR-067): the freeze-frame leg auto-selects the position_only
#: ghost variant (velocity-less) while the tracking leg serves the velocity default, so the two legs
#: legitimately predict DIFFERENT keeper positions -- a differing served ghost, not a fabrication.
#: Applicability is region_support (the served position responds to the frame), so this is a LIVE
#: signal, unlike the keeper-insensitive gkdv threat arm (which gkdv now declines on velocity-less
#: frames -- see silly_kicks/gkdv/_engine.py::_DROP_VELOCITY_UNAVAILABLE).
_PO_GHOST_UNLOCK_RATIONALE = (
    "SB360 unlock (ADR-067): the freeze-frame leg auto-selects the position_only ghost variant "
    "(velocity-less) while the tracking leg serves the velocity default, so the legs legitimately "
    "predict different keeper positions -- a differing served ghost, not a fabrication. "
    "[measured cause=velocity]"
)


_SB360_F2_XSHOT_XCROSS_DIFFERS = (
    "sb360-fixture-2 adds a striker ahead of the ball, so this now scores; the freeze-frame leg "
    "auto-selects the position_only variant (velocity-less) and the tracking leg the velocity "
    "default (ADR-067), so the two variants legitimately produce different scores. "
    "[measured cause=velocity]"
)

_SB360_XSHOT_XCROSS_NO_KEEPER = (
    "ADR-143 (H1b): a frame with no row of the defending keeper is not scored (NaN, counted in one "
    "warning). Only fixture action 2 (a home shot) is scored on either leg. gk_absent removes both "
    "keepers and gk_one_end keeps only the home keeper, so action 2's defending (away) keeper is absent "
    "on both legs. Released, the booster's learned missing branch made a value for it (leg B: xShot "
    "0.022 and 0.018, xCross 0.008 and 0.0104); now both legs are NaN: no_signal, not exercisable. "
    "[measured cause=no_keeper_row]"
)

_entry(
    "add_ghost_gk",
    C.generic(T.add_ghost_gk),
    columns=(
        "ghost_gk_x",
        "ghost_gk_y",
        "ghost_gk_source",
    ),
    velocity={
        "ghost_gk_x": AxisVerdict("differs", "differs_by_design", rationale=_PO_GHOST_UNLOCK_RATIONALE),
        "ghost_gk_y": AxisVerdict("differs", "differs_by_design", rationale=_PO_GHOST_UNLOCK_RATIONALE),
        # Both legs now identify the keeper natively (the velocity-less leg no longer degrades to
        # `velocity_unavailable`), so the source string matches across legs -> identical -> works.
        "ghost_gk_source": AxisVerdict("identical", "works"),
    },
    visibility={
        "gk_absent": {
            "ghost_gk_x": AxisVerdict(
                "no_signal",
                "not_exercised",
                rationale=(
                    "By construction: the gk_absent roster removes the keeper, so this GK feature has nothing to "
                    "measure in EITHER leg. Recorded as unexercised because the vocabulary admits nothing else "
                    "from no_signal -- but the collapse IS the visibility finding: the column hard-depends on the "
                    "keeper being in the freeze-frame, which for SB360 means in the broadcast camera's view. "
                    "[measured cause=n/a]"
                ),
            ),
            "ghost_gk_y": AxisVerdict(
                "no_signal",
                "not_exercised",
                rationale=(
                    "By construction: the gk_absent roster removes the keeper, so this GK feature has nothing to "
                    "measure in EITHER leg. Recorded as unexercised because the vocabulary admits nothing else "
                    "from no_signal -- but the collapse IS the visibility finding: the column hard-depends on the "
                    "keeper being in the freeze-frame, which for SB360 means in the broadcast camera's view. "
                    "[measured cause=n/a]"
                ),
            ),
            # A frame with no keeper reads `no_keeper` on both legs: a variant was served on each one.
            "ghost_gk_source": AxisVerdict("identical", "works"),
        },
        "defender_absent": {
            "ghost_gk_x": AxisVerdict("differs", "differs_by_design", rationale=_PO_GHOST_UNLOCK_RATIONALE),
            "ghost_gk_y": AxisVerdict("differs", "differs_by_design", rationale=_PO_GHOST_UNLOCK_RATIONALE),
            "ghost_gk_source": AxisVerdict("identical", "works"),
        },
        "gk_one_end": {
            "ghost_gk_x": AxisVerdict("differs", "differs_by_design", rationale=_PO_GHOST_UNLOCK_RATIONALE),
            "ghost_gk_y": AxisVerdict("differs", "differs_by_design", rationale=_PO_GHOST_UNLOCK_RATIONALE),
            "ghost_gk_source": AxisVerdict("identical", "works"),
        },
    },
    applicability={
        "ghost_gk_x": "region_support",
        "ghost_gk_y": "region_support",
        "ghost_gk_source": "no_support",
    },
    applicability_deltas={
        "ghost_gk_x": {"extreme": 0.0, "near": 6.118495295800017},
        "ghost_gk_y": {"extreme": 0.0, "near": 0.8690661909824939},
        "ghost_gk_source": {"extreme": 0.0, "near": 0.0},
    },
)

_NO_KEEPER_NO_MARK = (
    "The mark speaks of the keeper value beside it. Neither leg has one here, because the roster has no keeper against "
    "the actor, so the mark is missing on both legs. [measured cause=n/a]"
)

_entry(
    "add_gk_influence",
    ADAPTERS["add_gk_influence"](T.add_gk_influence),
    columns=(
        "gk_pitch_control_share_weighted",
        "gk_reachable_area_m2",
        "gk_closing_time_min_s__six_yard_box",
        "gk_closing_time_mean_s__six_yard_box",
        "gk_influence_reads_estimate",
    ),
    velocity={
        "gk_pitch_control_share_weighted": AxisVerdict(
            "differs",
            "differs_by_design",
            rationale=(
                "Pitch control evaluated at zero velocity is a well-defined POSITIONAL model -- weaker than the "
                "velocity-informed one, but a coherent quantity rather than an invented one. A consumer should "
                "know the value is positional-only; it is not a fabrication. [measured cause=velocity]"
            ),
        ),
        "gk_reachable_area_m2": AxisVerdict("all_nan", "honest_nan"),
        "gk_closing_time_min_s__six_yard_box": AxisVerdict("all_nan", "honest_nan"),
        "gk_closing_time_mean_s__six_yard_box": AxisVerdict("all_nan", "honest_nan"),
        "gk_influence_reads_estimate": AxisVerdict("identical", "works"),
    },
    visibility={
        "gk_absent": {
            "gk_pitch_control_share_weighted": AxisVerdict(
                "no_signal",
                "not_exercised",
                rationale=(
                    "By construction: the gk_absent roster removes the keeper, so this GK feature has nothing to "
                    "measure in EITHER leg. Recorded as unexercised because the vocabulary admits nothing else "
                    "from no_signal -- but the collapse IS the visibility finding: the column hard-depends on the "
                    "keeper being in the freeze-frame, which for SB360 means in the broadcast camera's view. "
                    "[measured cause=velocity]"
                ),
            ),
            "gk_reachable_area_m2": AxisVerdict(
                "no_signal",
                "not_exercised",
                rationale=(
                    "By construction: the gk_absent roster removes the keeper, so this GK feature has nothing to "
                    "measure in EITHER leg. Recorded as unexercised because the vocabulary admits nothing else "
                    "from no_signal -- but the collapse IS the visibility finding: the column hard-depends on the "
                    "keeper being in the freeze-frame, which for SB360 means in the broadcast camera's view. "
                    "[measured cause=n/a]"
                ),
            ),
            "gk_closing_time_min_s__six_yard_box": AxisVerdict(
                "no_signal",
                "not_exercised",
                rationale=(
                    "By construction: the gk_absent roster removes the keeper, so this GK feature has nothing to "
                    "measure in EITHER leg. Recorded as unexercised because the vocabulary admits nothing else "
                    "from no_signal -- but the collapse IS the visibility finding: the column hard-depends on the "
                    "keeper being in the freeze-frame, which for SB360 means in the broadcast camera's view. "
                    "[measured cause=n/a]"
                ),
            ),
            "gk_closing_time_mean_s__six_yard_box": AxisVerdict(
                "no_signal",
                "not_exercised",
                rationale=(
                    "By construction: the gk_absent roster removes the keeper, so this GK feature has nothing to "
                    "measure in EITHER leg. Recorded as unexercised because the vocabulary admits nothing else "
                    "from no_signal -- but the collapse IS the visibility finding: the column hard-depends on the "
                    "keeper being in the freeze-frame, which for SB360 means in the broadcast camera's view. "
                    "[measured cause=n/a]"
                ),
            ),
            "gk_influence_reads_estimate": AxisVerdict("no_signal", "not_exercised", rationale=_NO_KEEPER_NO_MARK),
        },
        "defender_absent": {
            "gk_pitch_control_share_weighted": AxisVerdict(
                "differs",
                "differs_by_design",
                rationale=(
                    "Pitch control evaluated at zero velocity is a well-defined POSITIONAL model -- weaker than "
                    "the velocity-informed one, but a coherent quantity rather than an invented one. A consumer "
                    "should know the value is positional-only; it is not a fabrication. [measured cause=velocity]"
                ),
            ),
            "gk_reachable_area_m2": AxisVerdict("all_nan", "honest_nan"),
            "gk_closing_time_min_s__six_yard_box": AxisVerdict("all_nan", "honest_nan"),
            "gk_closing_time_mean_s__six_yard_box": AxisVerdict("all_nan", "honest_nan"),
            "gk_influence_reads_estimate": AxisVerdict("identical", "works"),
        },
        "gk_one_end": {
            "gk_pitch_control_share_weighted": AxisVerdict(
                "differs",
                "differs_by_design",
                rationale=(
                    "Pitch control evaluated at zero velocity is a well-defined POSITIONAL model -- weaker than "
                    "the velocity-informed one, but a coherent quantity rather than an invented one. A consumer "
                    "should know the value is positional-only; it is not a fabrication. [measured cause=velocity]"
                ),
            ),
            "gk_reachable_area_m2": AxisVerdict("all_nan", "honest_nan"),
            "gk_closing_time_min_s__six_yard_box": AxisVerdict("all_nan", "honest_nan"),
            "gk_closing_time_mean_s__six_yard_box": AxisVerdict("all_nan", "honest_nan"),
            "gk_influence_reads_estimate": AxisVerdict("identical", "works"),
        },
    },
    applicability={
        "gk_pitch_control_share_weighted": "support_data_defined",
        "gk_reachable_area_m2": "no_support",
        "gk_closing_time_min_s__six_yard_box": "no_support",
        "gk_closing_time_mean_s__six_yard_box": "no_support",
        "gk_influence_reads_estimate": "no_support",
    },
    applicability_deltas={
        "gk_pitch_control_share_weighted": {"extreme": 1.139729816079793e-08, "near": 0.006220818992856925},
        "gk_reachable_area_m2": {"extreme": 0.0, "near": 0.0},
        "gk_closing_time_min_s__six_yard_box": {"extreme": 0.0, "near": 0.0},
        "gk_closing_time_mean_s__six_yard_box": {"extreme": 0.0, "near": 0.0},
        "gk_influence_reads_estimate": {"extreme": 0.0, "near": 0.0},
    },
)

_entry(
    "add_pre_shot_gk_angle",
    ADAPTERS["add_pre_shot_gk_angle"](T.add_pre_shot_gk_angle),
    columns=(
        "defending_gk_player_id",
        "pre_shot_gk_angle_to_shot_trajectory",
        "pre_shot_gk_angle_off_goal_line",
        "pre_shot_gk_reads_estimate",
    ),
    velocity={
        "defending_gk_player_id": AxisVerdict("identical", "works"),
        "pre_shot_gk_angle_to_shot_trajectory": AxisVerdict("identical", "works"),
        "pre_shot_gk_angle_off_goal_line": AxisVerdict("identical", "works"),
        "pre_shot_gk_reads_estimate": AxisVerdict("identical", "works"),
    },
    visibility={
        "gk_absent": {
            "defending_gk_player_id": AxisVerdict(
                "no_signal",
                "not_exercised",
                rationale=(
                    "By construction: the gk_absent roster removes the keeper, so this GK feature has nothing to "
                    "measure in EITHER leg. Recorded as unexercised because the vocabulary admits nothing else "
                    "from no_signal -- but the collapse IS the visibility finding: the column hard-depends on the "
                    "keeper being in the freeze-frame, which for SB360 means in the broadcast camera's view. "
                    "[measured cause=n/a]"
                ),
            ),
            "pre_shot_gk_angle_to_shot_trajectory": AxisVerdict(
                "no_signal",
                "not_exercised",
                rationale=(
                    "By construction: the gk_absent roster removes the keeper, so this GK feature has nothing to "
                    "measure in EITHER leg. Recorded as unexercised because the vocabulary admits nothing else "
                    "from no_signal -- but the collapse IS the visibility finding: the column hard-depends on the "
                    "keeper being in the freeze-frame, which for SB360 means in the broadcast camera's view. "
                    "[measured cause=n/a]"
                ),
            ),
            "pre_shot_gk_angle_off_goal_line": AxisVerdict(
                "no_signal",
                "not_exercised",
                rationale=(
                    "By construction: the gk_absent roster removes the keeper, so this GK feature has nothing to "
                    "measure in EITHER leg. Recorded as unexercised because the vocabulary admits nothing else "
                    "from no_signal -- but the collapse IS the visibility finding: the column hard-depends on the "
                    "keeper being in the freeze-frame, which for SB360 means in the broadcast camera's view. "
                    "[measured cause=n/a]"
                ),
            ),
            "pre_shot_gk_reads_estimate": AxisVerdict("no_signal", "not_exercised", rationale=_NO_KEEPER_NO_MARK),
        },
        "defender_absent": {
            "defending_gk_player_id": AxisVerdict("identical", "works"),
            "pre_shot_gk_angle_to_shot_trajectory": AxisVerdict("identical", "works"),
            "pre_shot_gk_angle_off_goal_line": AxisVerdict("identical", "works"),
            "pre_shot_gk_reads_estimate": AxisVerdict("identical", "works"),
        },
        "gk_one_end": {
            "defending_gk_player_id": AxisVerdict("identical", "works"),
            "pre_shot_gk_angle_to_shot_trajectory": AxisVerdict(
                "no_signal",
                "not_exercised",
                rationale=(
                    "The fixture does not produce this column's domain on either leg (no pressing sequence, shot- "
                    "occurrence context, or blocking defender to score). A fixture inadequacy, not a library "
                    "property -- widening the fixture would move it. [measured cause=n/a]"
                ),
            ),
            "pre_shot_gk_angle_off_goal_line": AxisVerdict(
                "no_signal",
                "not_exercised",
                rationale=(
                    "The fixture does not produce this column's domain on either leg (no pressing sequence, shot- "
                    "occurrence context, or blocking defender to score). A fixture inadequacy, not a library "
                    "property -- widening the fixture would move it. [measured cause=n/a]"
                ),
            ),
            "pre_shot_gk_reads_estimate": AxisVerdict("no_signal", "not_exercised", rationale=_NO_KEEPER_NO_MARK),
        },
    },
    applicability={
        "defending_gk_player_id": "no_support",
        "pre_shot_gk_angle_to_shot_trajectory": "no_support",
        "pre_shot_gk_angle_off_goal_line": "no_support",
        "pre_shot_gk_reads_estimate": "no_support",
    },
    applicability_deltas={
        "defending_gk_player_id": {"extreme": 0.0, "near": 0.0},
        "pre_shot_gk_angle_to_shot_trajectory": {"extreme": 0.0, "near": 0.0},
        "pre_shot_gk_angle_off_goal_line": {"extreme": 0.0, "near": 0.0},
        "pre_shot_gk_reads_estimate": {"extreme": 0.0, "near": 0.0},
    },
)

_entry(
    "add_pre_shot_gk_position",
    ADAPTERS["add_pre_shot_gk_position"](T.add_pre_shot_gk_position),
    columns=(
        "defending_gk_player_id",
        "pre_shot_gk_x",
        "pre_shot_gk_y",
        "pre_shot_gk_distance_to_goal",
        "pre_shot_gk_distance_to_shot",
        "pre_shot_gk_reads_estimate",
    ),
    velocity={
        "defending_gk_player_id": AxisVerdict("identical", "works"),
        "pre_shot_gk_x": AxisVerdict("identical", "works"),
        "pre_shot_gk_y": AxisVerdict("identical", "works"),
        "pre_shot_gk_distance_to_goal": AxisVerdict("identical", "works"),
        "pre_shot_gk_distance_to_shot": AxisVerdict("identical", "works"),
        "pre_shot_gk_reads_estimate": AxisVerdict("identical", "works"),
    },
    visibility={
        "gk_absent": {
            "defending_gk_player_id": AxisVerdict(
                "no_signal",
                "not_exercised",
                rationale=(
                    "By construction: the gk_absent roster removes the keeper, so this GK feature has nothing to "
                    "measure in EITHER leg. Recorded as unexercised because the vocabulary admits nothing else "
                    "from no_signal -- but the collapse IS the visibility finding: the column hard-depends on the "
                    "keeper being in the freeze-frame, which for SB360 means in the broadcast camera's view. "
                    "[measured cause=n/a]"
                ),
            ),
            "pre_shot_gk_x": AxisVerdict(
                "no_signal",
                "not_exercised",
                rationale=(
                    "By construction: the gk_absent roster removes the keeper, so this GK feature has nothing to "
                    "measure in EITHER leg. Recorded as unexercised because the vocabulary admits nothing else "
                    "from no_signal -- but the collapse IS the visibility finding: the column hard-depends on the "
                    "keeper being in the freeze-frame, which for SB360 means in the broadcast camera's view. "
                    "[measured cause=n/a]"
                ),
            ),
            "pre_shot_gk_y": AxisVerdict(
                "no_signal",
                "not_exercised",
                rationale=(
                    "By construction: the gk_absent roster removes the keeper, so this GK feature has nothing to "
                    "measure in EITHER leg. Recorded as unexercised because the vocabulary admits nothing else "
                    "from no_signal -- but the collapse IS the visibility finding: the column hard-depends on the "
                    "keeper being in the freeze-frame, which for SB360 means in the broadcast camera's view. "
                    "[measured cause=n/a]"
                ),
            ),
            "pre_shot_gk_distance_to_goal": AxisVerdict(
                "no_signal",
                "not_exercised",
                rationale=(
                    "By construction: the gk_absent roster removes the keeper, so this GK feature has nothing to "
                    "measure in EITHER leg. Recorded as unexercised because the vocabulary admits nothing else "
                    "from no_signal -- but the collapse IS the visibility finding: the column hard-depends on the "
                    "keeper being in the freeze-frame, which for SB360 means in the broadcast camera's view. "
                    "[measured cause=n/a]"
                ),
            ),
            "pre_shot_gk_distance_to_shot": AxisVerdict(
                "no_signal",
                "not_exercised",
                rationale=(
                    "By construction: the gk_absent roster removes the keeper, so this GK feature has nothing to "
                    "measure in EITHER leg. Recorded as unexercised because the vocabulary admits nothing else "
                    "from no_signal -- but the collapse IS the visibility finding: the column hard-depends on the "
                    "keeper being in the freeze-frame, which for SB360 means in the broadcast camera's view. "
                    "[measured cause=n/a]"
                ),
            ),
            "pre_shot_gk_reads_estimate": AxisVerdict("no_signal", "not_exercised", rationale=_NO_KEEPER_NO_MARK),
        },
        "defender_absent": {
            "defending_gk_player_id": AxisVerdict("identical", "works"),
            "pre_shot_gk_x": AxisVerdict("identical", "works"),
            "pre_shot_gk_y": AxisVerdict("identical", "works"),
            "pre_shot_gk_distance_to_goal": AxisVerdict("identical", "works"),
            "pre_shot_gk_distance_to_shot": AxisVerdict("identical", "works"),
            "pre_shot_gk_reads_estimate": AxisVerdict("identical", "works"),
        },
        "gk_one_end": {
            "defending_gk_player_id": AxisVerdict("identical", "works"),
            "pre_shot_gk_x": AxisVerdict(
                "no_signal",
                "not_exercised",
                rationale=(
                    "The fixture does not produce this column's domain on either leg (no pressing sequence, shot- "
                    "occurrence context, or blocking defender to score). A fixture inadequacy, not a library "
                    "property -- widening the fixture would move it. [measured cause=n/a]"
                ),
            ),
            "pre_shot_gk_y": AxisVerdict(
                "no_signal",
                "not_exercised",
                rationale=(
                    "The fixture does not produce this column's domain on either leg (no pressing sequence, shot- "
                    "occurrence context, or blocking defender to score). A fixture inadequacy, not a library "
                    "property -- widening the fixture would move it. [measured cause=n/a]"
                ),
            ),
            "pre_shot_gk_distance_to_goal": AxisVerdict(
                "no_signal",
                "not_exercised",
                rationale=(
                    "The fixture does not produce this column's domain on either leg (no pressing sequence, shot- "
                    "occurrence context, or blocking defender to score). A fixture inadequacy, not a library "
                    "property -- widening the fixture would move it. [measured cause=n/a]"
                ),
            ),
            "pre_shot_gk_distance_to_shot": AxisVerdict(
                "no_signal",
                "not_exercised",
                rationale=(
                    "The fixture does not produce this column's domain on either leg (no pressing sequence, shot- "
                    "occurrence context, or blocking defender to score). A fixture inadequacy, not a library "
                    "property -- widening the fixture would move it. [measured cause=n/a]"
                ),
            ),
            "pre_shot_gk_reads_estimate": AxisVerdict("no_signal", "not_exercised", rationale=_NO_KEEPER_NO_MARK),
        },
    },
    applicability={
        "defending_gk_player_id": "no_support",
        "pre_shot_gk_x": "no_support",
        "pre_shot_gk_y": "no_support",
        "pre_shot_gk_distance_to_goal": "no_support",
        "pre_shot_gk_distance_to_shot": "no_support",
        "pre_shot_gk_reads_estimate": "no_support",
    },
    applicability_deltas={
        "defending_gk_player_id": {"extreme": 0.0, "near": 0.0},
        "pre_shot_gk_x": {"extreme": 0.0, "near": 0.0},
        "pre_shot_gk_y": {"extreme": 0.0, "near": 0.0},
        "pre_shot_gk_distance_to_goal": {"extreme": 0.0, "near": 0.0},
        "pre_shot_gk_distance_to_shot": {"extreme": 0.0, "near": 0.0},
        "pre_shot_gk_reads_estimate": {"extreme": 0.0, "near": 0.0},
    },
)

_entry(
    "add_shot_goalmouth",
    C.generic(T.add_shot_goalmouth),
    columns=(
        "shot_crossing_y",
        "shot_crossing_z",
        "shot_speed",
        "shot_time_to_goal_line",
        "shot_on_target_derived",
        "shot_crossing_source",
        "shot_crossing_confidence",
        "shot_fit_n_frames",
        "shot_fit_rmse",
        "shot_fit_end_reason",
        "shot_z_profile",
    ),
    velocity={
        "shot_crossing_y": AxisVerdict("all_nan", "honest_nan"),
        "shot_crossing_z": AxisVerdict("all_nan", "honest_nan"),
        "shot_speed": AxisVerdict("all_nan", "honest_nan"),
        "shot_time_to_goal_line": AxisVerdict("all_nan", "honest_nan"),
        "shot_on_target_derived": AxisVerdict("all_nan", "honest_nan"),
        "shot_crossing_source": AxisVerdict(
            "differs",
            "differs_by_design",
            rationale=(
                "A provenance column: its job is to report WHICH path produced the value, so reporting a "
                "different path on a freeze-frame leg than on a tracking leg is correct behaviour. ADR-043 "
                "designed das_source to do exactly this. [measured cause=frame_count]"
            ),
        ),
        "shot_crossing_confidence": AxisVerdict(
            "differs",
            "differs_by_design",
            rationale=(
                "A provenance column: its job is to report WHICH path produced the value, so reporting a "
                "different path on a freeze-frame leg than on a tracking leg is correct behaviour. ADR-043 "
                "designed das_source to do exactly this. [measured cause=frame_count]"
            ),
        ),
        "shot_fit_n_frames": AxisVerdict("all_nan", "honest_nan"),
        "shot_fit_rmse": AxisVerdict("all_nan", "honest_nan"),
        "shot_fit_end_reason": AxisVerdict("all_nan", "honest_nan"),
        "shot_z_profile": AxisVerdict("all_nan", "honest_nan"),
    },
    visibility={
        "gk_absent": {
            "shot_crossing_y": AxisVerdict("all_nan", "honest_nan"),
            "shot_crossing_z": AxisVerdict("all_nan", "honest_nan"),
            "shot_speed": AxisVerdict("all_nan", "honest_nan"),
            "shot_time_to_goal_line": AxisVerdict("all_nan", "honest_nan"),
            "shot_on_target_derived": AxisVerdict("all_nan", "honest_nan"),
            "shot_crossing_source": AxisVerdict(
                "differs",
                "differs_by_design",
                rationale=(
                    "A provenance column: its job is to report WHICH path produced the value, so reporting a "
                    "different path on a freeze-frame leg than on a tracking leg is correct behaviour. ADR-043 "
                    "designed das_source to do exactly this. [measured cause=frame_count]"
                ),
            ),
            "shot_crossing_confidence": AxisVerdict(
                "differs",
                "differs_by_design",
                rationale=(
                    "A provenance column: its job is to report WHICH path produced the value, so reporting a "
                    "different path on a freeze-frame leg than on a tracking leg is correct behaviour. ADR-043 "
                    "designed das_source to do exactly this. [measured cause=frame_count]"
                ),
            ),
            "shot_fit_n_frames": AxisVerdict("all_nan", "honest_nan"),
            "shot_fit_rmse": AxisVerdict("all_nan", "honest_nan"),
            "shot_fit_end_reason": AxisVerdict("all_nan", "honest_nan"),
            "shot_z_profile": AxisVerdict("all_nan", "honest_nan"),
        },
        "defender_absent": {
            "shot_crossing_y": AxisVerdict("all_nan", "honest_nan"),
            "shot_crossing_z": AxisVerdict("all_nan", "honest_nan"),
            "shot_speed": AxisVerdict("all_nan", "honest_nan"),
            "shot_time_to_goal_line": AxisVerdict("all_nan", "honest_nan"),
            "shot_on_target_derived": AxisVerdict("all_nan", "honest_nan"),
            "shot_crossing_source": AxisVerdict(
                "differs",
                "differs_by_design",
                rationale=(
                    "A provenance column: its job is to report WHICH path produced the value, so reporting a "
                    "different path on a freeze-frame leg than on a tracking leg is correct behaviour. ADR-043 "
                    "designed das_source to do exactly this. [measured cause=frame_count]"
                ),
            ),
            "shot_crossing_confidence": AxisVerdict(
                "differs",
                "differs_by_design",
                rationale=(
                    "A provenance column: its job is to report WHICH path produced the value, so reporting a "
                    "different path on a freeze-frame leg than on a tracking leg is correct behaviour. ADR-043 "
                    "designed das_source to do exactly this. [measured cause=frame_count]"
                ),
            ),
            "shot_fit_n_frames": AxisVerdict("all_nan", "honest_nan"),
            "shot_fit_rmse": AxisVerdict("all_nan", "honest_nan"),
            "shot_fit_end_reason": AxisVerdict("all_nan", "honest_nan"),
            "shot_z_profile": AxisVerdict("all_nan", "honest_nan"),
        },
        "gk_one_end": {
            "shot_crossing_y": AxisVerdict("all_nan", "honest_nan"),
            "shot_crossing_z": AxisVerdict("all_nan", "honest_nan"),
            "shot_speed": AxisVerdict("all_nan", "honest_nan"),
            "shot_time_to_goal_line": AxisVerdict("all_nan", "honest_nan"),
            "shot_on_target_derived": AxisVerdict("all_nan", "honest_nan"),
            "shot_crossing_source": AxisVerdict(
                "differs",
                "differs_by_design",
                rationale=(
                    "A provenance column: its job is to report WHICH path produced the value, so reporting a "
                    "different path on a freeze-frame leg than on a tracking leg is correct behaviour. ADR-043 "
                    "designed das_source to do exactly this. [measured cause=frame_count]"
                ),
            ),
            "shot_crossing_confidence": AxisVerdict(
                "differs",
                "differs_by_design",
                rationale=(
                    "A provenance column: its job is to report WHICH path produced the value, so reporting a "
                    "different path on a freeze-frame leg than on a tracking leg is correct behaviour. ADR-043 "
                    "designed das_source to do exactly this. [measured cause=frame_count]"
                ),
            ),
            "shot_fit_n_frames": AxisVerdict("all_nan", "honest_nan"),
            "shot_fit_rmse": AxisVerdict("all_nan", "honest_nan"),
            "shot_fit_end_reason": AxisVerdict("all_nan", "honest_nan"),
            "shot_z_profile": AxisVerdict("all_nan", "honest_nan"),
        },
    },
    applicability={
        "shot_crossing_y": "no_support",
        "shot_crossing_z": "no_support",
        "shot_speed": "no_support",
        "shot_time_to_goal_line": "no_support",
        "shot_on_target_derived": "no_support",
        "shot_crossing_source": "no_support",
        "shot_crossing_confidence": "no_support",
        "shot_fit_n_frames": "no_support",
        "shot_fit_rmse": "no_support",
        "shot_fit_end_reason": "no_support",
        "shot_z_profile": "no_support",
    },
    applicability_deltas={
        "shot_crossing_y": {"extreme": 0.0, "near": 0.0},
        "shot_crossing_z": {"extreme": 0.0, "near": 0.0},
        "shot_speed": {"extreme": 0.0, "near": 0.0},
        "shot_time_to_goal_line": {"extreme": 0.0, "near": 0.0},
        "shot_on_target_derived": {"extreme": 0.0, "near": 0.0},
        "shot_crossing_source": {"extreme": 0.0, "near": 0.0},
        "shot_crossing_confidence": {"extreme": 0.0, "near": 0.0},
        "shot_fit_n_frames": {"extreme": 0.0, "near": 0.0},
        "shot_fit_rmse": {"extreme": 0.0, "near": 0.0},
        "shot_fit_end_reason": {"extreme": 0.0, "near": 0.0},
        "shot_z_profile": {"extreme": 0.0, "near": 0.0},
    },
)

_entry(
    "add_xcross_attempt",
    C.generic(T.add_xcross_attempt),
    columns=("xcross_attempt",),
    velocity={
        "xcross_attempt": AxisVerdict(
            "differs",
            "differs_by_design",
            rationale=_SB360_F2_XSHOT_XCROSS_DIFFERS,
        ),
    },
    visibility={
        "gk_absent": {
            "xcross_attempt": AxisVerdict("no_signal", "not_exercised", rationale=_SB360_XSHOT_XCROSS_NO_KEEPER),
        },
        "defender_absent": {
            "xcross_attempt": AxisVerdict(
                "differs",
                "differs_by_design",
                rationale=_SB360_F2_XSHOT_XCROSS_DIFFERS,
            ),
        },
        "gk_one_end": {
            "xcross_attempt": AxisVerdict("no_signal", "not_exercised", rationale=_SB360_XSHOT_XCROSS_NO_KEEPER),
        },
    },
    applicability={
        "xcross_attempt": "region_support",
    },
    applicability_deltas={
        "xcross_attempt": {"extreme": 0.0, "near": 0.03098130226135254},
    },
)

_entry(
    "add_xshot_occurrence",
    C.generic(T.add_xshot_occurrence),
    columns=("xshot_occurrence",),
    velocity={
        "xshot_occurrence": AxisVerdict(
            "differs",
            "differs_by_design",
            rationale=_SB360_F2_XSHOT_XCROSS_DIFFERS,
        ),
    },
    visibility={
        "gk_absent": {
            "xshot_occurrence": AxisVerdict("no_signal", "not_exercised", rationale=_SB360_XSHOT_XCROSS_NO_KEEPER),
        },
        "defender_absent": {
            "xshot_occurrence": AxisVerdict(
                "differs",
                "differs_by_design",
                rationale=_SB360_F2_XSHOT_XCROSS_DIFFERS,
            ),
        },
        "gk_one_end": {
            "xshot_occurrence": AxisVerdict("no_signal", "not_exercised", rationale=_SB360_XSHOT_XCROSS_NO_KEEPER),
        },
    },
    applicability={
        "xshot_occurrence": "region_support",
    },
    applicability_deltas={
        "xshot_occurrence": {"extreme": 0.0, "near": 0.004329834133386612},
    },
)
