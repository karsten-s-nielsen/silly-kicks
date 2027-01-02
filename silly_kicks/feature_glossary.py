"""Machine-readable glossary of every derived feature column silly-kicks emits.

A pure data registry: :class:`FeatureColumn` records keyed by exact base column name. It documents
the *derived* surface (``add_*`` / ``*_xfns`` outputs, atomic mirrors, spadl enrichers, vaep features),
NOT the base schema columns (``SPADL_COLUMNS`` etc.). ``describe_level`` lives in
:mod:`silly_kicks.reporting` (a generic transform, not metadata).

Completeness + attribution are CI-gated: ``tests/test_feature_glossary_coverage.py`` (every emitted
column has an entry, discovered by inspection) and ``tests/test_feature_glossary_notice_linkage.py``
(every non-None ``attribution`` token appears verbatim in ``NOTICE``). See NOTICE for citations.
"""

from __future__ import annotations

import importlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

# Closed unit vocabulary -- a typo or ad-hoc unit fails type-check, not just review (drift guard).
Unit = Literal[
    "metres",
    "m^2",
    "m/s",
    "m/s^2",
    "passes/min",
    "actions/min",
    "seconds",
    "degrees",
    "radians",
    "probability",
    "count",
    "xT",
    "xG",
    "points",
    "ratio",
    "cycles/min",  # TF-58 spectral median / peak frequency (oscillations per minute)
    "switches/min",  # TF-58 relative-stretch sign-switch rate (R5)
    "dimensionless",
]

# Frozen once ``dump_glossary`` output has external consumers (Hyrum): the JSON shape + column names.
GLOSSARY_SCHEMA_VERSION = "1.0"


@dataclass(frozen=True)
class FeatureColumn:
    """One derived feature column's documentation.

    Attributes
    ----------
    name :
        Exact base/semantic emitted column name (the glossary key).
    definition :
        One sentence, interpretable by a first-time reader.
    unit :
        A value from the closed :data:`Unit` vocabulary.
    emitting_module :
        The metric's home/computation module (where the logic lives), e.g.
        ``"silly_kicks.tracking._packing"`` -- NOT the monolithic ``features.py`` where the public
        producer is defined. Gate-checked for importability + not-``.features``; beyond that it is
        documentation, not gate-verified.
    attribution :
        ``None`` for house-original; else a citation TOKEN present verbatim in ``NOTICE``.
    higher_is_better :
        Direction for ``reporting.describe_level``; ``None`` when perspective-dependent / not asserted.

    Examples
    --------
    >>> fc = FeatureColumn(name="packing_made", definition="Defenders bypassed.", unit="count",
    ...                    emitting_module="silly_kicks.tracking._packing")
    >>> fc.higher_is_better is None
    True
    """

    name: str
    definition: str
    unit: Unit
    emitting_module: str
    attribution: str | None = None
    higher_is_better: bool | None = None


def _register(*entries: FeatureColumn) -> dict[str, FeatureColumn]:
    out: dict[str, FeatureColumn] = {}
    for e in entries:
        if e.name in out:
            raise ValueError(f"duplicate glossary entry: {e.name}")
        out[e.name] = e
    return out


# ---------------------------------------------------------------------------
# Home-module constants (the metric's compute home -- NEVER the features.py monolith).
# ---------------------------------------------------------------------------
_M_ACTIONTYPE = "silly_kicks.vaep.features.actiontype"
_M_RESULT = "silly_kicks.vaep.features.result"
_M_BODYPART = "silly_kicks.vaep.features.bodypart"
_M_SPATIAL = "silly_kicks.vaep.features.spatial"
_M_TEMPORAL = "silly_kicks.vaep.features.temporal"
_M_CONTEXT = "silly_kicks.vaep.features.context"
_M_SPADL_UTILS = "silly_kicks.spadl.utils"
_M_KERNELS = "silly_kicks.tracking._kernels"
_M_PLAYER_INFLUENCE = "silly_kicks.tracking._player_influence"
_M_OFF_BALL_RUNS = "silly_kicks.tracking._off_ball_runs"
_M_RUN_VALUES = "silly_kicks.tracking._run_values"
_M_STRUCTURAL = "silly_kicks.tracking._structural_pass"
_M_PACKING = "silly_kicks.tracking._packing"
_M_OBSO = "silly_kicks.tracking._obso"
_M_PAUSA = "silly_kicks.tracking._pausa"
_M_SPACE_CREATION = "silly_kicks.tracking._space_creation"
_M_TEAM_SHAPE = "silly_kicks.tracking._team_shape"
_M_SHAPE_GRAPH = "silly_kicks.tracking._shape_graph"
_M_DEFENSIVE_LINE = "silly_kicks.tracking._defensive_line"
_M_DAS = "silly_kicks.tracking._das"
_M_BALL_CONTACT = "silly_kicks.tracking._ball_contact"
_M_PRESSURE = "silly_kicks.tracking.pressure"
_M_PITCH_CONTROL = "silly_kicks.tracking.pitch_control"
_M_GK_INFLUENCE = "silly_kicks.tracking._gk_influence"
_M_COVER_SHADOWS = "silly_kicks.tracking._cover_shadows"
_M_SHOT_GOALMOUTH = "silly_kicks.tracking._shot_goalmouth"
_M_TRACKING_UTILS = "silly_kicks.tracking.utils"
_M_VISIBILITY = "silly_kicks.tracking._visibility"
_M_ELASTIC = "silly_kicks.tracking._elastic_sync"
_M_GK_GEOMETRY = "silly_kicks.tracking._gk_geometry"
_M_GK_RESOLVE = "silly_kicks.tracking._gk_resolve"
_M_GHOST_GK = "silly_kicks.tracking._ghost_gk"
_M_DEFENSIVE_CREDIT = "silly_kicks.tracking.defensive_credit._orchestration"
_M_PRESS_COMMITMENT = "silly_kicks.tracking._press_commitment"
_M_XSHOT = "silly_kicks.tracking._xshot_occurrence"
_M_XCROSS = "silly_kicks.tracking._xcross_attempt"
_M_COORDINATION = "silly_kicks.coordination._compute"  # TF-58 team-coordination family home

# Attribution TOKENS -- each MUST appear verbatim in NOTICE (notice-linkage gate, ADR-005).
_A_STRUCTURAL = "arXiv:2603.28916"  # Karakus & Arkadas 2026 (LBS/SGM/SDI; shared by packing's LBS inequality)
_A_SPEARMAN_2018 = "Spearman, W. (2018)"  # Beyond Expected Goals (OBSO / pitch-control foundation)
_A_PAUSA = "Lee, M., Jo, G., Hong, M., Bauer, P., & Ko, S.-K. (2026)"  # Valuing La Pausa
_A_FERNANDEZ_BORNN = "Fernandez, J., & Bornn, L. (2018)"  # Wide Open Spaces (space creation)
_A_SOTUDEH = "Sotudeh, H. (2026)"  # shape graph
#: No published methodology -- the observed region is a PROVIDER-SUPPLIED polygon (StatsBomb 360
#: `visible_area`), and the coverage quantity is plain polygon clipping over it. Recorded as the
#: data source rather than left blank, because "where does this come from" is the question the
#: attribution field answers.
_A_SB360 = "StatsBomb 360 visible_area (provider data)"
_A_DEFENSIVE_LINE = "arXiv:2511.06191"  # Dash et al. 2025 (back-four spatial-control indicators)
_A_TEAM_SHAPE = "Zhang, G., Kempe, M."  # Zhang 2025 (canonical team-shape metrics)
_A_DAS = "Bischofberger, J., & Baca, A. (2026)"  # Dangerous Accessible Space
_A_ANDRIENKO = "Andrienko, G."  # Andrienko 2017 oval pressure
_A_SPEARMAN_2017 = "Spearman, W., Basye, A."  # Physics-Based pass probabilities (pitch control)
_A_CASCIOLI = "Cascioli, L., Wang, A."  # cover shadows
_A_ANZER_BAUER = "Anzer, G., & Bauer, P. (2021)"  # shot xG / GK-position / xGOT lineage
_A_LUCEY = "Lucey, P., Bialkowski, A."  # defenders-in-triangle / nearest-defender
_A_POWER = "Power, P., Ruiz, H."  # receiver-zone risk/reward
_A_ELASTIC = "arXiv:2608.30227"  # Kim 2026 ELASTIC v2 (extended Needleman-Wunsch)
_A_GHOST_GK = "arXiv:2406.17220"  # Dutta 2024 NFL Ghosts (RFCDE density ghosting)
_A_DEFENSIVE_CREDIT = "arXiv:2606.19931"  # Bischofberger 2026 xDT turnover sizing
_A_PRESS_COMMITMENT = "TF-51 v2 pressure-commitment cue"  # practitioner concept (PSG/Luis Enrique; Sumpter)
_A_XSHOT = "arXiv:2512.00203"  # Pipping 2026 xShotOccurrence
_A_XCROSS = "arXiv:2505.11841"  # Cao 2025 xCrossAttempt
_A_FORCHER_2023 = "Forcher et al. (2023)"  # rest-defense KPI battery (TF-60)
_A_PETERS_2025 = "Peters et al. (2025)"  # rest-defense zone occupancy (TF-60)
_A_FIFA_2022 = "FIFA (2022)"  # practitioner GK line-height / GK-to-line distance (TF-60)
_A_NOVILLO_2025 = "Novillo et al. (2025)"  # λ_GK-included control behind the line (TF-60 PR2)
_A_GSAA = "Goals Saved Above Expected (PSxG-based GSAA)"  # TF-59 PR2 shot-stopping (StatsBomb PSxG / ASA GSAA)
_A_TERRITORY = "Sumpter, Soccermatics / Twelve.football 'Earpiece' (module 10.2)"  # TF-54 territorial dominance
_A_DUELS = "Glickman, 'The Glicko-2 rating system'"  # TF-55 Glicko-2 duel ratings
_A_GK_DECISION = "J. Eyestone, xT-GK collaboration (2026)"  # TF-62 GK build-up Decision-Value extension
_A_TEAM_METRICS = "Twelve.football match-report glossary + MSC Bootcamp practitioner KPIs"  # TF-52 team KPIs
_A_MATCH_OUTCOME = "Dixon & Coles (1997); Poisson-binomial goal model; Sumpter, Soccermatics (module 3)"  # TF-53
_A_WIN_PROB = "Paul, Klemp & Memmert (2025); Dixon & Robinson (1998); Robberechts, Van Haaren & Davis (2019)"  # TF-63
# TF-58 team-coordination methodology tokens, each against the method it supplies (spec §2); each MUST appear
# verbatim in NOTICE (ADR-005).
_A_TF58_BOURBOUSSON = "Bourbousson, Seve & McGarry (2010)"  # relative phase per axis; relative stretch index
_A_TF58_MARDIA = "Mardia & Jupp (2000)"  # circular statistics: circular mean, mean resultant length, circular SD
#: The three relative-phase CIRCULAR statistics are Bourbousson's construct scored with Mardia & Jupp's circular
#: statistics (spec 2; review B m9) -- both are credited, unlike the histogram / near-in-phase entries.
_A_TF58_RP_CIRCULAR = f"{_A_TF58_BOURBOUSSON}; {_A_TF58_MARDIA}"
_A_TF58_FOLGADO = "Folgado et al. (2014)"  # % time near in-phase (-30..30 deg)
_A_TF58_MOURA_2016 = "Moura et al. (2016)"  # lagged cross-correlation of team signals
_A_TF58_VECTOR_CODING = (
    "Moura et al. (2016); Sparrow et al. (1987); Chang, Van Emmerik & Hamill (2008)"  # coupling angle via Moura 2016
)
_A_TF58_MOURA_2013 = "Moura et al. (2013)"  # FFT spectrum median frequency
_A_TF58_COHERENCE = "Welch (1967); Carter (1987)"  # Welch-averaged coherence; its small-K upward bias
_A_TF58_RICHARDSON = "Richardson et al. (2012); Frank & Richardson (2010)"  # cluster phase; Kuramoto statistic
_A_TF58_DUARTE = "Duarte et al. (2013)"  # cluster phase in football: rho SD, team-team r
_A_TF58_RICHMAN = "Richman & Moorman (2000)"  # sample entropy / cross-sample entropy
_A_TF58_PFISTER = "Pfister et al. (2013)"  # bimodality coefficient (H7)
_A_POSITIONING = (
    "Oonk & Shah (databallpy optimization, MIT); Spearman pitch control; Le et al. (2017) ghosting; "
    "Pleuler TTI (Soccer Analytics Handbook)"  # TF-56
)

_M_XG = "silly_kicks.xg._compute"
_M_RESTDEFENSE = "silly_kicks.restdefense._structure"  # TF-60 rest-defense Layer-1 structure metrics
_M_RESTDEFENSE_DANGER = "silly_kicks.restdefense._danger"  # TF-60 PR2 Layer-2 danger valuation
_M_SHOT_STOPPING = "silly_kicks.shot_stopping._compute"  # TF-59 PR2 GK shot-stopping (GP / GSAA)
_M_TERRITORY = "silly_kicks.territory._compute"  # TF-54 territorial dominance (trimmed hull x injected xT)
_M_TERRITORY_CF = "silly_kicks.territory._counterfactual"  # TF-54b counterfactual q*c*xT prevented-valuation
_M_CORNER_TABLE = "silly_kicks.corners._identify"  # TF-46 Arm 1 corner table: the kick, its bounds, the touch
_M_CORNER_WINDOWS = "silly_kicks.corners._windows"  # TF-46 Arm 1 windows: the kick of the ball
_M_CORNER_RUNS = "silly_kicks.corners._encode"  # TF-46 Arm 1 run encoding: the marks of its two frames
_M_CORNER_KEEPER = "silly_kicks.corners._keeper"  # the defending keeper at a corner
_M_CORNERS = "silly_kicks.corners._effectiveness"  # TF-46 Arm 1 per-routine chance quality (descriptive)
_M_DUELS = "silly_kicks.duels._compute"  # TF-55 Glicko-2 duel ratings (per-match rating period)
_M_GK_DECISION = "silly_kicks.gk_decision._compute"  # TF-62 GK build-up decision-quality (chosen-vs-available)
_M_TEAM_PRESSING = "silly_kicks.team_metrics._pressing"  # TF-52 pressing / defensive KPIs
_M_TEAM_PROGRESSION = "silly_kicks.team_metrics._progression"  # TF-52 progression / possession KPIs
_M_TEAM_BUILDUP = "silly_kicks.team_metrics._buildup"  # TF-52 build-up / post-regain / switch KPIs
_M_TEAM_COMPUTE = "silly_kicks.team_metrics._compute"  # TF-52 within-Ns post-recovery companions
_M_MATCH_OUTCOME = "silly_kicks.match_outcome._compute"  # TF-53 match-outcome win/draw/loss + xPoints
_M_WIN_PROB = "silly_kicks.win_probability._compute"  # TF-63 in-game win probability + goal leverage
_M_POSITIONING = "silly_kicks.positioning._compute"  # TF-56 prescriptive positioning gap (reachable optimum)
# TF-54b territorial_defense was DEMOTED to experimental (ADR-090 construct-validity: instrument_void),
# so its three columns carry no glossary entry -- the code is retained privately for the redesign
# (mirrors the TF-60 Layer-3 arms). NOTICE keeps the attribution for the retained code.


def _onehot_entries() -> list[FeatureColumn]:
    """Generate the 171 one-hot indicator columns by looping the spadl-config vocabularies.

    Emits, in the exact order the vaep one-hot transformers produce them:
    ``actiontype_<type>`` (23), ``result_<result>`` (6), ``actiontype_<type>_result_<result>``
    (23x6=138), and ``bodypart_<bp>`` (4 -- ``foot_left``/``foot_right`` are folded into ``foot``,
    matching ``bodypart_onehot``). All are dimensionless {0, 1} indicators with no attribution.
    """
    from silly_kicks.spadl import config as spadlcfg

    entries: list[FeatureColumn] = []
    for t in spadlcfg.actiontypes:
        entries.append(
            FeatureColumn(
                name=f"actiontype_{t}",
                definition=f"One-hot indicator: 1 if the action type is '{t}', else 0.",
                unit="dimensionless",
                emitting_module=_M_ACTIONTYPE,
            )
        )
    for r in spadlcfg.results:
        entries.append(
            FeatureColumn(
                name=f"result_{r}",
                definition=f"One-hot indicator: 1 if the action result is '{r}', else 0.",
                unit="dimensionless",
                emitting_module=_M_RESULT,
            )
        )
    for t in spadlcfg.actiontypes:
        for r in spadlcfg.results:
            entries.append(
                FeatureColumn(
                    name=f"actiontype_{t}_result_{r}",
                    definition=f"One-hot indicator: 1 if the action is type '{t}' AND result '{r}', else 0.",
                    unit="dimensionless",
                    emitting_module=_M_RESULT,
                )
            )
    for b in spadlcfg.bodyparts:
        if b in ("foot_left", "foot_right"):  # folded into "foot" by bodypart_onehot
            continue
        entries.append(
            FeatureColumn(
                name=f"bodypart_{b}",
                definition=f"One-hot indicator: 1 if the action body part is '{b}', else 0.",
                unit="dimensionless",
                emitting_module=_M_BODYPART,
            )
        )
    return entries


# Authored in per-module batches; the coverage gate drives completeness (author until green).
FEATURE_GLOSSARY: dict[str, FeatureColumn] = _register(
    *_onehot_entries(),
    # -- VAEP spatial (start/end polar + movement) ---------------------------------------------
    FeatureColumn(
        name="start_dist_to_goal",
        definition="Straight-line distance (m) from the action's start location to the centre of the opponent goal.",
        unit="metres",
        emitting_module=_M_SPATIAL,
    ),
    FeatureColumn(
        name="start_angle_to_goal",
        definition=(
            "Angle (radians) of the action's start location relative to the opponent goal centre. Missing where the "
            "action has no start location."
        ),
        unit="radians",
        emitting_module=_M_SPATIAL,
    ),
    FeatureColumn(
        name="end_dist_to_goal",
        definition="Straight-line distance (m) from the action's end location to the centre of the opponent goal.",
        unit="metres",
        emitting_module=_M_SPATIAL,
    ),
    FeatureColumn(
        name="end_angle_to_goal",
        definition=(
            "Angle (radians) of the action's end location relative to the opponent goal centre. Missing where the "
            "action has no end location."
        ),
        unit="radians",
        emitting_module=_M_SPATIAL,
    ),
    FeatureColumn(
        name="movement",
        definition="Total straight-line distance (m) the ball travelled during the action (start to end).",
        unit="metres",
        emitting_module=_M_SPATIAL,
    ),
    FeatureColumn(
        name="mov",
        definition=(
            "Straight-line distance (m) between a previous action's end and the current action's start, per gamestate "
            "slot."
        ),
        unit="metres",
        emitting_module=_M_SPATIAL,
    ),
    # -- VAEP context (goalscore + team) --------------------------------------------------------
    FeatureColumn(
        name="goalscore_team",
        definition="Goals scored so far by the team performing the current action (before this action).",
        unit="count",
        emitting_module=_M_CONTEXT,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="goalscore_opponent",
        definition="Goals scored so far by the opponent of the team performing the current action.",
        unit="count",
        emitting_module=_M_CONTEXT,
        higher_is_better=False,
    ),
    FeatureColumn(
        name="goalscore_diff",
        definition="Goal difference (own minus opponent) for the acting team before the current action.",
        unit="count",
        emitting_module=_M_CONTEXT,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="team_1",
        definition=(
            "1 if the team that performed previous action a1 is the same as the current action's team (possession "
            "kept), else 0 (float64). Missing (NaN) where one of the two team ids is missing."
        ),
        unit="dimensionless",
        emitting_module=_M_CONTEXT,
    ),
    FeatureColumn(
        name="team_2",
        definition=(
            "1 if the team that performed previous action a2 is the same as the current action's team (possession "
            "kept), else 0 (float64). Missing (NaN) where one of the two team ids is missing."
        ),
        unit="dimensionless",
        emitting_module=_M_CONTEXT,
    ),
    # -- VAEP temporal --------------------------------------------------------------------------
    FeatureColumn(
        name="time_seconds_overall",
        definition="Seconds elapsed since kickoff (period-start offsets added; previous-period stoppage ignored).",
        unit="seconds",
        emitting_module=_M_TEMPORAL,
    ),
    FeatureColumn(
        name="time_delta_1",
        definition="Seconds between the current action a0 and the previous action a1.",
        unit="seconds",
        emitting_module=_M_TEMPORAL,
    ),
    FeatureColumn(
        name="time_delta_2",
        definition="Seconds between the current action a0 and the action a2 (two actions earlier).",
        unit="seconds",
        emitting_module=_M_TEMPORAL,
    ),
    # -- SPADL enrichers (launch + game state) --------------------------------------------------
    FeatureColumn(
        name="is_launch",
        definition=(
            "True if the action is a deliberate long distribution pass (length above the long threshold), else False."
        ),
        unit="dimensionless",
        emitting_module=_M_SPADL_UTILS,
    ),
    FeatureColumn(
        name="game_state",
        definition="Scoreline context for the acting team at the action: 'winning', 'losing', or 'drawing'; "
        "missing on a row with no team (it has no side).",
        unit="dimensionless",
        emitting_module=_M_SPADL_UTILS,
    ),
    # -- Tracking action-context (TF-20) --------------------------------------------------------
    FeatureColumn(
        name="nearest_defender_distance",
        definition="Distance (m) from the acting player to the nearest opponent at the linked tracking frame.",
        unit="metres",
        emitting_module=_M_KERNELS,
        attribution=_A_LUCEY,
    ),
    FeatureColumn(
        name="actor_speed",
        definition="Speed (m/s) of the acting player at the linked tracking frame.",
        unit="m/s",
        emitting_module=_M_KERNELS,
        attribution=_A_ANZER_BAUER,
    ),
    FeatureColumn(
        name="receiver_zone_density",
        definition="Number of opponents within a fixed radius of the action's end location at the linked frame.",
        unit="count",
        emitting_module=_M_KERNELS,
        attribution=_A_POWER,
    ),
    FeatureColumn(
        name="defenders_in_triangle_to_goal",
        definition=(
            "Number of opponents inside the triangle from the action's start location to the two goalposts "
            "(shot-blocking defenders)."
        ),
        unit="count",
        emitting_module=_M_KERNELS,
        attribution=_A_LUCEY,
    ),
    # -- Pre-shot GK position + angle (TF-21 / TF-24) -------------------------------------------
    FeatureColumn(
        name="pre_shot_gk_x",
        definition="Defending goalkeeper's x-coordinate (m, LTR-normalised) at the frame before a shot.",
        unit="metres",
        emitting_module=_M_KERNELS,
        attribution=_A_ANZER_BAUER,
    ),
    FeatureColumn(
        name="pre_shot_gk_y",
        definition="Defending goalkeeper's y-coordinate (m, LTR-normalised) at the frame before a shot.",
        unit="metres",
        emitting_module=_M_KERNELS,
        attribution=_A_ANZER_BAUER,
    ),
    FeatureColumn(
        name="pre_shot_gk_distance_to_goal",
        definition="Distance (m) from the defending goalkeeper to the centre of their own goal before a shot.",
        unit="metres",
        emitting_module=_M_KERNELS,
        attribution=_A_ANZER_BAUER,
    ),
    FeatureColumn(
        name="pre_shot_gk_distance_to_shot",
        definition="Distance (m) from the defending goalkeeper to the shot location before a shot.",
        unit="metres",
        emitting_module=_M_KERNELS,
        attribution=_A_ANZER_BAUER,
    ),
    FeatureColumn(
        name="pre_shot_gk_angle_off_goal_line",
        definition=(
            "Signed angle (radians) of the defending goalkeeper off the goal line, seen from the goal centre, before a "
            "shot."
        ),
        unit="radians",
        emitting_module=_M_KERNELS,
        attribution=_A_ANZER_BAUER,
    ),
    FeatureColumn(
        name="pre_shot_gk_angle_to_shot_trajectory",
        definition=(
            "Signed angle (radians) between the defending goalkeeper and the shooter-to-goal trajectory before a shot."
        ),
        unit="radians",
        emitting_module=_M_KERNELS,
        attribution=_A_ANZER_BAUER,
    ),
    FeatureColumn(
        name="pre_shot_gk_reads_estimate",
        definition=(
            "True where the pre_shot_gk_* values of the shot rest on a place of the defending goalkeeper that the "
            "provider estimated and no camera saw. <NA> where the row has none of these values."
        ),
        unit="dimensionless",
        emitting_module=_M_KERNELS,
    ),
    # -- Actor pre-window motion (TF-3) ---------------------------------------------------------
    FeatureColumn(
        name="actor_arc_length_pre_window",
        definition="Path length (m) travelled by the acting player over the tracking window just before the action.",
        unit="metres",
        emitting_module=_M_KERNELS,
    ),
    FeatureColumn(
        name="actor_displacement_pre_window",
        definition=(
            "Straight-line displacement (m) of the acting player over the tracking window just before the action."
        ),
        unit="metres",
        emitting_module=_M_KERNELS,
    ),
    # -- Player influence + actor reachable area (TF-33 / TF-36) --------------------------------
    FeatureColumn(
        name="actor_reachable_area_m2",
        definition="Pitch area (m^2) the acting player uniquely reaches before any opponent, at the linked frame.",
        unit="m^2",
        emitting_module=_M_PLAYER_INFLUENCE,
        attribution=_A_SPEARMAN_2018,
    ),
    FeatureColumn(
        name="reachable_area_team",
        definition=(
            "Total pitch area (m^2) uniquely reached first by the acting team's outfield players at the linked frame."
        ),
        unit="m^2",
        emitting_module=_M_PLAYER_INFLUENCE,
        attribution=_A_SPEARMAN_2018,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="reachable_area_opponent",
        definition=(
            "Total pitch area (m^2) uniquely reached first by the opponent's outfield players at the linked frame."
        ),
        unit="m^2",
        emitting_module=_M_PLAYER_INFLUENCE,
        attribution=_A_SPEARMAN_2018,
        higher_is_better=False,
    ),
    FeatureColumn(
        name="reachable_area_diff",
        definition="Acting team minus opponent uniquely-reachable area (m^2) at the linked frame.",
        unit="m^2",
        emitting_module=_M_PLAYER_INFLUENCE,
        attribution=_A_SPEARMAN_2018,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="off_ball_xt_team",
        definition="Acting team's summed off-ball threat (pitch-control share x expected threat) at the linked frame.",
        unit="xT",
        emitting_module=_M_PLAYER_INFLUENCE,
        attribution=_A_SPEARMAN_2018,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="off_ball_xt_opponent",
        definition="Opponent's summed off-ball threat (pitch-control share x expected threat) at the linked frame.",
        unit="xT",
        emitting_module=_M_PLAYER_INFLUENCE,
        attribution=_A_SPEARMAN_2018,
        higher_is_better=False,
    ),
    FeatureColumn(
        name="off_ball_xt_diff",
        definition="Acting team minus opponent off-ball threat (xT) at the linked frame.",
        unit="xT",
        emitting_module=_M_PLAYER_INFLUENCE,
        attribution=_A_SPEARMAN_2018,
        higher_is_better=True,
    ),
    # -- Off-ball runs + line break (TF-4) ------------------------------------------------------
    FeatureColumn(
        name="n_off_ball_runners_pre_window",
        definition="Number of attacking teammates making a qualifying off-ball run in the window before the action.",
        unit="count",
        emitting_module=_M_OFF_BALL_RUNS,
    ),
    FeatureColumn(
        name="max_off_ball_run_displacement_pre_window",
        definition="Largest displacement (m) among the attacking teammates' off-ball runs before the action.",
        unit="metres",
        emitting_module=_M_OFF_BALL_RUNS,
    ),
    FeatureColumn(
        name="mean_off_ball_run_speed_pre_window",
        definition="Mean speed (m/s) of the attacking teammates' off-ball runs before the action.",
        unit="m/s",
        emitting_module=_M_OFF_BALL_RUNS,
    ),
    FeatureColumn(
        name="n_off_ball_runners_toward_goal_pre_window",
        definition="Number of off-ball runners moving toward the attacked goal before the action.",
        unit="count",
        emitting_module=_M_OFF_BALL_RUNS,
    ),
    FeatureColumn(
        name="line_break",
        definition="True if the action's trajectory breaks through the opponent's defensive line, else False.",
        unit="dimensionless",
        emitting_module=_M_OFF_BALL_RUNS,
    ),
    FeatureColumn(
        name="n_attackers_behind_line",
        definition="Number of attacking players positioned beyond the opponent's defensive line at the action.",
        unit="count",
        emitting_module=_M_OFF_BALL_RUNS,
    ),
    # -- Off-ball run valuation (TF-35) ---------------------------------------------------------
    FeatureColumn(
        name="run_value_target",
        definition=(
            "Value (pitch control x threat) of the dangerous space controlled by the off-ball run that receives the "
            "pass."
        ),
        unit="xT",
        emitting_module=_M_RUN_VALUES,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="run_value_enabled_pass",
        definition="Threat of the space the pass exploits, attributed to the enabling off-ball run.",
        unit="xT",
        emitting_module=_M_RUN_VALUES,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="run_value_disruptive_sum",
        definition="Summed value of the disruptive off-ball runs that pulled defenders away on this action.",
        unit="xT",
        emitting_module=_M_RUN_VALUES,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="n_disruptive_runs",
        definition="Number of off-ball runs classified as disruptive (not the pass target) on this action; "
        "missing when a disruptive candidate has a window sample with no position.",
        unit="count",
        emitting_module=_M_RUN_VALUES,
    ),
    FeatureColumn(
        name="n_valued_disruptive_runs",
        definition="Number of disruptive runs whose value was resolvable (runner present in the linked frame).",
        unit="count",
        emitting_module=_M_RUN_VALUES,
    ),
    # -- Structural pass primitives (TF-45) -----------------------------------------------------
    FeatureColumn(
        name="structural_lbs",
        definition=(
            "Line Bypass Score: number of opponents removed from play along the attacking axis by a completed "
            "pass/carry."
        ),
        unit="count",
        emitting_module=_M_STRUCTURAL,
        attribution=_A_STRUCTURAL,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="structural_sgm",
        definition=(
            "Space Gain Metric: increase in open space (inverse defender density) from the passer to the receiver "
            "location."
        ),
        unit="dimensionless",
        emitting_module=_M_STRUCTURAL,
        attribution=_A_STRUCTURAL,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="structural_sdi",
        definition=(
            "Structural Disruption Index: change (m) in the receiver's distance from the opponents' positional "
            "centroid due to the pass."
        ),
        unit="metres",
        emitting_module=_M_STRUCTURAL,
        attribution=_A_STRUCTURAL,
        higher_is_better=True,
    ),
    # -- Packing (TF-49) ------------------------------------------------------------------------
    FeatureColumn(
        name="packing_made",
        definition=(
            "Number of opponents bypassed (taken out of the defensive phase) by a completed pass, cross, or carry."
        ),
        unit="count",
        emitting_module=_M_PACKING,
        attribution=_A_STRUCTURAL,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="packing_net",
        definition="Directional packing: bypassed opponents weighted +1 forward / +0.5 sideways / -1 backward.",
        unit="count",
        emitting_module=_M_PACKING,
        attribution=_A_STRUCTURAL,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="packing_goal_threat",
        definition=(
            "Number of bypassed opponents who were among the last defensive-line players (goal-threatening packing)."
        ),
        unit="count",
        emitting_module=_M_PACKING,
        attribution=_A_STRUCTURAL,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="packing_secured",
        definition="True if the packed pass was received and secured by a teammate, else False.",
        unit="dimensionless",
        emitting_module=_M_PACKING,
    ),
    FeatureColumn(
        name="packing_receiver_player_id",
        definition="Identifier of the teammate who receives the packed pass (NaN if unresolved).",
        unit="dimensionless",
        emitting_module=_M_PACKING,
    ),
    # -- OBSO (TF-40) ---------------------------------------------------------------------------
    FeatureColumn(
        name="obso_actual",
        definition=(
            "Off-Ball Scoring Opportunity at the actual pass target (pitch control x ball transition x expected "
            "threat)."
        ),
        unit="probability",
        emitting_module=_M_OBSO,
        attribution=_A_SPEARMAN_2018,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="obso_optimal",
        definition="Best Off-Ball Scoring Opportunity available across all teammate positions at the action frame.",
        unit="probability",
        emitting_module=_M_OBSO,
        attribution=_A_SPEARMAN_2018,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="obso_peak",
        definition="Maximum Off-Ball Scoring Opportunity at the pass target across the frame window.",
        unit="probability",
        emitting_module=_M_OBSO,
        attribution=_A_SPEARMAN_2018,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="obso_epv_source",
        definition=(
            "Provenance of the expected-possession-value surface used for OBSO: 'xt', 'synthetic', or 'injected'."
        ),
        unit="dimensionless",
        emitting_module=_M_OBSO,
    ),
    # -- PAUSA (TF-42) --------------------------------------------------------------------------
    FeatureColumn(
        name="pausa_temporal",
        definition="Temporal pass judgment: actual OBSO / peak OBSO in the window (1.0 = released at the best moment).",
        unit="ratio",
        emitting_module=_M_PAUSA,
        attribution=_A_PAUSA,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="pausa_spatial",
        definition="Spatial pass selection: actual OBSO / best available OBSO (1.0 = the best receiver was chosen).",
        unit="ratio",
        emitting_module=_M_PAUSA,
        attribution=_A_PAUSA,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="pausa_composite",
        definition="PAUSA pass quality: temporal x spatial (1.0 = perfectly timed and targeted).",
        unit="ratio",
        emitting_module=_M_PAUSA,
        attribution=_A_PAUSA,
        higher_is_better=True,
    ),
    # -- Space creation (TF-41) -----------------------------------------------------------------
    FeatureColumn(
        name="space_created_m2",
        definition=(
            "Off-ball scoring space (m^2 equivalent) the acting player generates for the attack (leave-one-out OBSO)."
        ),
        unit="m^2",
        emitting_module=_M_SPACE_CREATION,
        attribution=_A_FERNANDEZ_BORNN,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="space_denied_m2_opponent",
        definition="Off-ball scoring space (m^2 equivalent) the acting player denies the opponent in rest-defence.",
        unit="m^2",
        emitting_module=_M_SPACE_CREATION,
        attribution=_A_FERNANDEZ_BORNN,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="space_opponent_source",
        definition=(
            "Provenance of the opponent-perspective measurement: 'resolved' (two teams in the frame) "
            "or 'unresolved_one_team' (a one-team SB360 FOV crop -- space_denied_m2_opponent is NaN)."
        ),
        unit="dimensionless",
        emitting_module=_M_SPACE_CREATION,
    ),
    # -- Team shape envelope (TF-31 / TF-44) ----------------------------------------------------
    FeatureColumn(
        name="team_shape_centroid_x_attacking",
        definition="Attacking team's positional centroid x-coordinate (m) at the linked frame.",
        unit="metres",
        emitting_module=_M_TEAM_SHAPE,
        attribution=_A_TEAM_SHAPE,
    ),
    FeatureColumn(
        name="team_shape_centroid_x_defending",
        definition="Defending team's positional centroid x-coordinate (m) at the linked frame.",
        unit="metres",
        emitting_module=_M_TEAM_SHAPE,
        attribution=_A_TEAM_SHAPE,
    ),
    FeatureColumn(
        name="team_shape_centroid_y_attacking",
        definition="Attacking team's positional centroid y-coordinate (m) at the linked frame.",
        unit="metres",
        emitting_module=_M_TEAM_SHAPE,
        attribution=_A_TEAM_SHAPE,
    ),
    FeatureColumn(
        name="team_shape_centroid_y_defending",
        definition="Defending team's positional centroid y-coordinate (m) at the linked frame.",
        unit="metres",
        emitting_module=_M_TEAM_SHAPE,
        attribution=_A_TEAM_SHAPE,
    ),
    FeatureColumn(
        name="team_shape_convex_hull_area_attacking",
        definition="Area (m^2) of the convex hull enclosing the attacking team's outfield players.",
        unit="m^2",
        emitting_module=_M_TEAM_SHAPE,
        attribution=_A_TEAM_SHAPE,
    ),
    FeatureColumn(
        name="team_shape_convex_hull_area_defending",
        definition="Area (m^2) of the convex hull enclosing the defending team's outfield players.",
        unit="m^2",
        emitting_module=_M_TEAM_SHAPE,
        attribution=_A_TEAM_SHAPE,
    ),
    FeatureColumn(
        name="team_shape_team_length_attacking",
        definition="Longitudinal spread (m, x-extent) of the attacking team's outfield players.",
        unit="metres",
        emitting_module=_M_TEAM_SHAPE,
        attribution=_A_TEAM_SHAPE,
    ),
    FeatureColumn(
        name="team_shape_team_length_defending",
        definition="Longitudinal spread (m, x-extent) of the defending team's outfield players.",
        unit="metres",
        emitting_module=_M_TEAM_SHAPE,
        attribution=_A_TEAM_SHAPE,
    ),
    FeatureColumn(
        name="team_shape_team_width_attacking",
        definition="Lateral spread (m, y-extent) of the attacking team's outfield players.",
        unit="metres",
        emitting_module=_M_TEAM_SHAPE,
        attribution=_A_TEAM_SHAPE,
    ),
    FeatureColumn(
        name="team_shape_team_width_defending",
        definition="Lateral spread (m, y-extent) of the defending team's outfield players.",
        unit="metres",
        emitting_module=_M_TEAM_SHAPE,
        attribution=_A_TEAM_SHAPE,
    ),
    FeatureColumn(
        name="team_shape_stretch_index_attacking",
        definition="Mean distance (m) of the attacking team's players from their centroid (dispersion).",
        unit="metres",
        emitting_module=_M_TEAM_SHAPE,
        attribution=_A_TEAM_SHAPE,
    ),
    FeatureColumn(
        name="team_shape_stretch_index_defending",
        definition="Mean distance (m) of the defending team's players from their centroid (dispersion).",
        unit="metres",
        emitting_module=_M_TEAM_SHAPE,
        attribution=_A_TEAM_SHAPE,
    ),
    FeatureColumn(
        name="team_shape_defensive_line_height_attacking",
        definition="Height (m up the pitch) of the attacking team's deepest defensive line.",
        unit="metres",
        emitting_module=_M_TEAM_SHAPE,
        attribution=_A_TEAM_SHAPE,
    ),
    FeatureColumn(
        name="team_shape_defensive_line_height_defending",
        definition="Height (m up the pitch) of the defending team's deepest defensive line.",
        unit="metres",
        emitting_module=_M_TEAM_SHAPE,
        attribution=_A_TEAM_SHAPE,
    ),
    FeatureColumn(
        name="team_shape_inter_line_gap_1_attacking",
        definition="Gap (m) between the first and second defensive lines of the attacking team.",
        unit="metres",
        emitting_module=_M_TEAM_SHAPE,
        attribution=_A_TEAM_SHAPE,
    ),
    FeatureColumn(
        name="team_shape_inter_line_gap_1_defending",
        definition="Gap (m) between the first and second defensive lines of the defending team.",
        unit="metres",
        emitting_module=_M_TEAM_SHAPE,
        attribution=_A_TEAM_SHAPE,
    ),
    FeatureColumn(
        name="team_shape_inter_line_gap_2_attacking",
        definition="Gap (m) between the second and third defensive lines of the attacking team.",
        unit="metres",
        emitting_module=_M_TEAM_SHAPE,
        attribution=_A_TEAM_SHAPE,
    ),
    FeatureColumn(
        name="team_shape_inter_line_gap_2_defending",
        definition="Gap (m) between the second and third defensive lines of the defending team.",
        unit="metres",
        emitting_module=_M_TEAM_SHAPE,
        attribution=_A_TEAM_SHAPE,
    ),
    FeatureColumn(
        name="team_shape_n_outfield_players_attacking",
        definition="Number of the attacking team's outfield players visible in the frame.",
        unit="count",
        emitting_module=_M_TEAM_SHAPE,
        attribution=_A_TEAM_SHAPE,
    ),
    FeatureColumn(
        name="team_shape_n_outfield_players_defending",
        definition="Number of the defending team's outfield players visible in the frame.",
        unit="count",
        emitting_module=_M_TEAM_SHAPE,
        attribution=_A_TEAM_SHAPE,
    ),
    # -- Shape graph (TF-39) --------------------------------------------------------------------
    FeatureColumn(
        name="shape_graph_density_attacking",
        definition="Edge density of the attacking team's shape graph (realised vs possible proximity connections).",
        unit="ratio",
        emitting_module=_M_SHAPE_GRAPH,
        attribution=_A_SOTUDEH,
    ),
    FeatureColumn(
        name="shape_graph_density_defending",
        definition="Edge density of the defending team's shape graph (realised vs possible proximity connections).",
        unit="ratio",
        emitting_module=_M_SHAPE_GRAPH,
        attribution=_A_SOTUDEH,
    ),
    FeatureColumn(
        name="shape_graph_mean_stability_attacking",
        definition="Mean angular stability of the attacking team's shape-graph edges (formation rigidity).",
        unit="dimensionless",
        emitting_module=_M_SHAPE_GRAPH,
        attribution=_A_SOTUDEH,
    ),
    FeatureColumn(
        name="shape_graph_mean_stability_defending",
        definition="Mean angular stability of the defending team's shape-graph edges (formation rigidity).",
        unit="dimensionless",
        emitting_module=_M_SHAPE_GRAPH,
        attribution=_A_SOTUDEH,
    ),
    FeatureColumn(
        name="shape_graph_n_edges_attacking",
        definition="Number of edges in the attacking team's stable shape graph.",
        unit="count",
        emitting_module=_M_SHAPE_GRAPH,
        attribution=_A_SOTUDEH,
    ),
    FeatureColumn(
        name="shape_graph_n_edges_defending",
        definition="Number of edges in the defending team's stable shape graph.",
        unit="count",
        emitting_module=_M_SHAPE_GRAPH,
        attribution=_A_SOTUDEH,
    ),
    # -- Shape graph batch (compute_shape_graphs, spec 2026-11-08 tracking-batch W5.2) ----------------------------
    FeatureColumn(
        name="n_players",
        definition="Selected outfield players of the team-frame (not the ball, not a goalkeeper, a known position).",
        unit="count",
        emitting_module=_M_SHAPE_GRAPH,
        attribution=_A_SOTUDEH,
    ),
    FeatureColumn(
        name="n_edges",
        definition="Number of edges in the team-frame's stable shape graph.",
        unit="count",
        emitting_module=_M_SHAPE_GRAPH,
        attribution=_A_SOTUDEH,
    ),
    FeatureColumn(
        name="density",
        definition="Edge density of the team-frame's shape graph: n_edges / (n_players * (n_players - 1) / 2).",
        unit="ratio",
        emitting_module=_M_SHAPE_GRAPH,
        attribution=_A_SOTUDEH,
    ),
    FeatureColumn(
        name="mean_stability",
        definition="Mean angular stability (degrees) of the team-frame's shape-graph edges; NaN with no edges.",
        unit="degrees",
        emitting_module=_M_SHAPE_GRAPH,
        attribution=_A_SOTUDEH,
    ),
    FeatureColumn(
        name="shape_graph_source",
        definition=(
            "Provenance of the team-frame's graph and labels: ok / too_few_players / degenerate / "
            "direction_unresolved / incomplete_frame (an outfield row has no position: no graph); labels "
            "are set only for ok."
        ),
        unit="dimensionless",
        emitting_module=_M_SHAPE_GRAPH,
        attribution=_A_SOTUDEH,
    ),
    FeatureColumn(
        name="vertical",
        definition=(
            "Vertical role level B / DM / M / AM / F. Team-relative (spec 2026-11-08 tracking-batch W5.6): "
            "in the team's own frame with SPADL handedness, B is the team's own goal end."
        ),
        unit="dimensionless",
        emitting_module=_M_SHAPE_GRAPH,
        attribution=_A_SOTUDEH,
    ),
    FeatureColumn(
        name="horizontal",
        definition=(
            "Lateral role level L / LC / C / RC / R. Team-relative (spec 2026-11-08 tracking-batch W5.6): "
            "in the team's own frame with SPADL handedness, L is the left of a player who faces the attacked "
            "goal (high y for a team attacking +x, low y for -x)."
        ),
        unit="dimensionless",
        emitting_module=_M_SHAPE_GRAPH,
        attribution=_A_SOTUDEH,
    ),
    FeatureColumn(
        name="position_label",
        definition=(
            "Tactical position (e.g. LB, CDM, RCF) from the vertical and lateral levels. Team-relative "
            "(spec 2026-11-08 tracking-batch W5.6): in the team's own frame with SPADL handedness."
        ),
        unit="dimensionless",
        emitting_module=_M_SHAPE_GRAPH,
        attribution=_A_SOTUDEH,
    ),
    # -- Defensive line geometry (TF-14) --------------------------------------------------------
    FeatureColumn(
        name="defensive_line_x",
        definition="Mean x-coordinate (m) of the opponent's back line at the linked frame.",
        unit="metres",
        emitting_module=_M_DEFENSIVE_LINE,
        attribution=_A_DEFENSIVE_LINE,
    ),
    FeatureColumn(
        name="back_line_high_x",
        definition="x-coordinate (m) of the highest (most advanced) back-line defender.",
        unit="metres",
        emitting_module=_M_DEFENSIVE_LINE,
        attribution=_A_DEFENSIVE_LINE,
    ),
    FeatureColumn(
        name="back_n_count",
        definition="Number of players identified in the opponent's back line.",
        unit="count",
        emitting_module=_M_DEFENSIVE_LINE,
        attribution=_A_DEFENSIVE_LINE,
    ),
    FeatureColumn(
        name="compactness_x",
        definition="Longitudinal spread (m) of the opponent's back line (front-to-back compactness).",
        unit="metres",
        emitting_module=_M_DEFENSIVE_LINE,
        attribution=_A_DEFENSIVE_LINE,
    ),
    FeatureColumn(
        name="lateral_width",
        definition="Lateral spread (m) of the opponent's back line across the pitch.",
        unit="metres",
        emitting_module=_M_DEFENSIVE_LINE,
        attribution=_A_DEFENSIVE_LINE,
    ),
    FeatureColumn(
        name="max_lateral_gap",
        definition="Largest lateral gap (m) between adjacent back-line defenders.",
        unit="metres",
        emitting_module=_M_DEFENSIVE_LINE,
        attribution=_A_DEFENSIVE_LINE,
    ),
    # -- Dangerous Accessible Space (TF-28) -----------------------------------------------------
    FeatureColumn(
        name="das_team",
        definition="Dangerous Accessible Space (m^2) controlled by the acting team at the linked frame.",
        unit="m^2",
        emitting_module=_M_DAS,
        attribution=_A_DAS,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="das_opponent",
        definition="Dangerous Accessible Space (m^2) controlled by the opponent at the linked frame.",
        unit="m^2",
        emitting_module=_M_DAS,
        attribution=_A_DAS,
        higher_is_better=False,
    ),
    FeatureColumn(
        name="das_diff",
        definition="Acting team minus opponent Dangerous Accessible Space (m^2).",
        unit="m^2",
        emitting_module=_M_DAS,
        attribution=_A_DAS,
        higher_is_better=True,
    ),
    # -- Observed-region coverage (ADR-055) -------------------------------------------------------
    FeatureColumn(
        name="visible_area_fraction",
        definition=(
            "Share of the pitch the provider's freeze-frame actually observed, from the "
            "visible_area polygon CLIPPED to the pitch. 1.0 means the whole pitch was in view. "
            "NaN whenever visible_area_source is not 'observed' -- never 0.0, which would claim "
            "a measurement that the absent polygon does not support. Higher is better only in "
            "the sense that more of the scene is EVIDENCE; it says nothing about play."
        ),
        unit="ratio",
        emitting_module=_M_VISIBILITY,
        attribution=_A_SB360,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="visible_area_source",
        definition=(
            "Provenance of visible_area_fraction: observed / no_polygon / degenerate_polygon / "
            "unlinked. The three non-'observed' tokens are distinct facts with distinct remedies "
            "-- nothing was published, something unusable was published, or the action reached "
            "no frame at all."
        ),
        unit="dimensionless",
        emitting_module=_M_VISIBILITY,
        attribution=_A_SB360,
    ),
    # -- Players whom a camera saw (the provider estimated the others) -----------------------------
    *(
        FeatureColumn(
            name=f"detected_share_{side}_outfield",
            definition=(
                f"Outfield players of the {team} team whom a camera saw in the frame of the action, over its outfield "
                "players in that frame. 1.0 means that each of their positions was measured; below 1.0 the provider "
                "estimated some, or gave no place. Missing when detection_coverage_source is not provider_flag or "
                "all_seen. It speaks of the evidence, not of the play."
            ),
            unit="ratio",
            emitting_module=_M_VISIBILITY,
            higher_is_better=True,
        )
        for side, team in (("own", "acting"), ("opponent", "other"))
    ),
    *(
        FeatureColumn(
            name=f"{who}_detected",
            definition=(
                f"True when a camera saw {what} in the frame of the action. False: the provider estimated the "
                "position, or gave none. Missing when the frame has no such row, or two."
            ),
            unit="dimensionless",
            emitting_module=_M_VISIBILITY,
        )
        for who, what in (
            ("own_keeper", "the keeper of the acting team"),
            ("opponent_keeper", "the keeper of the other team"),
            ("actor", "the player of the action"),
            ("ball", "the ball"),
        )
    ),
    FeatureColumn(
        name="detection_coverage_source",
        definition=(
            "What the detected columns of the action rest on: provider_flag (the provider says it for each player) / "
            "all_seen (the provider sees each player) / freeze_frame (a picture lists only whom it shows, so there is "
            "no share: read visible_area_fraction) / unlinked (no frame) / provider_not_classified."
        ),
        unit="dimensionless",
        emitting_module=_M_VISIBILITY,
    ),
    FeatureColumn(
        name="das_source",
        definition=(
            "Provenance of the DAS value: computed / unlinked / unscoreable_frame / team_unresolved / unscoreable_call."
        ),
        unit="dimensionless",
        emitting_module=_M_DAS,
        attribution=_A_DAS,
    ),
    # -- Ball contact (TF-79) -------------------------------------------------------------------
    FeatureColumn(
        name="first_contact_time",
        definition="Period-relative time (s) of the first detected ball contact in the action window; NaN if none.",
        unit="seconds",
        emitting_module=_M_BALL_CONTACT,
    ),
    FeatureColumn(
        name="first_contact_player_id",
        definition="Player who made the first detected ball contact in the action window; <NA> if unresolved.",
        unit="dimensionless",
        emitting_module=_M_BALL_CONTACT,
    ),
    FeatureColumn(
        name="first_contact_x",
        definition="Pitch x (metres, frame-LTR) of the first detected ball contact in the action window.",
        unit="metres",
        emitting_module=_M_BALL_CONTACT,
    ),
    FeatureColumn(
        name="first_contact_y",
        definition="Pitch y (metres, frame-LTR) of the first detected ball contact in the action window.",
        unit="metres",
        emitting_module=_M_BALL_CONTACT,
    ),
    FeatureColumn(
        name="first_contact_velocity_change_ms",
        definition="Ball velocity-vector change |dv| (m/s) at the first contact; separates a touch from flight noise.",
        unit="m/s",
        emitting_module=_M_BALL_CONTACT,
    ),
    FeatureColumn(
        name="first_contact_confidence",
        definition="First-contact detector confidence in [0,1] (break x proximity x detection); higher = stronger.",
        unit="probability",
        emitting_module=_M_BALL_CONTACT,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="first_contact_is_aerial",
        definition="Whether the ball was in the air at the first contact; <NA> where the provider gives no height.",
        unit="dimensionless",
        emitting_module=_M_BALL_CONTACT,
    ),
    FeatureColumn(
        name="first_contact_source",
        definition="Detection provenance of the first contact: rdp / velocity_break / both / unresolved.",
        unit="dimensionless",
        emitting_module=_M_BALL_CONTACT,
    ),
    FeatureColumn(
        name="first_contact_aerial_source",
        definition="Ball-z provenance at the first contact (ADR-125): measured / estimated / absent. "
        "On 'estimated' the provider guessed the height that is_aerial reads.",
        unit="dimensionless",
        emitting_module=_M_BALL_CONTACT,
    ),
    FeatureColumn(
        name="first_contact_state",
        definition="Whether the first contact of the action's window is known (ADR-124): contact / no_contact / "
        "not_known. not_known: a ball sample with no position lies at or before the earliest contact found, or the "
        "window holds such a sample and no contact, or its period has no frame, or it lies before the first frame of "
        "its period or after the last one, or the frames hold no ball track (freeze frames). A window in a hole of the "
        "frames keeps its answer. The "
        "first_contact_* values are set only for contact. <NA> where the action opens no window: the action has no "
        "time, or its time is a limit and not a measured time.",
        unit="dimensionless",
        emitting_module=_M_BALL_CONTACT,
    ),
    # -- Pressure on actor (TF-2) ---------------------------------------------------------------
    FeatureColumn(
        name="pressure_on_actor",
        definition="Pressure exerted on the ball carrier by nearby opponents (default model); higher = more pressure.",
        unit="dimensionless",
        emitting_module=_M_PRESSURE,
        attribution=_A_ANDRIENKO,
    ),
    FeatureColumn(
        name="pressure_on_actor__andrienko_oval",
        definition="Pressure on the ball carrier from the Andrienko 2017 directional-oval model.",
        unit="dimensionless",
        emitting_module=_M_PRESSURE,
        attribution=_A_ANDRIENKO,
    ),
    # -- Pitch control at target (TF-7) ---------------------------------------------------------
    FeatureColumn(
        name="pitch_control_at_target__spearman",
        definition=(
            "Probability the acting team controls the action's target location (Spearman 2017 pitch-control model)."
        ),
        unit="probability",
        emitting_module=_M_PITCH_CONTROL,
        attribution=_A_SPEARMAN_2017,
    ),
    # -- GK influence (TF-15) -------------------------------------------------------------------
    FeatureColumn(
        name="gk_pitch_control_share_weighted",
        definition=(
            "Defending goalkeeper's threat-weighted share of pitch control at the frame (dominance where it matters). "
            "Where no camera saw the keeper it rests on the place that the provider estimated, and "
            "gk_influence_reads_estimate is true (ADR-109)."
        ),
        unit="ratio",
        emitting_module=_M_GK_INFLUENCE,
        attribution=_A_SPEARMAN_2018,
    ),
    FeatureColumn(
        name="gk_reachable_area_m2",
        definition=(
            "Pitch area (m^2) the defending goalkeeper uniquely reaches first at the frame. "
            "Where no camera saw the keeper it rests on the place that the provider estimated, and "
            "gk_influence_reads_estimate is true (ADR-109)."
        ),
        unit="m^2",
        emitting_module=_M_GK_INFLUENCE,
        attribution=_A_SPEARMAN_2018,
    ),
    FeatureColumn(
        name="gk_closing_time_min_s__six_yard_box",
        definition=(
            "Minimum time (s) for the defending goalkeeper to reach the six-yard-box zone. "
            "Where no camera saw the keeper it rests on the place that the provider estimated, and "
            "gk_influence_reads_estimate is true (ADR-109)."
        ),
        unit="seconds",
        emitting_module=_M_GK_INFLUENCE,
        attribution=_A_SPEARMAN_2018,
    ),
    FeatureColumn(
        name="gk_closing_time_mean_s__six_yard_box",
        definition=(
            "Mean time (s) for the defending goalkeeper to reach points across the six-yard-box zone. "
            "Where no camera saw the keeper it rests on the place that the provider estimated, and "
            "gk_influence_reads_estimate is true (ADR-109)."
        ),
        unit="seconds",
        emitting_module=_M_GK_INFLUENCE,
        attribution=_A_SPEARMAN_2018,
    ),
    FeatureColumn(
        name="gk_influence_reads_estimate",
        definition=(
            "True where the gk_* influence values of the action rest on a place of the defending goalkeeper that the "
            "provider estimated and no camera saw. <NA> where the row has none of these values."
        ),
        unit="dimensionless",
        emitting_module=_M_GK_INFLUENCE,
    ),
    # -- Cover shadows (TF-30) ------------------------------------------------------------------
    FeatureColumn(
        name="blocking_score",
        definition=(
            "Threat reduction from opponents' cover shadows blocking passing lanes to potential receivers. "
            "Non-negative BY CONSTRUCTION (clamped at zero), so it cannot express a defender whose "
            "positioning made things WORSE -- unlike the paper's SoccerMap-CNN counterfactual, which is "
            "signed. The underlying unclamped difference is argued non-negative structurally for the "
            "spearman and voronoi pitch-control methods, and verified empirically for fernandez_bornn."
        ),
        unit="xT",
        emitting_module=_M_COVER_SHADOWS,
        attribution=_A_CASCIOLI,
    ),
    FeatureColumn(
        name="n_blocked_receivers",
        definition="Number of potential receivers whose passing lane is blocked by a defender's cover shadow.",
        unit="count",
        emitting_module=_M_COVER_SHADOWS,
        attribution=_A_CASCIOLI,
    ),
    FeatureColumn(
        name="max_single_defender_blocking_score",
        definition=(
            "Largest blocking-score contribution from any single defender on this action. "
            "Non-negative BY CONSTRUCTION (clamped at zero), so it cannot express a defender whose "
            "positioning made things WORSE -- unlike the paper's SoccerMap-CNN counterfactual, which is "
            "signed. The underlying unclamped difference is argued non-negative structurally for the "
            "spearman and voronoi pitch-control methods, and verified empirically for fernandez_bornn."
        ),
        unit="xT",
        emitting_module=_M_COVER_SHADOWS,
        attribution=_A_CASCIOLI,
    ),
    FeatureColumn(
        name="blocked_threat_fraction",
        definition=(
            "Fraction of the total receiver threat blocked by opponents' cover shadows. "
            "Non-negative BY CONSTRUCTION (its numerator is the clamped blocking_score), so it cannot "
            "express a defender whose positioning made things WORSE -- unlike the paper's SoccerMap-CNN "
            "counterfactual, which is signed. The underlying unclamped difference is argued non-negative "
            "structurally for the spearman and voronoi pitch-control methods, and verified empirically "
            "for fernandez_bornn."
        ),
        unit="ratio",
        emitting_module=_M_COVER_SHADOWS,
        attribution=_A_CASCIOLI,
    ),
    FeatureColumn(
        name="max_single_defender_player_id",
        definition=(
            "Identity of the defender producing max_single_defender_blocking_score. "
            "POPULATED ONLY when add_cover_shadows is called with detailed=True; NA on the default "
            "detailed=False path, and NA wherever no defender earned an attribution. The cheap path "
            "can compute an identity but deliberately does not serve one: measured against the exact "
            "path on 970 qualifying actions it agreed only 0.157 of the time (95% CI [0.135, 0.181]) "
            "versus ~0.10 by chance, and the disagreements are not near-ties -- the median names a "
            "defender worth 1.6% of the true winner, and at the 90th percentile the named defender's "
            "exact contribution is zero. This is not a defect: the cheap path is faithful to a "
            "lane-based notion of 'blocks most' and the exact path to a pitch-control counterfactual, "
            "and the two rank the top of the list differently. Evidence: "
            "docs/research/cover_shadow_identity/."
        ),
        # No identifier token exists in the closed Unit vocabulary; "dimensionless" is the
        # least-wrong fit. Widening the Literal for one column would be a public contract change
        # (the speed_source -> "unavailable" precedent) that does not earn its cost here.
        unit="dimensionless",
        emitting_module=_M_COVER_SHADOWS,
        attribution=_A_CASCIOLI,
        # An identity has no direction -- "higher is better" is meaningless for a player id. Decided,
        # not forgotten; the five sibling cover-shadow columns are None for a different reason
        # (direction flips by perspective).
        higher_is_better=None,
    ),
    FeatureColumn(
        name="n_potential_receivers",
        definition=(
            "Number of teammates considered as potential pass receivers for the cover-shadow blocking computation."
        ),
        unit="count",
        emitting_module=_M_COVER_SHADOWS,
        attribution=_A_CASCIOLI,
    ),
    # -- Post-shot goalmouth geometry (TF-48) ---------------------------------------------------
    FeatureColumn(
        name="shot_crossing_y",
        definition=(
            "y-coordinate (m) where the shot's fitted trajectory crosses the goal plane (canonical attacked goal at "
            "x=105)."
        ),
        unit="metres",
        emitting_module=_M_SHOT_GOALMOUTH,
        attribution=_A_ANZER_BAUER,
    ),
    FeatureColumn(
        name="shot_crossing_z",
        definition="Height (m) at which the shot crosses the goal plane.",
        unit="metres",
        emitting_module=_M_SHOT_GOALMOUTH,
        attribution=_A_ANZER_BAUER,
    ),
    FeatureColumn(
        name="shot_crossing_confidence",
        definition="Confidence (0-1) of the fitted goal-plane crossing point.",
        unit="ratio",
        emitting_module=_M_SHOT_GOALMOUTH,
        attribution=_A_ANZER_BAUER,
    ),
    FeatureColumn(
        name="shot_crossing_source",
        definition="Provenance of the crossing estimate (trajectory-fit method or fallback).",
        unit="dimensionless",
        emitting_module=_M_SHOT_GOALMOUTH,
        attribution=_A_ANZER_BAUER,
    ),
    FeatureColumn(
        name="shot_fit_end_reason",
        definition="Why the trajectory-fit window ended: goal-plane straddle, trajectory break, or window cap.",
        unit="dimensionless",
        emitting_module=_M_SHOT_GOALMOUTH,
        attribution=_A_ANZER_BAUER,
    ),
    FeatureColumn(
        name="shot_fit_n_frames",
        definition="Number of tracking frames used to fit the post-contact shot trajectory.",
        unit="count",
        emitting_module=_M_SHOT_GOALMOUTH,
        attribution=_A_ANZER_BAUER,
    ),
    FeatureColumn(
        name="shot_fit_rmse",
        definition="Root-mean-square residual (m) of the shot-trajectory fit (lower = cleaner fit).",
        unit="metres",
        emitting_module=_M_SHOT_GOALMOUTH,
        attribution=_A_ANZER_BAUER,
        higher_is_better=False,
    ),
    FeatureColumn(
        name="shot_on_target_derived",
        definition="True if the fitted trajectory crosses within the goal frame (on target), else False.",
        unit="dimensionless",
        emitting_module=_M_SHOT_GOALMOUTH,
        attribution=_A_ANZER_BAUER,
    ),
    FeatureColumn(
        name="shot_speed",
        definition="Ball speed (m/s) over the contact segment of the shot.",
        unit="m/s",
        emitting_module=_M_SHOT_GOALMOUTH,
        attribution=_A_ANZER_BAUER,
    ),
    FeatureColumn(
        name="shot_time_to_goal_line",
        definition="Time (s) for the shot to travel from contact to the goal plane.",
        unit="seconds",
        emitting_module=_M_SHOT_GOALMOUTH,
        attribution=_A_ANZER_BAUER,
    ),
    FeatureColumn(
        name="shot_z_profile",
        definition="Flight-height profile class of the shot: rolling, airborne, or bounced.",
        unit="dimensionless",
        emitting_module=_M_SHOT_GOALMOUTH,
        attribution=_A_ANZER_BAUER,
    ),
    # -- Event/tracking sync quality (TF-6) -----------------------------------------------------
    FeatureColumn(
        name="sync_score_mean",
        definition="Mean event-to-tracking synchronization quality over the linked window (1.0 = perfectly aligned).",
        unit="ratio",
        emitting_module=_M_TRACKING_UTILS,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="sync_score_min",
        definition="Worst-case event-to-tracking synchronization quality over the linked window.",
        unit="ratio",
        emitting_module=_M_TRACKING_UTILS,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="sync_score_high_quality_frac",
        definition="Fraction of the linked window with high-quality event-to-tracking synchronization.",
        unit="ratio",
        emitting_module=_M_TRACKING_UTILS,
        higher_is_better=True,
    ),
    # -- ELASTIC v2 sync (TF-57; extended Needleman-Wunsch) -------------------------------------
    FeatureColumn(
        name="elastic_frame_id",
        definition="Tracking frame the ELASTIC-NW alignment places this action's START (touch) at.",
        unit="dimensionless",
        emitting_module=_M_ELASTIC,
        attribution=_A_ELASTIC,
    ),
    FeatureColumn(
        name="elastic_confidence",
        definition="Confidence (0-1) of the ELASTIC-NW event-start-to-frame alignment (the matched pairwise score).",
        unit="ratio",
        emitting_module=_M_ELASTIC,
        attribution=_A_ELASTIC,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="elastic_error_seconds",
        definition="Estimated time misalignment (s) between the action and its ELASTIC-NW-aligned start frame.",
        unit="seconds",
        emitting_module=_M_ELASTIC,
        attribution=_A_ELASTIC,
        higher_is_better=False,
    ),
    FeatureColumn(
        name="elastic_receive_frame_id",
        definition=(
            "Tracking frame of the action's END: a reception, from the ELASTIC-NW virtual event; a ball out or a goal, "
            "the first frame after the start frame where the ball leaves the pitch (set after the solve). NaN where "
            "none was matched, or where the ball does not leave the pitch before the next aligned action."
        ),
        unit="dimensionless",
        emitting_module=_M_ELASTIC,
        attribution=_A_ELASTIC,
    ),
    FeatureColumn(
        name="elastic_receive_confidence",
        definition="Confidence (0-1) of the ELASTIC-NW reception-frame alignment; 1.0 at a ball's leaving frame.",
        unit="ratio",
        emitting_module=_M_ELASTIC,
        attribution=_A_ELASTIC,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="elastic_receive_error_seconds",
        definition=(
            "Estimated time misalignment (s) between the expected reception time and its ELASTIC-NW-aligned frame; "
            "NaN for an end frame at the ball's leaving frame."
        ),
        unit="seconds",
        emitting_module=_M_ELASTIC,
        attribution=_A_ELASTIC,
        higher_is_better=False,
    ),
    # -- Restart-coordinate enrichment (ADR-025) ------------------------------------------------
    FeatureColumn(
        name="enriched_start_x",
        definition=(
            "Imputed action start x-coordinate (m) for restarts with a missing native coordinate (canonical start_x is "
            "never overwritten)."
        ),
        unit="metres",
        emitting_module=_M_GK_GEOMETRY,
    ),
    FeatureColumn(
        name="enriched_start_y",
        definition="Imputed action start y-coordinate (m) for restarts with a missing native coordinate.",
        unit="metres",
        emitting_module=_M_GK_GEOMETRY,
    ),
    FeatureColumn(
        name="enriched_end_x",
        definition="Imputed action end x-coordinate (m) for restarts with a missing native coordinate.",
        unit="metres",
        emitting_module=_M_GK_GEOMETRY,
    ),
    FeatureColumn(
        name="enriched_end_y",
        definition="Imputed action end y-coordinate (m) for restarts with a missing native coordinate.",
        unit="metres",
        emitting_module=_M_GK_GEOMETRY,
    ),
    FeatureColumn(
        name="start_coord_source",
        definition=(
            "Provenance tier of the imputed start coordinate (native / tracking_ball / tracking_gk / restart_prior / "
            "next_event / unresolved / tripwire_reverted)."
        ),
        unit="dimensionless",
        emitting_module=_M_GK_GEOMETRY,
    ),
    FeatureColumn(
        name="start_coord_confidence",
        definition="Confidence (0-1) of the imputed start coordinate.",
        unit="ratio",
        emitting_module=_M_GK_GEOMETRY,
    ),
    FeatureColumn(
        name="end_coord_source",
        definition=(
            "Provenance tier of the imputed end coordinate (native / tracking_ball / next_event / unresolved / etc.)."
        ),
        unit="dimensionless",
        emitting_module=_M_GK_GEOMETRY,
    ),
    FeatureColumn(
        name="end_coord_confidence",
        definition="Confidence (0-1) of the imputed end coordinate.",
        unit="ratio",
        emitting_module=_M_GK_GEOMETRY,
    ),
    # -- Possession segmentation ----------------------------------------------------------------
    FeatureColumn(
        name="possession_id",
        definition="Sequential identifier grouping consecutive actions into a single team possession.",
        unit="dimensionless",
        emitting_module=_M_SPADL_UTILS,
    ),
    # -- Defending-GK resolution (TF-13) --------------------------------------------------------
    FeatureColumn(
        name="defending_gk_player_id",
        definition=(
            "Identifier of the goalkeeper defending against the action (resolved from frames/roster; NaN before "
            "engagement). From events alone, the player of the last keeper action, who can be an outfield player."
        ),
        unit="dimensionless",
        emitting_module=_M_GK_RESOLVE,
    ),
    FeatureColumn(
        name="defending_gk_team_id",
        definition="Team of the goalkeeper in defending_gk_player_id; missing if no keeper is known.",
        unit="dimensionless",
        emitting_module="silly_kicks.keeper_identity",
    ),
    # -- GK role + pre-shot GK context (spadl enrichers) ----------------------------------------
    FeatureColumn(
        name="gk_role",
        definition="Goalkeeper's role for the action, e.g. 'distribution' (NaN for non-keeper actions).",
        unit="dimensionless",
        emitting_module=_M_SPADL_UTILS,
    ),
    FeatureColumn(
        name="gk_was_distributing",
        definition="True if the defending goalkeeper was distributing the ball in the possession preceding the shot.",
        unit="dimensionless",
        emitting_module=_M_SPADL_UTILS,
    ),
    FeatureColumn(
        name="gk_was_engaged",
        definition="True if the defending goalkeeper was actively engaged in play before the shot.",
        unit="dimensionless",
        emitting_module=_M_SPADL_UTILS,
    ),
    FeatureColumn(
        name="gk_actions_in_possession",
        definition="Number of goalkeeper actions in the possession preceding the shot.",
        unit="count",
        emitting_module=_M_SPADL_UTILS,
    ),
    FeatureColumn(
        name="gk_pass_length_m",
        definition="Length (m) of the goalkeeper distribution pass (NaN on non-distribution rows).",
        unit="metres",
        emitting_module=_M_SPADL_UTILS,
    ),
    FeatureColumn(
        name="gk_pass_length_class",
        definition="Goalkeeper distribution length class: short, medium, or long.",
        unit="dimensionless",
        emitting_module=_M_SPADL_UTILS,
    ),
    FeatureColumn(
        name="gk_xt_delta",
        definition="Expected-threat gain of a successful goalkeeper distribution (xT of end zone minus start zone).",
        unit="xT",
        emitting_module=_M_SPADL_UTILS,
    ),
    # -- Ghost-GK positioning model (TF-18) -----------------------------------------------------
    FeatureColumn(
        name="ghost_gk_x",
        definition=(
            "League-average 'ghost' goalkeeper's expected x-coordinate (m) for the same game state (positioning "
            "baseline)."
        ),
        unit="metres",
        emitting_module=_M_GHOST_GK,
        attribution=_A_GHOST_GK,
    ),
    FeatureColumn(
        name="ghost_gk_y",
        definition=(
            "League-average 'ghost' goalkeeper's expected y-coordinate (m) for the same game state (positioning "
            "baseline)."
        ),
        unit="metres",
        emitting_module=_M_GHOST_GK,
        attribution=_A_GHOST_GK,
    ),
    FeatureColumn(
        name="ghost_gk_source",
        definition=(
            "Provenance of the ghost-GK position: computed / velocity_unavailable (the frame source "
            "structurally cannot carry kinematics, so the model is refused rather than served "
            "imputed features) / no_keeper (the action reached a frame carrying no defending "
            "goalkeeper) / unlinked (the action reached no frame) / goal_end_unresolved (the goal that the "
            "keeper defends is not known) / direction_unresolved (the attacking direction of the acting "
            "team is not known) / incomplete_frame (a row the model "
            "reads has no position, or the ball has no velocity, so the position is missing) / "
            "score_or_phase_unknown (the score or the phase of the frame hangs on an action with no time)."
        ),
        unit="dimensionless",
        emitting_module=_M_GHOST_GK,
        attribution=_A_GHOST_GK,
    ),
    # -- Per-event defensive credit (TF-51) -----------------------------------------------------
    FeatureColumn(
        name="defensive_credit_net",
        definition=(
            "Net signed defensive credit for the defending team on this action (credit minus debit). Missing (NaN) "
            "where a rule can credit the action but cannot decide it (an input that the rule reads is missing) "
            "and where the action has no period (ADR-141). Three other missing inputs still give a "
            "number with no mark (listed in ADR-141)."
        ),
        unit="xT",
        emitting_module=_M_DEFENSIVE_CREDIT,
        attribution=_A_DEFENSIVE_CREDIT,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="defensive_credit_plus",
        definition=(
            "Sum of positive defensive credit awarded to the defending team on this action. Missing (NaN) "
            "where a rule can credit the action but cannot decide it (an input that the rule reads is missing) "
            "and where the action has no period (ADR-141). Three other missing inputs still give a "
            "number with no mark (listed in ADR-141)."
        ),
        unit="xT",
        emitting_module=_M_DEFENSIVE_CREDIT,
        attribution=_A_DEFENSIVE_CREDIT,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="defensive_credit_minus",
        definition=(
            "Sum of negative defensive credit (debit) charged to the defending team on this action. Missing (NaN) "
            "where a rule can credit the action but cannot decide it (an input that the rule reads is missing) "
            "and where the action has no period (ADR-141). Three other missing inputs still give a "
            "number with no mark (listed in ADR-141)."
        ),
        unit="xT",
        emitting_module=_M_DEFENSIVE_CREDIT,
        attribution=_A_DEFENSIVE_CREDIT,
    ),
    FeatureColumn(
        name="n_defensive_credits",
        definition=(
            "Number of defensive credit/debit rows attributed on this action. Missing (<NA>) "
            "where a rule can credit the action but cannot decide it (an input that the rule reads is missing) "
            "and where the action has no period (ADR-141). Three other missing inputs still give a "
            "number with no mark (listed in ADR-141)."
        ),
        unit="count",
        emitting_module=_M_DEFENSIVE_CREDIT,
        attribution=_A_DEFENSIVE_CREDIT,
    ),
    # -- Pressure-commitment cue (TF-51 v2 Item 5) ----------------------------------------------
    FeatureColumn(
        name="press_commitment",
        definition=(
            "Least-squares slope of the pressing defender's closing-speed over the pre-action window; "
            "positive = COMMITS (drives in), negative = CONTAINS (jockeys/brakes)."
        ),
        unit="m/s^2",
        emitting_module=_M_PRESS_COMMITMENT,
        attribution=_A_PRESS_COMMITMENT,
        higher_is_better=None,  # style descriptor -- neither committing nor containing is universally better
    ),
    FeatureColumn(
        name="press_commitment_closing_speed",
        definition="Pressing defender's closing speed toward the actor at the action frame (context).",
        unit="m/s",
        emitting_module=_M_PRESS_COMMITMENT,
        attribution=_A_PRESS_COMMITMENT,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="press_commitment_source",
        definition=(
            "Provenance of the cue: computed / no_pressing_defender / velocity_unavailable / "
            "window_too_short / degenerate_axis / unlinked."
        ),
        unit="dimensionless",
        emitting_module=_M_PRESS_COMMITMENT,
        attribution=_A_PRESS_COMMITMENT,
    ),
    # -- Trained state-anchored models (TF-16 / TF-17) ------------------------------------------
    FeatureColumn(
        name="xshot_occurrence",
        definition="Modelled probability that the in-possession team attempts a shot within ~1 s of the frame.",
        unit="probability",
        emitting_module=_M_XSHOT,
        attribution=_A_XSHOT,
    ),
    FeatureColumn(
        name="xcross_attempt",
        definition="Modelled probability that the in-possession team attempts a cross within ~1 s of the frame.",
        unit="probability",
        emitting_module=_M_XCROSS,
        attribution=_A_XCROSS,
    ),
    # Velocity-keyed variant provenance (closed set {default, position_only, custom}). Distinct from a
    # value: which model auto-select served, so a NaN->value change on SB360 is auditable per action.
    FeatureColumn(
        name="xshot_occurrence_variant",
        definition=(
            "Provenance of the served xS variant (velocity-keyed auto-select): 'default' (velocity "
            "model), 'position_only' (velocity-less SB360 freeze frames), or 'custom' (explicit model=)."
        ),
        unit="dimensionless",
        emitting_module=_M_XSHOT,
    ),
    FeatureColumn(
        name="xcross_attempt_variant",
        definition=(
            "Provenance of the served xCross variant (velocity-keyed auto-select): 'default', "
            "'position_only' (velocity-less SB360), or 'custom' (explicit model=)."
        ),
        unit="dimensionless",
        emitting_module=_M_XCROSS,
    ),
    FeatureColumn(
        name="ghost_gk_variant",
        definition=(
            "Provenance of the served ghost-GK variant (velocity-keyed auto-select): 'default', "
            "'position_only' (velocity-less SB360), or 'custom' (explicit model=)."
        ),
        unit="dimensionless",
        emitting_module=_M_GHOST_GK,
    ),
    # -- TF-60 rest-defense Layer-1 structure KPIs (restdefense._structure) ---------------------
    FeatureColumn(
        name="rd_num_superiority",
        definition=(
            "Numerical superiority behind the ball: (# in-possession-team players between the ball "
            "and its own goal) minus (# opponent players in the same band), keeper excluded."
        ),
        unit="count",
        emitting_module=_M_RESTDEFENSE,
        attribution=_A_FORCHER_2023,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="rd_num_superiority_gk",
        definition=(
            "As rd_num_superiority but INCLUDING the in-possession team's keeper in its count when "
            "the keeper is behind the ball (the coaches' '+1'; the novel GK-inclusive variant)."
        ),
        unit="count",
        emitting_module=_M_RESTDEFENSE,
        attribution=_A_FORCHER_2023,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="rd_zone_occupancy",
        definition=(
            "Headcount of the in-possession team's players (keeper included) inside the "
            "danger-behind-the-line zone (between the rearguard line and the own goal)."
        ),
        unit="count",
        emitting_module=_M_RESTDEFENSE,
        attribution=_A_PETERS_2025,
    ),
    FeatureColumn(
        name="rd_line_height",
        definition="Rearguard defensive-line distance (m) from the in-possession team's own goal.",
        unit="metres",
        emitting_module=_M_RESTDEFENSE,
        attribution=_A_DEFENSIVE_LINE,
    ),
    FeatureColumn(
        name="rd_line_height_relative",
        definition=(
            "Rearguard-line height minus ball height, both measured from the own goal (m); "
            "negative means the line sits behind the ball."
        ),
        unit="metres",
        emitting_module=_M_RESTDEFENSE,
        attribution=_A_DEFENSIVE_LINE,
    ),
    FeatureColumn(
        name="rd_compactness_x",
        definition="Longitudinal (x) spread of the in-possession team's rearguard back line (m).",
        unit="metres",
        emitting_module=_M_RESTDEFENSE,
        attribution=_A_DEFENSIVE_LINE,
    ),
    FeatureColumn(
        name="rd_width",
        definition="Rearguard lateral width (m) -- the y-spread of the in-possession team's back line.",
        unit="metres",
        emitting_module=_M_RESTDEFENSE,
        attribution=_A_DEFENSIVE_LINE,
    ),
    FeatureColumn(
        name="rd_depth",
        definition="Whole-team front-to-back length (m) of the in-possession team's outfield shape.",
        unit="metres",
        emitting_module=_M_RESTDEFENSE,
        attribution=_A_TEAM_SHAPE,
    ),
    FeatureColumn(
        name="rd_shape_2_3_vs_3_2",
        definition=(
            "Rest-defense stagger label 'n_deeper-n_shallower' from the largest-gap 2-line split of "
            "the behind-the-ball outfield unit (e.g. '3-2' / '2-3'; a generic 'n-m' off 5 players)."
        ),
        unit="dimensionless",
        emitting_module=_M_RESTDEFENSE,
    ),
    FeatureColumn(
        name="rd_gk_line_height",
        definition="In-possession team's keeper distance (m) from its own goal.",
        unit="metres",
        emitting_module=_M_RESTDEFENSE,
        attribution=_A_FIFA_2022,
    ),
    FeatureColumn(
        name="rd_gk_to_line_distance",
        definition=(
            "Keeper height minus rearguard-line height (m) for the in-possession team (the FIFA "
            "coupled-unit gap); usually negative (keeper deeper than the line)."
        ),
        unit="metres",
        emitting_module=_M_RESTDEFENSE,
        attribution=_A_FIFA_2022,
    ),
    FeatureColumn(
        name="rd_gk_reads_estimate",
        definition=(
            "True where the rest-defense metrics that read the keeper rest on a place that the provider estimated and "
            "no camera saw (ADR-109); nearly always so on Gradient Sports and SkillCorner. <NA>: no keeper value."
        ),
        unit="dimensionless",
        emitting_module=_M_RESTDEFENSE,
    ),
    FeatureColumn(
        name="keeper_estimated_share",
        definition=(
            "In a summary of a keeper or a match: of the rows with a mark, the share whose keeper is a place that the "
            "provider estimated and no camera saw (ADR-109). 0 = each keeper was seen."
        ),
        unit="ratio",
        emitting_module="silly_kicks.restdefense._compute",
    ),
    # -- TF-60 rest-defense Layer-2 danger valuation (restdefense._danger; PR2, ADR-081) ----------
    FeatureColumn(
        name="rd_attacker_space_control",
        definition=(
            "Opponent (counter-attacker) team's pitch-control share of the danger-behind-the-line "
            "zone Z (between the in-possession team's rearguard line and its own goal)."
        ),
        unit="ratio",
        emitting_module=_M_RESTDEFENSE_DANGER,
        attribution=_A_FORCHER_2023,
        higher_is_better=False,  # more opponent control of the rest-defense zone = worse for the defender
    ),
    FeatureColumn(
        name="rd_danger_behind_line",
        definition=(
            "Threat-weighted counter-danger of zone Z: the xT-toward-own-goal-weighted pitch-control "
            "threat of the opponent's dangerous receivers, with the in-possession keeper EXCLUDED "
            "from control (GK-blind)."
        ),
        unit="dimensionless",
        emitting_module=_M_RESTDEFENSE_DANGER,
        attribution=_A_NOVILLO_2025,
        higher_is_better=False,
    ),
    FeatureColumn(
        name="rd_danger_behind_line_gk",
        definition=(
            "As rd_danger_behind_line but with the in-possession keeper INCLUDED as a control agent "
            "(lambda_gk); the keeper's deterrent contribution is rd_danger_behind_line minus this."
        ),
        unit="dimensionless",
        emitting_module=_M_RESTDEFENSE_DANGER,
        attribution=_A_NOVILLO_2025,
        higher_is_better=False,
    ),
    FeatureColumn(
        name="rd_gk_coverage_behind_line",
        definition="In-possession keeper's mean share of its team's pitch control over the danger zone Z.",
        unit="ratio",
        emitting_module=_M_RESTDEFENSE_DANGER,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="rd_gk_reachable_coverage_m2",
        definition=(
            "Area (m^2) of zone Z the in-possession keeper can reach before any defender can "
            "(TF-15 reachable-area form); honest-NaN on velocity-less providers."
        ),
        unit="m^2",
        emitting_module=_M_RESTDEFENSE_DANGER,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="n_losses_open",
        definition="Of n_losses, the samples that can be no loss: the end of their possession hangs on a missing time.",
        unit="count",
        emitting_module="silly_kicks.restdefense._compute",
    ),
    # TF-60 Layer-3 counterfactual deterrent arms (restdefense._arms; ADR-089) are DELIBERATELY not
    # glossaried: an out-of-sample validity study found the outfield arms confounded with attacking
    # commitment, so they ship as experimental code, not public metrics, pending the
    # counterfactual-counter redesign. See docs/research/tf60_layer3_construct_validity/.
    # -- TF-59 PR2 GK shot-stopping (shot_stopping._compute) --------------------------------------
    FeatureColumn(
        name="shots_faced",
        definition=(
            "On-target, unblocked, in-play shots faced by this keeper in the match (own goals, "
            "blocked shots and the penalty shootout excluded); PSxG-presence is the on-target gate."
        ),
        unit="count",
        emitting_module=_M_SHOT_STOPPING,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="goals_conceded",
        definition="Goals scored on the on-target shots this keeper faced (successful shot-class actions).",
        unit="count",
        emitting_module=_M_SHOT_STOPPING,
        higher_is_better=False,
    ),
    FeatureColumn(
        name="psxg_faced",
        definition=(
            "Sum of injected Post-Shot xG over the on-target shots this keeper faced -- the expected "
            "goals conceded given shot quality."
        ),
        unit="xG",
        emitting_module=_M_SHOT_STOPPING,
        attribution=_A_GSAA,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="goals_prevented",
        definition=(
            "Goals Prevented == GSAA: sum(PSxG faced) minus goals conceded -- goals saved above the "
            "post-shot expectation. Positive = better than an average keeper on the same shots."
        ),
        unit="xG",
        emitting_module=_M_SHOT_STOPPING,
        attribution=_A_GSAA,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="shots_faced_excl_penalties",
        definition="As shots_faced but excluding in-play penalties (shot_penalty rows).",
        unit="count",
        emitting_module=_M_SHOT_STOPPING,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="goals_conceded_excl_penalties",
        definition="As goals_conceded but excluding in-play penalties.",
        unit="count",
        emitting_module=_M_SHOT_STOPPING,
        higher_is_better=False,
    ),
    FeatureColumn(
        name="psxg_faced_excl_penalties",
        definition="As psxg_faced but excluding in-play penalties.",
        unit="xG",
        emitting_module=_M_SHOT_STOPPING,
        attribution=_A_GSAA,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="goals_prevented_excl_penalties",
        definition=(
            "As goals_prevented (GSAA) but excluding in-play penalties -- open-play + free-kick shot-stopping."
        ),
        unit="xG",
        emitting_module=_M_SHOT_STOPPING,
        attribution=_A_GSAA,
        higher_is_better=True,
    ),
    # --- TF-54 territorial dominance (silly_kicks.territory) ---
    FeatureColumn(
        name="territory_xt_conceded",
        definition=(
            "Sum of injected xT at the destination of COMPLETED opponent passes whose end lands inside "
            "this defender's trimmed defensive hull -- threat that reached the player's territory."
        ),
        unit="xT",
        emitting_module=_M_TERRITORY,
        attribution=_A_TERRITORY,
        higher_is_better=False,
    ),
    FeatureColumn(
        name="territory_xt_prevented",
        definition=(
            "Sum of injected xT at the destination of FAILED opponent passes whose end (death/recovery "
            "location) lands inside the hull -- threat that died in the player's territory."
        ),
        unit="xT",
        emitting_module=_M_TERRITORY,
        attribution=_A_TERRITORY,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="territory_xt_net",
        definition="territory_xt_conceded - territory_xt_prevented (net threat through the territory).",
        unit="xT",
        emitting_module=_M_TERRITORY,
        attribution=_A_TERRITORY,
        higher_is_better=False,
    ),
    FeatureColumn(
        name="territory_xt_conceded_forward",
        definition="territory_xt_conceded restricted to FORWARD opponent passes (end_x > origin_x + threshold).",
        unit="xT",
        emitting_module=_M_TERRITORY,
        attribution=_A_TERRITORY,
        higher_is_better=False,
    ),
    FeatureColumn(
        name="territory_xt_prevented_forward",
        definition="territory_xt_prevented restricted to FORWARD opponent passes.",
        unit="xT",
        emitting_module=_M_TERRITORY,
        attribution=_A_TERRITORY,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="territory_passes_into_hull",
        definition="Count of opponent passes (valued) whose destination lands inside this defender's hull.",
        unit="count",
        emitting_module=_M_TERRITORY,
        attribution=_A_TERRITORY,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="territory_xt_conceded_rate",
        definition="territory_xt_conceded / territory_passes_into_hull (NaN on zero volume).",
        unit="xT",
        emitting_module=_M_TERRITORY,
        attribution=_A_TERRITORY,
        higher_is_better=False,
    ),
    FeatureColumn(
        name="territory_xt_prevented_rate",
        definition="territory_xt_prevented / territory_passes_into_hull (NaN on zero volume).",
        unit="xT",
        emitting_module=_M_TERRITORY,
        attribution=_A_TERRITORY,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="territory_hull_area_m2",
        definition="Area of the trimmed convex defensive hull -- the size of the player's defensive territory.",
        unit="m^2",
        emitting_module=_M_TERRITORY,
        attribution=_A_TERRITORY,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="territory_hull_centroid_x",
        definition="x of the centroid of the trimmed defensive-action locations (action-LTR frame).",
        unit="metres",
        emitting_module=_M_TERRITORY,
        attribution=_A_TERRITORY,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="territory_hull_centroid_y",
        definition="y of the centroid of the trimmed defensive-action locations (action-LTR frame).",
        unit="metres",
        emitting_module=_M_TERRITORY,
        attribution=_A_TERRITORY,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="territory_defensive_actions_in_hull",
        definition="Count of the player's own defensive actions inside their hull (descriptive context).",
        unit="count",
        emitting_module=_M_TERRITORY,
        attribution=_A_TERRITORY,
        higher_is_better=None,
    ),
    # --- TF-54b counterfactual "threat prevented" (silly_kicks.territory._counterfactual, method="counterfactual") ---
    # Emitted ONLY under method="counterfactual"; the completion-weighted expected-minus-realized (GSAA
    # idiom -- TF-59/ADR-085) valuation of opponent passes AIMED into the hull. See NOTICE for citations.
    FeatureColumn(
        name="territory_xt_prevented_above_expectation",
        definition=(
            "GSAA-style headline: Sum over opponent passes AIMED into the hull of "
            "(P_complete - outcome) * xT(target) -- the threat the defender's territory prevented above "
            "what the aimed passes were expected to yield (== territory_expected_threat_faced - "
            "territory_xt_conceded). For a failed pass the target is modeled over the death-direction "
            "cone's transition distribution; for a completed pass the target is its observed end."
        ),
        unit="xT",
        emitting_module=_M_TERRITORY_CF,
        attribution=_A_TERRITORY,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="territory_expected_threat_faced",
        definition=(
            "Sum over opponent passes AIMED into the hull of P_complete * xT(target) -- the EXPECTED "
            "threat the defender's territory faced (the 'expected' leg of the above-expectation headline). "
            "Descriptive magnitude of danger the opponent aimed at this territory, not a defender-quality "
            "score on its own (higher can simply mean the zone was tested more)."
        ),
        unit="xT",
        emitting_module=_M_TERRITORY_CF,
        attribution=_A_TERRITORY,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="territory_passes_aimed_into_hull",
        definition=(
            "Count of opponent passes AIMED into the hull that were scored (completed passes ending in the "
            "hull + failed passes whose death-direction cone intersects it, with resolvable targets) -- the "
            "counterfactual scoring denominator (method='counterfactual' rate denominator). Descriptive."
        ),
        unit="count",
        emitting_module=_M_TERRITORY_CF,
        attribution=_A_TERRITORY,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="territory_mean_completion_faced",
        definition=(
            "Mean modeled pass-completion probability c over the passes aimed into the hull "
            "(interpretability companion for the expected/above-expectation legs). Descriptive -- a higher "
            "mean means the aimed passes were geometrically easier, which is opponent context, not "
            "defender quality."
        ),
        unit="probability",
        emitting_module=_M_TERRITORY_CF,
        attribution=_A_TERRITORY,
        higher_is_better=None,
    ),
    # --- TF-55 Glicko-2 duel ratings (silly_kicks.duels) ---
    FeatureColumn(
        name="duel_rating",
        definition=(
            "Glicko-2 rating of the player after this match's duels -- a pairwise skill estimate over "
            "duel win/loss outcomes (seeded at 1500, rating period = match)."
        ),
        unit="dimensionless",
        emitting_module=_M_DUELS,
        attribution=_A_DUELS,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="duel_rating_deviation",
        definition="Glicko-2 rating deviation (RD) -- the uncertainty of duel_rating; shrinks with duels contested.",
        unit="dimensionless",
        emitting_module=_M_DUELS,
        attribution=_A_DUELS,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="duel_volatility",
        definition="Glicko-2 volatility -- expected fluctuation of the player's duel rating over time.",
        unit="dimensionless",
        emitting_module=_M_DUELS,
        attribution=_A_DUELS,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="duels_contested",
        definition="Count of ground duels the player contested in this match (won + lost).",
        unit="count",
        emitting_module=_M_DUELS,
        attribution=_A_DUELS,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="duels_won",
        definition="Count of the player's contested ground duels won in this match.",
        unit="count",
        emitting_module=_M_DUELS,
        attribution=_A_DUELS,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="duels_lost",
        definition="Count of the player's contested ground duels lost in this match.",
        unit="count",
        emitting_module=_M_DUELS,
        attribution=_A_DUELS,
        higher_is_better=False,
    ),
    # --- TF-62 GK build-up decision-quality (chosen-vs-available; option value = completion x progression) ---
    FeatureColumn(
        name="decision_value",
        definition=(
            "GK build-up decision value: EV(chosen distribution option) minus the mean EV of the options "
            "available -- positive = the keeper chose a better-than-average option (EV = pass-completion x "
            "(1 + opponents bypassed)). Scores the CHOICE, normalising out the team-created option set. "
            "Data quality (TF-64): the SkillCorner NATIVE tier reads the vendor's opaque Game-Intelligence "
            "feed, not an auditable frame keeper row, so its per-detection quality cannot be verified -- "
            "treat native-tier GK decisions on SkillCorner as caveat-only. The reconstruction tier marks an "
            "estimated keeper in gk_reads_estimate (ADR-109)."
        ),
        unit="dimensionless",
        emitting_module=_M_GK_DECISION,
        attribution=_A_GK_DECISION,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="sel_efficiency",
        definition=(
            "Selection efficiency: EV(chosen option) / EV(best available option), in [0, 1] (1 = picked the best)."
        ),
        unit="dimensionless",
        emitting_module=_M_GK_DECISION,
        attribution=_A_GK_DECISION,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="decision_pct",
        definition=(
            "Fraction of the available alternatives the chosen option beats by EV (ties count half); "
            "random choice = 0.5."
        ),
        unit="dimensionless",
        emitting_module=_M_GK_DECISION,
        attribution=_A_GK_DECISION,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="chosen_ev",
        definition=(
            "Expected value of the option the keeper chose (completion x (1 + opponents bypassed)); "
            "a raw/context term, not a decision-quality score on its own."
        ),
        unit="dimensionless",
        emitting_module=_M_GK_DECISION,
        attribution=_A_GK_DECISION,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="best_ev",
        definition=(
            "Expected value of the best available option in the decision's option set "
            "(a team/context term, not keeper-attributable)."
        ),
        unit="dimensionless",
        emitting_module=_M_GK_DECISION,
        attribution=_A_GK_DECISION,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="gk_reads_estimate",
        definition=(
            "True where the provider estimated the place of the keeper and no camera saw them (ADR-109): the keeper "
            "with the ball in the GK-decision table, the keeper of the row in the provenance of gkdv. <NA>: no place."
        ),
        unit="dimensionless",
        emitting_module=_M_GK_DECISION,
    ),
    # --- TF-52 team KPIs: pressing / defensive (silly_kicks.team_metrics._pressing) ---
    FeatureColumn(
        name="ppda",
        definition=(
            "Passes Per Defensive Action: opponent passes divided by the team's defensive actions "
            "(tackle/interception/foul), both in the opponent's defensive 60% of the pitch. Lower = "
            "more intense pressing."
        ),
        unit="ratio",
        emitting_module=_M_TEAM_PRESSING,
        attribution=_A_TEAM_METRICS,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="defensive_intensity",
        definition="Defensive actions (tackle/interception/foul) per minute out of possession.",
        unit="actions/min",
        emitting_module=_M_TEAM_PRESSING,
        attribution=_A_TEAM_METRICS,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="time_to_defensive_action_s",
        definition="Mean seconds from losing possession to the team's first defensive action.",
        unit="seconds",
        emitting_module=_M_TEAM_PRESSING,
        attribution=_A_TEAM_METRICS,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="time_to_recovery_s",
        definition=(
            "Mean seconds from losing possession to regaining it (counter-press speed); losses never "
            "regained are excluded from the mean."
        ),
        unit="seconds",
        emitting_module=_M_TEAM_PRESSING,
        attribution=_A_TEAM_METRICS,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="recoveries",
        definition="Number of ball recoveries (possessions won from the opponent).",
        unit="count",
        emitting_module=_M_TEAM_PRESSING,
        attribution=_A_TEAM_METRICS,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="recoveries_within_ns_pct",
        definition=(
            "Fraction of recoveries won within counterpress_seconds of losing the ball (gegenpressing "
            "execution); over recoveries with a measurable prior loss."
        ),
        unit="ratio",
        emitting_module=_M_TEAM_PRESSING,
        attribution=_A_TEAM_METRICS,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="counterpress_regains",
        definition="Counter-press regains within the configured window (seconds XOR opponent-passes-to-regain).",
        unit="count",
        emitting_module=_M_TEAM_PRESSING,
        attribution=_A_TEAM_METRICS,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="counterpress_regain_pct",
        definition="Fraction of losses regained within the configured counter-press window.",
        unit="ratio",
        emitting_module=_M_TEAM_PRESSING,
        attribution=_A_TEAM_METRICS,
        higher_is_better=True,
    ),
    # --- TF-52 team KPIs: progression / possession (silly_kicks.team_metrics._progression) ---
    FeatureColumn(
        name="field_tilt_pct",
        definition=(
            "Share of both teams' final-third open-play touches made by this team (territorial "
            "dominance in the attacking third)."
        ),
        unit="ratio",
        emitting_module=_M_TEAM_PROGRESSION,
        attribution=_A_TEAM_METRICS,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="pass_tempo",
        definition="Passes per minute of possession.",
        unit="passes/min",
        emitting_module=_M_TEAM_PROGRESSION,
        attribution=_A_TEAM_METRICS,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="long_ball_pct",
        definition="Fraction of the team's own-half passes travelling more than long_ball_distance_m.",
        unit="ratio",
        emitting_module=_M_TEAM_PROGRESSION,
        attribution=_A_TEAM_METRICS,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="defensive_action_height_m",
        definition="Mean x (m, own attacking direction) of the team's defensive actions.",
        unit="metres",
        emitting_module=_M_TEAM_PROGRESSION,
        attribution=_A_TEAM_METRICS,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="recovery_line_height_m",
        definition="Mean x (m) of the team's open-play ball recoveries.",
        unit="metres",
        emitting_module=_M_TEAM_PROGRESSION,
        attribution=_A_TEAM_METRICS,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="turnover_line_height_m",
        definition="Mean x (m) where the team's open-play possessions ended (turnover location).",
        unit="metres",
        emitting_module=_M_TEAM_PROGRESSION,
        attribution=_A_TEAM_METRICS,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="poss_to_final_third_pct",
        definition="Fraction of open-play possessions that reached the final third.",
        unit="ratio",
        emitting_module=_M_TEAM_PROGRESSION,
        attribution=_A_TEAM_METRICS,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="final_third_entries",
        definition=(
            "Number of the team's actions carrying the ball across x = 2*field_length/3 into the final "
            "third (started outside, ended inside), in the team's own attacking frame."
        ),
        unit="count",
        emitting_module=_M_TEAM_PROGRESSION,
        attribution=_A_TEAM_METRICS,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="final_third_to_box_pct",
        definition="Fraction of final-third possessions that reached the penalty box.",
        unit="ratio",
        emitting_module=_M_TEAM_PROGRESSION,
        attribution=_A_TEAM_METRICS,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="box_touches",
        definition="Number of the team's actions started inside the attacking penalty box.",
        unit="count",
        emitting_module=_M_TEAM_PROGRESSION,
        attribution=_A_TEAM_METRICS,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="box_to_shot_pct",
        definition="Fraction of box-entering possessions that produced a shot.",
        unit="ratio",
        emitting_module=_M_TEAM_PROGRESSION,
        attribution=_A_TEAM_METRICS,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="shots",
        definition="Raw count of all shots (open-play, set-piece, and penalty) taken by the team.",
        unit="count",
        emitting_module=_M_TEAM_PROGRESSION,
        attribution=_A_TEAM_METRICS,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="high_opportunity_shots",
        definition=(
            "Number of non-penalty shots with injected pre-shot xG above high_opportunity_xg "
            "(NaN if no xG column is injected)."
        ),
        unit="count",
        emitting_module=_M_TEAM_PROGRESSION,
        attribution=_A_TEAM_METRICS,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="breakout_left",
        definition="Possessions that progressed past halfway through the left channel.",
        unit="count",
        emitting_module=_M_TEAM_PROGRESSION,
        attribution=_A_TEAM_METRICS,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="breakout_center",
        definition="Possessions that progressed past halfway through the central channel.",
        unit="count",
        emitting_module=_M_TEAM_PROGRESSION,
        attribution=_A_TEAM_METRICS,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="breakout_right",
        definition="Possessions that progressed past halfway through the right channel.",
        unit="count",
        emitting_module=_M_TEAM_PROGRESSION,
        attribution=_A_TEAM_METRICS,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="breakout_left_pct",
        definition="Share of the team's halfway breakouts through the left channel.",
        unit="ratio",
        emitting_module=_M_TEAM_PROGRESSION,
        attribution=_A_TEAM_METRICS,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="breakout_center_pct",
        definition="Share of the team's halfway breakouts through the central channel.",
        unit="ratio",
        emitting_module=_M_TEAM_PROGRESSION,
        attribution=_A_TEAM_METRICS,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="breakout_right_pct",
        definition="Share of the team's halfway breakouts through the right channel.",
        unit="ratio",
        emitting_module=_M_TEAM_PROGRESSION,
        attribution=_A_TEAM_METRICS,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="possessions_retained_after_ns_pct",
        definition=(
            "Fraction of open-play possessions held for at least retained_after_seconds (possession security)."
        ),
        unit="ratio",
        emitting_module=_M_TEAM_PROGRESSION,
        attribution=_A_TEAM_METRICS,
        higher_is_better=True,
    ),
    # --- TF-52 team KPIs: build-up / post-regain / switch (silly_kicks.team_metrics._buildup) ---
    FeatureColumn(
        name="buildup_final_quarter",
        definition="Build-ups (own-build-up-zone open-play possessions) that reached the final quarter.",
        unit="count",
        emitting_module=_M_TEAM_BUILDUP,
        attribution=_A_TEAM_METRICS,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="buildup_next_phase",
        definition="Build-ups that crossed halfway (into the next phase) but not the final quarter.",
        unit="count",
        emitting_module=_M_TEAM_BUILDUP,
        attribution=_A_TEAM_METRICS,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="buildup_opp_int_own_half",
        definition="Build-ups lost to an opponent interception in the team's own half.",
        unit="count",
        emitting_module=_M_TEAM_BUILDUP,
        attribution=_A_TEAM_METRICS,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="buildup_stayed_phase_one",
        definition="Build-ups that stayed in phase one (no progression, no clear own-half loss).",
        unit="count",
        emitting_module=_M_TEAM_BUILDUP,
        attribution=_A_TEAM_METRICS,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="buildup_opp_won_own_half",
        definition="Build-ups lost to the opponent in the team's own half (other than an interception).",
        unit="count",
        emitting_module=_M_TEAM_BUILDUP,
        attribution=_A_TEAM_METRICS,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="buildup_led_opp_shot",
        definition="Build-ups lost whose immediate opponent possession produced a shot.",
        unit="count",
        emitting_module=_M_TEAM_BUILDUP,
        attribution=_A_TEAM_METRICS,
        higher_is_better=False,
    ),
    FeatureColumn(
        name="buildup_success_pct",
        definition="Fraction of build-ups that progressed to the next phase or the final quarter.",
        unit="ratio",
        emitting_module=_M_TEAM_BUILDUP,
        attribution=_A_TEAM_METRICS,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="post_regain_second_pass_pct",
        definition=(
            "Second-pass completion rate after a regain (possession security); over recoveries that had a second pass."
        ),
        unit="ratio",
        emitting_module=_M_TEAM_BUILDUP,
        attribution=_A_TEAM_METRICS,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="post_regain_failed_first_passes",
        definition="Number of recoveries whose first pass failed.",
        unit="count",
        emitting_module=_M_TEAM_BUILDUP,
        attribution=_A_TEAM_METRICS,
        higher_is_better=False,
    ),
    FeatureColumn(
        name="post_regain_forward_first_pct",
        definition="Fraction of recoveries whose first action played forward (end_x > start_x).",
        unit="ratio",
        emitting_module=_M_TEAM_BUILDUP,
        attribution=_A_TEAM_METRICS,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="switch_press_success_pct",
        definition=(
            "Over the opponent's short goal kicks: fraction the team kept switch-free AND regained. "
            "Small-N (see switch_press_n)."
        ),
        unit="ratio",
        emitting_module=_M_TEAM_BUILDUP,
        attribution=_A_TEAM_METRICS,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="switch_press_n",
        definition="Number of opponent short goal kicks faced (the switch-press sample size).",
        unit="count",
        emitting_module=_M_TEAM_BUILDUP,
        attribution=_A_TEAM_METRICS,
        higher_is_better=None,
    ),
    # --- TF-52 team KPIs: within-Ns post-recovery companions (silly_kicks.team_metrics._compute) ---
    # The transition-output block re-computed within post_recovery_window_seconds of a recovery.
    FeatureColumn(
        name="final_third_entries_post_recovery",
        definition="Final-third entries made within post_recovery_window_seconds of a recovery.",
        unit="count",
        emitting_module=_M_TEAM_COMPUTE,
        attribution=_A_TEAM_METRICS,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="box_touches_post_recovery",
        definition="Box touches made within post_recovery_window_seconds of a recovery.",
        unit="count",
        emitting_module=_M_TEAM_COMPUTE,
        attribution=_A_TEAM_METRICS,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="shots_post_recovery",
        definition="Shots taken within post_recovery_window_seconds of a recovery.",
        unit="count",
        emitting_module=_M_TEAM_COMPUTE,
        attribution=_A_TEAM_METRICS,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="high_opportunity_shots_post_recovery",
        definition=(
            "High-opportunity shots taken within post_recovery_window_seconds of a recovery "
            "(NaN if no xG column is injected)."
        ),
        unit="count",
        emitting_module=_M_TEAM_COMPUTE,
        attribution=_A_TEAM_METRICS,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="n_open_spells",
        definition="Possessions of the match, of both teams, that change with the possible times of a missing time.",
        unit="count",
        emitting_module=_M_TEAM_COMPUTE,
    ),
    # --- TF-53 match outcome: win/draw/loss + xPoints (silly_kicks.match_outcome._compute) ---
    FeatureColumn(
        name="p_win",
        definition=(
            "Probability this team wins. Pre-match (match_outcome, TF-53): the exact Poisson-binomial goal "
            "distributions of both teams (per-shot xG, not Poisson(sum xG)); the two opt-in corrections shift "
            "it. Per-action (win_probability, TF-63): the in-game win probability at the action's game state, "
            "from a forward Markov chain on the score difference."
        ),
        unit="probability",
        emitting_module=_M_MATCH_OUTCOME,
        attribution=_A_MATCH_OUTCOME,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="p_draw",
        definition=(
            "Probability the match is drawn. Pre-match: equal-scoreline mass of the two teams' goal PMFs "
            "(match_outcome, TF-53); per-action: the in-game draw probability at the action's game state "
            "(win_probability, TF-63)."
        ),
        unit="probability",
        emitting_module=_M_MATCH_OUTCOME,
        attribution=_A_MATCH_OUTCOME,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="p_loss",
        definition=(
            "Probability this team loses. Pre-match: the two teams' goal PMFs (match_outcome, TF-53); "
            "per-action: the in-game loss probability at the action's game state (win_probability, TF-63)."
        ),
        unit="probability",
        emitting_module=_M_MATCH_OUTCOME,
        attribution=_A_MATCH_OUTCOME,
        higher_is_better=False,
    ),
    FeatureColumn(
        name="xpoints",
        definition=(
            "Expected league points from the win/draw/loss simplex: 3 * p_win + p_draw -- the team's "
            "deserved points given chance quality, in [0, 3]."
        ),
        unit="points",
        emitting_module=_M_MATCH_OUTCOME,
        attribution=_A_MATCH_OUTCOME,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="expected_goals",
        definition="Sum of this team's injected per-shot xG in the match (total expected goals).",
        unit="xG",
        emitting_module=_M_MATCH_OUTCOME,
        attribution=_A_MATCH_OUTCOME,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="n_open_shots",
        definition="Shots of the match, of both teams, that share a possession with another shot at some times alone.",
        unit="count",
        emitting_module=_M_MATCH_OUTCOME,
    ),
    # --- TF-63 in-game win probability / xImpact leverage (silly_kicks.win_probability._compute) ---
    FeatureColumn(
        name="win_prob_leverage",
        definition=(
            "Goal leverage at the action's pre-action game state: dP(win | goal) = P(win | score+1) - "
            "P(win | score), the swing in the acting team's win probability from scoring one more goal. "
            "High for a late equalizer, ≈ 0 in a decided (garbage-time) state. Weights VAEP_adjusted into "
            "xImpact (VAEP.rate_ximpact)."
        ),
        unit="probability",
        emitting_module=_M_WIN_PROB,
        attribution=_A_WIN_PROB,
        higher_is_better=True,
    ),
    # --- TF-56 prescriptive positioning gap (silly_kicks.positioning._compute) ---
    FeatureColumn(
        name="positioning_gap",
        definition=(
            "Attacking threat the realized defensive shape failed to suppress versus the best REACHABLE "
            "repositioning: threat(actual) - threat(reachable optimum) >= 0, per defensive frame. The optimum "
            "is a simulated-annealing search over the defending outfielders' positions under per-player "
            "time-to-intercept reachability; 0 means the shape was already optimal within reach, higher means "
            "more suppressible threat was left on the table."
        ),
        unit="dimensionless",
        emitting_module=_M_POSITIONING,
        attribution=_A_POSITIONING,
        higher_is_better=False,
    ),
    FeatureColumn(
        name="threat_actual",
        definition="xT-weighted pitch-control threat the defence conceded at the FACTUAL shape (the SA incumbent-0).",
        unit="dimensionless",
        emitting_module=_M_POSITIONING,
        attribution=_A_POSITIONING,
        higher_is_better=False,
    ),
    FeatureColumn(
        name="threat_optimum",
        definition=(
            "xT-weighted pitch-control threat at the best REACHABLE defensive shape found by the solver "
            "(<= threat_actual by construction)."
        ),
        unit="dimensionless",
        emitting_module=_M_POSITIONING,
        attribution=_A_POSITIONING,
        higher_is_better=False,
    ),
    # ---------------------------------------------------------------------------
    # TF-58 team-coordination dynamics (7 families; home silly_kicks.coordination._compute)
    # ---------------------------------------------------------------------------
    FeatureColumn(
        name="coord_coh_band_mean",
        definition=(
            "Magnitude-squared coherence between the two teams' signals averaged over the analysis band, in [0, 1]: 1 "
            "= a fixed phase relation at those frequencies, 0 = unrelated (Welch-averaged spectra, Welch 1967). Biased "
            "upward when few segments are pooled (Carter 1987): read it with coord_coh_n_segments and its surrogate "
            "baseline."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_COHERENCE,
    ),
    FeatureColumn(
        name="coord_coh_band_mean_excess",
        definition=(
            "Observed in-band coherence minus its surrogate mean, in the metric's own units: > 0 = above chance, <= 0 "
            "= nothing beyond chance."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_COHERENCE,
    ),
    FeatureColumn(
        name="coord_coh_band_mean_percentile",
        definition=(
            "Percentile rank of the observed in-band coherence against its surrogate distribution, in [0, 1]: higher = "
            "the observed value exceeds more surrogates (stronger than chance); near 0.5 = indistinguishable from "
            "chance."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_COHERENCE,
    ),
    FeatureColumn(
        name="coord_coh_band_mean_surrogate_mean",
        definition=(
            "Mean in-band coherence over the surrogate baseline, in [0, 1]: the chance level the observed value is "
            "judged against. Higher when fewer segments are pooled (Carter 1987)."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_COHERENCE,
    ),
    FeatureColumn(
        name="coord_coh_n_segments",
        definition=(
            "Coverage: number of Welch segments pooled for the coherence estimate (more segments = less upward bias, "
            "Carter 1987)."
        ),
        unit="count",
        emitting_module=_M_COORDINATION,
        attribution=None,
    ),
    FeatureColumn(
        name="coord_coh_peak_freq_cpm",
        definition=(
            "Frequency of the peak in-band coherence, in cycles per minute: the oscillation rate at which the two "
            "teams are most tightly coupled."
        ),
        unit="cycles/min",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_COHERENCE,
    ),
    FeatureColumn(
        name="coord_detected_share",
        definition=(
            "Coverage: the detection share the insufficient_detection gate tests, in [0, 1] -- the lowest, over the "
            "row's sides, of the share of that side's on-pitch player-samples in the window that were detected "
            "(bridged samples count as not detected; a cluster player row takes the lower of its team's and its "
            "own). Higher = better observed; the row is insufficient_detection below the lowest bar of its metrics "
            "(min_observed_fraction of the family, or a lower one in min_observed_fraction_by_construct), and "
            "partly_scored where some of its metrics need more. docs/research/tf58_team_coordination/camera_error.md "
            "gives the measured error by share; 1.0 on a fully observed provider; NaN where no gate applies (the "
            "possession "
            "spectral row) or no side was on the pitch."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=None,
    ),
    FeatureColumn(
        name="coord_duration_s",
        definition="Coverage: scored duration of the window in seconds.",
        unit="seconds",
        emitting_module=_M_COORDINATION,
        attribution=None,
    ),
    FeatureColumn(
        name="coord_median_freq_cpm",
        definition=(
            "Median frequency of the signal's power spectrum (the frequency at which cumulative power reaches half the "
            "total, over the whole DC-excluded periodogram -- NOT restricted to the analysis band; review A-38), in "
            "cycles per minute: the dominant oscillation rate (higher = faster expansion-contraction cycles). Moura "
            "et al. (2013) reported 0.46-0.63 cycles/min (SD 0.10-0.16) for team surface area and spread, lower in "
            "the second half."
        ),
        unit="cycles/min",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_MOURA_2013,
    ),
    FeatureColumn(
        name="coord_n_players_mean",
        definition="Coverage: mean number of usable players contributing to the cluster phase per sample.",
        unit="count",
        emitting_module=_M_COORDINATION,
        attribution=None,
    ),
    FeatureColumn(
        name="coord_n_samples",
        definition="Coverage: number of scored samples in the window.",
        unit="count",
        emitting_module=_M_COORDINATION,
        attribution=None,
    ),
    FeatureColumn(
        name="coord_n_segments",
        definition="Coverage: number of contiguous segments contributing to the window.",
        unit="count",
        emitting_module=_M_COORDINATION,
        attribution=None,
    ),
    FeatureColumn(
        name="coord_observed_fraction",
        definition=(
            "Coverage: the share, in [0, 1], of the team's on-pitch player-samples in the window that were detected "
            "(samples bridged across a detection gap count as not detected); higher = better observed; 1.0 on a "
            "fully observed provider."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=None,
    ),
    FeatureColumn(
        name="coord_observed_fraction_a",
        definition=(
            "Coverage: the share, in [0, 1], of side A's on-pitch player-samples in the window that were detected "
            "(side A = team A, or player A on a dyad; bridged samples count as not detected); higher = better "
            "observed; 1.0 on a fully observed provider."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=None,
    ),
    FeatureColumn(
        name="coord_observed_fraction_b",
        definition=(
            "Coverage: the share, in [0, 1], of side B's on-pitch player-samples in the window that were detected "
            "(side B = team B, or player B on a dyad; bridged samples count as not detected); higher = better "
            "observed; 1.0 on a fully observed provider."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=None,
    ),
    FeatureColumn(
        name="coord_on_pitch_s",
        definition="Coverage: seconds a player was on the pitch within the window.",
        unit="seconds",
        emitting_module=_M_COORDINATION,
        attribution=None,
    ),
    FeatureColumn(
        name="coord_phi_mean_deg",
        definition=(
            "Per-player circular-mean relative phase to the team's cluster phase, in degrees (-180 to 180): 0 = moving "
            "with the team; the further from 0, the further the player leads or lags the team's rhythm (Richardson "
            "2012)."
        ),
        unit="degrees",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_RICHARDSON,
    ),
    FeatureColumn(
        name="coord_phi_sampen",
        definition=(
            "Sample entropy of a player's relative-phase series to the cluster phase, >= 0: lower = more regular "
            "(predictable) coupling to the team, higher = more irregular (Richman & Moorman 2000)."
        ),
        unit="dimensionless",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_RICHMAN,
    ),
    FeatureColumn(
        name="coord_phi_sd_deg",
        definition=(
            "Circular standard deviation of a player's relative phase to the team's cluster phase, in degrees, >= 0: "
            "lower = the player stays locked to the team's rhythm, higher = looser coupling (Richardson 2012)."
        ),
        unit="degrees",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_RICHARDSON,
    ),
    FeatureColumn(
        name="coord_rho_group_mean",
        definition=(
            "Group synchronisation index rho averaged over the window, in [0, 1]: 1 = all players phase-locked, 0 = "
            "incoherent (cluster phase, Richardson 2012). Duarte et al. (2013) reported 0.89 +- 0.12 longitudinally "
            "and 0.73 +- 0.16 laterally for football teams."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_RICHARDSON,
    ),
    FeatureColumn(
        name="coord_rho_group_mean_excess",
        definition=(
            "Observed group synchronisation index rho minus its surrogate mean, in the metric's own units: > 0 = above "
            "chance, <= 0 = nothing beyond chance."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_RICHARDSON,
    ),
    FeatureColumn(
        name="coord_rho_group_mean_percentile",
        definition=(
            "Percentile rank of the observed group synchronisation index rho against its surrogate distribution, in "
            "[0, 1]: higher = the observed value exceeds more surrogates (stronger than chance); near 0.5 = "
            "indistinguishable from chance."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_RICHARDSON,
    ),
    FeatureColumn(
        name="coord_rho_group_mean_surrogate_mean",
        definition=(
            "Mean group synchronisation index rho over the surrogate baseline, in [0, 1]: the chance level the "
            "observed value is judged against."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_RICHARDSON,
    ),
    FeatureColumn(
        name="coord_rho_group_sampen",
        definition=(
            "Sample entropy of the instantaneous group synchronisation series, >= 0: lower = the team's synchrony "
            "waxes and wanes regularly, higher = irregularly (Richman & Moorman 2000; as applied by Duarte 2013)."
        ),
        unit="dimensionless",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_RICHMAN,
    ),
    FeatureColumn(
        name="coord_rho_group_sd",
        definition=(
            "Standard deviation of the instantaneous group synchronisation index rho over the window, in [0, 0.5]: "
            "higher = the team's synchrony fluctuates more within the window (Duarte 2013)."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_DUARTE,
    ),
    FeatureColumn(
        name="coord_rho_k",
        definition=(
            "Per-player resultant length rho_k in [0, 1]: how tightly one player's phase locks to the team's cluster "
            "phase (1 = fully locked, 0 = unrelated; Richardson 2012)."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_RICHARDSON,
    ),
    FeatureColumn(
        name="coord_rp_circ_sd_deg",
        definition=(
            "Circular standard deviation of the relative phase over the window, in degrees, >= 0: lower = a more "
            "stable phase relation (tighter coupling). Bourbousson et al. (2010) reported SDs of 10.5 deg "
            "longitudinally and 39.9 deg laterally for basketball team centroids (linear SD of wrapped angles)."
        ),
        unit="degrees",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_RP_CIRCULAR,  # B m9: Bourbousson's construct + Mardia & Jupp's circular SD
    ),
    FeatureColumn(
        name="coord_rp_hist_bin_m030",
        definition=(
            "Fraction of window samples whose team-team relative phase falls in the [-30, 0) degree bin, in [0, 1]; "
            "the 12 bins sum to 1 (bins near 0 deg = in-phase, near +-180 deg = anti-phase; relative-phase "
            "distribution, Bourbousson 2010)."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_BOURBOUSSON,
    ),
    FeatureColumn(
        name="coord_rp_hist_bin_m060",
        definition=(
            "Fraction of window samples whose team-team relative phase falls in the [-60, -30) degree bin, in [0, 1]; "
            "the 12 bins sum to 1 (bins near 0 deg = in-phase, near +-180 deg = anti-phase; relative-phase "
            "distribution, Bourbousson 2010)."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_BOURBOUSSON,
    ),
    FeatureColumn(
        name="coord_rp_hist_bin_m090",
        definition=(
            "Fraction of window samples whose team-team relative phase falls in the [-90, -60) degree bin, in [0, 1]; "
            "the 12 bins sum to 1 (bins near 0 deg = in-phase, near +-180 deg = anti-phase; relative-phase "
            "distribution, Bourbousson 2010)."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_BOURBOUSSON,
    ),
    FeatureColumn(
        name="coord_rp_hist_bin_m120",
        definition=(
            "Fraction of window samples whose team-team relative phase falls in the [-120, -90) degree bin, in [0, 1]; "
            "the 12 bins sum to 1 (bins near 0 deg = in-phase, near +-180 deg = anti-phase; relative-phase "
            "distribution, Bourbousson 2010)."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_BOURBOUSSON,
    ),
    FeatureColumn(
        name="coord_rp_hist_bin_m150",
        definition=(
            "Fraction of window samples whose team-team relative phase falls in the [-150, -120) degree bin, in [0, "
            "1]; the 12 bins sum to 1 (bins near 0 deg = in-phase, near +-180 deg = anti-phase; relative-phase "
            "distribution, Bourbousson 2010)."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_BOURBOUSSON,
    ),
    FeatureColumn(
        name="coord_rp_hist_bin_m180",
        definition=(
            "Fraction of window samples whose team-team relative phase falls in the [-180, -150) degree bin, in [0, "
            "1]; the 12 bins sum to 1 (bins near 0 deg = in-phase, near +-180 deg = anti-phase; relative-phase "
            "distribution, Bourbousson 2010)."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_BOURBOUSSON,
    ),
    FeatureColumn(
        name="coord_rp_hist_bin_p000",
        definition=(
            "Fraction of window samples whose team-team relative phase falls in the [0, 30) degree bin, in [0, 1]; the "
            "12 bins sum to 1 (bins near 0 deg = in-phase, near +-180 deg = anti-phase; relative-phase distribution, "
            "Bourbousson 2010)."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_BOURBOUSSON,
    ),
    FeatureColumn(
        name="coord_rp_hist_bin_p030",
        definition=(
            "Fraction of window samples whose team-team relative phase falls in the [30, 60) degree bin, in [0, 1]; "
            "the 12 bins sum to 1 (bins near 0 deg = in-phase, near +-180 deg = anti-phase; relative-phase "
            "distribution, Bourbousson 2010)."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_BOURBOUSSON,
    ),
    FeatureColumn(
        name="coord_rp_hist_bin_p060",
        definition=(
            "Fraction of window samples whose team-team relative phase falls in the [60, 90) degree bin, in [0, 1]; "
            "the 12 bins sum to 1 (bins near 0 deg = in-phase, near +-180 deg = anti-phase; relative-phase "
            "distribution, Bourbousson 2010)."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_BOURBOUSSON,
    ),
    FeatureColumn(
        name="coord_rp_hist_bin_p090",
        definition=(
            "Fraction of window samples whose team-team relative phase falls in the [90, 120) degree bin, in [0, 1]; "
            "the 12 bins sum to 1 (bins near 0 deg = in-phase, near +-180 deg = anti-phase; relative-phase "
            "distribution, Bourbousson 2010)."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_BOURBOUSSON,
    ),
    FeatureColumn(
        name="coord_rp_hist_bin_p120",
        definition=(
            "Fraction of window samples whose team-team relative phase falls in the [120, 150) degree bin, in [0, 1]; "
            "the 12 bins sum to 1 (bins near 0 deg = in-phase, near +-180 deg = anti-phase; relative-phase "
            "distribution, Bourbousson 2010)."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_BOURBOUSSON,
    ),
    FeatureColumn(
        name="coord_rp_hist_bin_p150",
        definition=(
            "Fraction of window samples whose team-team relative phase falls in the [150, 180) degree bin, in [0, 1]; "
            "the 12 bins sum to 1 (bins near 0 deg = in-phase, near +-180 deg = anti-phase; relative-phase "
            "distribution, Bourbousson 2010)."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_BOURBOUSSON,
    ),
    FeatureColumn(
        name="coord_rp_mean_deg",
        definition=(
            "Circular-mean relative phase between the two teams' signals over the window, in degrees (-180 to 180): 0 "
            "deg = in-phase (moving together), +-180 deg = anti-phase. Bourbousson et al. (2010) reported 6.9 +- 10.5 "
            "deg longitudinally and -4.9 +- 39.9 deg laterally for basketball team centroids."
        ),
        unit="degrees",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_RP_CIRCULAR,  # B m9: Bourbousson's construct + Mardia & Jupp's circular mean
    ),
    FeatureColumn(
        name="coord_rp_pct_near_in_phase",
        definition=(
            "Fraction of samples whose relative phase lies within +-near_in_phase_deg (default 30 deg) of 0 deg, in "
            "[0, 1]: higher = more time moving in phase (Folgado 2014's % time near in-phase)."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_FOLGADO,
    ),
    FeatureColumn(
        name="coord_rp_pct_near_in_phase_excess",
        definition=(
            "Observed near-in-phase fraction minus its surrogate mean, in the metric's own units: > 0 = above chance, "
            "<= 0 = nothing beyond chance."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_FOLGADO,
    ),
    FeatureColumn(
        name="coord_rp_pct_near_in_phase_percentile",
        definition=(
            "Percentile rank of the observed near-in-phase fraction against its surrogate distribution, in [0, 1]: "
            "higher = the observed value exceeds more surrogates (stronger than chance); near 0.5 = indistinguishable "
            "from chance."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_FOLGADO,
    ),
    FeatureColumn(
        name="coord_rp_pct_near_in_phase_surrogate_mean",
        definition=(
            "Mean near-in-phase fraction over the surrogate baseline, in [0, 1]: the chance level the observed value "
            "is judged against."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_FOLGADO,
    ),
    FeatureColumn(
        name="coord_rp_phase_valid_fraction_a",
        definition="Coverage: fraction of window samples with a valid analytic phase for team A.",
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=None,
    ),
    FeatureColumn(
        name="coord_rp_phase_valid_fraction_b",
        definition="Coverage: fraction of window samples with a valid analytic phase for team B.",
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=None,
    ),
    FeatureColumn(
        name="coord_rp_resultant_length",
        definition=(
            "Mean resultant length R of the relative-phase distribution in [0, 1]: 1 = perfectly locked phase, 0 = "
            "uniform/uncoupled (circular statistics, Mardia & Jupp 2000, on Bourbousson 2010's relative phase)."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_RP_CIRCULAR,  # B m9: Bourbousson's construct + Mardia & Jupp's mean resultant length
    ),
    FeatureColumn(
        name="coord_rp_resultant_length_excess",
        definition=(
            "Observed resultant length R minus its surrogate mean, in the metric's own units: > 0 = above chance, <= 0 "
            "= nothing beyond chance."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_BOURBOUSSON,
    ),
    FeatureColumn(
        name="coord_rp_resultant_length_percentile",
        definition=(
            "Percentile rank of the observed resultant length R against its surrogate distribution, in [0, 1]: higher "
            "= the observed value exceeds more surrogates (stronger than chance); near 0.5 = indistinguishable from "
            "chance."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_BOURBOUSSON,
    ),
    FeatureColumn(
        name="coord_rp_resultant_length_surrogate_mean",
        definition=(
            "Mean resultant length R over the surrogate baseline, in [0, 1]: the chance level the observed value is "
            "judged against."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_BOURBOUSSON,
    ),
    FeatureColumn(
        name="coord_rsi_bimodality_coefficient",
        definition=(
            "Bimodality coefficient of the relative-stretch-index distribution (dimensionless): BC > 5/9 (about 0.556) "
            "indicates two modes, i.e. the stretch lead alternates between the teams rather than sitting with one "
            "(Pfister et al. 2013; the RSI per Bourbousson 2010)."
        ),
        unit="dimensionless",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_PFISTER,
    ),
    FeatureColumn(
        name="coord_rsi_fraction_positive",
        definition=(
            "Fraction of window samples where team A is more stretched than team B (RSI > 0), in [0, 1]: 0.5 = shared, "
            "near 1 = team A stays the more stretched team, near 0 = team B does (Bourbousson 2010)."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_BOURBOUSSON,
    ),
    FeatureColumn(
        name="coord_rsi_mean_m",
        definition=(
            "Mean relative stretch index (team A stretch minus team B stretch) over the window, in metres: > 0 = team "
            "A more spread out on average, < 0 = team B (Bourbousson 2010)."
        ),
        unit="metres",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_BOURBOUSSON,
    ),
    FeatureColumn(
        name="coord_rsi_switch_rate_per_min",
        definition=(
            "Rate of sign switches of the relative stretch index, in switches per minute, >= 0: higher = the stretch "
            "lead changes hands more often (Bourbousson 2010; the switch times feed H7)."
        ),
        unit="switches/min",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_BOURBOUSSON,
    ),
    FeatureColumn(
        name="coord_team_sync_cross_sampen",
        definition=(
            "Cross-sample entropy between the two teams' cluster-amplitude series, >= 0: lower = the two teams' "
            "synchrony patterns are more mutually regular (Richman & Moorman 2000; as applied by Duarte 2013)."
        ),
        unit="dimensionless",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_RICHMAN,
    ),
    FeatureColumn(
        name="coord_team_sync_pearson_r",
        definition=(
            "Pearson correlation between the two teams' cluster-amplitude series over the window, in [-1, 1]: > 0 = "
            "the teams synchronise and desynchronise together, < 0 = in alternation (Duarte 2013)."
        ),
        unit="dimensionless",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_DUARTE,
    ),
    FeatureColumn(
        name="coord_team_sync_pearson_r_excess",
        definition=(
            "Observed between-team amplitude correlation minus its surrogate mean, in the metric's own units: > 0 = "
            "above chance, <= 0 = nothing beyond chance."
        ),
        unit="dimensionless",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_DUARTE,
    ),
    FeatureColumn(
        name="coord_team_sync_pearson_r_percentile",
        definition=(
            "Percentile rank of the observed between-team amplitude correlation against its surrogate distribution, in "
            "[0, 1]: higher = the observed value exceeds more surrogates (stronger than chance); near 0.5 = "
            "indistinguishable from chance."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_DUARTE,
    ),
    FeatureColumn(
        name="coord_team_sync_pearson_r_surrogate_mean",
        definition=(
            "Mean between-team amplitude correlation over the surrogate baseline, in [-1, 1]: the chance level the "
            "observed value is judged against."
        ),
        unit="dimensionless",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_DUARTE,
    ),
    FeatureColumn(
        name="coord_vc_angle_variability_deg",
        definition=(
            "Circular standard deviation of the coupling angle, in degrees, >= 0: higher = the coordination pattern "
            "changes more often within the window (vector coding; Sparrow 1987, Chang 2008, Moura 2016)."
        ),
        unit="degrees",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_VECTOR_CODING,
    ),
    FeatureColumn(
        name="coord_vc_mean_angle_deg",
        definition=(
            "Circular-mean coupling angle over the window in [0, 360) degrees: 45 / 225 deg = in-phase, 135 / 315 deg "
            "= anti-phase, 0 / 180 deg = team A changing alone, 90 / 270 deg = team B changing alone (vector coding)."
        ),
        unit="degrees",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_VECTOR_CODING,
    ),
    FeatureColumn(
        name="coord_vc_n_stationary",
        definition=(
            "Coverage: count of samples excluded from vector coding because both signals were below their "
            "stationarity epsilon."
        ),
        unit="count",
        emitting_module=_M_COORDINATION,
        attribution=None,
    ),
    FeatureColumn(
        name="coord_vc_pct_a_phase",
        definition=(
            "Fraction of the scored (non-stationary) samples in the team-A-phase pattern (team A changing, team B "
            "nearly static), in [0, 1]; the four pattern fractions sum to 1 (vector coding; Sparrow 1987, Chang 2008, "
            "Moura 2016 Table 1)."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_VECTOR_CODING,
    ),
    FeatureColumn(
        name="coord_vc_pct_anti_phase",
        definition=(
            "Fraction of the scored (non-stationary) samples in the anti-phase pattern (the two teams' signals "
            "changing in opposite directions), in [0, 1]; the four pattern fractions sum to 1 (vector coding; Sparrow "
            "1987, Chang 2008, Moura 2016 Table 1)."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_VECTOR_CODING,
    ),
    FeatureColumn(
        name="coord_vc_pct_anti_phase_excess",
        definition=(
            "Observed anti-phase fraction minus its surrogate mean, in the metric's own units: > 0 = above chance, <= "
            "0 = nothing beyond chance."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_VECTOR_CODING,
    ),
    FeatureColumn(
        name="coord_vc_pct_anti_phase_percentile",
        definition=(
            "Percentile rank of the observed anti-phase fraction against its surrogate distribution, in [0, 1]: higher "
            "= the observed value exceeds more surrogates (stronger than chance); near 0.5 = indistinguishable from "
            "chance."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_VECTOR_CODING,
    ),
    FeatureColumn(
        name="coord_vc_pct_anti_phase_surrogate_mean",
        definition=(
            "Mean anti-phase fraction over the surrogate baseline, in [0, 1]: the chance level the observed value is "
            "judged against."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_VECTOR_CODING,
    ),
    FeatureColumn(
        name="coord_vc_pct_b_phase",
        definition=(
            "Fraction of the scored (non-stationary) samples in the team-B-phase pattern (team B changing, team A "
            "nearly static), in [0, 1]; the four pattern fractions sum to 1 (vector coding; Sparrow 1987, Chang 2008, "
            "Moura 2016 Table 1)."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_VECTOR_CODING,
    ),
    FeatureColumn(
        name="coord_vc_pct_in_phase",
        definition=(
            "Fraction of the scored (non-stationary) samples in the in-phase pattern (both teams' signals changing in "
            "the same direction), in [0, 1]; the four pattern fractions sum to 1 (vector coding; Sparrow 1987, Chang "
            "2008, Moura 2016 Table 1)."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_VECTOR_CODING,
    ),
    FeatureColumn(
        name="coord_vc_pct_in_phase_excess",
        definition=(
            "Observed in-phase fraction minus its surrogate mean, in the metric's own units: > 0 = above chance, <= 0 "
            "= nothing beyond chance."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_VECTOR_CODING,
    ),
    FeatureColumn(
        name="coord_vc_pct_in_phase_percentile",
        definition=(
            "Percentile rank of the observed in-phase fraction against its surrogate distribution, in [0, 1]: higher = "
            "the observed value exceeds more surrogates (stronger than chance); near 0.5 = indistinguishable from "
            "chance."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_VECTOR_CODING,
    ),
    FeatureColumn(
        name="coord_vc_pct_in_phase_surrogate_mean",
        definition=(
            "Mean in-phase fraction over the surrogate baseline, in [0, 1]: the chance level the observed value is "
            "judged against."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_VECTOR_CODING,
    ),
    FeatureColumn(
        name="coord_xc_lag_s",
        definition=(
            "Lag in seconds at the peak |r|, within +-xcorr_max_lag_s (default 15 s): positive = team A leads team B, "
            "negative = team B leads. Moura et al. (2016) reported mean lags of 0.21-0.33 s (SD 0.30-0.36) for the "
            "teams' spread."
        ),
        unit="seconds",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_MOURA_2016,
    ),
    FeatureColumn(
        name="coord_xc_max_abs_r",
        definition=(
            "Peak absolute lagged Pearson correlation between the two teams' signals within the lag window, in [0, 1]: "
            "higher = stronger co-movement at the best lag. Moura et al. (2016) reported r = 0.36-0.41 (SD 0.09-0.13) "
            "for the teams' spread."
        ),
        unit="dimensionless",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_MOURA_2016,
    ),
    FeatureColumn(
        name="coord_xc_max_abs_r_excess",
        definition=(
            "Observed peak |r| minus its surrogate mean, in the metric's own units: > 0 = above chance, <= 0 = nothing "
            "beyond chance."
        ),
        unit="dimensionless",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_MOURA_2016,
    ),
    FeatureColumn(
        name="coord_xc_max_abs_r_percentile",
        definition=(
            "Percentile rank of the observed peak |r| against its surrogate distribution, in [0, 1]: higher = the "
            "observed value exceeds more surrogates (stronger than chance); near 0.5 = indistinguishable from chance."
        ),
        unit="ratio",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_MOURA_2016,
    ),
    FeatureColumn(
        name="coord_xc_max_abs_r_surrogate_mean",
        definition=(
            "Mean peak |r| over the surrogate baseline, in [0, 1]: the chance level the observed value is judged "
            "against. Above 0 by construction: the peak is searched over lags."
        ),
        unit="dimensionless",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_MOURA_2016,
    ),
    FeatureColumn(
        name="coord_xc_r_at_max",
        definition=(
            "Signed lagged Pearson correlation at the peak-|r| lag, in [-1, 1]: > 0 = the signals move together, < 0 = "
            "in opposition."
        ),
        unit="dimensionless",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_MOURA_2016,
    ),
    FeatureColumn(
        name="coord_xc_r_lag0",
        definition=(
            "Pearson correlation at zero lag, in [-1, 1]: instantaneous co-movement (> 0 = together, < 0 = in "
            "opposition)."
        ),
        unit="dimensionless",
        emitting_module=_M_COORDINATION,
        attribution=_A_TF58_MOURA_2016,
    ),
    # --- TF-46 corners: the defending keeper, and what the frames show of the two places of each run --
    FeatureColumn(
        name="gk_setup_depth_m",
        definition="Distance of the defending keeper from the goal line at the kick of the corner.",
        unit="metres",
        emitting_module=_M_CORNER_KEEPER,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="gk_setup_lateral_m",
        definition=(
            "Distance of the defending keeper from the middle of the goal at the kick of the corner, "
            "positive toward the near post."
        ),
        unit="metres",
        emitting_module=_M_CORNER_KEEPER,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="gk_setup_n_attackers_within_2m",
        definition=(
            "Attackers at most 2 m from the defending keeper at the kick of the corner whom the camera "
            "shows: a lower bound."
        ),
        unit="count",
        emitting_module=_M_CORNER_KEEPER,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="gk_setup_n_attackers_within_2m_max",
        definition=(
            "Upper bound of the attackers at most 2 m from the defending keeper at the kick of the corner: "
            "it adds each hidden one whom the provider estimates near it."
        ),
        unit="count",
        emitting_module=_M_CORNER_KEEPER,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="gk_setup_nearest_attacker_m",
        definition=(
            "Distance from the defending keeper to the nearest attacker whom the camera shows, at the kick "
            "of the corner."
        ),
        unit="metres",
        emitting_module=_M_CORNER_KEEPER,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="gk_touch_depth_m",
        definition="Distance of the defending keeper from the goal line at the first touch after the kick.",
        unit="metres",
        emitting_module=_M_CORNER_KEEPER,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="gk_touch_lateral_m",
        definition=(
            "Distance of the defending keeper from the middle of the goal at the first touch after the kick, "
            "positive toward the near post."
        ),
        unit="metres",
        emitting_module=_M_CORNER_KEEPER,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="gk_touch_n_attackers_within_2m",
        definition=(
            "Attackers at most 2 m from the defending keeper at the first touch after the kick whom the "
            "camera shows: a lower bound."
        ),
        unit="count",
        emitting_module=_M_CORNER_KEEPER,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="gk_touch_n_attackers_within_2m_max",
        definition=(
            "Upper bound of the attackers at most 2 m from the defending keeper at the first touch after the "
            "kick: it adds each hidden one whom the provider estimates near it."
        ),
        unit="count",
        emitting_module=_M_CORNER_KEEPER,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="gk_touch_nearest_attacker_m",
        definition=(
            "Distance from the defending keeper to the nearest attacker whom the camera shows, at the first "
            "touch after the kick."
        ),
        unit="metres",
        emitting_module=_M_CORNER_KEEPER,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="gk_change_depth_m",
        definition="Depth of the defending keeper at the first touch less the depth at the kick.",
        unit="metres",
        emitting_module=_M_CORNER_KEEPER,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="gk_change_lateral_m",
        definition="Lateral place of the defending keeper at the first touch less the one at the kick.",
        unit="metres",
        emitting_module=_M_CORNER_KEEPER,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="gk_displacement_m",
        definition="Distance between the places of the defending keeper at the kick and at the first touch.",
        unit="metres",
        emitting_module=_M_CORNER_KEEPER,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="gk_detected_fraction",
        definition=(
            "Share of the frames from 3 s before the first touch of a corner to 1 s after it in which the "
            "camera shows the defending keeper. A frame with no player row counts as one that does not. "
            "With no first touch the window lies around the time 2 s after the kick, and ``gk_touch_source`` of the "
            "row is ``moment_not_known``."
        ),
        unit="ratio",
        emitting_module=_M_CORNER_KEEPER,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="n_corners",
        definition="Corners of the match.",
        unit="count",
        emitting_module=_M_CORNER_KEEPER,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="n_corners_with_fraction",
        definition="Corners of the match that have a ``gk_detected_fraction``: the base of its median.",
        unit="count",
        emitting_module=_M_CORNER_KEEPER,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="gk_detected_fraction_median",
        definition="Median over the corners of a match of ``gk_detected_fraction``.",
        unit="ratio",
        emitting_module=_M_CORNER_KEEPER,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="gk_detected_corner_share",
        definition=(
            "Of the corners of a match that have a ``gk_detected_fraction``, the share in which it is at least "
            "``min_fraction`` (by default half)."
        ),
        unit="ratio",
        emitting_module=_M_CORNER_KEEPER,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="gk_setup_to_contact_m",
        definition="Distance from the defending keeper at the kick of the corner to the place of the first touch.",
        unit="metres",
        emitting_module=_M_CORNER_KEEPER,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="gk_touch_to_contact_m",
        definition="Distance from the defending keeper to the place of the first touch, at that touch.",
        unit="metres",
        emitting_module=_M_CORNER_KEEPER,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="gk_setup_reads_estimate",
        definition=(
            "True where the reading of the defending keeper at the kick of a corner rests on a place that "
            "the provider estimated and no camera saw (ADR-109). <NA>: no reading."
        ),
        unit="dimensionless",
        emitting_module=_M_CORNER_KEEPER,
    ),
    FeatureColumn(
        name="gk_setup_source",
        definition=(
            "Why the reading of the defending keeper at the kick of a corner is there or missing: computed / "
            "computed_off_line (a reading, more than 4 m from the goal line) / keeper_undetected / keeper_absent / "
            "keeper_ambiguous / keeper_clamped / moment_not_known (no kick time or no period) / "
            "direction_unresolved / no_tracking (no frame at the moment)."
        ),
        unit="dimensionless",
        emitting_module=_M_CORNER_KEEPER,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="gk_touch_reads_estimate",
        definition=(
            "True where the reading of the defending keeper at the first touch of a corner rests on a place that "
            "the provider estimated and no camera saw (ADR-109). <NA>: no reading."
        ),
        unit="dimensionless",
        emitting_module=_M_CORNER_KEEPER,
    ),
    FeatureColumn(
        name="gk_touch_source",
        definition=(
            "Why the reading of the defending keeper at the first touch of a corner is there or missing: computed / "
            "computed_off_line (a reading, more than 4 m from the goal line) / keeper_undetected / keeper_absent / "
            "keeper_ambiguous / keeper_clamped / moment_not_known (no first touch time or no period) / "
            "direction_unresolved / no_tracking (no frame at the moment)."
        ),
        unit="dimensionless",
        emitting_module=_M_CORNER_KEEPER,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="gk_intervention",
        definition=(
            "True when the defending keeper claims, punches or picks up the ball from the kick of the corner to the "
            "end of its outcome window; a save is none. False only where the provider names each of them."
        ),
        unit="dimensionless",
        emitting_module=_M_CORNER_KEEPER,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="gk_intervention_type",
        definition=(
            "The kind of the first such action: claim, punch or pick_up; none where the provider names each of them "
            "and there is none."
        ),
        unit="dimensionless",
        emitting_module=_M_CORNER_KEEPER,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="init_frame_time",
        definition=(
            "The time of the frame that gives the start of the runs of a corner. A frame more than 0.2 s from the "
            "start of the window gives no run vector."
        ),
        unit="seconds",
        emitting_module=_M_CORNER_RUNS,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="init_detected_share",
        definition="Share of the corner team's players whom the camera detected in the frame of the start (0 to 1).",
        unit="ratio",
        emitting_module=_M_CORNER_RUNS,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="target_detected_share",
        definition="Share of the corner team's players whom the camera detected in the frame of the end (0 to 1).",
        unit="ratio",
        emitting_module=_M_CORNER_RUNS,
        higher_is_better=None,
    ),
    # --- TF-46 Arm 1 corner table: where the kick comes from, its bounds, and the first touch ----------
    FeatureColumn(
        name="kick_time_source",
        definition=(
            "Where the kick time of a corner comes from. SkillCorner: kick (the detected ball shows it), "
            "kick_estimated (only the estimated ball shows it), reception (no kick is seen: the time is a limit), or "
            "missing. Other providers: the time_source of the action row, where it has one."
        ),
        unit="dimensionless",
        emitting_module=_M_CORNER_TABLE,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="t_kick_earliest",
        definition=(
            "Earliest time of a SkillCorner corner kick that no detected ball shows: the end of the possession "
            "before it. Seconds from the start of the period."
        ),
        unit="seconds",
        emitting_module=_M_CORNER_TABLE,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="t_kick_latest",
        definition=(
            "Latest time of a SkillCorner corner kick: the first touch after it. For a corner with a kick time it "
            "comes from the ``possessions`` that the caller gives, and is missing without them. Seconds from the start "
            "of the period."
        ),
        unit="seconds",
        emitting_module=_M_CORNER_TABLE,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="touch_x",
        definition=(
            "Place of the first touch after a SkillCorner corner along the pitch. The corner's team attacks x = 105."
        ),
        unit="metres",
        emitting_module=_M_CORNER_TABLE,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="touch_y",
        definition=(
            "Place of the first touch after a SkillCorner corner across the pitch. The corner's team attacks x = 105."
        ),
        unit="metres",
        emitting_module=_M_CORNER_TABLE,
        higher_is_better=None,
    ),
    FeatureColumn(
        name="t_kick_ball",
        definition=(
            "Time of the corner kick that the ball shows, for DFL alone: the event comes before the kick there. "
            "Missing where the ball shows none. Seconds from the start of the period."
        ),
        unit="seconds",
        emitting_module=_M_CORNER_WINDOWS,
        higher_is_better=None,
    ),
    # --- the xG of a shot (silly_kicks.xg) ----------------------------------------------------------
    FeatureColumn(
        name="xg",
        definition=(
            "The probability that a shot is a goal, from a model that the user fits: from the place of the shot, or "
            "from the place and the players around it. A penalty gets the rate of the penalties of the fit. NaN for an "
            "action that is no shot and for a shot whose features are not known."
        ),
        unit="xG",
        emitting_module=_M_XG,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="xg_source",
        definition="What gave the xG: the variant of the model (place or players), or penalty_rate.",
        unit="dimensionless",
        emitting_module=_M_XG,
    ),
    FeatureColumn(
        name="xg_reads_estimate",
        definition=(
            "True where the xG of a shot reads the place of a defender or of the keeper whom the provider estimated "
            "and no camera saw: without that place the shot has other features. <NA> where the xG reads no player."
        ),
        unit="dimensionless",
        emitting_module=_M_XG,
    ),
    # --- TF-46 Arm 1 corner per-routine chance quality (descriptive outcome-association) ----------
    FeatureColumn(
        name="n_shots",
        definition="Shots taken inside a corner's outcome window [t_kick, t_kick+6s] (Shaw's shot-within-6s).",
        unit="count",
        emitting_module=_M_CORNERS,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="n_goals",
        definition="Goals scored inside a corner's outcome window [t_kick, t_kick+6s].",
        unit="count",
        emitting_module=_M_CORNERS,
        higher_is_better=True,
    ),
    FeatureColumn(
        name="sum_xg",
        definition=(
            "Summed (injected) xG of the shots inside a corner's outcome window -- a DESCRIPTIVE "
            "chance-quality association for the corner, not a causal routine valuation (that is Arm 3)."
        ),
        unit="xG",
        emitting_module=_M_CORNERS,
        higher_is_better=True,
    ),
)


def glossary_entry(name: str) -> FeatureColumn:
    """Return the :class:`FeatureColumn` for ``name`` (raises ``KeyError`` if undocumented).

    Examples
    --------
    Look up a documented column::

        from silly_kicks.feature_glossary import glossary_entry
        entry = glossary_entry("packing_made")
        entry.unit  # -> "count"
    """
    return FEATURE_GLOSSARY[name]


def undocumented_columns(cols: Iterable[str]) -> set[str]:
    """Return the subset of ``cols`` that have no glossary entry.

    Examples
    --------
    >>> undocumented_columns(["not_a_real_column"])
    {'not_a_real_column'}
    """
    return {c for c in cols if c not in FEATURE_GLOSSARY}


def glossary_to_json() -> str:
    """Serialise the glossary to JSON (pure; no I/O).

    Shape: ``{"schema_version": ..., "columns": {name: {definition, unit, emitting_module,
    attribution, higher_is_better}}}``.

    Examples
    --------
    >>> import json
    >>> json.loads(glossary_to_json())["schema_version"]
    '1.0'
    """
    columns = {
        fc.name: {
            "definition": fc.definition,
            "unit": fc.unit,
            "emitting_module": fc.emitting_module,
            "attribution": fc.attribution,
            "higher_is_better": fc.higher_is_better,
        }
        for fc in FEATURE_GLOSSARY.values()
    }
    return json.dumps(
        {"schema_version": GLOSSARY_SCHEMA_VERSION, "columns": columns},
        indent=2,
        sort_keys=True,
    )


def dump_glossary(path) -> None:
    """Write :func:`glossary_to_json` to ``path`` (the only impure symbol here).

    Examples
    --------
    Export for a language-agnostic consumer::

        from silly_kicks.feature_glossary import dump_glossary
        dump_glossary("feature_glossary.json")
    """
    Path(path).write_text(glossary_to_json(), encoding="utf-8")


def emitting_module_is_importable(name: str) -> bool:
    """True iff the dotted module ``name`` imports cleanly (no dead references).

    Examples
    --------
    >>> emitting_module_is_importable("silly_kicks.tracking._packing")
    True
    """
    try:
        importlib.import_module(name)
        return True
    except ImportError:
        return False
