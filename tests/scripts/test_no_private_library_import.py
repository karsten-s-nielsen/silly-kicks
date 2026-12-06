"""Guard: no script imports a private ``silly_kicks`` name, except the declared (file, name) pairs (cycle 3a, ADR-128).

``scripts/`` consumes the library through its public surface. A private name (a module or a name with a part that
starts with an underscore) is an internal that the library may change at any time, so a script that imports one breaks
without notice. The training layer imports none after cycle 3a. Every other private import is a declared pair, each
with its reason, and the declared set can only shrink.

The counting rule (spec 3.4): every ``import`` and ``from ... import`` statement under ``scripts/``, read with
``ast.parse`` (inside functions too). The qualified name of a statement is ``module.name`` for a ``from`` import and
``module`` for a plain ``import``. A statement counts when that name is under ``silly_kicks`` and has a part after the
root that starts with an underscore. A docstring or a comment is not a statement, so it never counts.

The string rule (spec 4.3, Q8 (a)): every ``str`` literal under ``scripts/`` that is not a module, class or function
docstring is read too. A ``silly_kicks`` dotted path in it (``module.name``, or ``module:Class``, read as
``module.Class``) with a part after the root that starts with an underscore is a pair, in the same declared set: an
``importlib`` target, a ``module:Class`` path or an input-contract record reaches a private module as surely as an
import does.

The guard asserts the found pairs against ``DECLARED`` in both directions: a found pair that is not declared fails (a
declared file cannot add a private import), and a declared pair that is not found fails (anti-rot: the list shrinks).

Not read (the named limit of this file): an f-string, and a ``+``-joined string as a whole (each part is read alone).
No f-string and no ``+`` join under ``scripts/`` names a private ``silly_kicks`` path today. Not read either: a private
attribute on a name imported through a public path (``import silly_kicks.tracking as t``, then ``t._x``). Under
``scripts/`` each private attribute read (24 in 6 files, cycle 3a) is on an alias of a private module, a pair already.

This file reads ``scripts/`` as text and imports only the standard library and ``pytest``.
"""

from __future__ import annotations

import ast
import pathlib
import re

import pytest

pytestmark = pytest.mark.repo_guard

_REPO = pathlib.Path(__file__).resolve().parents[2]
_ROOT = "silly_kicks"

# --------------------------------------------------------------------------- the declared pairs
#: The reason of each declared file, by the key on its table line.
_REASONS: dict[str, str] = {
    "D1": "D1's internals; D1 is re-derived in cycle 3b, which ports them (spec 4.1, DECLARED)",
    "LEGACY": "the legacy Databricks loader (not an approved source); its removal is owed (spec 4.1, DECLARED)",
    "FROZEN": "the frozen 4.139 shape-graph gate and its test aid, left as they are (spec 4.1, DECLARED)",
    "VALIDATION": (
        "a validation harness outside the training layer: it reads the internals of what it validates "
        "(spec 4.3, Q1 (a); no port in cycle 3a)"
    ),
    "RESEARCH": (
        "a research, calibration or measurement driver outside the training layer "
        "(spec 4.3, Q1 (a); no port in cycle 3a)"
    ),
    "PUBLISH": "a model publish script outside the training layer (spec 4.3, Q1 (a); no port in cycle 3a)",
    "CONTRACT": (
        "an input-contract record (declare_inputs): its strings name the modules that an artifact's numbers depend "
        "on, and nothing imports them (spec 4.3, Q8 (a))"
    ),
    "PROBE": "a check that a private module exists (importlib.util.find_spec), with no import of it (spec 4.3, Q8 (a))",
    "FIXTURE": (
        "a fixture or golden generator: it rebuilds a committed test artifact from library internals "
        "(spec 4.3, Q1 (a); no port in cycle 3a)"
    ),
}

#: The declared (file, qualified name) pairs of the end state of cycle 3a: a file line with its reason key, then one
#: indented line per private name that the file imports or names in a string. 268 pairs in 59 files.
_DECLARED_TABLE = """
scripts/_coordination_corpus.py D1
    silly_kicks.coordination._compute._result_from_signals
scripts/_coordination_params_codegen.py D1
    silly_kicks.coordination._config._merge_override
scripts/_coordination_reliability.py D1
    silly_kicks.coordination._columns.COVERAGE_COLUMNS
scripts/_das_path_timing.py PROBE
    silly_kicks.tracking._das_engine
scripts/_label_path_flags.py FROZEN
    silly_kicks.tracking._shape_graph
scripts/_loader_databricks.py LEGACY
    silly_kicks._frame_index.group_rows
    silly_kicks.xtgk._retention.variant_key_for_provider
scripts/build_corner_routines.py RESEARCH
    silly_kicks.corners._encode._nearest_frame_xy
    silly_kicks.corners._encode._reflect_y
    silly_kicks.corners._encode._run_column_names
    silly_kicks.tracking._ball_contact.detect_ball_contacts
scripts/build_gkdv_arm_values.py CONTRACT
    silly_kicks.gkdv._arms
    silly_kicks.gkdv._engine
    silly_kicks.tracking._ghost_gk.GhostGkModel
scripts/build_layer2_spells.py RESEARCH
    silly_kicks.causal._confounders.join_layer2_confounders
scripts/build_rq_pass_scores.py RESEARCH
    silly_kicks.tracking._cover_shadows.CoverShadowParams
    silly_kicks.tracking._cover_shadows.lane_control
    silly_kicks.tracking._geometry.GEOMETRY_VERSION
    silly_kicks.tracking._link_identity.LinkedFrameRows
    silly_kicks.tracking._receiver.ReceiverModel
scripts/build_sb360_coverage.py RESEARCH
    silly_kicks.spadl._sb_coordinates
scripts/build_territory_ranking_census.py CONTRACT
    silly_kicks.territory._compute
    silly_kicks.territory._counterfactual
scripts/build_tf19_instrument_responsiveness.py RESEARCH
    silly_kicks.gkdv._arms
    silly_kicks.gkdv._engine
    silly_kicks.gkdv._probe
    silly_kicks.gkdv._probe.MIN_DOMAIN_FRAMES
    silly_kicks.gkdv._probe.PHYSICS_ARM_PROBE_RATIO
    silly_kicks.gkdv._probe.R
    silly_kicks.gkdv._probe.REALISTIC_MIN_DISP_M
    silly_kicks.gkdv._probe.REGIME_I_LADDER_M
    silly_kicks.gkdv._probe.SATURATING_MULTIPLE
    silly_kicks.gkdv._probe.SATURATING_X30_GR
    silly_kicks.gkdv._probe.impose_defending_keeper_dose
    silly_kicks.gkdv._probe.layer0_instrument_verdict
    silly_kicks.gkdv._probe.layer1_responsiveness_verdict
    silly_kicks.gkdv._probe.paired_vector_controls
    silly_kicks.gkdv._validate.expected_direction_for_arm
    silly_kicks.tracking._ghost_gk.GhostGkModel
scripts/build_tf56_positioning_validity.py RESEARCH
    silly_kicks.positioning._compute
    silly_kicks.positioning._probe
    silly_kicks.positioning._probe.MIN_DOMAIN_FRAMES
    silly_kicks.positioning._probe.PREDICTIVE_ALPHA
    silly_kicks.positioning._probe.discrimination_verdict
    silly_kicks.positioning._probe.predictive_verdict
    silly_kicks.positioning._solve
scripts/build_tf60_layer3_arm_values.py RESEARCH
    silly_kicks.restdefense._arms
    silly_kicks.restdefense._arms.merge_rest_defense
    silly_kicks.restdefense._arms.rest_defense_gk_deterrent
    silly_kicks.restdefense._arms.rest_defense_outfield_deterrent
    silly_kicks.restdefense._columns.RD_COMPACTNESS_X
    silly_kicks.restdefense._columns.RD_GK_DETER_SPACE
    silly_kicks.restdefense._columns.RD_GK_DETER_THREAT
    silly_kicks.restdefense._columns.RD_GK_SOURCE
    silly_kicks.restdefense._columns.RD_NUM_SUPERIORITY
    silly_kicks.restdefense._columns.RD_OUTFIELD_DETER_SPACE
    silly_kicks.restdefense._columns.RD_OUTFIELD_DETER_THREAT
    silly_kicks.restdefense._columns.RD_OUTFIELD_SOURCE
    silly_kicks.restdefense._compute
    silly_kicks.restdefense._counterfactual
    silly_kicks.tracking._ghost_gk.GhostGkModel
    silly_kicks.tracking._ghost_outfield.GhostOutfieldModel
scripts/calibrate_coordination.py RESEARCH
    silly_kicks.coordination._columns.CIRCULAR_MEAN_COLUMNS
    silly_kicks.coordination._columns.COORD_METHOD_FAMILIES
    silly_kicks.coordination._kernels._circular.circular_reliability
    silly_kicks.tracking._geometry.GEOMETRY_VERSION
scripts/calibrate_tracking_defaults.py RESEARCH
    silly_kicks.calibration._carrier_objective.CarrierAccuracyObjective
    silly_kicks.calibration._vaep_brier_objective.AugmentedVaepBrierObjective
    silly_kicks.calibration._xt.fit_frozen_xt
    silly_kicks.calibration._xt.load_xt
    silly_kicks.calibration._xt.save_xt
    silly_kicks.tracking._ball_carrier.DEFAULT_CARRIER_PARAMS
scripts/calibrate_xt_bandwidth.py RESEARCH
    silly_kicks.calibration._cv.match_cv_splits
    silly_kicks.calibration._spaces.grid_from_str
    silly_kicks.calibration._spaces.xt_bandwidth_config
    silly_kicks.calibration._xt_bandwidth_objective.XtBandwidthObjective
scripts/check_stage1_argmax.py VALIDATION
    silly_kicks.calibration._carrier_objective.CarrierAccuracyObjective
    silly_kicks.calibration._cv.cv_scheme_for
    silly_kicks.calibration._cv.cv_standard_error
    silly_kicks.calibration._cv.match_cv_splits
    silly_kicks.calibration._spaces.stage1_config
    silly_kicks.tracking._ball_carrier.infer_ball_carrier
scripts/derive_coordination_params.py RESEARCH
    silly_kicks.coordination._columns.COORD_METHOD_FAMILIES
    silly_kicks.coordination._columns.TEAM_SIGNALS
    silly_kicks.coordination._columns.reliability_kind
    silly_kicks.coordination._compute._result_from_signals
    silly_kicks.coordination._config.CoordinationParams
    silly_kicks.coordination._kernels._circular.wrap_deg
    silly_kicks.coordination._kernels._spectral.median_frequency_cpm
    silly_kicks.coordination._kernels._spectral.min_spectral_samples
    silly_kicks.coordination._kernels._spectral.pooled_median_frequency
    silly_kicks.coordination._kernels._surrogates.key_words
    silly_kicks.coordination._signals._build_coordination_signals
    silly_kicks.coordination._signals._split_indices
    silly_kicks.tracking._geometry.GEOMETRY_VERSION
    silly_kicks.tracking._provider_visibility.detected_mask
    silly_kicks.tracking.preprocess._butterworth.butterworth_min_length
    silly_kicks.tracking.preprocess._butterworth.residual_analysis_cutoff
    silly_kicks.tracking.preprocess._butterworth.residual_analysis_noise_rms
scripts/derive_opengoal_range.py RESEARCH
    silly_kicks.gkdv._engine
    silly_kicks.gkdv._validate.LAYER3_HEADROOM_RANGE_FRACTION
    silly_kicks.tracking._xshot_occurrence.prepare_xshot_training_data
scripts/evolve_xsuccess_features.py RESEARCH
    silly_kicks.xsuccess._features.xsuccess_features
scripts/gen_ghost_gk_kde_golden.py FIXTURE
    silly_kicks.tracking._ghost_gk.GHOST_GK_FEATURE_NAMES
scripts/make_xcross_directional_fixture.py FIXTURE
    silly_kicks.tracking._xcross_attempt.XCROSS_FEATURE_NAMES_FAITHFUL
    silly_kicks.tracking._xcross_attempt.XCrossAttemptModel
    silly_kicks.tracking._xcross_attempt._ADVANCE_M
    silly_kicks.tracking._xcross_attempt._in_wide_area
    silly_kicks.tracking._xcross_attempt.extract_xcross_features
scripts/make_xshot_directional_fixture.py FIXTURE
    silly_kicks.tracking._xshot_occurrence
scripts/measure_box_constant_delta.py RESEARCH
    silly_kicks.tracking._geometry
    silly_kicks.tracking._geometry.GOAL_Y
    silly_kicks.tracking._geometry.to_goal_relative_x
    silly_kicks.tracking._gk_resolve.resolve_defended_goals
scripts/measure_covariate_invariance.py RESEARCH
    silly_kicks.tracking._geometry
    silly_kicks.tracking._xcross_attempt
    silly_kicks.tracking._xshot_occurrence
scripts/measure_cover_shadow_argmax_agreement.py RESEARCH
    silly_kicks.tracking._action_orientation.FIELD_LENGTH
    silly_kicks.tracking._action_orientation.FIELD_WIDTH
    silly_kicks.tracking._action_orientation.acting_team_attacks_rtl
    silly_kicks.tracking._cover_shadows
    silly_kicks.tracking._cover_shadows.TOL_ATTRIB
    silly_kicks.tracking._cover_shadows._compute_cover_shadow_dict
    silly_kicks.tracking._cover_shadows.compute_blocking_score
    silly_kicks.tracking._link_identity.linked_frame_rows
scripts/measure_f1b_feature_delta.py RESEARCH
    silly_kicks.tracking._ball_carrier.DEFAULT_CARRIER_PARAMS
    silly_kicks.tracking._ball_carrier.infer_ball_carrier
    silly_kicks.tracking._ghost_gk.GHOST_GK_FEATURE_NAMES
    silly_kicks.tracking._ghost_gk.prepare_ghost_gk_training_data
    silly_kicks.tracking._ghost_outfield.GHOST_OUTFIELD_FEATURE_NAMES
    silly_kicks.tracking._ghost_outfield._extract_all_ghost_outfield_features
    silly_kicks.tracking._link_identity.linked_frame_rows
    silly_kicks.tracking._receiver._PUBLIC_COLS
    silly_kicks.tracking._receiver.receiver_candidate_features
    silly_kicks.tracking._xcross_attempt.XCROSS_FEATURE_NAMES_FAITHFUL
    silly_kicks.tracking._xcross_attempt.prepare_xcross_training_data
    silly_kicks.tracking._xshot_occurrence.XSHOT_FEATURE_NAMES_FAITHFUL
    silly_kicks.tracking._xshot_occurrence.prepare_xshot_training_data
scripts/measure_platform_probe.py RESEARCH
    silly_kicks.tracking._feature_contract._CONTRACT_ATOL
    silly_kicks.tracking._feature_contract._CONTRACT_RTOL
    silly_kicks.tracking._geometry
    silly_kicks.tracking._ghost_gk
    silly_kicks.tracking._xcross_attempt
    silly_kicks.tracking._xshot_occurrence
scripts/measure_rc4_orientation.py RESEARCH
    silly_kicks.tracking._action_orientation.acting_team_attacks_rtl
scripts/probe_action_context_baselines.py RESEARCH
    silly_kicks.tracking.utils._derive_speed
scripts/profile_ac1_hotpaths.py RESEARCH
    silly_kicks.tracking._ghost_gk.GHOST_GK_FEATURE_NAMES
    silly_kicks.tracking._ghost_gk.GhostGkModel
scripts/publish_ghost_gk.py PUBLISH
    silly_kicks.tracking._ghost_gk.GHOST_GK_FEATURE_NAMES
    silly_kicks.tracking._ghost_gk.GhostGkModel
scripts/publish_ghost_outfield.py PUBLISH
    silly_kicks.tracking._ghost_outfield.GHOST_OUTFIELD_FEATURE_NAMES
    silly_kicks.tracking._ghost_outfield.GhostOutfieldModel
scripts/publish_xcross_attempt.py PUBLISH
    silly_kicks.tracking._xcross_attempt.XCROSS_FEATURE_NAMES_FAITHFUL
    silly_kicks.tracking._xcross_attempt.XCROSS_FEATURE_NAMES_POSITION_ONLY
    silly_kicks.tracking._xcross_attempt.XCrossAttemptModel
scripts/publish_xshot_occurrence.py PUBLISH
    silly_kicks.tracking._xshot_occurrence.XSHOT_FEATURE_NAMES_FAITHFUL
    silly_kicks.tracking._xshot_occurrence.XSHOT_FEATURE_NAMES_POSITION_ONLY
    silly_kicks.tracking._xshot_occurrence.XShotOccurrenceModel
scripts/run_signoff_power.py RESEARCH
    silly_kicks._group_metrics.icc_power_curve
    silly_kicks.causal._confounders.join_layer2_confounders
    silly_kicks.gkdv._validate.ATT_RELATIVE_ANCHORS
    silly_kicks.gkdv._validate.ICC_ANCHORS
scripts/stamp_feature_contracts.py FIXTURE
    silly_kicks.tracking._geometry
    silly_kicks.tracking._ghost_gk
    silly_kicks.tracking._xcross_attempt
    silly_kicks.tracking._xshot_occurrence
scripts/tune_structural_pass_sigma.py RESEARCH
    silly_kicks.tracking._link_identity.linked_frame_rows
    silly_kicks.tracking._structural_pass._structural_pass_core
scripts/validate_coordination_numerics.py VALIDATION
    silly_kicks.coordination._compute.REFERENCE_NUMERICS_ENV
    silly_kicks.tracking._geometry.GEOMETRY_VERSION
scripts/validate_corners.py VALIDATION
    silly_kicks.corners._encode._nearest_frame_xy
    silly_kicks.corners._encode._reflect_y
    silly_kicks.corners._zones._gaussian_responsibilities
    silly_kicks.tracking._ball_contact.detect_ball_contacts
scripts/validate_das_native_parity.py VALIDATION
    silly_kicks._numba_dispatch
    silly_kicks.tracking._das.get_individual_das
    silly_kicks.tracking._das.individual_das_paired
    silly_kicks.tracking._das_engine
    silly_kicks.tracking._das_engine.compute_das
    silly_kicks.tracking._das_pack
    silly_kicks.tracking._das_pack.PackedFrames
    silly_kicks.tracking._das_pack.Reason
    silly_kicks.tracking._das_pack.pack_frames
    silly_kicks.tracking._das_params
    silly_kicks.tracking._das_params.DAS_PARAMS
    silly_kicks.tracking._gk_resolve.resolve_defended_goals
    silly_kicks.tracking._link_identity.frame_join_keys
    silly_kicks.tracking._link_identity.pointers_with_action_columns
scripts/validate_hub_variants.py VALIDATION
    silly_kicks.tracking._ghost_gk
    silly_kicks.tracking._ghost_outfield
    silly_kicks.tracking._xshot_occurrence
scripts/validate_match_outcome_calibration.py VALIDATION
    silly_kicks.match_outcome._collapse
    silly_kicks.match_outcome._collapse.collapse_team_xgs
    silly_kicks.match_outcome._dependence
    silly_kicks.match_outcome._pmf
    silly_kicks.spadl._goals.in_match_mask
    silly_kicks.spadl._goals.match_goal_counts
scripts/validate_receiver_widening.py VALIDATION
    silly_kicks.tracking._receiver.ReceiverModel
scripts/validate_shape_graph_roles.py FROZEN
    silly_kicks.tracking._shape_graph._outfield_selection
scripts/validate_shot_goalmouth_sb.py VALIDATION
    silly_kicks.tracking._gk_geometry._truthy_bool
    silly_kicks.tracking._shot_goalmouth
    silly_kicks.tracking._shot_goalmouth.ShotGoalmouthParams
    silly_kicks.tracking._shot_goalmouth.ShotGoalmouthReport
scripts/validate_team_coordination.py VALIDATION
    silly_kicks.coordination._columns.COORDINATION_CLUSTER_PLAYER_METRIC_COLUMNS
    silly_kicks.coordination._columns.COORDINATION_CLUSTER_TEAM_METRIC_COLUMNS
    silly_kicks.coordination._columns.COORDINATION_PAIR_METRIC_COLUMNS
    silly_kicks.coordination._columns.COORDINATION_PAIR_PHASE_METRIC_COLUMNS
    silly_kicks.coordination._columns.COORDINATION_RSI_METRIC_COLUMNS
    silly_kicks.coordination._columns.COORDINATION_SPECTRAL_METRIC_COLUMNS
    silly_kicks.coordination._columns.COORDINATION_TEAM_SYNC_METRIC_COLUMNS
    silly_kicks.coordination._windows.resolve_stoppages
    silly_kicks.tracking._geometry.GEOMETRY_VERSION
scripts/validate_territorial_defense.py VALIDATION
    silly_kicks._frame_index.group_rows
    silly_kicks.territorial_defense._arms
    silly_kicks.territorial_defense._arms.arm_a_threat_suppressed
    silly_kicks.territorial_defense._compute.compute_territorial_defense
    silly_kicks.territorial_defense._config.TerritorialDefenseParams
    silly_kicks.territorial_defense._engine
    silly_kicks.territorial_defense._engine.action_ltr_goal_map
    silly_kicks.territorial_defense._engine.classify_arm_a_domain
    silly_kicks.territorial_defense._engine.remove_player_row
    silly_kicks.territorial_defense._engine.select_arm_a_domain
    silly_kicks.territorial_defense._probe
    silly_kicks.territorial_defense._probe.MIN_DOMAIN_FRAMES
    silly_kicks.territorial_defense._probe.SATURATING_MULTIPLE
    silly_kicks.territorial_defense._probe.TD_PROBE_RATIO
    silly_kicks.territorial_defense._probe.expected_direction_for_arm
    silly_kicks.territorial_defense._probe.impose_defender_dose
    silly_kicks.territorial_defense._probe.layer0_instrument_verdict
    silly_kicks.territorial_defense._probe.layer1_responsiveness_verdict
    silly_kicks.territorial_defense._probe.paired_vector_controls
scripts/validate_territory_counterfactual.py VALIDATION
    silly_kicks.expected_passing._model
    silly_kicks.territory._columns.TR_EXPECTED_THREAT_FACED
    silly_kicks.territory._columns.TR_PASSES_AIMED_INTO_HULL
    silly_kicks.territory._columns.TR_PASSES_INTO_HULL
    silly_kicks.territory._columns.TR_XT_CONCEDED
    silly_kicks.territory._columns.TR_XT_NET
    silly_kicks.territory._columns.TR_XT_PREVENTED
    silly_kicks.territory._columns.TR_XT_PREVENTED_ABOVE_EXPECTATION
    silly_kicks.territory._compute
    silly_kicks.territory._counterfactual
    silly_kicks.territory._counterfactual._within_cone
scripts/validate_trained_artifact_integrity.py VALIDATION
    silly_kicks.tracking._artifact_integrity.MODEL_INTEGRITY_TOL
    silly_kicks.tracking._artifact_integrity.base_rate_plausible
    silly_kicks.tracking._artifact_integrity.skill_gates
scripts/validate_xcross_causal.py VALIDATION
    silly_kicks.tracking._geometry
    silly_kicks.tracking._xcross_attempt
scripts/validate_xs_probe.py VALIDATION
    silly_kicks.tracking._ghost_gk.GhostGkModel
    silly_kicks.tracking._model_eval.PROBE_WRAPPERS
    silly_kicks.tracking._model_eval.evaluate_xs_probe
    silly_kicks.tracking._model_eval.regate_verdict
    silly_kicks.tracking._model_eval.substitution_deltas
    silly_kicks.tracking._xshot_occurrence.XShotOccurrenceModel
scripts/validate_xshot_causal.py VALIDATION
    silly_kicks.tracking._geometry
    silly_kicks.tracking._xshot_occurrence
scripts/validate_xtgk_possession_value.py VALIDATION
    silly_kicks.xtgk._diagnostics.frame_present_null_pressure_count
    silly_kicks.xtgk._diagnostics.ood_rate_by_source
scripts/validate_xtgk_v2.py VALIDATION
    silly_kicks.xtgk._diagnostics.DEEP_ZONE_CELLS
    silly_kicks.xtgk._possession_value.flat_zones
    silly_kicks.xtgk._retention.variant_key_for_provider
    silly_kicks.xtgk._retention_features.extract_retention_features
    silly_kicks.xtgk._turnover.EmpiricalTurnoverValue
scripts/xtgk_v2_kappa_sweep.py RESEARCH
    silly_kicks.xtgk._retention.variant_key_for_provider
scripts/xtgk_v2_keeper_discrimination.py RESEARCH
    silly_kicks._group_metrics.DEFAULT_MIN_N
    silly_kicks._group_metrics.group_spread
    silly_kicks.xtgk._resolved_geometry.GK_GEOMETRY_SOURCE_COLUMN
    silly_kicks.xtgk._retention.variant_key_for_provider
    silly_kicks.xtgk._retention_features.extract_retention_features
"""


def _parse(table: str) -> dict[tuple[str, str], str]:
    declared: dict[tuple[str, str], str] = {}
    file, reason = "", ""
    for line in table.splitlines():
        if not line.strip():
            continue
        if line.startswith(" "):
            declared[(file, line.strip())] = reason
        else:
            file, key = line.split()
            reason = _REASONS[key]
    return declared


DECLARED: dict[tuple[str, str], str] = _parse(_DECLARED_TABLE)
#: The size of ``DECLARED``. A change that removes a pair lowers it in the same diff, so a pair can never come back.
DECLARED_CEILING = 268


# --------------------------------------------------------------------------- the reader
def _is_private(qualified: str) -> bool:
    """True when ``qualified`` is under ``silly_kicks`` and a part after the root starts with an underscore."""
    parts = qualified.split(".")
    return parts[0] == _ROOT and any(part.startswith("_") for part in parts[1:])


def private_names(source: str) -> set[str]:
    """The private ``silly_kicks`` names that the import statements of ``source`` import (the counting rule)."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names |= {q for alias in node.names if _is_private(q := f"{node.module}.{alias.name}")}
        elif isinstance(node, ast.Import):
            names |= {alias.name for alias in node.names if _is_private(alias.name)}
    return names


#: A ``silly_kicks`` dotted path in a string: ``module.name`` or ``module:Class`` (not part of a longer identifier).
_STRING_PATH = re.compile(r"(?<![\w.])silly_kicks(?:\.[A-Za-z_]\w*)+(?::[A-Za-z_]\w*)?")


def _docstring_nodes(tree: ast.Module) -> set[int]:
    """The ``id`` of each module, class and function docstring node of ``tree``."""
    scopes = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    owners = [tree] + [n for n in ast.walk(tree) if isinstance(n, scopes)]
    return {
        id(first.value)
        for owner in owners
        if owner.body
        and isinstance(first := owner.body[0], ast.Expr)
        and isinstance(first.value, ast.Constant)
        and isinstance(first.value.value, str)
    }


def private_string_paths(source: str) -> set[str]:
    """The private ``silly_kicks`` paths in the string literals of ``source`` (spec 4.3, Q8 (a)).

    Every ``str`` literal node that is not a module, class or function docstring counts. A ``module:Class`` path is
    read as ``module.Class``, the form of an import pair. The named limit: an f-string is not read, and the parts of a
    ``+``-joined string are read one by one, never joined.
    """
    tree = ast.parse(source)
    skipped = _docstring_nodes(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            skipped |= {id(part) for part in ast.walk(node)}
    return {
        path
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in skipped
        for match in _STRING_PATH.finditer(node.value)
        if _is_private(path := match.group(0).replace(":", "."))
    }


def found_pairs(root: pathlib.Path) -> set[tuple[str, str]]:
    """Every (file, qualified name) pair under ``root / "scripts"``, the file as a ``/`` path from ``root``.

    A pair comes from an import statement (``private_names``) or from a string literal (``private_string_paths``).
    """
    pairs: set[tuple[str, str]] = set()
    for path in sorted((root / "scripts").rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        rel = path.relative_to(root).as_posix()
        pairs |= {(rel, name) for name in private_names(source) | private_string_paths(source)}
    return pairs


def violations(found: set[tuple[str, str]], declared: set[tuple[str, str]]) -> tuple[set, set]:
    """``(undeclared, stale)``: found pairs that are not declared, and declared pairs that are not found."""
    return found - declared, declared - found


def _listing(pairs: set[tuple[str, str]]) -> str:
    return "\n".join(f"  {file}: {name}" for file, name in sorted(pairs))


# --------------------------------------------------------------------------- the gate
def test_no_script_imports_an_undeclared_private_name() -> None:
    undeclared, _stale = violations(found_pairs(_REPO), set(DECLARED))
    assert not undeclared, (
        "a script imports a private silly_kicks name. Import its public path, or add a public port to the library "
        "(docs/howto/compute-pipelines.md):\n" + _listing(undeclared)
    )


def test_every_declared_pair_is_still_imported() -> None:
    _undeclared, stale = violations(found_pairs(_REPO), set(DECLARED))
    assert not stale, "a declared pair is no longer imported: delete it from DECLARED (the list only shrinks):\n" + (
        _listing(stale)
    )


def test_every_declared_pair_has_a_reason() -> None:
    assert len(DECLARED) == DECLARED_CEILING, (
        f"DECLARED holds {len(DECLARED)} pairs and its ceiling is {DECLARED_CEILING}: a diff that removes a pair "
        "lowers the ceiling too, so the list only shrinks (spec 4.3)"
    )
    assert all(reason.strip() for reason in DECLARED.values())


# --------------------------------------------------------------------------- the reader's rule, red proofs
def _tree(tmp_path: pathlib.Path, files: dict[str, str]) -> pathlib.Path:
    for rel, source in files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    return tmp_path


def test_the_counting_rule() -> None:
    # built from quoted lines, so no line of THIS file starts with an import of the repository (the marker rule)
    source = "\n".join(
        [
            '"""A docstring naming silly_kicks.tracking._ghost_gk is not an import."""',
            "import silly_kicks._numba_dispatch",
            "import silly_kicks.tracking",
            "from silly_kicks import _flags",
            "from silly_kicks.tracking import add_action_context",
            "from silly_kicks.tracking._receiver import ReceiverModel, _passer_xy",
            "from silly_kicks.spadl.utils import _chronological_order",
            "from . import _local",
            "import numpy._core",
            "def f():",
            "    from silly_kicks.coordination._compute import rsi_switch_times  # inside a function: counts",
        ]
    )
    assert private_names(source) == {
        "silly_kicks._numba_dispatch",
        "silly_kicks._flags",
        "silly_kicks.tracking._receiver.ReceiverModel",
        "silly_kicks.tracking._receiver._passer_xy",
        "silly_kicks.spadl.utils._chronological_order",
        "silly_kicks.coordination._compute.rsi_switch_times",
    }


def test_a_planted_import_in_a_clean_file_fails(tmp_path: pathlib.Path) -> None:
    root = _tree(tmp_path, {"scripts/clean.py": "from silly_kicks.tracking._ghost_gk import GhostGkModel\n"})
    undeclared, stale = violations(found_pairs(root), set())
    assert undeclared == {("scripts/clean.py", "silly_kicks.tracking._ghost_gk.GhostGkModel")}
    assert not stale


def test_a_new_import_in_a_declared_file_fails(tmp_path: pathlib.Path) -> None:
    declared = {("scripts/legacy.py", "silly_kicks._frame_index.group_rows")}
    root = _tree(
        tmp_path,
        {
            "scripts/legacy.py": (
                "from silly_kicks._frame_index import group_rows\n"
                "from silly_kicks.xtgk._retention import GkRetentionModel\n"
            )
        },
    )
    undeclared, stale = violations(found_pairs(root), declared)
    assert undeclared == {("scripts/legacy.py", "silly_kicks.xtgk._retention.GkRetentionModel")}
    assert not stale


def test_a_declared_pair_made_clean_fails_the_anti_rot_direction(tmp_path: pathlib.Path) -> None:
    declared = {("scripts/legacy.py", "silly_kicks._frame_index.group_rows")}
    root = _tree(tmp_path, {"scripts/legacy.py": "from silly_kicks.tracking import add_action_context\n"})
    undeclared, stale = violations(found_pairs(root), declared)
    assert not undeclared
    assert stale == declared


# --------------------------------------------------------------------------- the string rule, red proofs (Q8 (a))
def test_the_string_rule() -> None:
    source = "\n".join(
        [
            '"""The module docstring names silly_kicks.tracking._ghost_gk: not read."""',
            "import importlib",
            "class C:",
            '    """A class docstring names silly_kicks._flags: not read."""',
            "def f(y):",
            '    """A function docstring names silly_kicks.tracking._receiver: not read."""',
            '    importlib.import_module("silly_kicks.tracking._receiver")',
            '    loader = "silly_kicks.tracking._ghost_gk:GhostGkModel"',
            '    public = "silly_kicks.tracking:GhostGkModel"',
            '    message = "see silly_kicks.spadl._goals for the goal rule"',
            '    other = "my_silly_kicks._x.y"',
            '    limit = f"silly_kicks.tracking._das_engine{y}"',
            '    return ("silly_kicks.xtgk._retention", y)',
        ]
    )
    assert private_string_paths(source) == {
        "silly_kicks.tracking._receiver",
        "silly_kicks.tracking._ghost_gk.GhostGkModel",
        "silly_kicks.spadl._goals",
        "silly_kicks.xtgk._retention",
    }


def test_a_planted_string_path_in_a_clean_file_fails(tmp_path: pathlib.Path) -> None:
    root = _tree(tmp_path, {"scripts/clean.py": 'LOADER = "silly_kicks.tracking._receiver:ReceiverModel"\n'})
    undeclared, stale = violations(found_pairs(root), set())
    assert undeclared == {("scripts/clean.py", "silly_kicks.tracking._receiver.ReceiverModel")}
    assert not stale


def test_a_docstring_that_names_a_private_module_passes(tmp_path: pathlib.Path) -> None:
    source = '"""Reads silly_kicks.tracking._receiver through its public port."""\n'
    assert found_pairs(_tree(tmp_path, {"scripts/clean.py": source})) == set()
