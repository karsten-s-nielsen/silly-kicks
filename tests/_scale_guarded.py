"""Registry of scale-guarded primitives + AST discovery of group_rows callers (ADR-073, spec 4.3).

Every function that calls ``group_rows`` must appear in ``SCALE_GUARDED`` (the forcing function --
a new caller with no growth guard fails CI). ``DEGENERATE_OK`` marks entries whose counter is zero
by design (e.g. a fully-vectorized primitive); each MUST carry a discriminating companion.
"""

from __future__ import annotations

import ast

from tests.scripts._script_population import iter_package_modules, iter_script_modules

#: All guard tests live in this module (values below are function names within it).
SCALE_GUARD_MODULE = "tests.test_scale_guards"

#: guarded primitive qualname -> the guard test's function name (growth or constant).
SCALE_GUARDED: dict[str, str] = {
    "silly_kicks.causal._confounders._pressure_at_entry": "test__pressure_at_entry_is_subquadratic",
    "silly_kicks.causal.opportunities.build_opportunities": "test_build_opportunities_is_subquadratic",
    "silly_kicks.tracking.defensive_credit._orchestration.compute_defensive_credits": (
        "test_compute_defensive_credits_is_subquadratic"
    ),
    "silly_kicks.spadl._skillcorner_inference.infer_defensive_actions": "test_infer_defensive_actions_is_subquadratic",
    "silly_kicks.tracking._off_ball_runs._off_ball_runs_kernel": "test__off_ball_runs_kernel_is_subquadratic",
    "silly_kicks.tracking._gk_identification.derive_goalkeepers": "test_derive_goalkeepers_is_subquadratic",
    "silly_kicks.tracking._run_values.detect_off_ball_runs": "test_detect_off_ball_runs_is_subquadratic",
    "silly_kicks.xtgk._turnover._opp_first_shot_scan": "test__opp_first_shot_scan_is_subquadratic",
    "silly_kicks.vaep.labels._possession_labels": "test__possession_labels_loc_is_subquadratic",
    "silly_kicks.spadl.utils.add_possessions": "test_add_possessions_is_subquadratic",
    "silly_kicks.atomic.spadl.utils.add_possessions": "test_atomic_add_possessions_is_subquadratic",
    # The ball-carrier pre-index places every player row in ONE stable sort and one scatter (no group_rows;
    # HFU fit-units spec 4.5): the guard scales the frame dimension of one match.
    "silly_kicks.tracking._ball_carrier._pre_index_frames": "test__pre_index_frames_is_subquadratic",
    # The converters' order seam runs the order steps once for each untimed action (no group_rows;
    # ADR-141): the guard scales the untimed actions.
    "silly_kicks.spadl.base._run_ordered": "test__run_ordered_is_subquadratic",
    "silly_kicks.restdefense._counting.count_goalside_by_sample": ("test_count_goalside_by_sample_is_subquadratic"),
    "silly_kicks.restdefense._compute._score_samples": "test_score_samples_is_subquadratic",
    "silly_kicks.gkdv._probe.paired_vector_controls": "test_paired_vector_controls_is_subquadratic",
    "silly_kicks.restdefense._probe.paired_vector_controls": "test_paired_vector_controls_rd_is_subquadratic",
    "silly_kicks.territorial_defense._engine.classify_arm_a_domain": "test_classify_arm_a_domain_is_subquadratic",
    "silly_kicks.territorial_defense._compute._score_arm_a": "test_score_arm_a_is_subquadratic",
    "silly_kicks.territorial_defense._compute._score_arm_b": "test_score_arm_b_is_subquadratic",
    # arm_a_threat_suppressed_batch groups BOTH legs via group_rows (L9); scales the frame-group dim.
    "silly_kicks.territorial_defense._arms.arm_a_threat_suppressed_batch": "test_arm_a_batch_is_subquadratic",
    # The public entry builds group_rows ONCE (L7) and threads it into classify + both arms.
    "silly_kicks.territorial_defense._compute.compute_territorial_defense": (
        "test_compute_territorial_defense_is_subquadratic"
    ),
    # _distinct_defenders groups the defensive actions once (ADR-068); it is driven (transitively) by
    # the _score_arm_b guard, which scales GAMES so its per-defender group lookup stays linear.
    "silly_kicks.territorial_defense._compute._distinct_defenders": "test_score_arm_b_is_subquadratic",
    # The validation driver's per-scored-frame dose-battery loop: group_rows over the frames ONCE, one
    # .get per scored Arm-A frame (scales the scored-frame dimension within a single match).
    "scripts.validate_territorial_defense._measure_match": "test_td_measure_match_is_subquadratic",
    # ELASTIC-NW (TF-57): both group_rows callers run INSIDE align_events_to_frames -- candidate
    # detection groups the feasible (frame,player) rows ONCE; _build_frame_lookups groups the merged
    # player-ball distances ONCE. The shared guard scales the episode + frame dimensions together so a
    # rescan-in-loop (O(episodes*frames)) would go quadratic; the real code uses searchsorted.
    "silly_kicks.tracking._elastic_sync._detect_candidate_frames": "test_elastic_align_is_subquadratic",
    "silly_kicks.tracking._elastic_sync._build_frame_lookups": "test_elastic_align_is_subquadratic",
    "silly_kicks.tracking._elastic_sync._end_terminations": "test__end_terminations_is_subquadratic",  # cycle 6, A5
    # TF-52 team KPIs: every family compute_* builds group_rows ONCE over (game_id[, team_id]) and
    # .get per (game, team) in the loop. The growth fixtures scale the GAME dimension (2 teams each),
    # so a per-(game, team) rescan of the full actions/spells would be O(games^2).
    "silly_kicks.team_metrics._pressing.compute_pressing_kpis": "test_compute_pressing_kpis_is_subquadratic",
    "silly_kicks.team_metrics._progression.compute_progression_kpis": ("test_compute_progression_kpis_is_subquadratic"),
    "silly_kicks.team_metrics._buildup.compute_buildup_kpis": "test_compute_buildup_kpis_is_subquadratic",
    # TF-53 match-outcome: compute_match_outcome builds group_rows ONCE over game_id and .get per game;
    # the growth fixture scales the GAME dimension so a per-game full-table rescan would go O(games^2).
    "silly_kicks.match_outcome._compute._figures": "test_compute_match_outcome_is_subquadratic",
    # ADR-103 F2: compute_pitch_control_batch groups the frames ONCE over (game_id,period_id,frame_id)
    # and .get per request; the growth fixture scales the DISTINCT-frame (loop-iteration) dimension so a
    # per-request `frames[frames.frame_id==fid]` rescan would be O(requests*frames) == quadratic.
    "silly_kicks.tracking.pitch_control._dispatch.compute_pitch_control_batch": (
        "test_compute_pitch_control_batch_is_subquadratic"
    ),
    # PitchControlCache.warm groups the frames ONCE (its own group_rows, on top of the batch it calls)
    # and .get per request; same linear pattern, scaled on the distinct-frame (loop) dimension.
    "silly_kicks.tracking.pitch_control._cache.warm": "test_cache_warm_is_subquadratic",
    # TF-58 coordination: _build_coordination_signals -- the body behind the public build_coordination_signals and
    # the D1 raw-resample seam, and the actual group_rows caller -- groups the frames ONCE over (game_id,period_id)
    # and the windows ONCE (ADR-068), then .get per (game,period); the growth fixture (through the public entry
    # point) scales the GAME dimension so a per-game full-frame rescan would be O(games^2). The mandatory regression
    # companion proves the counter distinguishes (a rescan shim monkeypatched into the loop goes super-linear).
    "silly_kicks.coordination._signals._build_coordination_signals": "test_build_coordination_signals_is_subquadratic",
    # TF-79 ball-contact: detect_ball_contacts groups the ball rows by period and the non-ball rows by
    # (period, frame_id) ONCE (ADR-068), then .get the players per candidate contact in the loop. The
    # growth fixture is a zigzag whose candidate count scales with the frame count, so a per-candidate
    # `frames[frames.frame_id==fid]` rescan would be O(candidates*frames) == quadratic; group_rows keeps it linear.
    "silly_kicks.tracking._ball_contact.detect_ball_contacts": "test_detect_ball_contacts_is_subquadratic",
    # W9.1 (Task 4): the game-aware linker groups frames per (game, period) once; the candidate counter is one
    # searchsorted pass per (game, period) instead of a per-action rescan.
    "silly_kicks.tracking.utils.link_actions_to_frames": "test_link_actions_to_frames_is_subquadratic",
    "silly_kicks.tracking.utils._count_candidates_within_tolerance": (
        "test__count_candidates_within_tolerance_is_subquadratic"
    ),
    # W9.4 (Task 5): LinkedFrameRows groups the (game, period, frame) keys once and takes each action's frame by
    # position; the guard scales the frame count in two games.
    "silly_kicks.tracking._link_identity.__init__": "test_linked_frame_rows_is_subquadratic",
    # W9 (Task 5): compute_defensive_credits runs per game; the per-game body is now the group_rows caller, driven
    # by the public entry's guard.
    "silly_kicks.tracking.defensive_credit._orchestration._credit_rows_one_game": (
        "test_compute_defensive_credits_is_subquadratic"
    ),
    # Review A-02a (owner ruling 2026-11-23): the through-ball signal groups the frames once on (period_id,
    # frame_id) and looks each candidate up; the public entry's guard drives it.
    "silly_kicks.tracking.defensive_credit._line_break_signal.precompute_line_break_between_lines": (
        "test_compute_defensive_credits_is_subquadratic"
    ),
    # W3 (Task 8): compute_pitch_control_batch groups through build_pitch_control_index (once per call, whatever
    # the chunk count); the batch guard drives it.
    "silly_kicks.tracking.pitch_control._dispatch.build_pitch_control_index": (
        "test_compute_pitch_control_batch_is_subquadratic"
    ),
    # Reviewer C TBC-IMPL-10: the batch splits its distinct requests over the frame chunks in one pass, never one
    # scan of every request per chunk (that grew with requests x chunks, the square of the match length).
    "silly_kicks.tracking.pitch_control._dispatch._requests_per_chunk": "test_requests_per_chunk_is_subquadratic",
    # W5.2 (Task 11): the shape-graph core groups the outfield selection once by (game, period, frame, team);
    # compute_shape_graphs, add_shape_graph and shape_graph_xfns all run through it.
    "silly_kicks.tracking._shape_graph._team_frame_graphs": "test_compute_shape_graphs_is_subquadratic",
    # W6 (Task 12): detect_line_breaking groups the outfield opponents once by (game, period, frame, team).
    "silly_kicks.tracking._line_breaking.detect_line_breaking": "test_detect_line_breaking_is_subquadratic",
    # L1a (H7): the ghost-GK feature build groups the frames ONCE (the `groupby().indices` positions behind group_rows)
    # and splits the teams with ONE `ids_match` per keeper team; the guard scales the frame dimension.
    "silly_kicks.tracking._ghost_gk._extract_all_ghost_gk_features": (
        "test__extract_all_ghost_gk_features_is_subquadratic"
    ),
    # L1a (the corner lookup): the corner encoders read each snapshot through ONE (period, team) index per match.
    "silly_kicks.corners._encode.__init__": "test_frame_snapshots_is_subquadratic",
    "silly_kicks.corners._encode._snapshots_by_game": "test_frame_snapshots_is_subquadratic",
    "silly_kicks.corners._keeper.add_corner_gk": "test_add_corner_gk_is_subquadratic",
}

#: entries degenerate-by-design (zero counted work IS the guarantee) -> their MANDATORY companion.
DEGENERATE_OK: dict[str, str] = {
    "silly_kicks.vaep.labels._possession_labels": "test_possession_labels_ref_loop_is_superlinear",
}


def group_rows_callers() -> set[str]:
    """Every function that CALLS group_rows in silly_kicks/ + scripts/ (AST; excludes the def site).

    The modules come from the shared walkers in ``tests/scripts/_script_population.py`` (one parse, R12)."""
    out: set[str] = set()
    for modules in (iter_package_modules(), iter_script_modules()):
        for mod, tree in modules.items():
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == "group_rows":
                            if not (mod.endswith("_frame_index") and node.name == "group_rows"):
                                out.add(f"{mod}.{node.name}")
    return out


if __name__ == "__main__":  # pragma: no cover -- ad-hoc: print the derived caller set
    import json

    callers = group_rows_callers()
    print(json.dumps(sorted(callers), indent=2))
    print("MISSING from SCALE_GUARDED:", sorted(callers - set(SCALE_GUARDED)))
