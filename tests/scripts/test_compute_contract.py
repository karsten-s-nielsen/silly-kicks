"""Born-ready compute gate (ADR-128, ADR-056 derive-and-assert). Every train_*.py and every corpus walker
(a module that calls for_each or declares an ItemStage) is a compute-contract pipeline, or is on the legacy
list with an explicit approval, or is named in _NOT_A_PIPELINE with a reason."""

from __future__ import annotations

import ast
import importlib
import pathlib
import re

import pytest

import tests.scripts._corpus_load_rules as clr

_SEED = "ADR-128 landing seed"
_RULING = re.compile(r"^owner ruling \d{4}-\d{2}-\d{2}: .+")

#: The shared reason of the DGX stagers (refit 4.144.0).
_STAGER_REASON = (
    "a DGX STAGER on the `scripts._stage_core` seam (refit 4.144.0): it reads the pining "
    "cache, which stays off HF, and writes a staged dataset the moved entry points read; it computes nothing a "
    "stage owns."
)

#: Members that are legitimately not compute pipelines (the ADR-056 _NOT_A_DRIVER pattern). Adding one is
#: a reviewed decision.
_NOT_A_PIPELINE: dict[str, str] = {
    "stage_corners": (
        "the DGX staging of the corner dataset (refit 4.144.0): it reads the pining cache, which "
        "stays off HF, and writes the staged dataset the corner pipelines read; it computes nothing a stage owns."
    ),
    "_loader_pining_to_cache": (
        "the pining CACHE WARMER: it downloads raw artifacts into a local cache and computes nothing a stage "
        "could own; it runs only where the pining token lives (DGX), never on HF."
    ),
    "materialize_tc3_frames": (
        "the DGX STAGING tool: it materialises the neutral flat corpus that `datasets record` then measures; "
        "it is the input side of every staged dataset, not a compute pipeline."
    ),
    "_xt_corpus": "a LIBRARY helper (the xT corpus pass) called by drivers; its pipeline is its caller's.",
    "_stage_core": (
        "a LIBRARY helper: the ONE DGX staging seam (refit 4.144.0) -- `stage_units` drives "
        "`for_each` for the stagers; it has no CLI of its own and its pipeline is its caller's."
    ),
    "stage_tracking_corpus": "the `tracking_corpus` " + _STAGER_REASON,
    "stage_events_corpus": "the `events_corpus` " + _STAGER_REASON,
    "stage_sb360_corpus": "the `sb360_corpus` " + _STAGER_REASON,
    "stage_raw_provider": "the `raw_provider` " + _STAGER_REASON,
    "_stages": (
        "the stage-contract ENGINE itself (ADR-128): it calls for_each only to run one ItemStage unit; every "
        "pipeline is built on it, it is not one."
    ),
}

#: Compliant pipelines that are LOCAL-ONLY: they declare PIPELINE, plan on a toy and carry a W1N1-vs-W2N2 parity
#: test, but read pining and run only where the pining token lives, so they have NO HF registry entry (and the I1
#: gate, which covers every registered module, never sees them). Every entry cites a dated owner ruling.
_LOCAL_ONLY: dict[str, str] = {
    "validate_shape_graph_roles": (
        "owner ruling 2026-11-11: the W5.7 role gate (spec 2026-11-08 tracking-batch) reads the 20 public "
        "SkillCorner matches and their match.json rosters through pining and runs on the DGX (spec R22); no "
        "staged dataset carries the rosters, so it is a local-only pipeline, never launched on HF."
    ),
}


#: Non-compliant members on the day the gate lands. Every entry carries a reason and an approval; a later
#: addition must cite a dated owner ruling ("owner ruling YYYY-MM-DD: ..."). The PR diff is the review
#: point for growth (no in-repo test can see history).
_LEGACY_UNMIGRATED: dict[str, dict[str, str]] = {
    # TF-46's build_corner_routines and validate_corners were the first burn-down item of the compute contract
    # (ADR-128); they are pipelines over the corner dataset since refit 4.144.0. measure_f1b_feature_delta, the last
    # seed entry, is a pipeline over the raw idsse files since refit 4.144.0 (owner ruling 17).
}


def _calls(tree) -> set[str]:
    return {clr._call_name(n) for n in ast.walk(tree) if isinstance(n, ast.Call)}


def _population() -> dict[str, ast.AST]:
    return {
        name: tree
        for name, tree in clr.all_script_trees().items()
        # `stage_units` is the DGX staging seam's corpus walk (scripts._stage_core; it calls `for_each`)
        if name.startswith("train_") or ({"for_each", "ItemStage", "stage_units"} & _calls(tree))
    }


def _declares_pipeline(tree) -> bool:
    return any(
        isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "PIPELINE" for t in n.targets)
        and isinstance(n.value, ast.Call)
        and clr._call_name(n.value) == "Pipeline"
        for n in tree.body
    )


def _compliant() -> list[str]:
    return sorted(set(_population()) - set(_LEGACY_UNMIGRATED) - set(_NOT_A_PIPELINE))


def test_lists_are_subsets_of_the_derived_population_and_disjoint():
    pop = set(_population())
    assert set(_LEGACY_UNMIGRATED) <= pop, sorted(set(_LEGACY_UNMIGRATED) - pop)
    assert set(_NOT_A_PIPELINE) <= pop, sorted(set(_NOT_A_PIPELINE) - pop)
    assert not set(_LEGACY_UNMIGRATED) & set(_NOT_A_PIPELINE)


@pytest.mark.parametrize("name", sorted(_LEGACY_UNMIGRATED))
def test_every_legacy_entry_carries_reason_and_approval(name):
    e = _LEGACY_UNMIGRATED[name]
    assert set(e) == {"reason", "approval"} and e["reason"].strip()
    assert e["approval"] == _SEED or _RULING.match(e["approval"]), e


@pytest.mark.parametrize("name", sorted(_NOT_A_PIPELINE))
def test_not_a_pipeline_names_an_existing_file_with_a_reason(name):
    assert pathlib.Path(f"scripts/{name}.py").is_file() and len(_NOT_A_PIPELINE[name]) > 40


@pytest.mark.parametrize("name", _compliant())
def test_member_declares_a_valid_pipeline(name):
    assert _declares_pipeline(clr.all_script_trees()[name]), (
        f"{name}.py must declare PIPELINE = Pipeline(...) (ADR-128)"
    )
    mod = importlib.import_module(f"scripts.{name}")
    mod.PIPELINE.validate()
    assert mod.PIPELINE.module == f"scripts.{name}"


@pytest.mark.parametrize("name", _compliant())
def test_member_plans_on_its_toy_input(name, tmp_path):
    from scripts._stages import LocalStore, build_parser, make_context, plan
    from scripts._toy_corpora import TOY_PARAMS, build_toy_for

    mod = importlib.import_module(f"scripts.{name}")
    assert mod.PIPELINE.module in TOY_PARAMS, f"{name}: register a toy input in scripts/_toy_corpora.TOY_PARAMS"
    data = build_toy_for(mod.PIPELINE.module, tmp_path / "data")
    ns = build_parser(mod.PIPELINE).parse_args(
        [*TOY_PARAMS[mod.PIPELINE.module], "--plan", "--store", str(tmp_path / "s")]
    )
    params = {p.name: getattr(ns, p.name) for p in mod.PIPELINE.params}
    ctx = make_context(
        mod.PIPELINE,
        params,
        {"commit": "t", "tree_state": "clean", "code_identity": "t"},
        store=LocalStore(tmp_path / "s"),
        data_root=data,
    )
    out = plan(ctx)
    assert [s["name"] for s in out["stages"]] == [s.name for s in mod.PIPELINE.stages]


@pytest.mark.parametrize("name", _compliant())
def test_member_registers_a_parity_fixture_and_a_job_entry(name):
    from scripts.hf_jobs.registry import DRIVERS, REGISTRY

    mod = importlib.import_module(f"scripts.{name}")
    tests = list(pathlib.Path("tests/scripts").glob("test_parity_*.py"))
    assert any(f'"{mod.PIPELINE.module}"' in t.read_text(encoding="utf-8") for t in tests), (
        f"{name}: no W1N1-vs-W2N2 parity test"
    )
    registered = any(s.pipeline == mod.PIPELINE.module for s in REGISTRY.values()) or any(
        d.module == mod.PIPELINE.module for d in DRIVERS.values()
    )
    assert registered != (name in _LOCAL_ONLY), (
        f"{name}: a local-only pipeline has no HF job entry; every other compliant member has one"
    )


def test_local_only_entries_are_compliant_and_cite_a_ruling():
    assert set(_LOCAL_ONLY) <= set(_compliant())
    assert all(_RULING.match(reason) for reason in _LOCAL_ONLY.values())


def test_the_gate_FLAGS_a_member_without_PIPELINE():
    """Red fixture (spec 5.8): a toy corpus walker without PIPELINE is a member and is NOT compliant."""
    tree = ast.parse(
        "from scripts._driver import for_each\n\ndef main():\n"
        "    for_each([], key=str, work=print, shard_root='x', token_inputs={'a': 1})\n"
    )
    assert {"for_each"} & _calls(tree)
    assert not _declares_pipeline(tree)


def test_the_compliant_set_is_the_cycle1_migration():
    assert set(_compliant()) == {
        "train_ghost_gk",
        "train_ghost_outfield",
        "train_xshot_occurrence",
        "train_xcross_attempt",
        "train_receiver_model",
        "train_win_probability",
        "train_match_outcome_dependence",
        "train_pass_completion",
        "train_xsuccess",
        "build_territory_ranking_census",
        "build_cross_definition",  # ADR-133: born ready (scaffolded)
        "train_xg",  # refit 4.144.0 (the library xG): born ready (scaffolded)
        "build_xtgk_cohort",  # refit 4.144.0 (the xT-GK cohort on the library xG): born ready (scaffolded)
        "validate_xg",  # refit 4.144.0 (the validation of the library xG)
        "validate_shape_graph_roles",  # local-only (owner ruling 2026-11-11)
        "build_corner_routines",  # refit 4.144.0: the first burn-down item, migrated
        "validate_corners",  # refit 4.144.0
        "derive_coordination_params",  # refit 4.144.0: the HF move
        "validate_team_coordination",  # refit 4.144.0: the HF move
        "validate_coordination_numerics",  # refit 4.144.0: the HF move
        "calibrate_coordination",  # refit 4.144.0 (group E): the HF move, off the burn-down list
        "validate_das_native_parity",  # refit 4.144.0: the HF move
        "validate_shot_goalmouth_sb",  # refit 4.144.0: the HF move
        "validate_gk_decision",  # refit 4.144.0: the HF move
        "validate_team_kpi_reliability",  # refit 4.144.0: the HF move
        "probe_tracking_baselines",  # refit 4.144.0: the HF move
        "check_stage1_argmax",  # refit 4.144.0: the HF move
        "calibrate_tracking_defaults",  # refit 4.144.0: the HF move
        "train_gk_retention",  # refit 4.144.0: the tracking_corpus cohort, off Databricks
        "calibrate_xt_bandwidth",  # refit 4.144.0: the HF move
        "validate_territory_counterfactual",  # refit 4.144.0: the HF move
        "build_sb360_coverage",  # refit 4.144.0: the HF move
        "build_worldcup_fixture",  # refit 4.144.0: the HF move
        "validate_match_outcome_calibration",  # refit 4.144.0: the HF move
        "evolve_xsuccess_features",  # refit 4.144.0: the HF move
        "measure_box_constant_delta",  # refit 4.144.0: the HF move
        "_tf23b_g1_dump",  # refit 4.144.0: the HF move
        "build_skillcorner_s1_event_validity",  # refit 4.144.0: the HF move
        "build_tf56_positioning_validity",  # refit 4.144.0: the HF move
        "regenerate_gs_et_native_gk",  # refit 4.144.0: the HF move
        "validate_territorial_defense",  # refit 4.144.0: the HF move
        "validate_sb360_licensed_corpus",  # refit 4.144.0: the HF move
        "_pass_completion_pining",  # refit 4.144.0: the HF move
        "measure_rc4_orientation",  # refit 4.144.0: the HF move
        "measure_gs_shot_distribution",  # refit 4.144.0: the HF move
        "measure_cover_shadow_argmax_agreement",  # refit 4.144.0: the HF move
        "build_tf19_instrument_responsiveness",  # refit 4.144.0: the HF move
        "build_tf60_layer3_arm_values",  # refit 4.144.0: the HF move
        "build_gkdv_arm_values",  # refit 4.144.0: the HF move
        "validate_xcross_causal",  # refit 4.144.0: the HF move
        "validate_xshot_causal",  # refit 4.144.0: the HF move
        "validate_xs_probe",  # refit 4.144.0: the HF move
        "measure_f1b_feature_delta",  # refit 4.144.0 (owner ruling 17): off the burn-down list, the raw idsse files
        "measure_ball_contact_validation",  # refit 4.144.0: the HF move
        "build_layer2_spells",  # refit 4.144.0: the HF move
        "run_signoff_power",  # refit 4.144.0: the HF move
        "build_rq_pass_scores",  # refit 4.144.0: the HF move
        "tune_structural_pass_sigma",  # refit 4.144.0: the HF move
        "derive_opengoal_range",  # refit 4.144.0: the HF move
    }
