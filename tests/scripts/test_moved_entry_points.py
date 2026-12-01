"""The HF move (refit 4.144.0; spec 10): the moved entry points each run as an ADR-128 pipeline.
The appendix lists 88; the owner retired one of them (`RETIRED`), so 87 move.

Each path below (the spec's move appendix, by group) declares a ``PIPELINE``, is registered
(`scripts/hf_jobs/registry.py`) and is a job of a committed move campaign
(``scripts/hf_jobs/campaigns/move_<group>.toml``); none reads the pining source or a local path. The moved scripts under
``docs/research/`` keep their paths: ``python -m`` runs a module under a hyphenated folder or with a digit-led name
(namespace packages)."""

from __future__ import annotations

import ast
import pathlib

_DOCS = "docs/research/"
_ATR = _DOCS + "action-time-repair/scripts/"
_GSA = _DOCS + "ghost_gk_spread_aggregates/harness/"

#: The move set by group (the spec's move appendix): a1 pining jobs (37), a2 raw cache + stage (5), a3 raw cache (5), b
#: corpus by argument (18), C stage readers (4), D DGX-bound (4), E coordination cache (4), F single rows (5), G open
#: data (6).
MOVED: dict[str, tuple[str, ...]] = {
    "a1": (
        _ATR + "acc_counts.py", _ATR + "acc_zero.py", _ATR + "idsse_penalty_rows_check.py",
        _DOCS + "gk-observability/gk_observability_multi.py", _DOCS + "gk-observability/outfield_detection_probe.py",
        *(
            f"scripts/{n}.py"
            for n in (
                "_pass_completion_pining", "_tf23b_g1_dump", "build_corner_routines", "build_gkdv_arm_values",
                "build_layer2_spells", "build_rq_pass_scores", "build_skillcorner_s1_event_validity",
                "build_tf19_instrument_responsiveness", "build_tf56_positioning_validity",
                "build_tf60_layer3_arm_values",
                "calibrate_tracking_defaults", "calibrate_xt_bandwidth", "derive_opengoal_range",
                "measure_ball_contact_validation", "measure_cover_shadow_argmax_agreement",
                "measure_gs_shot_distribution", "measure_rc4_orientation", "regenerate_gs_et_native_gk",
                "run_signoff_power", "train_gk_retention", "tune_structural_pass_sigma", "validate_corners",
                "validate_das_native_parity", "validate_gk_decision", "validate_receiver_widening",
                "validate_sb360_licensed_corpus", "validate_shot_goalmouth_sb", "validate_team_kpi_reliability",
                "validate_territorial_defense", "validate_xcross_causal", "validate_xs_probe", "validate_xshot_causal",
            )
        ),
    ),
    "a2": tuple(
        _ATR + f"{n}.py"
        for n in ("acc_a6_12", "corner_kick_check", "derived_key_check", "elastic_check", "spec_r2_checks")
    ),
    "a3": tuple(
        _ATR + f"{n}.py"
        for n in (
            "order_only_corner_check", "order_only_overlap", "restart_release_reach", "sc_penalty_check",
            "sc_score_lag",
        )
    ),
    "b": (
        _ATR + "penalty_wait_check.py",
        *(_GSA + f"12_prod_probe{i}.py" for i in (1, 2, 4, 5)),
        _DOCS + "tf60_layer3_construct_validity/harness/construct_validity_anchor.py",
        _DOCS + "tf60_layer3_construct_validity/harness/predictive_validity.py",
        *(
            f"scripts/{n}.py"
            for n in (
                "_tf23b_g1_compare", "audit_velocity_fixtures", "check_stage1_argmax", "measure_box_constant_delta",
                "measure_covariate_invariance", "measure_f1b_feature_delta", "validate_cover_shadow_rq1",
                "validate_pass_risk_calibration", "validate_xtgk_v2", "xtgk_v2_kappa_sweep",
                "xtgk_v2_keeper_discrimination",
            )
        ),
    ),
    "c": tuple(_ATR + f"{n}.py" for n in ("acc_blank", "acc_corner_windows", "kick_rule_compare", "release_check")),
    "d": (
        _GSA + "12_prod_probe3.py",
        "scripts/_das_path_timing.py", "scripts/_das_reference_leg.py",
        "scripts/validate_trained_artifact_integrity.py",
    ),
    "e": tuple(
        f"scripts/{n}.py"
        for n in (
            "calibrate_coordination", "derive_coordination_params", "validate_coordination_numerics",
            "validate_team_coordination",
        )
    ),
    "f": (
        "scripts/make_xshot_directional_fixture.py", "scripts/measure_platform_probe.py",
        "scripts/probe_tracking_baselines.py", "scripts/validate_xtgk_possession_value.py",
    ),
    "g": (
        "scripts/build_sb360_coverage.py", "scripts/build_worldcup_fixture.py", "scripts/evolve_xsuccess_features.py",
        "scripts/hf_jobs/headtohead.py", "scripts/validate_match_outcome_calibration.py",
        "scripts/validate_territory_counterfactual.py",
    ),
}  # fmt: skip

#: The source tokens a moved entry point may not reach: the pining client and its token, a raw provider cache flag,
#: and a home path.
_FORBIDDEN = (
    "pining_source",
    "PINING_FOR_THE_DATA_TOKEN",
    "_loader_pining",
    "--cache-dir",
    "/home/",
    "~/",
    "C:\\Users",
)


def _module(path: str) -> str:
    return path.removesuffix(".py").replace("/", ".")


def _declares_pipeline(tree: ast.Module) -> bool:
    return any(
        isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "PIPELINE" for t in n.targets)
        for n in tree.body
    )


def _move_campaign_jobs() -> set[str]:
    from scripts._toml import load_toml

    jobs: set[str] = set()
    for f in sorted(pathlib.Path("scripts/hf_jobs/campaigns").glob("move_*.toml")):
        jobs |= {str(j["job"]) for j in load_toml(f).get("jobs", [])}
    return jobs


#: The entry points of the appendix that the owner retired, each with his ruling. A retired entry point is deleted:
#: it is in no group, and its file is gone.
RETIRED: dict[str, str] = {
    _DOCS + "tf19_instrument_responsiveness/harness/reduce_tf19_manual.py": (
        'owner ruling 2026-11-23 ("Retire it"): a manual reduce over exactly the 179 shards of '
        "build_tf19_instrument_responsiveness, written because the old driver's reduce re-streamed the full provider "
        "manifest. The converted pipeline's report stage does the same reduce with the same functions over exactly "
        "its units, so a pipeline version would be a second implementation of that report."
    ),
}


#: Moved entry points that run as LEGS of another moved pipeline, each with the owner's ruling: a leg declares no
#: PIPELINE of its own; its owner's pipeline runs it (a subprocess under a foreign interpreter) and names its file.
LEGS: dict[str, tuple[str, str]] = {
    leg: (
        "scripts/validate_das_native_parity.py",
        'owner ruling 2026-11-23 ("Move as legs of the parity job"): the reference leg runs accessible-space 2.0.15 '
        "under pandas 2 in the job image's /opt/das-ref venv; the path-timing leg runs the released 4.127.0 old path "
        "in its own venv, added to the image pinned by hash.",
    )
    for leg in ("scripts/_das_reference_leg.py", "scripts/_das_path_timing.py")
}


def test_a_leg_runs_inside_its_owners_pipeline():
    flat = {q for group in MOVED.values() for q in group}
    for leg, (owner, ruling) in LEGS.items():
        assert leg in flat and owner in flat and "owner ruling" in ruling
        assert not _declares_pipeline(ast.parse(pathlib.Path(leg).read_text(encoding="utf-8"))), f"{leg} is a leg"
        owner_src = pathlib.Path(owner).read_text(encoding="utf-8")
        assert _declares_pipeline(ast.parse(owner_src)), f"{owner}: the owner of {leg} declares no PIPELINE"
        assert pathlib.Path(leg).name in owner_src, f"{owner} never names its leg {leg}"


def test_the_move_set_is_the_88_of_the_appendix_minus_the_retired_entries():
    flat = [p for group in MOVED.values() for p in group]
    sizes = {g: len(v) for g, v in MOVED.items()}
    assert sizes == {"a1": 37, "a2": 5, "a3": 5, "b": 18, "c": 4, "d": 4, "e": 4, "f": 4, "g": 6}
    assert len(flat) == len(set(flat)) == 88 - len(RETIRED) == 87
    assert not set(flat) & set(RETIRED)


def test_a_retired_entry_point_is_gone_and_its_replacement_exists():
    for path, ruling in RETIRED.items():
        assert not pathlib.Path(path).exists(), f"{path} is retired ({ruling[:40]}...): delete the file"
        assert "owner ruling" in ruling
    # the replacement of the manual TF-19 reduce: the pipeline's own report stage
    import scripts.build_tf19_instrument_responsiveness as D

    assert [s.name for s in D.PIPELINE.stages][-1] == "report" and D.PIPELINE.output == "report"


def test_every_moved_entry_point_is_a_registered_pipeline():
    from scripts.hf_jobs.registry import DRIVERS, REGISTRY

    by_module = {s.module: name for name, s in DRIVERS.items()}
    by_module |= {getattr(s, "pipeline", None) or s.module: name for name, s in REGISTRY.items()}
    in_campaign = _move_campaign_jobs()
    problems = []
    for group, paths in MOVED.items():
        for p in paths:
            f = pathlib.Path(p)
            if not f.is_file():
                problems.append(f"{group}: {p}: no file (written fresh in the HF move)")
                continue
            if p in LEGS:  # its owner's pipeline runs it (test_a_leg_runs_inside_its_owners_pipeline)
                continue
            if not _declares_pipeline(ast.parse(f.read_text(encoding="utf-8"))):
                problems.append(f"{group}: {p}: declares no PIPELINE")
                continue
            name = by_module.get(_module(p))
            if name is None:
                problems.append(f"{group}: {p}: not in scripts/hf_jobs/registry.py")
            elif name not in in_campaign:
                problems.append(f"{group}: {p}: job {name!r} is in no scripts/hf_jobs/campaigns/move_*.toml")
    assert not problems, f"{len(problems)} of 87 moved entry points are not HF pipelines yet:\n" + "\n".join(problems)


def test_no_moved_entry_point_reads_pining_or_a_local_path():
    found = []
    for paths in MOVED.values():
        for p in paths:
            f = pathlib.Path(p)
            if not f.is_file():
                continue
            text = f.read_text(encoding="utf-8")
            found += [f"{p}: {tok!r}" for tok in _FORBIDDEN if tok in text]
    assert not found, "\n".join(found)


#: The parameters that choose WHICH units an ItemStage walks. A stage token digests the stage's params, never its
#: unit set, and the executor reuses a reduced output whose token matches (`try_reduce`): a selection param left out
#: of an ItemStage's ``params`` lets a second run with a different selection reuse the first run's reduce -- a
#: corpus table or fit over the wrong matches, under a clean token.
_SELECTION_PARAMS = frozenset(
    {"providers", "provider", "max_per_provider", "max_matches", "n_matches", "match_ids", "match_ids_json"}
)


def test_every_item_stage_of_a_moved_pipeline_digests_its_selection():
    import importlib
    import warnings

    from scripts._stages import ItemStage

    checked, problems = 0, []
    for paths in MOVED.values():
        for p in paths:
            f = pathlib.Path(p)
            if not f.is_file() or not _declares_pipeline(ast.parse(f.read_text(encoding="utf-8"))):
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pipeline = importlib.import_module(_module(p)).PIPELINE
            selection = {q.name for q in pipeline.params} & _SELECTION_PARAMS
            for st in pipeline.stages:
                if isinstance(st, ItemStage):
                    checked += 1
                    missing = sorted(selection - set(st.params))
                    if missing:
                        problems.append(f"{p}: ItemStage {st.name!r} leaves {missing} out of its params")
    assert checked, "no moved pipeline declares an ItemStage -- the gate is vacuous"
    assert not problems, "\n".join(problems)


def test_only_the_entries_the_owner_ruled_on_compare_with_a_tolerance():
    """The golden bar (refit spec section 9; both values are the owner's, rulings of 2026-11-23): every float
    compares at the CPU last-bit bar of 1e-12 and everything else exactly. An entry whose difference between
    environments is a float from an iterative fit compares at 1e-9, each with its cause; the f1b measurement, whose
    floats are differences of near-equal features, at 1e-8 (owner ruling 70, 2026-11-26). A new entry here needs
    its cause in its `Entry`, a ledger record and a report to the owner."""
    from tests.scripts import _moved_harness as H
    from tests.scripts._moved_goldens import ENTRIES

    assert H.CPU_LAST_BIT_RTOL == 1e-12, "the float bar is the owner's value: a change needs his ruling"

    with_tolerance = {name: e for name, e in ENTRIES.items() if e.rtol != 0.0}
    # owner ruling 70 (2026-11-26): the f1b measurement's float outputs are differences of near-equal features
    ruled = {"validate_receiver_widening": 1e-9, "measure_f1b_feature_delta": 1e-8}
    assert set(with_tolerance) == set(ruled)
    for name, e in with_tolerance.items():
        assert e.rtol == ruled[name], name
        assert len(e.rtol_cause) > 80, f"{name}: a tolerance needs its measured cause"
    assert not [name for name, e in ENTRIES.items() if e.rtol == 0.0 and e.rtol_cause]
