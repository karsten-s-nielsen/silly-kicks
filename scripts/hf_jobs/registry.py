"""Single source of truth for how each trainer runs as a stage-contract pipeline and how it is certified.

ADR-128: a trainer runs as ``python -m <pipeline>`` (the uniform stage CLI, one ``--out``). Every module runs
as ``python -m`` -- the file form raises ``ModuleNotFoundError: No module named 'scripts'`` (there is no
``scripts/__init__.py``). The per-variant ``run_args`` are pinned from each committed variant's
``metadata.json``; ``fresh_subdir`` is where the artifact lands inside ``--out`` (``""`` for a pipeline).
The flavor is ONE constant (``launch.FLAVOR``, INV-4); job size and timeout are the driver's (one full box per
job; ADR-128 amendment 2026-11-02); the corpus shape is the dataset's (``datasets.toml``). The campaign driver
consumes this.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any


@dataclass(frozen=True)
class VariantBuild:
    """One committed model variant a trainer run produces, and how to reproduce + score it.

    ``run_args`` are the variant-only trainer args (pinned from the committed variant's metadata);
    ``committed_path`` is the repo dir (under ``silly_kicks/``) holding the committed variant that the
    head-to-head loads as the baseline; ``fresh_subdir`` is where THIS run writes the fresh weights
    under its own output dir (so the head-to-head's ``--fresh-dir`` is ``{out}/{variant}/{fresh_subdir}``).
    """

    variant: str
    run_args: tuple[str, ...]
    committed_path: str
    fresh_subdir: str
    #: The feature vintage this variant was fit at. The head-to-head eval extracts features at THIS
    #: set so a velocity-free (position_only) booster is scored on a matching frame -- xgboost
    #: predict_proba is strict on feature_names (the floor-crash fix, ADR-123 / spec §5). Default
    #: "faithful" for the velocity-bearing variants and the public trainers.
    feature_set: str = "faithful"
    #: Public certification gates on the in-sample head-to-head too (HFU spec 14.4). ``False`` only for a build whose
    #: committed params came from another tuning run (ADR-128 item 17: no parameter match), where in-sample scores
    #: favour the committed params: it certifies on CV parity and records the head-to-head (HFU spec 17.3).
    in_sample_gate: bool = True


@dataclass(frozen=True)
class TrainerSpec:
    name: str  # "win_probability"
    module: str  # "scripts.train_win_probability" (run via python -m; NEVER the file path)
    extras: tuple[str, ...]  # extra pip args beyond ".[train]" (e.g. ("statsbombpy",))
    base_args: tuple[str, ...]  # trainer args shared across every variant
    builds: tuple[VariantBuild, ...]  # one per committed variant (>=1)
    primary_metric: str  # the metric the head-to-head scorer EMITS for both models
    metric_direction: str  # "lower_better" | "higher_better"
    delta: float  # pinned per-trainer regression tolerance
    #: Why a ``BLOCKED`` trainer is not campaign-adopted (``""`` for a registered one).
    blocked_reason: str = ""
    #: This trainer reproduces a held-out TF-19 probe from a STAGED per-game probe dataset (ADR-123
    #: dataset-agnostic, never in-job pining). ADR-128: the campaign names it (`probe_dataset`) and the job
    #: mounts it; the trainer's `probe` stage reads it via --probe-dataset. Only xcross.
    probe: bool = False
    #: This trainer ships a VISIBILITY-GATED candidate (public / sc_extended; ADR-132). The public/owner
    #: policy is computed OFF-HF by the controller (``arm_policy.compute_arms`` over the ``_corpus`` registries) and
    #: passed as the neutral ``--arms-json`` job parameter; the in-job trainer has NO public/private concept
    #: (ADR-123 Amendment B). Only xshot_occurrence + xcross_attempt.
    visibility_gated: bool = False
    #: The trainer takes ``--ship-variant`` (action-time repair spec 4.8): a campaign job may force the shipped arm
    #: of a paired run, over the paired verdict (which the trainer records as ``rule_verdict``).
    ship_variant_option: bool = False
    #: ADR-128: how an artifact of this trainer is certified at adoption (spec 5.5, single-sourced):
    #: ``public`` = head-to-head floor + ADR-126 integrity gate; ``owner`` = CV-parity against the
    #: committed ``metrics.json`` + integrity gate (head-to-head diagnostic only); ``rebaseline`` = the
    #: criterion-3 identity comparison. ``tier_certification`` overrides it per campaign tier.
    certification: str = "owner"
    tier_certification: dict[str, str] | None = None
    #: ADR-128: the dotted module path whose ``PIPELINE`` the campaign launches.
    pipeline: str = ""
    #: ADR-128 owner certification (CV parity): the dotted path of the CV metric in BOTH the fresh and the
    #: committed ``metrics.json`` (``{shipped_variant}`` is filled from that file); ``""`` = not CV-certified.
    cv_metric: str = ""
    #: Public CV parity is relative (``floor.PUBLIC_CV_REL_TOL``); a fitted-parameter metric (match-outcome
    #: ``rho``) sets an absolute two-sided bound here instead (HFU spec 14.4).
    cv_tolerance: float | None = None
    #: The test files that load or read this job's committed artifact (refit spec 12 step 9): `adopt`'s local gate
    #: runs them by path, never the tests/ tree. Set from `ARTIFACT_TESTS`.
    artifact_tests: tuple[str, ...] = ()
    #: False for a trainer whose artifact is never adopted (its campaigns set ``adopt = false``; the library xG).
    adopted: bool = True
    #: The head-to-head scores this trainer's fit against the committed model (owner ruling 112); a declared exemption
    #: sets False and gives its reason in ``no_headtohead_reason``.
    headtohead: bool = True
    no_headtohead_reason: str = ""

    @property
    def weights_paths(self) -> tuple[str, ...]:
        """Every committed WHEEL variant dir -- the head-to-head baselines (kept for the registry gates).
        A Hub-only build (empty ``committed_path``, e.g. ghost ``full``) has no wheel dir."""
        return tuple(b.committed_path for b in self.builds if b.committed_path)

    def certification_for(self, tier: str) -> str:
        """The certification policy for a campaign ``tier`` (spec 5.5)."""
        if self.tier_certification is not None:
            return self.tier_certification[tier]
        return self.certification


@dataclass(frozen=True)
class DriverSpec:
    """A corpus driver the campaign launches (ADR-128 spec 5.8): its pipeline module, how its output is
    certified, and where its committed output lives (``output_rel``, repo-relative)."""

    name: str
    module: str
    certification: str
    output_rel: str
    #: The committed recipe's corpus-scope args (HFU spec 14.2): every instance of the driver gets them.
    base_args: tuple[str, ...] = ()
    #: A rebaseline that differs only within this passes (HFU spec 17.4; `adopt._within_tolerance`): ``rel`` for
    #: every number, ``abs`` per dotted field, ``uncompared`` top-level keys, ``fresh_zero`` keys the fresh run
    #: must record as 0. ``None``: byte identity (after the provenance keys).
    tolerance: Mapping[str, Any] | None = None
    #: The campaign computes the job's ``--corpus-visibility`` from the lock's staged units of its dataset and its own
    #: selection (`arm_policy.corpus_label`); the job only stamps it (ADR-123 Amendment B, owner ruling 74).
    corpus_label_from_units: bool = False
    #: The test files that read this driver's committed output (a rebaseline driver; a check adopts nothing): `adopt`'s
    #: local gate runs them by path. Set from `ARTIFACT_TESTS`.
    artifact_tests: tuple[str, ...] = ()


# ``primary_metric`` is the metric name the head-to-head scorer (scripts/hf_jobs/headtohead.py) computes
# IDENTICALLY for both the committed and the fresh model on the SAME rows. Those rows lie inside both training
# sets, so the head-to-head is IN-SAMPLE PARITY (the fresh model agrees with the committed one), not a
# generalisation check; public certification adds two-sided CV parity on ``cv_metric`` (HFU spec 14.4).
# The floor gates EVERY variant (no silent regression on a non-default variant). ``delta`` is the pinned
# per-trainer tolerance; OWNER-RATIFIED, FAIL-CLOSED (missing/NaN blocks). A noisier trainer needs a LARGER
# delta; tightened by the owner after the first head-to-head deltas, never loosened silently.
REGISTRY: dict[str, TrainerSpec] = {
    "win_probability": TrainerSpec(
        name="win_probability",
        module="scripts.train_win_probability",
        extras=("statsbombpy",),
        base_args=(),
        # ADR-128: `--run-all --out` writes the bundle files directly (no weights/ subdir).
        builds=(VariantBuild("default", ("--all-competitions",), "win_probability/weights", ""),),
        primary_metric="ece",
        metric_direction="lower_better",
        delta=0.01,
        certification="public",
        pipeline="scripts.train_win_probability",
        cv_metric="ece",
    ),
    "pass_completion": TrainerSpec(
        name="pass_completion",
        module="scripts.train_pass_completion",
        extras=("statsbombpy",),
        # The committed recipe (HFU spec 14.2, F6): the whole public open-data corpus.
        base_args=("--all-competitions",),
        builds=(VariantBuild("default", (), "expected_passing/weights", ""),),
        certification="public",
        pipeline="scripts.train_pass_completion",  # ADR-128 pipeline (HFU spec 15.5a)
        primary_metric="ece",
        metric_direction="lower_better",
        delta=0.01,
        cv_metric="ece",
    ),
    "match_outcome_dependence": TrainerSpec(
        name="match_outcome_dependence",
        module="scripts.train_match_outcome_dependence",
        extras=("statsbombpy",),
        base_args=(),
        # match_outcome writes the artifact DIRECTLY to --out (no weights/ subdir) -- verified.
        builds=(VariantBuild("default", (), "match_outcome/weights", ""),),
        certification="public",
        pipeline="scripts.train_match_outcome_dependence",  # ADR-128 pipeline (HFU spec §5)
        primary_metric="log_loss",
        metric_direction="lower_better",
        delta=0.01,
        # One MLE parameter, no out-of-fold metric: parity is the fitted rho (launch 3 measured 2e-11).
        cv_metric="rho",
        cv_tolerance=1e-6,
    ),
    "xsuccess": TrainerSpec(
        name="xsuccess",
        module="scripts.train_xsuccess",
        extras=("statsbombpy",),
        # The committed recipe (HFU spec 14.2, F7): the whole public open-data corpus, 30 HPO trials.
        base_args=("--all-competitions", "--hpo-trials", "30"),
        builds=(VariantBuild("default", (), "xsuccess/weights", ""),),
        certification="public",
        pipeline="scripts.train_xsuccess",  # ADR-128 pipeline (HFU spec 15.5a)
        primary_metric="ece",
        metric_direction="lower_better",
        delta=0.01,
        cv_metric="brier",
    ),
    "ghost_gk": TrainerSpec(
        name="ghost_gk",
        module="scripts.train_ghost_gk",
        extras=(),
        base_args=(),
        # 5 builds (4 wheel variants + the Hub-only `full`); ADR-128: `--run-all --out` writes the bundle
        # files directly (no ghost_gk_v1/ subdir). run_args pinned from the committed variants' metadata
        # (feature_set + grid_spec): default/position_only use the 30 m DEFAULT_GHOST_GRID; the sweeper
        # pair lift the grid ceiling to 52.5 m. `default` and `full` share extract/cache/cv/fit (E11).
        builds=(
            # Decision P10 (ADR-128): the committed default bundle records "variant": "default", so the build
            # passes it explicitly (the trainer's own default is "full").
            VariantBuild(
                "default",
                ("--feature-set", "faithful", "--variant", "default"),
                "tracking/_ghost_gk_weights/default",
                "",
            ),
            # P10 applies here too: the committed position_only bundle ALSO records "variant": "default".
            VariantBuild(
                "position_only",
                ("--feature-set", "position_only", "--variant", "default"),
                "tracking/_ghost_gk_weights/position_only",
                "",
                feature_set="position_only",
            ),
            VariantBuild(
                "sweeper",
                ("--feature-set", "faithful", "--grid-x-max", "52.5", "--variant", "sweeper"),
                "tracking/_ghost_gk_weights/sweeper",
                "",
            ),
            VariantBuild(
                "sweeper_position_only",
                ("--feature-set", "position_only", "--grid-x-max", "52.5", "--variant", "sweeper_position_only"),
                "tracking/_ghost_gk_weights/sweeper_position_only",
                "",
                feature_set="position_only",
            ),
            # Hub-only (silly-kicks/ghost-gk-v1): no wheel dir; the artifact manifest names its destination.
            VariantBuild("full", ("--feature-set", "faithful", "--variant", "full"), "", ""),
        ),
        pipeline="scripts.train_ghost_gk",
        cv_metric="cv_mae_euclidean_mean",
        primary_metric="cv_mae_euclidean",
        metric_direction="lower_better",
        delta=0.05,
    ),  # metres; committed default ~1.13 m
    "ghost_outfield": TrainerSpec(
        name="ghost_outfield",
        module="scripts.train_ghost_outfield",
        extras=(),
        base_args=(),
        builds=(
            # ADR-128: `--run-all --out` writes the bundle files directly (no <variant>/ subdir).
            VariantBuild("default", ("--variant", "default"), "tracking/_ghost_outfield_weights/default", ""),
            VariantBuild(
                "position_only",
                ("--variant", "position_only"),
                "tracking/_ghost_outfield_weights/position_only",
                "",
                feature_set="position_only",
            ),
        ),
        pipeline="scripts.train_ghost_outfield",
        cv_metric="cv_mae",
        primary_metric="cv_mae",
        metric_direction="lower_better",
        delta=0.10,
    ),  # metres; committed default ~6.0 m
    "xshot_occurrence": TrainerSpec(
        name="xshot_occurrence",
        module="scripts.train_xshot_occurrence",
        extras=(),
        base_args=("--n-trials", "50"),
        visibility_gated=True,  # ships public/sc_extended/full; --arms policy computed off-HF (ADR-123 Amd B)
        ship_variant_option=True,  # --ship-variant forces the shipped arm (spec 4.8)
        # ADR-128: `--run-all --out` writes the bundle files directly (no xshot_occurrence_v1/ subdir); the
        # controller adds `--dataset` and `--arms-json` (the off-HF arm policy).
        builds=(
            VariantBuild("default", ("--feature-set", "faithful"), "tracking/_xshot_weights/default", ""),
            VariantBuild(
                "position_only",
                ("--feature-set", "position_only"),
                "tracking/_xshot_weights/position_only",
                "",
                feature_set="position_only",
            ),
        ),
        pipeline="scripts.train_xshot_occurrence",
        cv_metric="candidates.{shipped_variant}.metrics.pr_auc",
        primary_metric="pr_auc",
        metric_direction="higher_better",
        delta=0.01,
        tier_certification={"public": "public", "sc_extended": "owner"},
    ),
    "xcross_attempt": TrainerSpec(
        name="xcross_attempt",
        module="scripts.train_xcross_attempt",
        extras=(),
        base_args=("--n-trials", "50"),
        probe=True,  # held-out TF-19 probe from a staged per-game probe dataset (ADR-123: --probe-data-dir, no pining)
        visibility_gated=True,  # ships public/sc_extended/full; --arms policy computed off-HF (ADR-123 Amd B)
        ship_variant_option=True,  # --ship-variant forces the shipped arm (spec 4.8)
        # ADR-128: `--run-all --out` writes the bundle files directly (no xcross_attempt_v1/ subdir); the
        # controller adds `--dataset`, `--probe-dataset` and `--arms-json` (the off-HF arm policy).
        builds=(
            # No parameter match (ADR-128 item 17; owner 2026-11-09): CV parity certifies, in-sample is recorded.
            VariantBuild(
                "default", ("--feature-set", "faithful"), "tracking/_xcross_weights/default", "", in_sample_gate=False
            ),
            VariantBuild(
                "position_only",
                ("--feature-set", "position_only"),
                "tracking/_xcross_weights/position_only",
                "",
                feature_set="position_only",
            ),
        ),
        pipeline="scripts.train_xcross_attempt",
        cv_metric="candidates.{shipped_variant}.metrics.pr_auc",
        primary_metric="pr_auc",
        metric_direction="higher_better",
        delta=0.01,
        tier_certification={"public": "public", "sc_extended": "owner"},
    ),
    "receiver_model": TrainerSpec(
        name="receiver_model",
        module="scripts.train_receiver_model",
        extras=(),
        # ADR-123 dataset-AGNOSTIC: the job reads the STAGED dataset (--dataset); the controller passes the
        # visibility as parameters (--corpus-visibility / --corpus-n-matches, decision P5). NO pining in-job.
        # --provider still selects the labeling strategy; --feature-set public is the shipped variant.
        # The pool (HFU spec 14.2, F10): the campaign job names `pool_dataset`; only its Gradient Sports units
        # pool in (the committed `providers_trained`).
        base_args=("--provider", "statsbomb", "--feature-set", "public", "--pool-provider", "gradientsports"),
        # ADR-128: `--run-all --out` writes the bundle files directly (no model/ subdir).
        builds=(VariantBuild("default", (), "tracking/_receiver_weights/default", ""),),
        pipeline="scripts.train_receiver_model",
        cv_metric="top1_cv",
        primary_metric="top1",
        metric_direction="higher_better",
        delta=0.01,
    ),
    # The library xG trainer (refit 4.144.0): no weights ship (the owner's decision). Its artifact stays in the
    # run's private campaign bucket and is never adopted; a run that uses it declares it as a campaign input.
    "xg": TrainerSpec(
        name="xg",
        module="scripts.train_xg",
        extras=("statsbombpy",),
        base_args=(),
        builds=(VariantBuild("default", (), "", ""),),
        primary_metric="log_loss",  # the out-of-fold log-loss of metrics.json; no head-to-head adoption
        metric_direction="lower_better",
        delta=0.01,
        certification="owner",
        pipeline="scripts.train_xg",
        cv_metric="variants.geometric.skill_by_group.men_recent.log_loss",
        adopted=False,
        headtohead=False,
        no_headtohead_reason=(
            "no weights ship and the artifact is never adopted (owner's decision); owner CV-parity certification; "
            "mode retrain: no committed model to score against (owner ruling 112)"
        ),
    ),
    # --- scaffold: trainers above ---
}

BLOCKED: dict[str, TrainerSpec] = {
    "gk_retention": TrainerSpec(
        name="gk_retention",
        module="scripts.train_gk_retention",
        extras=(),
        base_args=(),
        builds=(VariantBuild("default", (), "xtgk/_retention_weights/default", "model"),),
        primary_metric="ece",
        metric_direction="lower_better",
        delta=0.01,
        # Refit 4.144.0: it reads the staged tracking_corpus now, not the Databricks marts; the release adopts no
        # retention model this cycle, so its HF run is the moved check `train_gk_retention` (acceptance only, N10a).
        blocked_reason="no retention model is adopted in refit 4.144.0; the HF run is an acceptance check",
    ),
}


#: ADR-128 spec 5.8: the corpus drivers a campaign launches (the census in Cycle 1).
DRIVERS: dict[str, DriverSpec] = {
    "build_territory_ranking_census": DriverSpec(
        "build_territory_ranking_census",
        "scripts.build_territory_ranking_census",
        "rebaseline",
        "docs/research/territory_ranking_census",
        base_args=("--all-competitions",),  # the committed census scope (HFU spec 14.2, F8)
        # Owner-ratified 2026-11-09 (HFU spec 17.4, F32): launch 6 drifted by icc 3.1e-15 rel, lo 4.5e-6,
        # n_boot_effective 1 (one bootstrap replicate converged), 4,094 ranking values <= 1.27e-14 rel; the P4 pass
        # counters describe the run and the committed census predates them.
        tolerance={
            "rel": 1e-9,
            "abs": {"census.tier2.lo": 1e-5, "census.tier2.n_boot_effective": 1},
            "uncompared": ("n_attempted", "n_failed", "n_counters_unrecorded", "n_excluded"),
            "fresh_zero": ("n_failed", "n_counters_unrecorded", "n_excluded"),
        },
    ),
    "cross_definition": DriverSpec(
        "cross_definition", "scripts.build_cross_definition", "rebaseline", "docs/research/cross-definition"
    ),
    # The production-scale oracle runs (refit spec 9): a check, never adopted; one row per unit, equal or the first
    # difference, read from the run's store.
    "run_oracle": DriverSpec("run_oracle", "scripts.oracles.run_oracle", "check", "scripts/oracles"),
    # The xgboost-cpu compare (refit spec 5.7): a check, never adopted; `xgb_image_compare verdict` reads its runs.
    "xgb_image_compare": DriverSpec(
        "xgb_image_compare", "scripts.hf_jobs.xgb_image_compare", "check", "scripts/hf_jobs/image_verdict.json"
    ),
    # The corner jobs (refit 4.144.0): ADR-128 pipelines over the corner dataset. Each is a check
    # until the corner refit's adoption is declared (the manifest's corner bundles are still `legacy`).
    "build_corner_routines": DriverSpec(
        "build_corner_routines", "scripts.build_corner_routines", "check", "silly_kicks/corners"
    ),
    "validate_corners": DriverSpec(
        "validate_corners", "scripts.validate_corners", "check", "docs/research/corner_routines"
    ),
    # The xT-GK cohort on the library xG (refit 4.144.0): the input of the four xT-GK checks, never adopted; it reads
    # the declared train_xg run's model and refuses a unit outside that run's tracking listing.
    "xtgk_cohort": DriverSpec("xtgk_cohort", "scripts.build_xtgk_cohort", "check", "docs/research/xtgk_cohort"),
    # The validation of the library xG (refit 4.144.0): reads the declared fit and reproduction train_xg runs; a check,
    # never adopted; its metrics.json feeds the memo under docs/research/xg_model.
    "validate_xg": DriverSpec("validate_xg", "scripts.validate_xg", "check", "docs/research/xg_model"),
    # --- scaffold: drivers above ---
}

#: The action-time acceptance and check pipelines (refit 4.144.0; spec r15 section 8): checks, never
#: adopted. Each reads a stage and, where it needs fields that conversion drops, the raw_provider dataset; its
#: outputs are compared with the stage of record's by the cross-machine rule (refit spec section 9).
_ATR_MODULE = "docs.research.action-time-repair.scripts."
_ATR_CHECKS: tuple[str, ...] = (
    "acc_a6_12",
    "acc_blank",
    "acc_corner_windows",
    "acc_counts",
    "acc_zero",
    "corner_kick_check",
    "derived_key_check",
    "elastic_check",
    "idsse_penalty_rows_check",
    "kick_rule_compare",
    "order_only_corner_check",
    "order_only_overlap",
    "penalty_wait_check",
    "release_check",
    "restart_release_reach",
    "sc_penalty_check",
    "sc_score_lag",
    "spec_r2_checks",
)
DRIVERS.update({n: DriverSpec(n, _ATR_MODULE + n, "check", "docs/research/action-time-repair") for n in _ATR_CHECKS})


#: The moved scripts/ entry points (refit 4.144.0; spec section 10): checks, never adopted; each is a
#: pipeline over a staged dataset, run by its move_<group> campaign. ``{name: repo-relative output home}``.
_MOVED_DRIVERS: dict[str, str] = {
    "_pass_completion_pining": "docs/research/pass_completion_pining",
    "_tf23b_g1_compare": "docs/research/tf23b_g1",
    "_tf23b_g1_dump": "docs/research/tf23b_g1",
    "audit_velocity_fixtures": "docs/research/velocity_fixture_audit",
    "build_gkdv_arm_values": "docs/research/tf19_signoff_power",
    "build_layer2_spells": "docs/research/tf19_signoff_power",
    "build_rq_pass_scores": "docs/research/cover_shadow_rq1",
    "build_sb360_coverage": "docs/research/sb360_coverage",
    "build_skillcorner_s1_event_validity": "docs/research/skillcorner_s1_event_validity",
    "build_tf19_instrument_responsiveness": "docs/research/tf19_instrument_responsiveness",
    "build_tf56_positioning_validity": "docs/research/tf56_positioning",
    "build_tf60_layer3_arm_values": "docs/research/tf60_layer3_construct_validity",
    # the retention trainer's acceptance run; its numbers are compared with the committed models'
    # metrics.json and reported to the owner (nothing is adopted).
    "train_gk_retention": "silly_kicks/xtgk/_retention_weights",
    "build_worldcup_fixture": "tests/datasets/statsbomb",
    "calibrate_coordination": "docs/research/tf58_team_coordination",
    "calibrate_tracking_defaults": "docs/research/tf24_stage1_confirmation",
    "calibrate_xt_bandwidth": "docs/research/xt_bandwidth",
    "check_stage1_argmax": "docs/research/tf24_stage1_confirmation",
    "derive_coordination_params": "docs/research/tf58_team_coordination",
    "derive_opengoal_range": "silly_kicks/gkdv/_validate.py",
    "evolve_xsuccess_features": "docs/research/xsuccess_vaep_adjusted",
    "make_xshot_directional_fixture": "tests/datasets/tracking/xshot_directional",
    "measure_ball_contact_validation": "docs/research/ball_contact_detection",
    "measure_box_constant_delta": "docs/research/box_constant_delta",
    "measure_covariate_invariance": "docs/research/covariate_invariance",
    "measure_cover_shadow_argmax_agreement": "docs/research/cover_shadow_identity",
    "measure_gs_shot_distribution": "docs/research/gs_input_convention",
    "measure_platform_probe": "docs/research/pr5_platform_atol",
    "measure_rc4_orientation": "docs/research/adr028_rc4_orientation",
    "probe_tracking_baselines": "tests/datasets/tracking",
    "regenerate_gs_et_native_gk": "tests/regressions/extratime/gs_et",
    "run_signoff_power": "docs/research/tf19_signoff_power",
    "tune_structural_pass_sigma": "silly_kicks/tracking/_structural_pass.py",
    "validate_coordination_numerics": "docs/research/tf58_team_coordination",
    "validate_cover_shadow_rq1": "docs/research/cover_shadow_rq1",
    "validate_das_native_parity": "docs/research/das_native_parity",
    "validate_gk_decision": "docs/research/gk_decision_construct_validity",
    "validate_match_outcome_calibration": "docs/research/tf53_match_outcome_calibration",
    "validate_pass_risk_calibration": "docs/research/pass_risk_calibration",
    "validate_receiver_widening": "docs/research/f1b_float32",
    "validate_sb360_licensed_corpus": "docs/research/sb360_licensed_coverage",
    "validate_shot_goalmouth_sb": "docs/research/tf48_shot_goalmouth",
    "validate_team_coordination": "docs/research/tf58_team_coordination",
    "validate_team_kpi_reliability": "docs/research/tf52_team_kpi_reliability",
    "validate_territorial_defense": "docs/research/territorial_defense_construct_validity",
    "validate_territory_counterfactual": "docs/research/territory_counterfactual_construct_validity",
    "validate_trained_artifact_integrity": "docs/research/trained_artifact_integrity",
    # the four xT-GK entry points on the library xG (refit 4.144.0): each reads a build_xtgk_cohort run
    "validate_xtgk_v2": "docs/research/xtgk_v2_construct_validity",
    "xtgk_v2_kappa_sweep": "docs/research/xtgk_v2_construct_validity",
    "xtgk_v2_keeper_discrimination": "docs/research/xtgk_v2_construct_validity",
    "validate_xtgk_possession_value": "docs/research/xtgk_possession_value",
    "validate_xcross_causal": "docs/research/xcross_causal",
    "validate_xs_probe": "docs/research/tf19_pr3b_xs_v2",
    "validate_xshot_causal": "docs/research/tf19_entanglement",
    # owner rulings 11 and 17: its own folder, so the committed 179-match record of the F1b retrain decision
    # (docs/research/f1b_float32/metrics.json) stays as it is
    "measure_f1b_feature_delta": "docs/research/f1b_float32/idsse_raw",
}
#: The corpus-scope arguments of a moved entry point (every instance gets them). The two pass-scores consumers get
#: the label of the corpus their upstream `build_rq_pass_scores` run reads: the 64 Gradient Sports matches, all
#: publicly obtainable (ADR-132). The jobs are visibility-blind, so the label is given here;
#: `tests/scripts/test_validate_cover_shadow_rq1.py` checks it against the corpus registry and the upstream roster.
_MOVED_BASE_ARGS: dict[str, tuple[str, ...]] = {
    "validate_cover_shadow_rq1": ("--corpus-visibility", "public"),
    "validate_pass_risk_calibration": ("--corpus-visibility", "public"),
    # one provider per run; the committed retention variants are Gradient Sports `default` and `skillcorner`
    "train_gk_retention": ("--provider", "gradientsports", "--variant", "default"),
}
#: The moved entry points whose artifact carries the label of the units they read (the TF-58 coordination drivers,
#: spec 8.3): the campaign computes it from the staged units (owner ruling 74).
_UNIT_LABELLED = frozenset(
    {
        "validate_coordination_numerics",
        "validate_team_coordination",
        "derive_coordination_params",
        "calibrate_coordination",
    }
)
DRIVERS.update(
    {
        n: DriverSpec(
            n,
            f"scripts.{n}",
            "check",
            rel,
            base_args=_MOVED_BASE_ARGS.get(n, ()),
            corpus_label_from_units=n in _UNIT_LABELLED,
        )
        for n, rel in _MOVED_DRIVERS.items()
    }
)

#: The moved docs/research harness entry points (refit 4.144.0): checks, never adopted.
#: ``{name: (pipeline module, repo-relative output home)}``.
_MOVED_RESEARCH: dict[str, tuple[str, str]] = {
    "tf60_construct_validity_anchor": (
        "docs.research.tf60_layer3_construct_validity.harness.construct_validity_anchor",
        "docs/research/tf60_layer3_construct_validity",
    ),
    "tf60_predictive_validity": (
        "docs.research.tf60_layer3_construct_validity.harness.predictive_validity",
        "docs/research/tf60_layer3_construct_validity",
    ),
    # the GK-observability research (owner ruling 27): its input is the private SkillCorner Open Data snapshot
    "gk_observability_multi": (
        "docs.research.gk-observability.gk_observability_multi",
        "docs/research/gk-observability",
    ),
    "outfield_detection_probe": (
        "docs.research.gk-observability.outfield_detection_probe",
        "docs/research/gk-observability",
    ),
    # the five Stage-B ghost-GK prod probes (owner ruling 25): their input is the private dataset ghost_gk_full
    "12_prod_probe1": (
        "docs.research.ghost_gk_spread_aggregates.harness.12_prod_probe1",
        "docs/research/ghost_gk_spread_aggregates",
    ),
    "12_prod_probe2": (
        "docs.research.ghost_gk_spread_aggregates.harness.12_prod_probe2",
        "docs/research/ghost_gk_spread_aggregates",
    ),
    "12_prod_probe3": (
        "docs.research.ghost_gk_spread_aggregates.harness.12_prod_probe3",
        "docs/research/ghost_gk_spread_aggregates",
    ),
    "12_prod_probe4": (
        "docs.research.ghost_gk_spread_aggregates.harness.12_prod_probe4",
        "docs/research/ghost_gk_spread_aggregates",
    ),
    "12_prod_probe5": (
        "docs.research.ghost_gk_spread_aggregates.harness.12_prod_probe5",
        "docs/research/ghost_gk_spread_aggregates",
    ),
}
DRIVERS.update({n: DriverSpec(n, module, "check", rel) for n, (module, rel) in _MOVED_RESEARCH.items()})


#: The SkillCorner retention variant's acceptance run (the same pipeline, the other committed variant).
DRIVERS["train_gk_retention_skillcorner"] = DriverSpec(
    "train_gk_retention_skillcorner",
    "scripts.train_gk_retention",
    "check",
    "silly_kicks/xtgk/_retention_weights",
    base_args=("--provider", "skillcorner", "--variant", "skillcorner"),
)

#: The head-to-head (refit 4.144.0, owner ruling 24): an HF job after each public trainer, a check (its
#: own run is never verified or adopted: `adopt._certify` reads its headtohead.json for the fit it scored).
DRIVERS["headtohead"] = DriverSpec("headtohead", "scripts.hf_jobs.headtohead", "check", "scripts/hf_jobs")

#: The old-test job (refit 4.144.0): the old cycle's changed tests against the new code; a check
#: (the release checks class each failure), never adopted.
DRIVERS["old_tests"] = DriverSpec("old_tests", "scripts.hf_jobs.old_tests", "check", "scripts/hf_jobs")

#: The data-test campaign (refit 4.144.0, owner ruling 66): the test modules that hold a test CI
#: never runs, each by its file path with the staged datasets mounted; a check (a per-module report), never adopted.
DRIVERS["data_tests"] = DriverSpec("data_tests", "scripts.hf_jobs.test_campaign", "check", "scripts/hf_jobs")


#: Every adopted trainer edits the artifact manifest, the observed record and the model cards.
_MANIFEST_TESTS = ("tests/test_artifact_manifest.py", "tests/test_model_cards_match_bundles.py")
#: The test files that load or read each adoptable job's committed artifact (refit spec 12 step 9). A
#: test that fits its own model in a temp folder is not one: it never reads the committed bytes.
ARTIFACT_TESTS: dict[str, tuple[str, ...]] = {
    "win_probability": (
        *_MANIFEST_TESTS,
        "tests/test_bundled_card_citations.py",
        "tests/test_public_api_examples.py",
        "tests/test_statsbomb_credit.py",
        "tests/win_probability/test_bundled.py",
        "tests/win_probability/test_model_io.py",
    ),
    "pass_completion": (
        *_MANIFEST_TESTS,
        "tests/expected_passing/test_model_serialization.py",
        "tests/test_bundled_card_citations.py",
        "tests/test_public_api_examples.py",
        "tests/test_statsbomb_credit.py",
    ),
    "match_outcome_dependence": (
        *_MANIFEST_TESTS,
        "tests/match_outcome/test_dependence.py",
        "tests/test_public_api_examples.py",
        "tests/test_statsbomb_credit.py",
    ),
    "xsuccess": (
        *_MANIFEST_TESTS,
        "tests/test_bundled_card_citations.py",
        "tests/test_public_api_examples.py",
        "tests/test_statsbomb_credit.py",
        "tests/xsuccess/test_model_serialization.py",
    ),
    "ghost_gk": (
        *_MANIFEST_TESTS,
        "tests/scripts/test_artifact_provenance_output.py",
        "tests/scripts/test_research_models.py",
        "tests/test_bundled_weights_classification.py",
        "tests/test_bundled_weights_corpus_policy.py",
        "tests/test_public_api_examples.py",
        "tests/tracking/test_bundled_weights_allowlist.py",
        "tests/tracking/test_chirality_enforcement.py",
        "tests/tracking/test_chirality_fingerprint.py",
        "tests/tracking/test_declared_constant_values.py",
        "tests/tracking/test_feature_contract.py",
        "tests/tracking/test_ghost_gk_grid_refactor.py",
        "tests/tracking/test_model_recipe.py",
        "tests/tracking/test_position_only_bundled.py",
    ),
    "ghost_outfield": (
        *_MANIFEST_TESTS,
        "tests/test_bundled_weights_classification.py",
        "tests/test_public_api_examples.py",
        "tests/tracking/test_ghost_outfield_model.py",
        "tests/tracking/test_model_recipe.py",
    ),
    "xshot_occurrence": (
        *_MANIFEST_TESTS,
        "tests/scripts/test_corpus_guard.py",
        "tests/scripts/test_research_models.py",
        "tests/test_bundled_probe_ids_are_committed_ids.py",
        "tests/test_bundled_weights_classification.py",
        "tests/test_bundled_weights_corpus_policy.py",
        "tests/test_public_api_examples.py",
        "tests/tracking/test_chirality_enforcement.py",
        "tests/tracking/test_chirality_fingerprint.py",
        "tests/tracking/test_declared_constant_values.py",
        "tests/tracking/test_feature_contract.py",
        "tests/tracking/test_position_only_bundled.py",
        "tests/tracking/test_xshot_occurrence.py",
        "tests/tracking/test_xshot_occurrence_integration.py",
    ),
    "xcross_attempt": (
        *_MANIFEST_TESTS,
        "tests/test_bundled_probe_ids_are_committed_ids.py",
        "tests/test_bundled_weights_classification.py",
        "tests/test_public_api_examples.py",
        "tests/tracking/test_chirality_enforcement.py",
        "tests/tracking/test_chirality_fingerprint.py",
        "tests/tracking/test_declared_constant_values.py",
        "tests/tracking/test_feature_contract.py",
        "tests/tracking/test_position_only_bundled.py",
        "tests/tracking/test_velocity_variant_resolution.py",
        "tests/tracking/test_xcross_attempt.py",
        "tests/tracking/test_xcross_attempt_integration.py",
        "tests/tracking/test_xshot_xcross_masking.py",
    ),
    "receiver_model": (
        *_MANIFEST_TESTS,
        "tests/test_bundled_card_citations.py",
        "tests/test_card_regions.py",
        "tests/test_public_api_examples.py",
        "tests/test_statsbomb_credit.py",
        "tests/tracking/test_model_recipe.py",
        "tests/tracking/test_receiver_model.py",
    ),
    "build_territory_ranking_census": ("tests/scripts/hf_jobs/test_rebaseline_tolerance.py",),
    "cross_definition": ("tests/scripts/test_artifact_provenance_output.py", "tests/spadl/test_classify_deliveries.py"),
}
for _name, _files in ARTIFACT_TESTS.items():
    if _name in REGISTRY:
        REGISTRY[_name] = replace(REGISTRY[_name], artifact_tests=tuple(sorted(set(_files))))
    else:
        DRIVERS[_name] = replace(DRIVERS[_name], artifact_tests=tuple(sorted(set(_files))))


def spec_for(name: str) -> TrainerSpec | DriverSpec:
    """The trainer or driver spec for a campaign job name (REGISTRY, then DRIVERS, then BLOCKED)."""
    for table in (REGISTRY, DRIVERS, BLOCKED):
        if name in table:
            return table[name]
    raise KeyError(f"no trainer or driver named {name!r} in the job registry")


def get(name: str) -> TrainerSpec:
    if name in REGISTRY:
        return REGISTRY[name]
    return BLOCKED[name]
