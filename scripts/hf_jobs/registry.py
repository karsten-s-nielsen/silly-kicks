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

import functools
import importlib
import pathlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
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
    databricks_blocked: bool = False
    #: This trainer reproduces a held-out TF-19 probe from a STAGED per-game probe dataset (ADR-123
    #: dataset-agnostic, never in-job pining). ADR-128: the campaign names it (`probe_dataset`) and the job
    #: mounts it; the trainer's `probe` stage reads it via --probe-dataset. Only xcross.
    probe: bool = False
    #: This trainer ships a VISIBILITY-GATED candidate (public / sc_extended; ADR-132). The public/owner
    #: policy is computed OFF-HF by the controller (``arm_policy.compute_arms`` over the ``_corpus`` registries) and
    #: passed as the neutral ``--arms-json`` job parameter; the in-job trainer has NO public/private concept
    #: (ADR-123 Amendment B). Only xshot_occurrence + xcross_attempt.
    visibility_gated: bool = False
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
    #: The files that a run writes. The folder ``output_rel`` also holds texts and scripts that no run writes.
    outputs: tuple[str, ...]
    #: The committed recipe's corpus-scope args (HFU spec 14.2): every instance of the driver gets them.
    base_args: tuple[str, ...] = ()
    #: A rebaseline that differs only within this passes (HFU spec 17.4; `adopt._within_tolerance`): ``rel`` for
    #: every number, ``abs`` per dotted field, ``uncompared`` top-level keys, ``fresh_zero`` keys the fresh run
    #: must record as 0. ``None``: byte identity (after the provenance keys).
    tolerance: Mapping[str, Any] | None = None


# ``primary_metric`` is the metric name the head-to-head scorer (scripts/hf_jobs/headtohead.py) computes
# IDENTICALLY for both the committed and the fresh model on the SAME rows. Those rows lie inside both training
# sets, so the head-to-head is IN-SAMPLE PARITY (the fresh model agrees with the committed one), not a
# generalisation check; public certification adds two-sided CV parity on ``cv_metric`` (HFU spec 14.4).
# The floor gates EVERY variant (no silent regression on a non-default variant). ``delta`` is the pinned
# per-trainer tolerance; OWNER-RATIFIED, FAIL-CLOSED (missing/NaN blocks). A noisier trainer needs a LARGER
# delta; tightened by the owner after the first head-to-head deltas, never loosened silently.
#
# Cycle 3a: each trainer declares its spec in its own ``ADAPTER`` (``TrainerAdapter`` below), and the registry
# finds the trainers by their file names (``trainer_names``): no table of models here (spec 4.2).


#: ADR-128 spec 5.8: the corpus drivers a campaign launches (the census in Cycle 1).
DRIVERS: dict[str, DriverSpec] = {
    "build_territory_ranking_census": DriverSpec(
        "build_territory_ranking_census",
        "scripts.build_territory_ranking_census",
        "rebaseline",
        "docs/research/territory_ranking_census",
        ("census.json", "ranking.parquet"),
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
        "cross_definition",
        "scripts.build_cross_definition",
        "rebaseline",
        "docs/research/cross-definition",
        ("cross_definition.json",),
    ),
    "validate_corner_gk": DriverSpec(
        "validate_corner_gk",
        "scripts.validate_corner_gk",
        "rebaseline",
        "docs/research/corner_gk_construct_validity",
        ("metrics.json",),
    ),
    "validate_team_coordination": DriverSpec(
        "validate_team_coordination",
        "scripts.validate_team_coordination",
        "rebaseline",
        "docs/research/tf58_team_coordination",
        ("derivation.json", "metrics.json", "numerics_noflip.json", "report.md", "camera_error.md"),
        base_args=("--corpus-visibility", "sc_extended"),  # the label of the matches in the data set (ADR-038)
    ),
    # --- scaffold: drivers above ---
}


#: What a fit does with a position that the provider estimated, because no camera saw the player or the ball: each word
#: of ``TrainerAdapter.estimated_positions`` with its meaning, as a model card gives it. The word speaks of the place
#: and the speed that a training row holds. The team on the ball and the defended goal come from all players as the
#: provider gives them.
ESTIMATE_WORDS = {
    "learned": "read as the provider gives it, estimate or not",
    "learned_not_as_target": "read as a feature, and a row whose target is an estimate is left out",
    "left_out": "a row that rests on an estimate is left out",
    "not_read": "not read",
}
_ESTIMATED = {"keeper": "Keeper", "outfield": "Outfield players", "ball": "Ball"}


def estimates_line(words: Mapping[str, str]) -> str:
    """The line of a model card for one set of ``estimated_positions``."""
    said = " ".join(f"{label}: {ESTIMATE_WORDS[words[key]]}." for key, label in _ESTIMATED.items())
    return f"**Positions that the provider estimated.** {said}"


@dataclass(frozen=True)
class TrainerAdapter:
    """What the HF job modules read of one model; its trainer declares it as ``ADAPTER`` (cycle 3a, spec 4.2).

    The HF job modules (``registry``, ``headtohead``, ``adopt``, ``campaign``, ``manifest``) hold no per-model
    code: they read each model through its adapter, which the registry finds by the trainer's file name.

    - ``spec``: the registry fields (``TrainerSpec``).
    - ``scorer``: the head-to-head scorer, ``(committed_dir, fresh_dir, bundle) -> {"committed_<m>", "fresh_<m>"}``;
      ``None`` for a model with no head-to-head.
    - ``synthetic_bundle``: ``(committed_dir) -> bundle``, an in-shape eval bundle for the feasibility tests only.
    - ``public_eval``: ``() -> bundle``, the public eval from open data; ``None`` when the public eval scores the
      run's own extract rows (``rows_eval``) or there is none.
    - ``owner_eval``: ``(shards, home, actions_dir[, feature_set]) -> bundle``, the eval over the staged corpus.
    - ``rows_eval``: ``(feature_set) -> feature columns`` when the public eval reads the run's own extract rows.
    - ``feature_set_eval``: the owner eval takes the scored variant's feature set (xgboost names are strict).
    - ``model_class``: the public ``module:Class`` whose ``load`` reads the artifact (``adopt``).
    - ``integrity_family``: the ADR-126 integrity verdict is part of certification.
    - ``campaign_params``: ``(job) -> extra arguments`` of a campaign job of this model, or ``None``.
    - ``card_rows``: the mirror card's table rows (label -> ``[(metrics key, format)]``), or ``None`` for a model
      with no mirror card (``manifest.table_rows`` refuses it).
    - ``time_sources``: the marks of ``time_source`` whose actions this trainer learns from; ``None``: its corpus has
      no mark (``scripts/_time_sources.py``).
    - ``estimated_positions``: a word of ``ESTIMATE_WORDS`` for each of ``keeper``, ``outfield`` and ``ball``, or such a
      set for each variant; ``None``: its fit has no row with an estimate. A trainer names both this and
      ``time_sources``, or neither.
    - ``bundle_classes``: for a job that gives more than one bundle, the ``module:Class`` that loads each, by the
      folder that the manifest entry names (``output_dir``); ``None`` for one bundle (``model_class``).
    """

    spec: TrainerSpec
    scorer: Callable[[pathlib.Path, pathlib.Path, dict], dict[str, float]] | None
    synthetic_bundle: Callable[[pathlib.Path], dict] | None
    public_eval: Callable[[], dict] | None
    owner_eval: Callable[..., dict] | None
    rows_eval: Callable[[str], list[str]] | None
    feature_set_eval: bool
    model_class: str | None
    integrity_family: bool
    campaign_params: Callable[[Any], tuple[str, ...]] | None
    card_rows: Mapping[str, Sequence[tuple[Any, str]]] | None
    time_sources: tuple[str, ...] | None
    estimated_positions: Mapping[str, Any] | None
    bundle_classes: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        field = self.estimated_positions
        if (field is None) != (self.time_sources is None):
            raise ValueError(f"{self.spec.name}: name both time_sources and estimated_positions, or neither")
        for words in () if field is None else field.values() if "keeper" not in field else (field,):
            if words.keys() != _ESTIMATED.keys() or not ESTIMATE_WORDS.keys() >= set(words.values()):
                raise ValueError(f"{self.spec.name}: estimated_positions has a wrong key or word: {dict(words)}")

    def estimates_for(self, variant: str) -> Mapping[str, str] | None:
        """The words of ``estimated_positions`` for one variant."""
        field = self.estimated_positions
        return field if field is None or "keeper" in field else field[variant]


_SCRIPTS = pathlib.Path(__file__).resolve().parents[1]


def trainer_names() -> tuple[str, ...]:
    """The model names, one per ``scripts/train_<name>.py``, read from the file names: no import, no list."""
    return tuple(sorted(p.stem[len("train_") :] for p in _SCRIPTS.glob("train_*.py")))


def adapter_for(name: str) -> TrainerAdapter:
    """The ``ADAPTER`` of ``scripts/train_<name>.py``; this imports that trainer only."""
    if name not in trainer_names():
        raise KeyError(f"no trainer named {name!r} (no scripts/train_{name}.py)")
    adapter = getattr(importlib.import_module(f"scripts.train_{name}"), "ADAPTER", None)
    if adapter is None:
        raise LookupError(f"scripts/train_{name}.py declares no ADAPTER")
    if not isinstance(adapter, TrainerAdapter) or adapter.spec.name != name:
        raise TypeError(f"scripts/train_{name}.py: ADAPTER must be a TrainerAdapter whose spec is named {name!r}")
    return adapter


def adapter_field(name: str, field: str) -> Any:
    """One model's adapter field, or ``None`` for a job name that is no trainer (a driver); this imports that trainer
    only. ``False`` reads as ``None``."""
    if name not in trainer_names():
        return None
    value = getattr(adapter_for(name), field)
    return None if value is False else value


@functools.cache
def adapters() -> Mapping[str, TrainerAdapter]:
    """Every adapter by model name. The first call imports every trainer once; the result is cached."""
    return MappingProxyType({n: adapter_for(n) for n in trainer_names()})


def trainer_specs(*, blocked: bool = False) -> dict[str, TrainerSpec]:
    """The trainers' specs by model name: the launchable ones, or with ``blocked=True`` the ones that
    ``databricks_blocked`` keeps from a campaign. The first call imports every trainer once (spec 4.2)."""
    return {n: a.spec for n, a in adapters().items() if a.spec.databricks_blocked == blocked}


def spec_for(name: str) -> TrainerSpec | DriverSpec:
    """The trainer or driver spec for a campaign job name. A trainer's spec imports that trainer only."""
    if name in DRIVERS:
        return DRIVERS[name]
    if name in trainer_names():
        return adapter_for(name).spec
    raise KeyError(f"no trainer or driver named {name!r} in the job registry")


def get(name: str) -> TrainerSpec:
    """The trainer spec of ``name`` (a driver name is a ``KeyError``)."""
    spec = spec_for(name)
    if isinstance(spec, DriverSpec):
        raise KeyError(f"{name!r} is a driver, not a trainer")
    return spec
