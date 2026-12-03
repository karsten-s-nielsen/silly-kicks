"""The HF campaign model and the operator commands that are not the driver loop (ADR-128, spec 5.5).

A campaign is a COMMITTED TOML file (``scripts/hf_jobs/campaigns/<name>.toml``, INV-7): name, bucket,
concurrency cap, attempts, and per job the trainer or driver, its tier, its dataset and its variants.
Run keys are DERIVED (``{campaign}-{commit7}-{job}-{tier}``, plus ``-r<N>`` for a fresh replica store,
decision P18), so two campaigns can never share a store by accident.

The controller is the minimal driver (``scripts/hf_jobs/driver.py``, ADR-128 amendment 2026-11-02): it
holds no state and rebuilds it every step from each instance's ``--plan`` and the HF job labels. This module
supplies its model (``load_campaign``, ``instances``, ``read_plan``) and the ``preflight`` / ``status`` /
``cancel`` commands. ``python -m scripts.hf_jobs campaign <file> <command>`` routes to ``driver.main``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
from collections.abc import Iterable, Mapping
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


#: How `verify` judges an instance (ADR-130). A campaign sets one; a job may override it.
MODES = ("rematerialize", "refit", "retrain")
#: The sizing marks of a campaign (refit spec 8 h): sizes from the cost record, or limits declared by hand.
SIZINGS = ("derived", "declared")
#: Where a launch reads its records (refit spec 8 h): the tree, or the candidate store of its manifest.
RECORDS = ("tree", "candidate")
#: The release and the parity campaign: they run at commit 2 or 3, from the tree.
TREE_ONLY_CAMPAIGNS = frozenset({"tf46_refit", "cycle1"})


@dataclasses.dataclass(frozen=True)
class CampaignInput:
    """A finished campaign's artifact a job reads (refit 4.144.0): ``[[jobs.campaign_inputs]]``. The launcher
    mounts ``bucket`` read-only and the job reads ``<run_key>/<path>`` through
    `scripts._driver_sources.read_campaign_artifact`, which checks ``sha256``; the declaration keys the stage
    tokens."""

    bucket: str
    run_key: str
    path: str
    sha256: str


@dataclasses.dataclass(frozen=True)
class CampaignJob:
    job: str
    tier: str
    #: The staged dataset the job reads; ``None`` for a driver that reads only declared campaign inputs (refit
    #: 4.144.0). A trainer job always names one (`instances` refuses otherwise).
    dataset: str | None
    variants: tuple[str, ...]
    probe_dataset: str | None = None
    #: A second staged dataset the trainer pools in (``--pool-dataset``); mounted and capped like the probe.
    pool_dataset: str | None = None
    #: The arms a VISIBILITY-GATED job trains (ADR-132, spec 5.5): a non-empty subset of ``public`` /
    #: ``sc_extended``. Required on a gated job, refused on any other; ``instances`` restricts the dataset's
    #: ``compute_arms`` payload to it.
    arms: tuple[str, ...] | None = None
    #: This job's `verify` mode (one of `MODES`); None takes the campaign's `mode`.
    mode: str | None = None
    #: The job image variant this job runs in (``image.VARIANTS``); None runs the release image (refit spec 5.7).
    #: Set by the xgboost-cpu compare, which runs each consumer once in each image.
    image: str | None = None
    #: The job's name in the campaign file, unique; required when another job names it as its `control`.
    name: str | None = None
    #: A G fit's control (refit 4.144.0; spec 5.10): the `name` of the job that fits the same instances
    #: with every detection rule of this cycle off. `verify` judges the G fit against it (gate B).
    control: str | None = None
    #: The providers this job's fits read as fully observed (the trainer's `--detection-off`); () = the G fit.
    detection_off: tuple[str, ...] = ()
    #: The finished campaigns' artifacts this job reads (``[[jobs.campaign_inputs]]``).
    campaign_inputs: tuple[CampaignInput, ...] = ()
    #: A DRIVER job's own arguments, after the registry's (refit 4.144.0, owner ruling 24: the head-to-head job names
    #: its trainer instance). A trainer job has none: its arguments stay single-sourced in the registry.
    args: tuple[str, ...] = ()
    #: Further datasets the job MOUNTS without an argument (refit 4.144.0, owner ruling 72: the data-test job, whose
    #: tests read the datasets by name under the staged root). Each a declared dataset the job names nowhere else.
    mounts: tuple[str, ...] = ()
    #: A measurement job's last stage (refit spec 8 b, owner ruling 106): the stages before it run in full, and no
    #: stage after it runs. None = the whole pipeline.
    stop_after: str | None = None
    #: The units of the stop stage this measurement job runs (``[jobs.measure] <stop stage> = [keys]``), in ONE job
    #: and never reduced; () = the stage in full.
    measure_units: tuple[str, ...] = ()
    #: A measurement job "on one shard" (refit spec 8 b: each moved pipeline and each xG pipeline): every stage of the
    #: instance runs all its units in ONE job.
    one_shard: bool = False
    #: A measurement job's extra trainer arguments (``measure_args``, a measurement campaign only; owner ruling 113:
    #: the xSuccess HPO runs ``--hpo-trials 1`` and ends by itself).
    measure_args: tuple[str, ...] = ()
    #: A declared campaign's job sizes by stage (refit spec 8 b, 8 h; owner ruling 114): ``[jobs.units_per_job]`` and
    #: the hand limits ``[jobs.timeout_s]`` (seconds, before the calibration allowance).
    stage_units_per_job: Mapping[str, int] = dataclasses.field(default_factory=dict)
    stage_timeout_s: Mapping[str, int] = dataclasses.field(default_factory=dict)
    #: A declared campaign's estimate of each stage's units (``[jobs.units]``, owner ruling 124): the gate counts the
    #: jobs of a stage whose units are not known yet from it.
    stage_units: Mapping[str, int] = dataclasses.field(default_factory=dict)
    #: The stages of ``stage_units`` counted on another tier or variant of the job (``[jobs.units_other_tier]``,
    #: owner ruling 125).
    stage_units_other: frozenset[str] = frozenset()
    #: The arm the trainer ships over the paired verdict (``--ship-variant``; action-time repair spec 4.8).
    #: Only on a trainer that takes the option, and one of the job's ``arms``. None = the paired rule decides.
    ship_variant: str | None = None

    @property
    def datasets(self) -> tuple[str, ...]:
        """Every dataset the job mounts: its dataset, the probe and pool datasets it names, then its `mounts`."""
        return (*(n for n in (self.dataset, self.probe_dataset, self.pool_dataset) if n), *self.mounts)


@dataclasses.dataclass(frozen=True)
class Campaign:
    name: str
    bucket: str
    #: The in-flight ceiling: at most this many jobs run at once (not the per-stage shard count, which is
    #: `units_per_job`/`max_shards` since the resource-sharing overhaul, 2026-11-03).
    concurrency_cap: int
    #: The per-unit bound: a unit that this many of the run's jobs covered without completing is reported.
    attempts: int
    jobs: tuple[CampaignJob, ...]
    path: pathlib.Path | None
    sha256: str
    #: Job-sizing: a stage of N units launches ceil(N / units_per_job) jobs, capped at max_shards.
    units_per_job: int = 20
    max_shards: int = 12
    #: Per-dataset concurrent-mount cap: default plus overrides keyed by dataset name. Distinct from the
    #: in-job read gate `read_concurrency`.
    mount_cap: int = 25
    mount_cap_by_dataset: Mapping[str, int] = dataclasses.field(default_factory=dict)
    #: a dataset whose mount faults (transient sidecar 401s) exceed this is reported a mount outage.
    mount_fault_budget: int = 12
    #: Launch pacing / backoff.
    launch_batch: int = 8
    backoff_max_s: float = 300.0
    #: Memory sizing hint: peak RSS bytes keyed by "job/stage" for the memory-heavy stages only.
    peak_rss_by_stage: Mapping[str, int] = dataclasses.field(default_factory=dict)
    #: Preflight check 7 (`preflight.check_storage`): the org's private storage must leave the headroom under
    #: the limit. The limit is 100 GB (owner-verified 2026-11-10, the HF billing page); the headroom is two
    #: campaigns and a margin.
    storage_limit_bytes: int = 100_000_000_000
    storage_headroom_bytes: int = 20_000_000_000
    #: How `verify` judges an instance (ADR-130): ``rematerialize`` (the fresh run must reproduce the committed
    #: model: the `_integrity` check), ``refit`` (new data replaces the model on purpose: each arm passes on its
    #: own acceptance gates, and the comparison with the committed model is reported, not gated) or ``retrain``
    #: (the standing certification, with the public CV parity one-sided). A job may override it.
    mode: str = "rematerialize"
    #: The ``--jobs`` names this campaign was narrowed to (sorted), or None for the whole file (ADR-128 amendment).
    selection: tuple[str, ...] | None = None
    #: False for a run that adopts nothing (refit 4.144.0: the attribution run); `adopt` refuses it.
    adopt: bool = True
    #: A measurement campaign (refit spec 8 b): every job runs the calibration at its start and its end, and a job can
    #: stop after a stage and run chosen units of it (`CampaignJob.stop_after`, `CampaignJob.measure_units`).
    measurement: bool = False
    #: How the jobs get their sizes and limits (refit spec 8 h): ``derived`` (from the cost record, `derive_sizing`) or
    #: ``declared`` (each job's limit set by hand, its stages' ``timeout_s``, and the campaign's ``units_per_job``).
    #: The launch gate admits ``declared`` for the check campaigns alone (`preflight.DECLARED_SIZING_CAMPAIGNS`).
    sizing: str = "derived"
    #: Where the launch reads the stage record, the cost record and the image verdict (refit spec 8 h): ``tree`` or,
    #: before commit 2, ``candidate`` (the candidate store of the launch's ``--candidate-manifest``). The release and
    #: the parity campaign run only at commit 2 or 3, from the tree.
    records: str = "tree"

    def mount_cap_for(self, dataset: str) -> int:
        return int(self.mount_cap_by_dataset.get(dataset, self.mount_cap))


@dataclasses.dataclass(frozen=True)
class Instance:
    """One (job, tier, variant) of a campaign: the module the jobs run, its args, datasets and store."""

    job: str
    tier: str
    variant: str
    module: str
    args: tuple[str, ...]
    datasets: tuple[Any, ...]  # launch.DatasetMount
    run_key: str
    #: How `verify` judges this instance: the job's mode, else the campaign's (one of `MODES`).
    mode: str = "rematerialize"
    #: The campaign-wide store key of the shared stages (refit spec 5.2): ``{campaign}-{commit7}-shared``, plus
    #: the replica.
    shared_key: str = ""
    #: The job image variant this instance runs in; "" runs the release image (refit spec 5.7).
    image: str = ""
    #: The providers this instance's fit reads as fully observed (refit 4.144.0); () = every rule on.
    detection_off: tuple[str, ...] = ()
    #: A G fit's control: the run key of the instance that fits it with the rules off ("" = none).
    control: str = ""
    #: The finished campaigns' artifacts this instance reads.
    campaign_inputs: tuple[CampaignInput, ...] = ()
    #: A measurement instance's last stage and the chosen units of it (`CampaignJob`); "" and () = none.
    stop_after: str = ""
    measure_units: tuple[str, ...] = ()
    #: Every stage in ONE job (`CampaignJob.one_shard`).
    one_shard: bool = False
    #: A declared campaign's job sizes and hand limits by stage (`CampaignJob`); empty = the campaign's.
    stage_units_per_job: Mapping[str, int] = dataclasses.field(default_factory=dict)
    stage_timeout_s: Mapping[str, int] = dataclasses.field(default_factory=dict)
    stage_units: Mapping[str, int] = dataclasses.field(default_factory=dict)
    stage_units_other: frozenset[str] = frozenset()

    @property
    def id(self) -> str:
        return f"{self.run_key}/{self.variant}"


# ---- model ---------------------------------------------------------------------------------------


def _job_arms(path: pathlib.Path, j: Mapping[str, Any]) -> tuple[str, ...] | None:
    """A job's declared ``arms`` (spec 5.5): known names only, and only on a visibility-gated trainer."""
    from scripts.hf_jobs.arm_policy import ARM_ORDER
    from scripts.hf_jobs.registry import DriverSpec, spec_for

    if "arms" not in j:
        return None
    arms = tuple(str(a) for a in j["arms"])
    unknown = sorted(set(arms) - set(ARM_ORDER))
    if unknown:
        raise ValueError(f"{path}: job {j['job']!r} declares unknown arm(s) {unknown} (known: {list(ARM_ORDER)})")
    spec = spec_for(j["job"])
    if isinstance(spec, DriverSpec) or not spec.visibility_gated:
        raise ValueError(f"{path}: job {j['job']!r} declares `arms` but is not visibility-gated")
    return arms


def _job_ship_variant(path: pathlib.Path, j: Mapping[str, Any]) -> str | None:
    """A job's ``ship_variant`` (spec 4.8): only on a trainer that takes ``--ship-variant``, and one of its ``arms``."""
    from scripts.hf_jobs.registry import DriverSpec, spec_for

    if "ship_variant" not in j:
        return None
    value = str(j["ship_variant"])
    spec = spec_for(j["job"])
    if isinstance(spec, DriverSpec) or not spec.ship_variant_option:
        raise ValueError(f"{path}: job {j['job']!r} declares ship_variant but its trainer takes no --ship-variant")
    arms = _job_arms(path, j)
    if arms is None or value not in arms:
        raise ValueError(f"{path}: job {j['job']!r} ship_variant {value!r} is not one of its arms {list(arms or ())}")
    return value


def _job_image(path: pathlib.Path, j: Mapping[str, Any]) -> str | None:
    """A job's own image variant (refit spec 5.7): one of ``image.VARIANTS``, or None for the release image."""
    from scripts.hf_jobs.image import VARIANTS

    if "image" not in j:
        return None
    img = str(j["image"])
    if img not in VARIANTS:
        raise ValueError(f"{path}: job {j['job']!r} image {img!r} is not one of {', '.join(VARIANTS)}")
    return img


def _job_mode(path: pathlib.Path, j: Mapping[str, Any]) -> str | None:
    """A job's own `verify` mode (ADR-130): one of `MODES`, or None to take the campaign's."""
    if "mode" not in j:
        return None
    mode = str(j["mode"])
    if mode not in MODES:
        raise ValueError(f"{path}: job {j['job']!r} mode {mode!r} is not one of {', '.join(MODES)}")
    return mode


#: The campaign jobs whose trainer carries the `detection_off` switch, with the model the switch belongs to
#: (`silly_kicks.tracking._provider_visibility.MAIN_DETECTION_OFF`; refit 4.144.0).
DETECTION_MODELS: dict[str, str] = {
    "ghost_gk": "ghost_gk",
    "ghost_outfield": "ghost_outfield",
    "receiver_model": "receiver",
    "xshot_occurrence": "xshot_occurrence",
    "xcross_attempt": "xcross_attempt",
}


def _job_detection_off(path: pathlib.Path, j: Mapping[str, Any]) -> tuple[str, ...]:
    """A job's `detection_off` (refit 4.144.0): sorted; only on a job whose trainer has the switch, and only
    providers its model can switch."""
    from silly_kicks.tracking._provider_visibility import validate_detection_off

    if "detection_off" not in j:
        return ()
    if j["job"] not in DETECTION_MODELS:
        raise ValueError(
            f"{path}: job {j['job']!r} has no detection_off switch (only {sorted(DETECTION_MODELS)} have one)"
        )
    try:
        return tuple(sorted(validate_detection_off(j["detection_off"], model=DETECTION_MODELS[j["job"]])))
    except ValueError as exc:
        raise ValueError(f"{path}: job {j['job']!r} ({j['tier']}): {exc}") from exc


def _check_stores(path: pathlib.Path, jobs: tuple[CampaignJob, ...]) -> None:
    """Each job's instances have their own key. An instance is keyed by its run key (`run_key`: the job, its tier,
    image and detection set) and its variant (`Instance.id`); the launcher plans, tracks and retrieves by that key. Two
    jobs of one driver that share it would be one instance to the launcher: one plan would replace the other and one
    job would never run. Such jobs need their own variants (for example the provider of a per-provider run)."""
    seen: dict[tuple, str] = {}
    for j in jobs:
        for v in j.variants:
            key = (j.job, j.tier, j.image, j.detection_off, v)
            if key in seen:
                raise ValueError(
                    f"{path}: jobs {seen[key]!r} and {j.name or j.job!r} share an instance key "
                    f"({j.job}, {j.tier}, variant {v!r}): give each its own variant"
                )
            seen[key] = j.name or j.job


def _check_controls(path: pathlib.Path, jobs: tuple[CampaignJob, ...]) -> None:
    """Each `control` names a job of this campaign that fits the same instances with every detection rule of this
    cycle off (`MAIN_DETECTION_OFF` of the model); a G fit has no set of its own, a control no control."""
    from silly_kicks.tracking._provider_visibility import MAIN_DETECTION_OFF

    names = [j.name for j in jobs if j.name]
    if len(names) != len(set(names)):
        raise ValueError(f"{path}: job names are not unique: {sorted(names)}")
    by_name = {j.name: j for j in jobs if j.name}
    for g in jobs:
        if g.control is None:
            continue
        ctl = by_name.get(g.control)
        if ctl is None:
            raise ValueError(f"{path}: job {g.name!r} names the control {g.control!r}, a name no job has")
        same = (g.job, g.tier, g.dataset, g.variants, g.probe_dataset, g.pool_dataset, g.arms, g.image)
        if same != (
            ctl.job,
            ctl.tier,
            ctl.dataset,
            ctl.variants,
            ctl.probe_dataset,
            ctl.pool_dataset,
            ctl.arms,
            ctl.image,
        ):
            raise ValueError(f"{path}: the control {ctl.name!r} does not fit the instances of {g.name!r}")
        want = sorted(MAIN_DETECTION_OFF[DETECTION_MODELS[g.job]])
        if g.detection_off or ctl.control is not None or list(ctl.detection_off) != want:
            raise ValueError(
                f"{path}: the control {ctl.name!r} of {g.name!r} must set detection_off = {want} (every detection rule "
                "of this cycle off) and name no control; the G fit sets none"
            )


_SHA256_RE = re.compile(r"[0-9a-f]{64}")


def _job_mounts(path: pathlib.Path, j: Mapping[str, Any]) -> tuple[str, ...]:
    """A job's ``mounts`` (owner ruling 72): a list of dataset names, none repeated and none the job's dataset, probe or
    pool dataset."""
    if "mounts" not in j:
        return ()
    raw = j["mounts"]
    if not isinstance(raw, list) or not all(isinstance(m, str) for m in raw):
        raise ValueError(f"{path}: job {j.get('job')!r} mounts must be a list of dataset names, got {raw!r}")
    named = {v for v in (j.get("dataset"), j.get("probe_dataset"), j.get("pool_dataset")) if v is not None}
    if len(set(raw)) != len(raw) or named & set(raw):
        raise ValueError(
            f"{path}: job {j.get('job')!r} mounts repeat a dataset: {raw!r} (the job names {sorted(named)})"
        )
    return tuple(raw)


def _job_args(path: pathlib.Path, j: Mapping[str, Any]) -> tuple[str, ...]:
    """A job's ``args`` (owner ruling 24): a list of strings, and only on a driver job."""
    from scripts.hf_jobs.registry import DriverSpec, spec_for

    if "args" not in j:
        return ()
    raw = j["args"]
    if not isinstance(raw, list) or not all(isinstance(a, str) for a in raw):
        raise ValueError(f"{path}: job {j.get('job')!r} args must be a list of strings, got {raw!r}")
    if not isinstance(spec_for(j["job"]), DriverSpec):
        raise ValueError(
            f"{path}: job {j['job']!r} is a trainer: its args come from the registry (its builds), never from args"
        )
    return tuple(raw)


def _job_campaign_inputs(path: pathlib.Path, j: Mapping[str, Any]) -> tuple[CampaignInput, ...]:
    """A job's ``[[jobs.campaign_inputs]]``: each a bucket ``<ns>/<name>``, a run key, a relative POSIX path
    without ``..`` and a lowercase hex sha256; anything else refuses by name."""
    out = []
    for i, e in enumerate(j.get("campaign_inputs") or []):
        where = f"{path}: job {j.get('job')!r} campaign_inputs[{i}]"
        missing = [k for k in ("bucket", "run_key", "path", "sha256") if not e.get(k)]
        if missing:
            raise ValueError(f"{where}: missing {missing}")
        raw_path = str(e["path"])
        rel = pathlib.PurePosixPath(raw_path)
        if rel.is_absolute() or ".." in rel.parts or chr(92) in raw_path:
            raise ValueError(f"{where}: path {raw_path!r} must be a relative POSIX path inside the run")
        if not _SHA256_RE.fullmatch(str(e["sha256"])):
            raise ValueError(f"{where}: sha256 {e['sha256']!r} is not 64 lowercase hex digits")
        if str(e["bucket"]).count("/") != 1:
            raise ValueError(f"{where}: bucket {e['bucket']!r} is not <namespace>/<name>")
        out.append(CampaignInput(str(e["bucket"]), str(e["run_key"]), str(rel), str(e["sha256"])))
    return tuple(out)


def _job_measure_args(path: pathlib.Path, j: Mapping[str, Any], measurement: bool) -> tuple[str, ...]:
    """A measurement job's ``measure_args`` (owner ruling 113): a list of strings, in a measurement campaign only."""
    raw = j.get("measure_args")
    if raw is None:
        return ()
    if not measurement:
        raise ValueError(f"{path}: job {j.get('name') or j.get('job')!r} measure_args belong to a measurement campaign")
    if not isinstance(raw, list) or not all(isinstance(a, str) for a in raw):
        raise ValueError(f"{path}: job {j.get('job')!r} measure_args must be a list of strings, got {raw!r}")
    return tuple(raw)


def _job_sizes(path: pathlib.Path, j: Mapping[str, Any], key: str, declared_sizing: bool) -> dict[str, int]:
    """A job's ``[jobs.<key>]`` table of positive integers by stage (owner ruling 114): only a campaign with
    ``sizing = "declared"`` sizes its jobs by hand."""
    raw = j.get(key)
    if raw is None:
        return {}
    if not declared_sizing:
        raise ValueError(f"{path}: job {j.get('name') or j.get('job')!r} [jobs.{key}] belongs to a declared campaign")
    if not isinstance(raw, Mapping) or not all(isinstance(v, int) and v > 0 for v in raw.values()):
        raise ValueError(f"{path}: job {j.get('job')!r} [jobs.{key}] must map stages to positive integers")
    return {str(k): int(v) for k, v in raw.items()}


def _job_one_shard(path: pathlib.Path, j: Mapping[str, Any], measurement: bool) -> bool:
    """A job's ``one_shard`` (refit spec 8 b): true or false, and true only in a measurement campaign."""
    raw = j.get("one_shard", False)
    if not isinstance(raw, bool):
        raise ValueError(f"{path}: job {j.get('name') or j.get('job')!r} one_shard must be true or false, got {raw!r}")
    if raw and not measurement:
        raise ValueError(f"{path}: job {j.get('name') or j.get('job')!r} one_shard belongs to a measurement campaign")
    return raw


def _job_measure(path: pathlib.Path, j: Mapping[str, Any], measurement: bool) -> tuple[str | None, tuple[str, ...]]:
    """A job's ``stop_after`` and ``[jobs.measure]`` (refit spec 8 b, owner ruling 106): only in a measurement
    campaign; the only restricted stage is the stop stage, and its chosen units are distinct keys."""
    where = f"{path}: job {j.get('name') or j.get('job')!r}"
    stop, measure = j.get("stop_after"), j.get("measure")
    if (stop is not None or measure is not None) and not measurement:
        raise ValueError(f"{where}: stop_after and measure belong to a measurement campaign (measurement = true)")
    if stop is not None and (not isinstance(stop, str) or not stop):
        raise ValueError(f"{where}: stop_after must name a stage, got {stop!r}")
    if measure is None:
        return stop, ()
    if stop is None:
        raise ValueError(f"{where}: [jobs.measure] needs stop_after: only the stop stage runs chosen units")
    if not isinstance(measure, Mapping) or set(measure) != {stop}:
        raise ValueError(f"{where}: [jobs.measure] may restrict only the stop stage {stop!r}, got {sorted(measure)}")
    units = measure[stop]
    if (
        not isinstance(units, list)
        or not units
        or not all(isinstance(u, str) and u for u in units)
        or len(set(units)) != len(units)
    ):
        raise ValueError(f"{where}: [jobs.measure] {stop} must be a list of distinct unit keys, got {units!r}")
    return stop, tuple(units)


def load_campaign(path: str | pathlib.Path) -> Campaign:
    from scripts._toml import load_toml

    path = pathlib.Path(path)
    raw = load_toml(path)
    c = raw["campaign"]
    measurement = c.get("measurement", False)
    if not isinstance(measurement, bool):
        raise ValueError(f"{path}: campaign measurement must be true or false, got {measurement!r}")
    declared_sizing = str(c.get("sizing", "derived")) == "declared"
    jobs = tuple(
        CampaignJob(
            j["job"],
            j["tier"],
            j.get("dataset"),
            tuple(j["variants"]),
            j.get("probe_dataset"),
            j.get("pool_dataset"),
            _job_arms(path, j),
            _job_mode(path, j),
            _job_image(path, j),
            j.get("name"),
            j.get("control"),
            _job_detection_off(path, j),
            _job_campaign_inputs(path, j),
            _job_args(path, j),
            _job_mounts(path, j),
            *_job_measure(path, j, measurement),
            _job_one_shard(path, j, measurement),
            measure_args=_job_measure_args(path, j, measurement),
            stage_units_per_job=_job_sizes(path, j, "units_per_job", declared_sizing),
            stage_timeout_s=_job_sizes(path, j, "timeout_s", declared_sizing),
            stage_units={
                **_job_sizes(path, j, "units", declared_sizing),
                **_job_sizes(path, j, "units_other_tier", declared_sizing),
            },
            stage_units_other=frozenset(_job_sizes(path, j, "units_other_tier", declared_sizing)),
            ship_variant=_job_ship_variant(path, j),
        )
        for j in raw.get("jobs", [])
    )
    _check_controls(path, jobs)
    _check_stores(path, jobs)
    defaults = Campaign.__dataclass_fields__
    if "units_per_job_by_stage" in c:
        raise ValueError(
            f"{path}: units_per_job_by_stage is retired: a stage's job size comes from the cost record "
            "(scripts/hf_jobs/costs.toml, scripts/hf_jobs/costs.py)"
        )
    mode = str(c.get("mode", defaults["mode"].default))
    if mode not in MODES:
        raise ValueError(f"{path}: campaign mode {mode!r} is not one of {', '.join(MODES)}")
    sizing = str(c.get("sizing", defaults["sizing"].default))
    if sizing not in SIZINGS:
        raise ValueError(f"{path}: campaign sizing {sizing!r} is not one of {', '.join(SIZINGS)}")
    records = str(c.get("records", defaults["records"].default))
    if records not in RECORDS:
        raise ValueError(f"{path}: campaign records {records!r} is not one of {', '.join(RECORDS)}")
    if records == "candidate" and c["name"] in TREE_ONLY_CAMPAIGNS:
        raise ValueError(f"{path}: {c['name']} runs at commit 2 or 3 from the tree, never with candidate records")
    return Campaign(
        name=c["name"],
        bucket=c["bucket"],
        concurrency_cap=int(c["concurrency_cap"]),
        attempts=int(c["attempts"]),
        jobs=jobs,
        path=path,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        units_per_job=int(c.get("units_per_job", defaults["units_per_job"].default)),
        max_shards=int(c.get("max_shards", defaults["max_shards"].default)),
        mount_cap=int(c.get("mount_cap", defaults["mount_cap"].default)),
        mount_cap_by_dataset={str(k): int(v) for k, v in (c.get("mount_cap_by_dataset") or {}).items()},
        mount_fault_budget=int(c.get("mount_fault_budget", defaults["mount_fault_budget"].default)),
        launch_batch=int(c.get("launch_batch", defaults["launch_batch"].default)),
        backoff_max_s=float(c.get("backoff_max_s", defaults["backoff_max_s"].default)),
        peak_rss_by_stage={str(k): int(v) for k, v in (c.get("peak_rss_by_stage") or {}).items()},
        storage_limit_bytes=int(c.get("storage_limit_bytes", defaults["storage_limit_bytes"].default)),
        storage_headroom_bytes=int(c.get("storage_headroom_bytes", defaults["storage_headroom_bytes"].default)),
        mode=mode,
        adopt=bool(c.get("adopt", defaults["adopt"].default)),
        measurement=measurement,
        sizing=sizing,
        records=records,
    )


def select_jobs(c: Campaign, value: str) -> Campaign:
    """The campaign narrowed to the jobs that ``--jobs`` names (every tier of a name), in file order (ADR-128).

    An unknown, empty or repeated name is refused, so an empty or mistyped value can never launch the whole file.
    Each selected instance keeps its id, run key, store and arguments: they depend on the job, never on the
    selection."""
    names = value.split(",")
    known = sorted({j.job for j in c.jobs})
    if not value or "" in names or len(set(names)) != len(names) or not set(names) <= set(known):
        raise ValueError(f"--jobs {value!r}: give distinct job names of {c.name}, comma-separated (known: {known})")
    return dataclasses.replace(c, jobs=tuple(j for j in c.jobs if j.job in names), selection=tuple(sorted(names)))


def run_key(
    c: Campaign,
    commit: str,
    job: str,
    tier: str,
    *,
    replica: int | None = None,
    image: str | None = None,
    detection_off: tuple[str, ...] = (),
) -> str:
    """``{campaign}-{commit7}-{job}-{tier}`` (+ ``-<image>`` for a job that names its image variant, so the two
    images of the xgboost-cpu compare never share a store; + ``-r<N>``: a FRESH store for the replica gate)."""
    key = f"{c.name}-{commit[:7]}-{job}-{tier}" + (f"-{image}" if image else "")
    key += f"-off-{'+'.join(detection_off)}" if detection_off else ""  # a control: its own store
    return f"{key}-r{replica}" if replica is not None else key


def _mounts(names: Iterable[str | None]) -> tuple[Any, ...]:
    from scripts.hf_jobs.datasets import declared, locked
    from scripts.hf_jobs.launch import DatasetMount

    out = []
    for name in names:
        if name is None:
            continue
        d, rec = declared()[name], locked(name)
        snap = rec.get("snapshot")  # an open dataset mounts its staged snapshot once it is recorded
        cap = d.read_concurrency if (d.access == "mount" or snap) else None
        out.append(
            DatasetMount(
                name,
                d.repo,
                rec["revision"],
                d.access,
                cap,
                d.snapshot_repo if snap else None,
                snap["revision"] if snap else None,
            )
        )
    return tuple(out)


def corpus_visibility_arg(d: Any) -> str:
    """``--corpus-visibility`` for ``receiver_model`` (its CLI vocabulary, ADR-132 spec 6.2): ``public`` iff the
    dataset's provenance is public, else ``restricted``."""
    return "public" if d.provenance == "public" else "restricted"


def _corpus_label(j: Any, args: tuple[str, ...]) -> str:
    """A coordination job's ``--corpus-visibility`` (ADR-038, ADR-132): computed here, off HF, from the lock's staged
    units of its dataset and its own selection; the job only stamps it (ADR-123 Amendment B, owner ruling 74)."""
    from scripts._coordination_corpus import selection_from_args
    from scripts.hf_jobs import arm_policy
    from scripts.hf_jobs.datasets import staged_units

    if "--corpus-visibility" in args:
        raise ValueError(
            f"job {j.job!r} ({j.tier}) names `--corpus-visibility`: the launcher computes it from the staged units "
            "(ADR-123 Amendment B)"
        )
    if j.dataset is None:
        raise ValueError(f"job {j.job!r} ({j.tier}) names no dataset whose units label its corpus")
    return arm_policy.corpus_label(staged_units(j.dataset), **selection_from_args(args))


def instances(c: Campaign, commit: str, *, replica: int | None = None) -> list[Instance]:
    """Every (job, tier, variant) of the campaign with its module, args and datasets (spec 5.5)."""
    from scripts.hf_jobs import arm_policy
    from scripts.hf_jobs.datasets import declared, locked, staged_units
    from scripts.hf_jobs.registry import DriverSpec, spec_for

    out: list[Instance] = []
    by_name = {j.name: j for j in c.jobs if j.name}
    for j in c.jobs:
        spec = spec_for(j.job)
        rk = run_key(c, commit, j.job, j.tier, replica=replica, image=j.image, detection_off=j.detection_off)
        ctl = by_name[j.control] if j.control else None
        control = (
            run_key(c, commit, ctl.job, ctl.tier, replica=replica, image=ctl.image, detection_off=ctl.detection_off)
            if ctl is not None
            else ""
        )
        img = j.image or ""
        mounts = _mounts(j.datasets)
        mode = j.mode or c.mode
        shared = shared_key(c, commit, replica=replica)
        if isinstance(spec, DriverSpec):
            for v in j.variants:
                args = (*spec.base_args, *(("--dataset", j.dataset) if j.dataset is not None else ()))
                if j.probe_dataset is not None:  # a driver's second staged dataset (the compare's tracking stage)
                    args += ("--probe-dataset", j.probe_dataset)
                if j.pool_dataset is not None:  # a driver's third (the action-time checks: stage, old stage, raw)
                    args += ("--pool-dataset", j.pool_dataset)
                args += j.args  # the job's own (owner ruling 24), after the registry's
                if spec.corpus_label_from_units:
                    args += ("--corpus-visibility", _corpus_label(j, args))
                inst = Instance(j.job, j.tier, v, spec.module, args, mounts, rk, mode, shared, img)
                out.append(
                    _with_sizes(
                        dataclasses.replace(
                            inst,
                            campaign_inputs=j.campaign_inputs,
                            stop_after=j.stop_after or "",
                            measure_units=j.measure_units,
                            one_shard=j.one_shard,
                        ),
                        j,
                    )
                )
            continue
        if j.dataset is None:
            raise ValueError(f"job {j.job!r} ({j.tier}) is a trainer and names no dataset")
        builds = {b.variant: b for b in spec.builds}
        for v in j.variants:
            b = builds[v]
            args = (*spec.base_args, *b.run_args, "--dataset", j.dataset)
            if j.probe_dataset is not None:
                args += ("--probe-dataset", j.probe_dataset)
            if j.pool_dataset is not None:
                args += ("--pool-dataset", j.pool_dataset)
            if spec.visibility_gated:
                if j.arms is None:
                    raise ValueError(
                        f"job {j.job!r} ({j.tier}) is visibility-gated and declares no `arms` (spec 5.5: no default)"
                    )
                units = staged_units(j.dataset)
                payload = arm_policy.restrict_arms(arm_policy.compute_arms(units), j.arms, units)
                args += ("--arms-json", json.dumps(payload, sort_keys=True))
                if j.ship_variant is not None:  # the campaign forces the shipped arm (spec 4.8)
                    args += ("--ship-variant", j.ship_variant)
            if j.job == "receiver_model":  # decision P5: visibility is a parameter, never read in-job
                args += (
                    "--corpus-visibility",
                    corpus_visibility_arg(declared()[j.dataset]),
                    "--corpus-n-matches",
                    str(locked(j.dataset)["n_units"]),
                )
            if j.detection_off:  # refit 4.144.0: the control's providers read as fully observed
                args += ("--detection-off", ",".join(j.detection_off))
            out.append(
                _with_sizes(
                    Instance(
                        j.job,
                        j.tier,
                        v,
                        spec.pipeline or spec.module,
                        args,
                        mounts,
                        rk,
                        mode,
                        shared,
                        img,
                        j.detection_off,
                        control,
                        j.campaign_inputs,
                        j.stop_after or "",
                        j.measure_units,
                        j.one_shard,
                    ),
                    j,
                )
            )
    return out


def _with_sizes(inst: Instance, j: CampaignJob) -> Instance:
    """The measurement arguments (ruling 113) and the declared job sizes (ruling 114) of ``j`` on its instance."""
    if not (j.measure_args or j.stage_units_per_job or j.stage_timeout_s or j.stage_units):
        return inst  # nothing to carry
    return dataclasses.replace(
        inst,
        args=(*inst.args, *j.measure_args),
        stage_units_per_job=dict(j.stage_units_per_job),
        stage_timeout_s=dict(j.stage_timeout_s),
        stage_units=dict(j.stage_units),
        stage_units_other=j.stage_units_other,
    )


def shared_key(c: Campaign, commit: str, *, replica: int | None = None) -> str:
    """``{campaign}-{commit7}-shared`` (+ ``-r<N>``): the store key of the campaign's shared stages (refit spec 5.2)."""
    key = f"{c.name}-{commit[:7]}-shared"
    return f"{key}-r{replica}" if replica is not None else key


def store_uri(bucket: str, key: str) -> str:
    return f"hf://buckets/{bucket}/{key}"


#: A `--plan` read that runs longer is killed and reported (HFU spec 13.4, F3: three plan reads hung 2 h 10 min).
PLAN_TIMEOUT_S = 600
PLAN_DEADLINE_ENV = "SILLY_KICKS_PLAN_DEADLINE_S"


class PlanTimeoutError(RuntimeError):
    """A ``--plan`` read passed its deadline; the message holds the child's dumped stack."""


def rate_limited(exc: BaseException) -> bool:
    """An HF rate limit: the reason phrase or "rate limit", never a bare "429" (a path or a match id can hold those
    digits; the text can be subprocess stderr). A plan timeout is never one, so a permanent failure stays a STUCK
    report. The one rule for the driver's `--plan` failures and `adopt.retrieve` (HFU launch top-up spec §22.2)."""
    if isinstance(exc, PlanTimeoutError):
        return False
    text = str(exc).lower()
    return "too many requests" in text or "rate limit" in text


#: How much of the child's stack dump a plan-timeout report keeps (from the dump's start).
PLAN_DUMP_KEEP_CHARS = 3000


def _plan_timeout_detail(exc: subprocess.TimeoutExpired) -> str:
    """The child's stack dump from its header line (`liveness.stack_dump`: the main thread and the most recent call
    FIRST, so its head holds the frame where the plan hung). Without a dump, the stderr tail.
    ``TimeoutExpired.stderr`` is ``bytes`` on POSIX even with ``text=True`` and ``str`` on Windows."""
    from scripts.hf_jobs.liveness import DUMP_MARK

    err = exc.stderr
    if isinstance(err, bytes):
        err = err.decode("utf-8", errors="replace")
    err = err or ""
    mark = err.rfind(DUMP_MARK)
    if mark < 0:
        return err[-PLAN_DUMP_KEEP_CHARS:]
    return err[err.rfind("\n", 0, mark) + 1 :][:PLAN_DUMP_KEEP_CHARS]


def read_plan(inst: Instance, *, bucket: str, run=subprocess.run) -> dict:
    """The instance's ``--plan`` JSON against its bucket store (read-only; the module is the authority). A read past
    ``PLAN_TIMEOUT_S`` is killed and raises ``PlanTimeoutError`` with the child's dumped stack. The Hub request
    count that the plan process prints is added to `hub_client`'s tally, also for a plan that ended with an error
    (a 429 inside the plan). A plan that timed out was killed and reports none."""
    from scripts.hf_jobs.hub_client import add_plan_requests, parse_plan_requests

    argv = [sys.executable, "-m", inst.module, *inst.args, "--plan", "--store", store_uri(bucket, inst.run_key)]
    if inst.shared_key:  # the shared stages' records are in the campaign-wide store (refit spec 5.2)
        argv += ["--shared-store", store_uri(bucket, inst.shared_key)]
    from scripts.hf_jobs.launch import campaign_inputs_env

    # The plan computes the job's stage tokens, which key on the declared campaign inputs: same declarations.
    env = {**os.environ, PLAN_DEADLINE_ENV: str(PLAN_TIMEOUT_S), **campaign_inputs_env(inst.campaign_inputs)}
    try:
        p = run(argv, capture_output=True, text=True, check=False, cwd=REPO_ROOT, timeout=PLAN_TIMEOUT_S, env=env)
    except subprocess.TimeoutExpired as exc:
        raise PlanTimeoutError(
            f"{inst.id}: --plan failed (timeout after {PLAN_TIMEOUT_S} s): {_plan_timeout_detail(exc)}"
        ) from None
    sent = parse_plan_requests(p.stderr)
    if sent is not None:
        add_plan_requests(sent)
    if p.returncode != 0:
        raise RuntimeError(f"{inst.id}: --plan failed (rc={p.returncode}): {(p.stderr or '')[-2000:]}")
    return json.loads(p.stdout)


def _head() -> str:
    argv = ["git", "rev-parse", "HEAD"]  # git from PATH is the house pattern
    return subprocess.run(argv, capture_output=True, text=True, check=True, cwd=REPO_ROOT).stdout.strip()  # noqa: S603


# ---- operator commands ---------------------------------------------------------------------------


def _running(jobs: Iterable[Any]) -> tuple[dict[tuple[str, str], set[str]], dict[tuple[str, str, str], Any]]:
    """``{(run_key, variant): {running stage labels}}`` and the LATEST job per (run_key, variant, stage)."""
    from scripts.hf_jobs.launch import TERMINAL

    running: dict[tuple[str, str], set[str]] = {}
    latest: dict[tuple[str, str, str], Any] = {}
    for info in jobs:
        lab = dict(getattr(info, "labels", None) or {})
        key = (lab.get("run_key", ""), lab.get("variant", ""))
        stage = lab.get("stage", "")
        status = str(getattr(getattr(info, "status", None), "stage", "") or "")
        if status not in TERMINAL:
            for s in stage.split("-"):
                running.setdefault(key, set()).add(s)
        k3 = (*key, stage)
        prev = latest.get(k3)
        if prev is None or (getattr(info, "created_at", None) or 0) > (getattr(prev, "created_at", None) or 0):
            latest[k3] = info
    return running, latest


def cmd_preflight(c: Campaign, commit: str, *, api: Any) -> dict:
    """The seven no-spend checks; uploads the report the launch gate (``preflight.require_preflight``, called
    by ``driver.step``) requires (spec 5.4): commit pushed and green, lockfile and image, numba, API contract,
    datasets, every instance's ``--plan``, and the org's storage headroom (HFU fit-units spec C3)."""
    from scripts.hf_jobs import preflight
    from scripts.hf_jobs.store import BucketStore

    insts = instances(c, commit)
    names = [n for j in c.jobs for n in j.datasets]
    checks = preflight.run_checks(
        [
            ("check_ref", lambda: preflight.check_ref(commit)),
            ("check_lock", lambda: preflight.check_lock(commit)),
            ("check_numba", preflight.check_numba),
            ("check_api", lambda: preflight.check_api(api)),
            ("check_datasets", lambda: preflight.check_datasets(names, api=api)),
            ("check_plans", lambda: preflight.check_plans(insts)),
            (
                "check_storage",
                lambda: preflight.check_storage(
                    api,
                    org=c.bucket.split("/")[0],
                    limit_bytes=c.storage_limit_bytes,
                    headroom_bytes=c.storage_headroom_bytes,
                ),
            ),
        ]
    )
    report = preflight.assemble_report(c.name, commit, c.sha256, checks, jobs=c.selection)
    BucketStore(c.bucket, "", api=api).upload_bytes(
        preflight.report_rel(c.name, commit, c.selection), json.dumps(report, indent=2).encode("utf-8")
    )
    return report


def cmd_status(c: Campaign, commit: str, *, api: Any, replica: int | None = None) -> list[dict]:
    from scripts.hf_jobs import launch as launcher

    running, latest = _running(launcher.jobs_for(api, campaign=c.name, commit=commit))
    rows = []
    for inst in instances(c, commit, replica=replica):
        try:
            plan = read_plan(inst, bucket=c.bucket)
        except RuntimeError as exc:
            rows.append({"instance": inst.id, "error": str(exc)[-300:]})
            continue
        rows.append(
            {
                "instance": inst.id,
                "stages": [
                    {
                        "name": s["name"],
                        "done": s["done"],
                        "pending": s["pending"],
                        "failed": s["failed"],
                        "reduced": s["reduced"],
                    }
                    for s in plan["stages"]
                ],
                "running": sorted(running.get((inst.run_key, inst.variant), set())),
                "errors": sorted(
                    f"{k[2]}:{getattr(v, 'id', '?')}"
                    for k, v in latest.items()
                    if k[:2] == (inst.run_key, inst.variant)
                    and str(getattr(getattr(v, "status", None), "stage", "")) == "ERROR"
                ),
            }
        )
    return rows


def cmd_cancel(c: Campaign, commit: str, *, api: Any) -> list[str]:
    from scripts.hf_jobs import launch as launcher

    ids = []
    for info in launcher.jobs_for(api, campaign=c.name, commit=commit):
        if c.selection is not None and dict(info.labels or {}).get("job") not in c.selection:
            continue  # a selection cancels its own jobs only; without one, every job of the commit
        if str(getattr(getattr(info, "status", None), "stage", "")) not in launcher.TERMINAL:
            print(f"cancel {info.id} {dict(info.labels or {})}", file=sys.stderr)
            api.cancel_job(job_id=info.id)
            ids.append(info.id)
    return ids
