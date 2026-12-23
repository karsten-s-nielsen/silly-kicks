"""The committed Cycle 1 campaign file resolves against the registries and the dataset lock."""

from __future__ import annotations

import importlib
import pathlib

import pytest

from scripts._stages import build_parser
from scripts.hf_jobs import campaign as C
from scripts.hf_jobs.datasets import declared
from scripts.hf_jobs.registry import TrainerSpec, spec_for

CYCLE1 = pathlib.Path("scripts/hf_jobs/campaigns/cycle1.toml")


def test_cycle1_names_known_jobs_variants_and_datasets():
    c = C.load_campaign(CYCLE1)
    for j in c.jobs:
        spec = spec_for(j.job)
        assert j.dataset in declared()
        if isinstance(spec, TrainerSpec):
            assert set(j.variants) <= {b.variant for b in spec.builds}, j.job


def test_cycle1_covers_the_spec_job_set():
    jobs = {(j.job, j.tier) for j in C.load_campaign(CYCLE1).jobs}
    assert {
        ("ghost_gk", "owner"),
        ("ghost_outfield", "owner"),
        ("xshot_occurrence", "public"),
        ("xshot_occurrence", "sc_extended"),
        ("xcross_attempt", "sc_extended"),
        ("receiver_model", "owner"),
        ("win_probability", "public"),
        ("build_territory_ranking_census", "public"),
        ("match_outcome_dependence", "public"),
        ("pass_completion", "public"),
        ("xsuccess", "public"),
        ("corner_routines", "owner"),
    } == jobs


def test_instances_carry_dataset_args_and_derived_run_keys():
    c = C.load_campaign(CYCLE1)
    insts = C.instances(c, "abcdef1" + "0" * 33)
    assert len(insts) == 20
    xc = next(i for i in insts if i.job == "xcross_attempt" and i.tier == "sc_extended" and i.variant == "default")
    assert ["--dataset", "xshot115"] == list(xc.args[xc.args.index("--dataset") : xc.args.index("--dataset") + 2])
    assert "--probe-dataset" in xc.args and "--arms-json" in xc.args
    assert xc.run_key == "cycle1-abcdef1-xcross_attempt-sc_extended"


def test_a_staged_dataset_instance_fails_loud_without_its_dataset():
    """The legacy launcher refused an owner trainer without ``corpus_repo`` and xcross without
    ``probe_repo``. On the stage CLI each staged (non-open) ``--dataset`` / ``--probe-dataset`` is a
    REQUIRED param: the full argv parses, and the argv without that pair exits at parse time."""
    c = C.load_campaign(CYCLE1)
    checked: set[tuple[str, str]] = set()
    for inst in C.instances(c, "abcdef1" + "0" * 33):
        ap = build_parser(importlib.import_module(inst.module).PIPELINE)
        tail = ["--store", "s", "--plan"]
        ap.parse_args([*inst.args, *tail])
        access = {d.name: d.access for d in inst.datasets}
        for flag in ("--dataset", "--probe-dataset"):
            if flag not in inst.args:
                continue
            i = inst.args.index(flag)
            if access[inst.args[i + 1]] == "open":
                continue  # public open data: the revision-pinned default, never a staged corpus
            with pytest.raises(SystemExit):
                ap.parse_args([*inst.args[:i], *inst.args[i + 2 :], *tail])
            checked.add((inst.job, flag))
    assert checked == {
        ("ghost_gk", "--dataset"),
        ("ghost_outfield", "--dataset"),
        ("receiver_model", "--dataset"),
        ("xshot_occurrence", "--dataset"),
        ("xcross_attempt", "--dataset"),
        ("xcross_attempt", "--probe-dataset"),
        ("corner_routines", "--dataset"),
    }


def test_the_long_pole_is_the_first_instance():
    """HFU spec 16.6: a step launches in instance order (`driver.py:125`), so xsuccess (refs, extract, a ~2.7 h hpo
    and a ~1.5 h fit) comes first in the file; launch 5 started its extract ~1.5 h in."""
    first = C.instances(C.load_campaign(CYCLE1), "0" * 40)[0]
    assert (first.job, first.tier) == ("xsuccess", "public")


def test_cycle1_runs_the_36_xsuccess_fits_as_twelve_jobs_of_three():
    """HFU fit-units spec 3.4: the `fit` stage has its own job size (3 units) and a peak-RSS hint (8 GiB) that
    gives exactly 3 unit workers on a `cpu-upgrade` box, so 12 jobs run all 36 fits at once."""
    from scripts._parallel_launch import size_workers
    from scripts.hf_jobs.driver import _nshards
    from scripts.hf_jobs.executor import ExecutorConfig
    from scripts.train_xsuccess import FIT_UNITS

    c = C.load_campaign(CYCLE1)
    assert c.units_per_job_by_stage == {"xsuccess/fit": 3}
    assert c.peak_rss_by_stage["xsuccess/fit"] == 8 * 1024**3
    assert _nshards(len(FIT_UNITS), c.units_per_job_by_stage["xsuccess/fit"], c.max_shards) == 12
    gib = 1024**3
    for box_ram in (30 * gib, 32 * gib):  # the cgroup figure of a 32 GB cpu-upgrade box
        assert size_workers(c.peak_rss_by_stage["xsuccess/fit"], box_ram, 8, ExecutorConfig().headroom_bytes) == 3


def test_each_campaign_that_fits_a_sweeper_runs_three_cv_folds_side_by_side():
    """One `cv` fold of a sweeper ghost peaks at 7.0 GiB (ADR-069). With no hint the executor starts all five on one
    box, and the job runs out of memory. The files come from the folder, so a new campaign file is held too."""
    from scripts._parallel_launch import size_workers
    from scripts.hf_jobs.executor import ExecutorConfig

    campaigns = {p.name: C.load_campaign(p) for p in sorted(CYCLE1.parent.glob("*.toml"))}
    fits_a_sweeper = {
        name: c
        for name, c in campaigns.items()
        if any(j.job == "ghost_gk" and any(v.startswith("sweeper") for v in j.variants) for j in c.jobs)
    }
    assert {"cycle1.toml", "cycle6_refit.toml"} <= set(fits_a_sweeper)
    gib = 1024**3
    for name, c in fits_a_sweeper.items():
        hint = c.peak_rss_by_stage.get("ghost_gk/cv")
        assert hint is not None and hint > 7 * gib, name
        for box_ram in (30 * gib, 32 * gib):  # the cgroup figure of a 32 GB cpu-upgrade box
            assert size_workers(hint, box_ram, 8, ExecutorConfig().headroom_bytes) == 3, name
