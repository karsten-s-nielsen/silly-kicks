"""The one committed campaign file resolves against the registries, the manifest and the dataset lock."""

from __future__ import annotations

import importlib
import pathlib

import pytest

from scripts._stages import build_parser
from scripts._toml import load_toml
from scripts.hf_jobs import campaign as C
from scripts.hf_jobs import manifest
from scripts.hf_jobs.datasets import declared
from scripts.hf_jobs.registry import TrainerSpec, spec_for

ONE = pathlib.Path("scripts/hf_jobs/campaigns/refit.toml")


def test_the_file_names_known_jobs_variants_and_datasets():
    c = C.load_campaign(ONE)
    for j in c.jobs:
        spec = spec_for(j.job)
        assert j.dataset in declared()
        if isinstance(spec, TrainerSpec):
            assert set(j.variants) <= {b.variant for b in spec.builds}, j.job


#: The fits with no artifact in the manifest: the library ships no fitted xG model, and a driver gives a table or a
#: memo.
_REST = {
    "xg-public/default",
    "xg-public/women",
    "build_territory_ranking_census-public/default",
    "validate_corner_gk-owner/default",
    "validate_team_coordination-owner/default",
}


def test_the_file_and_the_manifest_name_the_same_fits():
    fits = {f"{j.job}-{j.tier}/{v}": j.dataset for j in C.load_campaign(ONE).jobs for v in j.variants}
    shipped = {(f"{a.job}-{a.tier}/{a.variant}", a.dataset) for a in manifest.load().artifacts.values()}
    assert set(fits) >= _REST and shipped == {(fit, data) for fit, data in fits.items() if fit not in _REST}


def test_the_loaded_settings_are_these():
    c = C.load_campaign(ONE)
    got = (c.name, c.concurrency_cap, c.attempts, c.launch_batch, c.mount_cap, c.storage_limit_bytes)
    assert got == ("refit", 25, 3, 16, 25, 10**12) and c.storage_headroom_bytes == 20_000_000_000
    assert c.mount_cap_by_dataset == {} and len(c.sha256) == 64


def test_the_file_states_no_default():
    """A line that repeats a default hides which settings are a choice."""
    fields = C.Campaign.__dataclass_fields__
    stated = load_toml(ONE)["campaign"]
    assert [k for k, v in stated.items() if fields[k].default == v] == []


def test_instances_carry_dataset_args_and_derived_run_keys():
    c = C.load_campaign(ONE)
    insts = C.instances(c, "abcdef1" + "0" * 33)
    assert len(insts) == 26
    xc = next(i for i in insts if i.job == "xcross_attempt" and i.tier == "sc_extended" and i.variant == "default")
    assert ["--dataset", "xshot115"] == list(xc.args[xc.args.index("--dataset") : xc.args.index("--dataset") + 2])
    assert "--probe-dataset" in xc.args and "--arms-json" in xc.args
    assert xc.run_key == "refit-abcdef1-xcross_attempt-sc_extended"


def test_a_staged_dataset_instance_fails_loud_without_its_dataset():
    """The legacy launcher refused an owner trainer without ``corpus_repo`` and xcross without
    ``probe_repo``. On the stage CLI each staged (non-open) ``--dataset`` / ``--probe-dataset`` is a
    REQUIRED param: the full argv parses, and the argv without that pair exits at parse time."""
    c = C.load_campaign(ONE)
    checked: set[tuple[str, str]] = set()
    for inst in C.instances(c, "abcdef1" + "0" * 33):
        ap = build_parser(importlib.import_module(inst.module).PIPELINE)
        tail = ["--store", "s", "--plan"]
        ap.parse_args([*inst.args, *tail])
        for flag in ("--dataset", "--probe-dataset"):
            if flag not in inst.args:
                continue
            i = inst.args.index(flag)
            if declared()[inst.args[i + 1]].access == "open":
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
        ("gk_retention", "--dataset"),
        ("validate_corner_gk", "--dataset"),
        ("validate_team_coordination", "--dataset"),
    }


def test_the_label_of_the_coordination_run_is_that_of_its_data_set():
    """A job never reads the visibility of a match, so the run gets the label of its matches (ADR-038)."""
    run = next(i for i in C.instances(C.load_campaign(ONE), "0" * 40) if i.job == "validate_team_coordination")
    label, data = (run.args[run.args.index(flag) + 1] for flag in ("--corpus-visibility", "--dataset"))
    assert label == {"public": "public", "extended": "sc_extended"}[declared()[data].provenance]


def test_the_coordination_run_has_the_draws_of_its_constants():
    """400 draws make each interval, 1,000 each standard error and 199 each null. No entry sets another count."""
    from scripts.validate_team_coordination import PIPELINE

    run = next(i for i in C.instances(C.load_campaign(ONE), "0" * 40) if i.job == "validate_team_coordination")
    assert not [a for a in run.args if a.startswith("--n-")]
    counts = {p.name: p.default for p in PIPELINE.params if p.name.startswith("n_")}
    assert counts == {"n_draws": 400, "n_boot": 1000, "n_surrogates": 199}


def test_the_longest_fit_is_the_first_instance():
    """HFU spec 16.6: a step launches in instance order (`driver.decide`), so xsuccess (refs, extract, a ~2.7 h hpo
    and a ~1.5 h fit) comes first in the file; launch 5 started its extract ~1.5 h in."""
    first = C.instances(C.load_campaign(ONE), "0" * 40)[0]
    assert (first.job, first.tier) == ("xsuccess", "public")


def test_the_file_runs_the_36_xsuccess_fits_as_twelve_jobs_of_three():
    """HFU fit-units spec 3.4: the `fit` stage has its own job size (3 units) and a peak-RSS hint (8 GiB) that
    gives exactly 3 unit workers on a `cpu-upgrade` box, so 12 jobs run all 36 fits at once."""
    from scripts._parallel_launch import size_workers
    from scripts.hf_jobs.driver import _nshards
    from scripts.hf_jobs.executor import ExecutorConfig
    from scripts.train_xsuccess import FIT_UNITS

    c = C.load_campaign(ONE)
    assert c.units_per_job_by_stage == {"xsuccess/fit": 3}
    assert c.peak_rss_by_stage["xsuccess/fit"] == 8 * 1024**3
    assert _nshards(len(FIT_UNITS), c.units_per_job_by_stage["xsuccess/fit"], c.max_shards) == 12
    gib = 1024**3
    for box_ram in (30 * gib, 32 * gib):  # the cgroup figure of a 32 GB cpu-upgrade box
        assert size_workers(c.peak_rss_by_stage["xsuccess/fit"], box_ram, 8, ExecutorConfig().headroom_bytes) == 3


def test_a_sweeper_runs_three_cv_folds_side_by_side():
    """One `cv` fold of a sweeper ghost peaks at 7.0 GiB (ADR-069). With no hint the executor starts all five on one
    box, and the job runs out of memory."""
    from scripts._parallel_launch import size_workers
    from scripts.hf_jobs.executor import ExecutorConfig

    c = C.load_campaign(ONE)
    assert any(j.job == "ghost_gk" and "sweeper" in j.variants for j in c.jobs)
    gib = 1024**3
    hint = c.peak_rss_by_stage["ghost_gk/cv"]
    assert hint > 7 * gib
    for box_ram in (30 * gib, 32 * gib):  # the cgroup figure of a 32 GB cpu-upgrade box
        assert size_workers(hint, box_ram, 8, ExecutorConfig().headroom_bytes) == 3
