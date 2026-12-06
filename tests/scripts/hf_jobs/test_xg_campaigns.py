"""The library xG research campaigns (the library xG spec, docs/superpowers/specs/2026-11-23-library-xg-model-design.md,
sections 5.5 and 7): `xg_research` runs the fit, the cohort per provider, the four xT-GK entry points and the
validation, in that order; `xg_reproduce` runs the one independent re-fit. Their campaign inputs are added from the runs
before them before each launch, so this test holds the order and the jobs each later job reads."""

from __future__ import annotations

import pathlib
import re

from scripts.hf_jobs.campaign import load_campaign

_CAMPAIGNS = pathlib.Path(__file__).resolve().parents[3] / "scripts" / "hf_jobs" / "campaigns"

#: Each job of xg_research by its name, and the jobs whose runs it reads (its campaign inputs come from those runs).
READS = {
    "train_xg": (),
    "xtgk_cohort_gradientsports": ("train_xg",),
    "xtgk_cohort_skillcorner": ("train_xg",),
    "validate_xtgk_v2_gradientsports": ("xtgk_cohort_gradientsports",),
    "validate_xtgk_v2_skillcorner": ("xtgk_cohort_skillcorner",),
    "xtgk_v2_keeper_discrimination_gradientsports": ("xtgk_cohort_gradientsports",),
    "xtgk_v2_keeper_discrimination_skillcorner": ("xtgk_cohort_skillcorner",),
    "xtgk_v2_kappa_sweep_gradientsports": ("xtgk_cohort_gradientsports",),
    "validate_xtgk_possession_value": ("xtgk_cohort_gradientsports", "xtgk_cohort_skillcorner"),
    "validate_xg": ("train_xg", "xg_reproduce:train_xg_reproduce"),
}


def test_xg_research_campaign_order():
    campaign = load_campaign(_CAMPAIGNS / "xg_research.toml")
    names = [j.name for j in campaign.jobs]
    assert names == list(READS)  # file order is launch order
    for name, upstream in READS.items():
        for up in upstream:
            if ":" not in up:  # a job of this campaign: it runs before the reader
                assert names.index(up) < names.index(name), (name, up)
    jobs = {j.name: j for j in campaign.jobs}
    assert jobs["train_xg"].job == "xg" and jobs["train_xg"].dataset == "sb_open"
    assert jobs["train_xg"].probe_dataset == "tracking_corpus"  # the run-time hold-out
    for p in ("gradientsports", "skillcorner"):
        assert jobs[f"xtgk_cohort_{p}"].args == ("--provider", p, "--variant", "geometric")
    assert {j.tier for j in campaign.jobs} == {"owner"}  # it reads the private staged tracking corpus


def test_the_reproduction_is_its_own_campaign_of_one_fit():
    research = load_campaign(_CAMPAIGNS / "xg_research.toml")
    repro = load_campaign(_CAMPAIGNS / "xg_reproduce.toml")
    assert repro.name != research.name  # its own run key
    (job,) = repro.jobs
    fit = next(j for j in research.jobs if j.name == "train_xg")
    assert (job.job, job.dataset, job.probe_dataset, job.variants) == (
        fit.job,
        fit.dataset,
        fit.probe_dataset,
        fit.variants,
    )
    assert job.name == READS["validate_xg"][1].split(":")[1]


_RUN_KEY = re.compile(r"^(?P<campaign>[a-z0-9_]+)-(?P<commit>[0-9a-f]{7})-(?P<job>[a-z0-9_]+)-(?P<tier>[a-z_]+)$")


def input_role_errors(campaign) -> list[str]:
    """Each declared campaign input of an xg_research job must come from a run of a job it reads (``READS``): its run
    key names that job's campaign, registry job and tier (`campaign.run_key`). Checked on the filled file before each
    launch (the inputs are added from the retrieved runs)."""
    jobs = {j.name: j for j in campaign.jobs}
    repro = load_campaign(_CAMPAIGNS / "xg_reproduce.toml")
    errors = []
    for name, upstream in READS.items():
        allowed = set()
        for up in upstream:
            camp, up_name = (repro, up.split(":")[1]) if ":" in up else (campaign, up)
            src = next(j for j in camp.jobs if j.name == up_name)
            allowed.add((camp.name, src.job, src.tier))
        for inp in jobs[name].campaign_inputs:
            m = _RUN_KEY.match(inp.run_key)
            role = (m["campaign"], m["job"], m["tier"]) if m else None
            if role not in allowed:
                errors.append(f"{name}: input {inp.run_key}/{inp.path} is not a run of {sorted(allowed)}")
    return errors


def test_each_campaign_input_names_a_run_the_job_reads(tmp_path):
    assert input_role_errors(load_campaign(_CAMPAIGNS / "xg_research.toml")) == []
    # non-vacuity: a cohort job that declares the validation's input instead of the fit's is caught
    text = (_CAMPAIGNS / "xg_research.toml").read_text(encoding="utf-8")
    wrong = text.replace(
        'args = ["--provider", "gradientsports", "--variant", "geometric"]\n',
        'args = ["--provider", "gradientsports", "--variant", "geometric"]\n\n[[jobs.campaign_inputs]]\n'
        'bucket = "karstenskyt/hf-refit-scratch"\nrun_key = "xg_research-0123456-validate_xg-owner"\n'
        f'path = "report/t/_output/metrics.json"\nsha256 = "{"ab" * 32}"\n',
        1,
    )
    assert wrong != text
    p = tmp_path / "xg_research.toml"
    p.write_text(wrong, encoding="utf-8")
    right = wrong.replace("validate_xg-owner", "xg-owner")
    q = tmp_path / "right" / "xg_research.toml"
    q.parent.mkdir()
    q.write_text(right, encoding="utf-8")
    assert [e.split(":")[0] for e in input_role_errors(load_campaign(p))] == ["xtgk_cohort_gradientsports"]
    assert input_role_errors(load_campaign(q)) == []


def test_each_per_provider_reader_names_its_provider():
    """The per-provider xT-GK jobs pass their provider (the job's variant), so the entry point refuses a declared
    cohort of the other provider: the run key alone cannot tell the two cohorts apart."""
    import importlib

    campaign = load_campaign(_CAMPAIGNS / "xg_research.toml")
    readers = [
        j
        for j in campaign.jobs
        if j.job in ("validate_xtgk_v2", "xtgk_v2_keeper_discrimination", "xtgk_v2_kappa_sweep")
    ]
    assert len(readers) == 5
    for j in readers:
        (variant,) = j.variants
        assert j.args == ("--provider", variant), j.name
        pipe = importlib.import_module(f"scripts.{j.job}").PIPELINE
        assert "provider" in {p.name for p in pipe.params}, j.job
