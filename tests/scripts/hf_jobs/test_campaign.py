"""The campaign model and the operator commands ``preflight`` / ``status`` / ``cancel`` (ADR-128).

The driver loop is tested in ``test_hf_driver.py``. These tests run the command BODIES (review D1-IMPL-06):
``cmd_cancel`` and ``cmd_status`` on real ``huggingface_hub`` ``JobInfo`` objects, ``cmd_preflight`` over the
real cycle1 campaign with the seven checks stubbed.
"""

from __future__ import annotations

import dataclasses
import pathlib
import re

import pytest

from scripts.hf_jobs import campaign as C
from scripts.hf_jobs import preflight
from scripts.hf_jobs import store as store_mod

_jobs_api = pytest.importorskip("huggingface_hub._jobs_api")

SHA = "abcdef1" + "0" * 33
CYCLE1 = pathlib.Path("scripts/hf_jobs/campaigns/cycle1.toml")


def _campaign() -> C.Campaign:
    return C.Campaign(name="cycle1", bucket="b/x", concurrency_cap=10, attempts=3, jobs=(), path=None, sha256="h")


def _jobinfo(**resp):
    resp.setdefault("owner", {"id": "u1", "name": "silly-kicks", "type": "user"})
    return _jobs_api.JobInfo(**resp)


class _ListApi:
    """A minimal HfApi double: ``list_jobs`` returns the given real ``JobInfo``s; ``cancel_job`` records ids."""

    def __init__(self, jobs=()) -> None:
        self._jobs = list(jobs)
        self.canceled: list[str] = []

    def list_jobs(self, labels=None):
        return self._jobs

    def cancel_job(self, *, job_id):
        self.canceled.append(job_id)


def test_run_key_is_derived():
    c = _campaign()
    assert C.run_key(c, SHA, "ghost_gk", "owner") == "cycle1-abcdef1-ghost_gk-owner"
    assert C.run_key(c, SHA, "ghost_gk", "owner", replica=2) == "cycle1-abcdef1-ghost_gk-owner-r2"


def test_load_campaign_reads_the_driver_settings():
    c = C.load_campaign(CYCLE1)
    assert (c.name, c.concurrency_cap, c.attempts) == ("cycle1", 25, 3)
    assert c.launch_batch == 16  # HFU spec 17.5
    # Refit 4.144.0: the karstenskyt namespace's private limit is 1 TB (was the silly-kicks org's 100 GB)
    assert (c.storage_limit_bytes, c.storage_headroom_bytes) == (1_000_000_000_000, 20_000_000_000)
    assert len(c.sha256) == 64 and c.jobs


def test_cmd_cancel_cancels_only_non_terminal_jobs() -> None:
    running = _jobinfo(id="r1", status={"stage": "RUNNING"}, labels={"stage": "extract"})
    done = _jobinfo(id="c1", status={"stage": "COMPLETED"}, labels={"stage": "extract"})
    api = _ListApi([running, done])
    ids = C.cmd_cancel(_campaign(), SHA, api=api)
    assert ids == ["r1"] and api.canceled == ["r1"]  # the COMPLETED job is terminal, left alone


def test_cmd_status_reports_progress_running_and_errors_per_instance(monkeypatch) -> None:
    plan = {
        "stages": [
            {"name": "extract", "done": 1, "pending": 2, "failed": 0, "reduced": False, "token": "deadbeefcafe0001"}
        ]
    }
    monkeypatch.setattr(C, "read_plan", lambda inst, *, bucket: plan)
    camp = C.load_campaign(CYCLE1)
    first = C.instances(camp, SHA)[0]
    labels = {"run_key": first.run_key, "variant": first.variant, "stage": "extract"}
    live = [
        _jobinfo(id="run1", status={"stage": "RUNNING"}, labels=labels, createdAt="2026-11-02T03:00:00.000000Z"),
        _jobinfo(
            id="err1",
            status={"stage": "ERROR", "message": "Job failed with exit code: 1. Reason: Error"},
            labels={**labels, "stage": "study"},
            createdAt="2026-11-02T03:00:00.000000Z",
        ),
    ]
    rows = C.cmd_status(camp, SHA, api=_ListApi(live))
    assert len(rows) == len(C.instances(camp, SHA))
    row = next(r for r in rows if r["instance"] == first.id)
    assert row["stages"] == [{"name": "extract", "done": 1, "pending": 2, "failed": 0, "reduced": False}]
    assert row["running"] == ["extract"] and row["errors"] == ["study:err1"]


def test_cmd_status_reports_a_plan_failure_as_a_row(monkeypatch) -> None:
    def boom(inst, *, bucket):
        raise RuntimeError(f"{inst.id}: --plan failed (rc=1): boom")

    monkeypatch.setattr(C, "read_plan", boom)
    rows = C.cmd_status(C.load_campaign(CYCLE1), SHA, api=_ListApi([]))
    assert rows and all("boom" in r["error"] for r in rows)


def test_cmd_preflight_runs_the_seven_checks_and_uploads_the_gate_report(monkeypatch, capsys) -> None:
    calls: list[str] = []
    names = ("check_ref", "check_lock", "check_numba", "check_api", "check_datasets", "check_plans", "check_storage")
    for name in names:
        monkeypatch.setattr(
            preflight, name, lambda *a, _n=name, **k: (calls.append(_n), preflight.Check(_n, True, "ok"))[1]
        )
    uploaded: dict[str, bytes] = {}

    class _Store:
        def __init__(self, *a, **k) -> None: ...

        def upload_bytes(self, rel, data) -> None:
            uploaded[rel] = data

    monkeypatch.setattr(store_mod, "BucketStore", _Store)  # cmd_preflight imports it from the store module
    camp = C.load_campaign(CYCLE1)
    report = C.cmd_preflight(camp, SHA, api=_ListApi([]))
    assert calls == list(names)
    assert report["ok"] is True and report["commit"] == SHA and report["campaign_sha256"] == camp.sha256
    lines = capsys.readouterr().out.splitlines()  # one timed progress line per check, as it finishes
    assert [ln.split()[1] for ln in lines] == list(names)
    assert all(re.fullmatch(r"\[preflight\] \S+ ok \d+\.\ds: ok", ln) for ln in lines), lines
    assert list(uploaded) == [preflight.REPORT_REL.format(campaign="cycle1", commit7=SHA[:7])]


def test_storage_values_default_when_the_campaign_file_has_none(tmp_path):
    text = CYCLE1.read_text(encoding="utf-8")
    lines = [ln for ln in text.splitlines() if not ln.startswith(("storage_limit_bytes", "storage_headroom_bytes"))]
    assert len(lines) == len(text.splitlines()) - 2  # cycle1.toml states both values
    p = tmp_path / "c.toml"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    c = C.load_campaign(p)
    assert (c.storage_limit_bytes, c.storage_headroom_bytes) == (100_000_000_000, 20_000_000_000)


# ---- ADR-130: the campaign mode and the refit campaign file --------------------------------------------------

REFIT = pathlib.Path("scripts/hf_jobs/campaigns/tf46_refit.toml")


def _with_mode(tmp_path, mode: str | None) -> pathlib.Path:
    text = CYCLE1.read_text(encoding="utf-8")
    if mode is not None:
        text = text.replace("[campaign]\n", f'[campaign]\nmode = "{mode}"\n', 1)
    p = tmp_path / "c.toml"
    p.write_text(text, encoding="utf-8")
    return p


def test_the_campaign_mode_defaults_to_rematerialize_and_accepts_each_mode(tmp_path):
    assert C.load_campaign(_with_mode(tmp_path, None)).mode == "rematerialize"
    for mode in C.MODES:
        assert C.load_campaign(_with_mode(tmp_path, mode)).mode == mode


def test_the_campaign_mode_refuses_any_other_value(tmp_path):
    with pytest.raises(ValueError, match="mode"):
        C.load_campaign(_with_mode(tmp_path, "rebuild"))


def _with_job_mode(tmp_path, mode: str) -> pathlib.Path:
    text = CYCLE1.read_text(encoding="utf-8")
    text = text.replace('job = "pass_completion"\n', f'job = "pass_completion"\nmode = "{mode}"\n', 1)
    p = tmp_path / "c.toml"
    p.write_text(text, encoding="utf-8")
    return p


@pytest.mark.parametrize("mode", C.MODES)
def test_a_job_mode_overrides_the_campaign_mode(tmp_path, mode):
    c = C.load_campaign(_with_job_mode(tmp_path, mode))
    modes = {i.job: i.mode for i in C.instances(c, "0" * 40)}
    assert modes["pass_completion"] == mode
    assert modes["xsuccess"] == c.mode == "rematerialize"  # a job without its own mode takes the campaign's


def test_a_job_mode_refuses_any_other_value(tmp_path):
    with pytest.raises(ValueError, match="mode"):
        C.load_campaign(_with_job_mode(tmp_path, "rebuild"))


def test_tf46_refit_holds_the_release_refit_instances_and_their_modes():
    """The 4.144.0 release refit: the 8 xShot/xCross arms and the match-outcome fit refit on their own acceptance
    gates; the same-corpus models retrain under the standing certification; the census rematerializes."""
    c = C.load_campaign(REFIT)
    got = {(i.job, i.tier, i.variant): i.mode for i in C.instances(c, "0" * 40)}
    want = {
        **{
            (job, tier, variant): "refit"
            for job in ("xshot_occurrence", "xcross_attempt")
            for tier in ("public", "sc_extended")
            for variant in ("default", "position_only")
        },
        ("match_outcome_dependence", "public", "default"): "refit",
        ("xsuccess", "public", "default"): "retrain",
        ("pass_completion", "public", "default"): "retrain",
        ("win_probability", "public", "default"): "retrain",
        ("receiver_model", "owner", "default"): "retrain",
        **{
            ("ghost_gk", "owner", v): "retrain"
            for v in ("default", "position_only", "sweeper", "sweeper_position_only", "full")
        },
        **{("ghost_outfield", "owner", v): "retrain" for v in ("default", "position_only")},
        ("build_territory_ranking_census", "public", "default"): "rematerialize",
    }
    assert got == want and len(got) == 21
    assert c.mode == "refit" and c.bucket == "karstenskyt/hf-refit-scratch"
    assert c.storage_limit_bytes == 10**12 and c.jobs[0].job == "xsuccess"


CAMPAIGNS = sorted(pathlib.Path("scripts/hf_jobs/campaigns").glob("*.toml"))


@pytest.mark.usefixtures("commit2_datasets_mount_by_name")  # tests/scripts/hf_jobs/conftest.py
@pytest.mark.parametrize("path", CAMPAIGNS, ids=lambda p: p.stem)
def test_a_selection_gives_each_jobs_instances_unchanged(path) -> None:
    c = C.load_campaign(path)
    full = C.instances(c, SHA)
    for name in sorted({j.job for j in c.jobs}):
        sel = C.select_jobs(c, name)
        assert sel.selection == (name,) and {j.job for j in sel.jobs} == {name}
        assert C.instances(sel, SHA) == [i for i in full if i.job == name]


@pytest.mark.parametrize("bad", ["", "ghost_gk,,xsuccess", "ghost_gk,ghost_gk", "no_such_job"])
def test_a_selection_refuses_a_bad_value(bad) -> None:
    with pytest.raises(ValueError, match="--jobs"):
        C.select_jobs(C.load_campaign(CYCLE1), bad)


def test_cmd_cancel_with_a_selection_cancels_only_the_selected_jobs() -> None:
    a = _jobinfo(id="a", status={"stage": "RUNNING"}, labels={"job": "ghost_gk"})
    b = _jobinfo(id="b", status={"stage": "RUNNING"}, labels={"job": "xsuccess"})
    api = _ListApi([a, b])
    assert C.cmd_cancel(dataclasses.replace(_campaign(), selection=("ghost_gk",)), SHA, api=api) == ["a"]
    assert api.canceled == ["a"]


def test_cmd_cancel_without_a_selection_cancels_every_job_of_the_commit() -> None:
    a = _jobinfo(id="a", status={"stage": "RUNNING"}, labels={"job": "ghost_gk"})
    b = _jobinfo(id="b", status={"stage": "RUNNING"}, labels={"job": "not_in_the_file"})
    assert C.cmd_cancel(_campaign(), SHA, api=_ListApi([a, b])) == ["a", "b"]


def test_cmd_preflight_of_a_selection_writes_its_own_report(monkeypatch) -> None:
    for name in (
        "check_ref",
        "check_lock",
        "check_numba",
        "check_api",
        "check_datasets",
        "check_plans",
        "check_storage",
    ):
        monkeypatch.setattr(preflight, name, lambda *a, _n=name, **k: preflight.Check(_n, True, "ok"))
    uploaded: dict[str, bytes] = {}
    monkeypatch.setattr(
        store_mod,
        "BucketStore",
        lambda *a, **k: type(
            "S", (), {"upload_bytes": staticmethod(lambda rel, data: uploaded.__setitem__(rel, data))}
        )(),
    )
    report = C.cmd_preflight(C.select_jobs(C.load_campaign(CYCLE1), "ghost_gk"), SHA, api=_ListApi([]))
    assert report["jobs"] == ["ghost_gk"]
    assert list(uploaded) == [preflight.report_rel("cycle1", SHA, ("ghost_gk",))]


# ---- one instance key per job: two jobs of one driver need their own variants ------------------------------------

_XG_RESEARCH = pathlib.Path("scripts/hf_jobs/campaigns/xg_research.toml")


def test_two_jobs_that_would_share_an_instance_key_are_refused(tmp_path):
    """An instance is keyed by its run key (campaign, commit, job, tier, image, detection set) and its variant. Two
    jobs of one driver with one variant would be one instance to the launcher: one plan would replace the other."""
    text = _XG_RESEARCH.read_text(encoding="utf-8")
    shared = text.replace('variants = ["skillcorner"]', 'variants = ["gradientsports"]')
    assert shared != text  # the per-provider jobs carry their own variants
    p = tmp_path / "c.toml"
    p.write_text(shared, encoding="utf-8")
    with pytest.raises(ValueError, match="share an instance key"):
        C.load_campaign(p)
    C.load_campaign(_XG_RESEARCH)  # the committed file: one instance key per job
