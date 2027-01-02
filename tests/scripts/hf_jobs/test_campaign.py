"""The campaign model and the operator commands ``preflight`` / ``status`` / ``cancel`` (ADR-128).

The driver loop is tested in ``test_hf_driver.py``. These tests run the command BODIES (review D1-IMPL-06):
``cmd_cancel`` and ``cmd_status`` on real ``huggingface_hub`` ``JobInfo`` objects, ``cmd_preflight`` over the
real campaign with the seven checks stubbed.
"""

from __future__ import annotations

import pathlib
import re

import pytest

from scripts.hf_jobs import campaign as C
from scripts.hf_jobs import preflight
from scripts.hf_jobs import store as store_mod

_jobs_api = pytest.importorskip("huggingface_hub._jobs_api")

SHA = "abcdef1" + "0" * 33
ONE = pathlib.Path("scripts/hf_jobs/campaigns/refit.toml")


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
    camp = C.load_campaign(ONE)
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
    rows = C.cmd_status(C.load_campaign(ONE), SHA, api=_ListApi([]))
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
    camp = C.load_campaign(ONE)
    report = C.cmd_preflight(camp, SHA, api=_ListApi([]))
    assert calls == list(names)
    assert report["ok"] is True and report["commit"] == SHA and report["campaign_sha256"] == camp.sha256
    lines = capsys.readouterr().out.splitlines()  # one timed progress line per check, as it finishes
    assert [ln.split()[1] for ln in lines] == list(names)
    assert all(re.fullmatch(r"\[preflight\] \S+ ok \d+\.\ds: ok", ln) for ln in lines), lines
    assert list(uploaded) == [preflight.REPORT_REL.format(campaign="refit", commit7=SHA[:7])]


def test_storage_values_default_when_the_campaign_file_has_none(tmp_path):
    text = ONE.read_text(encoding="utf-8")
    lines = [ln for ln in text.splitlines() if not ln.startswith(("storage_limit_bytes", "storage_headroom_bytes"))]
    assert len(lines) == len(text.splitlines()) - 1  # the file states the limit of its space, and no headroom
    p = tmp_path / "c.toml"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    c = C.load_campaign(p)
    assert (c.storage_limit_bytes, c.storage_headroom_bytes) == (100_000_000_000, 20_000_000_000)


def test_a_file_with_a_mode_is_refused(tmp_path):
    """ADR-130: the mode is a choice of `verify`. A file that states one would be read by nobody."""
    p = tmp_path / "c.toml"
    p.write_text(
        ONE.read_text(encoding="utf-8").replace("[campaign]\n", '[campaign]\nmode = "refit"\n'), encoding="utf-8"
    )
    with pytest.raises(ValueError, match=r"`mode` is no setting.*--mode"):
        C.load_campaign(p)


def test_a_selection_gives_each_jobs_instances_unchanged() -> None:
    c = C.load_campaign(ONE)
    full = C.instances(c, SHA)
    for name in sorted({j.job for j in c.jobs}):
        assert C.instances(C.select_jobs(c, name), SHA) == [i for i in full if i.job == name]


@pytest.mark.parametrize(
    ("value", "n"),
    [
        ("ghost_gk", 5),
        ("xshot_occurrence", 4),
        ("xshot_occurrence-public", 2),
        ("ghost_gk-owner/sweeper", 1),
        ("ghost_gk-owner/sweeper,xsuccess", 2),
        ("all", 26),
    ],
)
def test_a_choice_takes_these_fits(value, n) -> None:
    c = C.load_campaign(ONE)
    chosen = C.select_jobs(c, value)
    full, got = C.instances(c, SHA), C.instances(chosen, SHA)
    names = {f"{i.job}-{i.tier}/{i.variant}": i for i in full}
    want = [i for k, i in names.items() if value == "all" or {i.job, f"{i.job}-{i.tier}", k} & set(value.split(","))]
    assert len(got) == n and got == want  # in the order of the file, and each as the whole file gives it
    assert chosen.selection == (None if value == "all" else tuple(sorted(k for k, i in names.items() if i in want)))


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "ghost_gk,",
        "ghost_gk,,xsuccess",
        "no_such",
        "ghost_gk-public",
        "ghost_gk-owner/no",
        "ghost_gk/sweeper",
        "ghost_gk,ghost_gk",
        "ghost_gk,ghost_gk-owner/sweeper",
        "all,ghost_gk",
    ],
)
def test_a_choice_refuses_a_bad_value(bad) -> None:
    with pytest.raises(ValueError, match="--jobs"):
        C.select_jobs(C.load_campaign(ONE), bad)


def test_the_names_hold_no_hyphen_and_no_slash() -> None:
    names = {n for i in C.instances(C.load_campaign(ONE), SHA) for n in (i.job, i.tier, i.variant)}
    assert [n for n in names if not re.fullmatch(r"[a-z0-9_]+", n)] == [] and "all" not in names


@pytest.mark.parametrize("replica", [None, 2])
def test_cancel_leaves_the_other_variants_alone(replica) -> None:
    c = C.load_campaign(ONE)

    def job(name, variant):
        labels = {"run_key": C.run_key(c, SHA, name, "owner", replica=replica), "job": name, "variant": variant}
        return _jobinfo(id=f"{name}/{variant}", status={"stage": "RUNNING"}, labels=labels)

    api = _ListApi([job("ghost_gk", "sweeper"), job("ghost_gk", "full"), job("ghost_outfield", "default")])
    assert C.cmd_cancel(C.select_jobs(c, "ghost_gk-owner/sweeper"), SHA, api=api) == ["ghost_gk/sweeper"]
    assert api.canceled == ["ghost_gk/sweeper"]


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
    fit = "ghost_gk-owner/sweeper"
    report = C.cmd_preflight(C.select_jobs(C.load_campaign(ONE), fit), SHA, api=_ListApi([]))
    assert report["selection"] == [fit]
    assert list(uploaded) == [preflight.report_rel("refit", SHA, (fit,))]


# ---- one store and its selections (one mount for one repository) ---------------------------------------------


def _two_fits(tmp_path, limits: str = "") -> pathlib.Path:
    """A file whose two fits read the selections ``part`` and ``other`` of one store."""
    jobs = "".join(
        f'[[jobs]]\njob = "{job}"\ntier = "owner"\ndataset = "{name}"\nvariants = ["default"]\n'
        for job, name in (("ghost_gk", "part"), ("ghost_outfield", "other"))
    )
    p = tmp_path / "c.toml"
    head = '[campaign]\nname = "c"\nbucket = "o/b"\nconcurrency_cap = 9\nattempts = 3\n'
    p.write_text(f"{head}[campaign.mount_cap_by_dataset]\n{limits}\n{jobs}", encoding="utf-8")
    return p


def test_two_selections_of_one_store_are_one_mount(one_store):
    (mount,) = C._mounts(("part", None, "other"))
    assert (mount.name, mount.repo, mount.path, mount.read_concurrency) == ("store", "o/store", "/data/store", 4)


def test_the_mount_limit_counts_the_store(tmp_path, one_store):
    from tests.scripts.hf_jobs.test_hf_driver import _single_stage_plan, decide

    c = C.load_campaign(_two_fits(tmp_path, "store = 1"))
    insts, plan = C.instances(c, SHA), _single_stage_plan(tmp_path)
    assert [i.args[i.args.index("--dataset") + 1] for i in insts] == ["part", "other"]

    def launches(cap_for):
        return decide(
            instances=insts,
            plans={i.id: plan for i in insts},
            live_jobs=[],
            mount_cap_for=cap_for,
            attempts=3,
            units_per_job=20,
            max_shards=12,
        ).launches

    assert len(launches(c.mount_cap_for)) == 1 and len(launches(lambda _d: 9)) == 2


@pytest.mark.parametrize("name", ["part", "no_such", "sb_open"])
def test_a_mount_limit_under_a_name_that_no_job_mounts_is_refused(tmp_path, one_store, name):
    with pytest.raises(ValueError, match=rf"mount_cap_by_dataset.*\['{name}'\].*\['store'\]"):
        C.load_campaign(_two_fits(tmp_path, f"store = 6\n{name} = 6"))


def test_a_choice_that_does_not_mount_a_limited_store_is_no_error(tmp_path, one_store):
    p = _two_fits(tmp_path, "store = 6")
    with (tmp_path / "datasets.toml").open("a", encoding="utf-8") as f:  # the declaration of `one_store`
        f.write('[datasets.sb_open]\nrepo = "o/open"\nkind = "statsbomb_open"\naccess = "open"\n')
        f.write('raw = "redistributable"\nprovenance = "public"\n')
    row = '[[jobs]]\njob = "xsuccess"\ntier = "public"\ndataset = "sb_open"\nvariants = ["default"]\n'
    p.write_text(p.read_text(encoding="utf-8") + row, encoding="utf-8")
    chosen = C.select_jobs(C.load_campaign(p), "xsuccess")
    assert dict(chosen.mount_cap_by_dataset) == {"store": 6} and {j.dataset for j in chosen.jobs} == {"sb_open"}
