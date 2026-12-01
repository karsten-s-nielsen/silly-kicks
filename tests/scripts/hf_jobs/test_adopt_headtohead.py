"""`adopt` and the head-to-head as an HF job after the trainer (refit 4.144.0, owner ruling 24).

`retrieve` records, for each public instance, the bucket files the head-to-head job reads (its output files and, for
a staged-corpus trainer, its extract rows and their ``_inputs.json``); `headtohead_jobs` writes the head-to-head
campaign's ``[[jobs]]`` blocks from those records; `_certify` (public) reads the head-to-head artifact that scored
THIS fresh bundle (bound by the sha256 of its files) instead of running the head-to-head here."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.hf_jobs import adopt as A
from scripts.hf_jobs import campaign as Camp
from scripts.hf_jobs import manifest as M

C = "c" * 40
MAN = M.load()
CYCLE1 = Path("scripts/hf_jobs/campaigns/cycle1.toml")


def _instance(job: str, tier: str = "public", variant: str = "default"):
    c = Camp.load_campaign(CYCLE1)
    return next(i for i in Camp.instances(c, C) if (i.job, i.tier, i.variant) == (job, tier, variant))


def _retrieve(tmp_path, target):
    """`retrieve` over a fake store holding ``target``'s output FileSet and extract rows (with ``_inputs.json``)."""
    from scripts._stages import FileSet, LocalStore, write_result

    c = Camp.load_campaign(CYCLE1)
    store = LocalStore(tmp_path / "bucket")
    write_result(store, "assemble/g1/_output", FileSet({"metrics.json": b'{"m": 1}', "model.json": b"{}"}))
    write_result(store, "extract/g0/_output", pd.DataFrame({"f": [1.0, 2.0], "_y": [0, 1], "_group": ["a", "b"]}))
    store.write_bytes("extract/g0/_inputs.json", b'{"params": {"detection_off": ""}}')

    def plan_fn(inst, *, bucket):
        reduced = inst.id == target.id
        return {
            "output": "assemble",
            "stages": [
                {"name": "extract", "generation": "extract/g0", "reduced": reduced, "units": []},
                {"name": "assemble", "generation": "assemble/g1", "reduced": reduced},
            ],
        }

    A.retrieve(c, C, staging=tmp_path / "staging", plan_fn=plan_fn, store_fn=lambda _uri: store)
    return c, store, json.loads(A._record_path(tmp_path / "staging", target.id).read_text(encoding="utf-8"))


def _sha(store, path: str) -> str:
    return hashlib.sha256(store.read_bytes(path)).hexdigest()


def test_retrieve_records_the_head_to_head_inputs_of_a_staged_corpus_public_instance(tmp_path):
    target = _instance("xshot_occurrence")
    c, store, rec = _retrieve(tmp_path, target)
    want = [
        (c.bucket, target.run_key, p, _sha(store, p))
        for p in (
            "assemble/g1/_output.files/metrics.json",
            "assemble/g1/_output.files/model.json",
            "extract/g0/_inputs.json",
            "extract/g0/_output.parquet",
        )
    ]
    assert [(d["bucket"], d["run_key"], d["path"], d["sha256"]) for d in rec["headtohead_inputs"]] == want


def test_an_open_data_public_instance_records_only_its_output_files(tmp_path):
    target = _instance("win_probability")
    _c, _store, rec = _retrieve(tmp_path, target)
    assert [d["path"] for d in rec["headtohead_inputs"]] == [
        "assemble/g1/_output.files/metrics.json",
        "assemble/g1/_output.files/model.json",
    ]


def test_an_owner_instance_records_no_head_to_head_inputs(tmp_path):
    c = Camp.load_campaign(CYCLE1)
    owner = next((i for i in Camp.instances(c, C) if i.tier == "owner"), None)
    if owner is None:
        pytest.skip("cycle1 has no owner instance")
    _c, _store, rec = _retrieve(tmp_path, owner)
    assert "headtohead_inputs" not in rec


def test_headtohead_jobs_writes_one_job_per_public_instance_with_its_inputs(tmp_path):
    target = _instance("xshot_occurrence")
    c, _store, rec = _retrieve(tmp_path, target)
    text = A.headtohead_jobs(c, C, staging=tmp_path / "staging")
    header = Path("scripts/hf_jobs/campaigns/move_b.toml").read_text(encoding="utf-8").split("[[jobs]]", 1)[0]
    (tmp_path / "h2h.toml").write_text(header + text, encoding="utf-8")
    (job,) = Camp.load_campaign(tmp_path / "h2h.toml").jobs
    assert (job.job, job.tier, job.variants) == ("headtohead", "public", ("xshot_occurrence.default",))
    assert job.args == ("--trainer", "xshot_occurrence", "--variant", "default")
    assert job.dataset is None  # a staged-corpus trainer: its rows come in as campaign inputs
    assert [(i.bucket, i.run_key, i.path, i.sha256) for i in job.campaign_inputs] == [
        (d["bucket"], d["run_key"], d["path"], d["sha256"]) for d in rec["headtohead_inputs"]
    ]


def test_an_open_data_head_to_head_job_mounts_the_trainers_dataset(tmp_path):
    target = _instance("win_probability")
    c, _store, _rec = _retrieve(tmp_path, target)
    header = Path("scripts/hf_jobs/campaigns/move_b.toml").read_text(encoding="utf-8").split("[[jobs]]", 1)[0]
    (tmp_path / "h2h.toml").write_text(header + A.headtohead_jobs(c, C, staging=tmp_path / "staging"), "utf-8")
    (job,) = Camp.load_campaign(tmp_path / "h2h.toml").jobs
    assert job.dataset == target.datasets[0].name == "sb_open"


def test_the_campaign_command_prints_the_head_to_head_jobs(tmp_path, capsys):
    from scripts.hf_jobs import driver

    target = _instance("xshot_occurrence")
    c, _store, _rec = _retrieve(tmp_path, target)
    rc = driver.main(
        [str(CYCLE1), "headtohead-jobs", "--staging", str(tmp_path / "staging")],
        load=lambda _p: c,
        head=lambda: C,
        make_api=lambda: (_ for _ in ()).throw(AssertionError("headtohead-jobs reads local files only")),
    )
    assert rc == 0 and capsys.readouterr().out == A.headtohead_jobs(c, C, staging=tmp_path / "staging")


# ---- _certify reads the head-to-head that scored THIS fresh bundle ---------------------------------------------------


def _fresh(staging: Path, inst) -> Path:
    fresh = A._artifact_dir(staging, inst.id)
    fresh.mkdir(parents=True)
    (fresh / "model.json").write_bytes(b'{"w": 1}')
    (fresh / "metrics.json").write_bytes(b"{}")
    return fresh


def _h2h(staging: Path, name: str, fresh: Path, pair: dict) -> None:
    d = staging / "toyh2h-1111111-headtohead-public" / name
    d.mkdir(parents=True)
    files = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in fresh.iterdir()}
    (d / "headtohead.json").write_text(json.dumps({**pair, "fresh": files}), encoding="utf-8")


def _certify(inst, ref_id: str, fresh: Path):
    from scripts.hf_jobs.registry import get

    ref = MAN.artifacts[ref_id]
    return A._certify(get(inst.job), inst, ref, fresh, A._committed_metrics(ref, {}), {})


def test_certify_reads_the_head_to_head_that_scored_this_fresh_bundle(tmp_path):
    inst = _instance("win_probability")
    staging = tmp_path / "s"
    fresh = _fresh(staging, inst)
    _h2h(staging, "win_probability.default", fresh, {"committed_ece": 0.5, "fresh_ece": 0.5})
    res = _certify(inst, "win_probability", fresh)
    assert res["ok"] and res["in_sample_parity"]["basis"] == "in_sample_parity"


def test_certify_refuses_without_a_head_to_head_of_this_fresh_bundle(tmp_path):
    inst = _instance("win_probability")
    staging = tmp_path / "s"
    fresh = _fresh(staging, inst)
    res = _certify(inst, "win_probability", fresh)
    assert not res["ok"] and "no head-to-head" in res["reason"]


def test_a_head_to_head_of_another_fit_does_not_certify(tmp_path):
    inst = _instance("win_probability")
    staging = tmp_path / "s"
    fresh = _fresh(staging, inst)
    other = tmp_path / "other"
    other.mkdir()
    (other / "model.json").write_bytes(b'{"w": 2}')  # another fit's bundle
    (other / "metrics.json").write_bytes(b"{}")
    _h2h(staging, "win_probability.default", other, {"committed_ece": 0.5, "fresh_ece": 0.5})
    res = _certify(inst, "win_probability", fresh)
    assert not res["ok"] and "no head-to-head" in res["reason"]


def test_two_head_to_heads_of_one_fit_that_disagree_refuse(tmp_path):
    inst = _instance("win_probability")
    staging = tmp_path / "s"
    fresh = _fresh(staging, inst)
    _h2h(staging, "a", fresh, {"committed_ece": 0.5, "fresh_ece": 0.5})
    _h2h(staging, "b", fresh, {"committed_ece": 0.5, "fresh_ece": 0.9})
    res = _certify(inst, "win_probability", fresh)
    assert not res["ok"] and "disagree" in res["reason"]
