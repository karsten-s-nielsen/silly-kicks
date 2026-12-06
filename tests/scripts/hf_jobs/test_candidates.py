"""The candidate store (refit spec 8 h): the records commit 2 will hold, read before commit 2.

A step-3 launch cannot read the stage record, the cost record or the image verdict from the tree (preflight check 1
refuses tracked changes, and a job clones the pushed commit). It reads them from ``candidates/<commit 1>/`` of the
cycle's bucket: each ``put`` adds an immutable manifest version (each record's name and sha256, and the sha256 of the
manifest before it), and the launch names one manifest's sha256. The launcher and each job check the manifest against
that sha256, and each record against the manifest. The tests use a local directory store with the bucket's interface.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import pathlib

import pytest

from scripts.hf_jobs import candidates as K
from scripts.hf_jobs import costs_build as B
from scripts.hf_jobs import driver as D
from scripts.hf_jobs import preflight as P
from scripts.hf_jobs.campaign import load_campaign
from scripts.hf_jobs.costs import Costs, StageCost, UnitCost
from tests.scripts.hf_jobs.test_hf_driver import _campaign

COMMIT = "a" * 40
CAMPAIGNS = pathlib.Path("scripts/hf_jobs/campaigns")


@pytest.fixture(autouse=True)
def _no_active_candidate():
    K.activate(None)
    yield
    K.activate(None)


def _costs_bytes() -> bytes:
    st = StageCost((1.0, 1.0, 1.0), {"a": UnitCost(100.0, 90.0)})
    return B.dump_costs(Costs("measured", 300, {("xshot", "extract"): st}, {}, (B.REFERENCE_LOAD_RECORD,))).encode(
        "utf-8"
    )


def _lock_bytes() -> bytes:
    return (
        json.dumps({"tc3": {"kind": "flat_tc3", "revision": "c" * 40, "units": []}}, sort_keys=True) + "\n"
    ).encode()


def _store(tmp_path) -> tuple[K.LocalStore, str]:
    store = K.LocalStore(tmp_path / "bucket")
    K.put(store, COMMIT, "datasets.lock.json", _lock_bytes())
    sha = K.put(store, COMMIT, "costs.toml", _costs_bytes())
    return store, sha


# ---- the store --------------------------------------------------------------------------------------------------


def test_put_writes_a_new_manifest_version_and_returns_its_sha256(tmp_path):
    store = K.LocalStore(tmp_path)
    s1 = K.put(store, COMMIT, "costs.toml", b"one")
    s2 = K.put(store, COMMIT, "image_verdict.json", b"{}")
    m1 = store.read_bytes(f"candidates/{COMMIT}/manifest-1.json")
    m2 = store.read_bytes(f"candidates/{COMMIT}/manifest-2.json")
    assert m1 is not None and m2 is not None
    assert hashlib.sha256(m1).hexdigest() == s1 and hashlib.sha256(m2).hexdigest() == s2
    man2 = json.loads(m2)
    assert man2["previous"] == s1 and man2["version"] == 2
    assert man2["records"] == {
        "costs.toml": hashlib.sha256(b"one").hexdigest(),
        "image_verdict.json": hashlib.sha256(b"{}").hexdigest(),
    }
    assert json.loads(m1)["previous"] is None and json.loads(m1)["records"] == {
        "costs.toml": hashlib.sha256(b"one").hexdigest()
    }
    sha_one = hashlib.sha256(b"one").hexdigest()
    assert store.read_bytes(f"candidates/{COMMIT}/records/{sha_one}") == b"one"  # content-addressed (owner ruling 116)
    K.put(store, COMMIT, "costs.toml", b"two")  # a new version of a listed record
    assert K.get(store, COMMIT, "costs.toml", manifest_sha256=s1) == b"one"  # every older manifest stays readable
    with pytest.raises(ValueError, match="record name"):
        K.put(store, COMMIT, "../costs.toml", b"x")


def test_get_refuses_a_record_that_differs_from_the_manifest(tmp_path):
    store, sha = _store(tmp_path)
    assert K.get(store, COMMIT, "costs.toml", manifest_sha256=sha) == _costs_bytes()
    _tamper(store, "costs.toml", b"changed")
    with pytest.raises(K.CandidateError, match=r"costs\.toml"):
        K.get(store, COMMIT, "costs.toml", manifest_sha256=sha)


def test_get_refuses_a_manifest_that_differs_from_the_launch_sha256(tmp_path):
    store, sha = _store(tmp_path)
    with pytest.raises(K.CandidateError, match="manifest"):
        K.get(store, COMMIT, "costs.toml", manifest_sha256="0" * 64)
    raw = store.read_bytes(f"candidates/{COMMIT}/manifest-2.json")
    assert raw is not None
    store.upload_bytes(f"candidates/{COMMIT}/manifest-2.json", raw.replace(b'"version": 2', b'"version":  2'))
    with pytest.raises(K.CandidateError, match="manifest"):
        K.get(store, COMMIT, "costs.toml", manifest_sha256=sha)  # a manifest edited in place matches no sha


def test_verify_reports_a_tree_record_that_differs_from_its_candidate(tmp_path):
    store, sha = _store(tmp_path)
    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "costs.toml").write_bytes(_costs_bytes())
    (tree / "datasets.lock.json").write_bytes(b"{}\n")
    paths = {"costs.toml": tree / "costs.toml", "datasets.lock.json": tree / "datasets.lock.json"}
    assert K.verify(store, COMMIT, manifest_sha256=sha, tree=paths) == ["datasets.lock.json"]
    assert set(K.TRACKED) == {
        "datasets.toml",
        "datasets.lock.json",
        "stage_provenance.json",
        "costs.toml",
        "image_verdict.json",
    }


# ---- the readers ------------------------------------------------------------------------------------------------


def test_campaign_reads_candidate_records_not_the_tree(tmp_path):
    """While a launch's manifest is active, the dataset lock, the image verdict and the cost record come from the
    candidate store; without one they come from the tree."""
    from scripts.hf_jobs import datasets, image

    store, sha = _store(tmp_path)
    K.put(store, COMMIT, "image_verdict.json", json.dumps({"lock_sha256": "L", "verdict": "bitwise"}).encode())
    sha = K.latest_sha256(store, COMMIT)
    assert sha is not None
    K.activate(K.reader(store, COMMIT, manifest_sha256=sha))
    assert datasets.locked("tc3")["revision"] == "c" * 40
    assert image.compare_verdict("L") == "bitwise"
    assert P.gate_costs().state == "measured"
    K.activate(None)
    assert P.gate_costs().state == "format-only"  # the tree's record
    assert datasets.locked("tc3")["revision"] != "c" * 40


def test_datasets_record_writes_the_candidate_store_before_commit_2(tmp_path, monkeypatch):
    """Before commit 2, `datasets record` writes the lock with `put`, never into the tree."""
    from scripts.hf_jobs import arm_policy
    from scripts.hf_jobs import datasets as DS

    class _Api:
        def dataset_info(self, repo, revision=None, **kw):
            return type("I", (), {"sha": "f" * 40, "private": True})()

        def list_repo_files(self, repo, repo_type=None, revision=None):
            return ["shards/g/statsbomb__1.parquet", "_actions/statsbomb__1.parquet", "_home/statsbomb__1.json"]

    decl = tmp_path / "datasets.toml"
    decl.write_text(
        '[datasets.sb]\nrepo = "silly-kicks/fx-sb"\nkind = "flat_tc3"\naccess = "mount"\nread_concurrency = 4\n'
        'raw = "restricted"\nprovenance = "extended"\nhome_teams = false\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(DS, "DECLARED", decl)
    monkeypatch.setattr(DS, "_source_provider", lambda fs, path: "snapshot")
    monkeypatch.setattr(DS, "measure_id_kinds", lambda *a, **k: {"statsbomb": "int"})
    monkeypatch.setattr(DS, "_home_record", lambda fs, path: {})
    store = K.LocalStore(tmp_path / "bucket")
    tree_lock = tmp_path / "lock.json"
    DS.record("sb", policy=arm_policy, api=_Api(), fs=object(), lock_path=tree_lock, candidate=(store, COMMIT))
    assert not tree_lock.exists()
    sha = K.latest_sha256(store, COMMIT)
    assert sha is not None
    assert "sb" in json.loads(K.get(store, COMMIT, "datasets.lock.json", manifest_sha256=sha))


def test_cost_record_build_writes_the_candidate_store(tmp_path):
    store = K.LocalStore(tmp_path / "bucket")
    sha = B.put_costs(store, COMMIT, Costs("measured", 300, {}, {}, (B.REFERENCE_LOAD_RECORD,)))
    assert b"\n[meta]\n" in K.get(store, COMMIT, "costs.toml", manifest_sha256=sha)


# ---- the campaign mark and the launch ---------------------------------------------------------------------------


def test_release_and_parity_campaigns_refuse_candidate_records(tmp_path):
    """They run only at commit 2 or 3, from the tree."""
    for name in ("tf46_refit", "cycle1"):
        text = (
            (CAMPAIGNS / f"{name}.toml")
            .read_text(encoding="utf-8")
            .replace("[campaign]\n", '[campaign]\nrecords = "candidate"\n', 1)
        )
        p = tmp_path / f"{name}.toml"
        p.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match="candidate"):
            load_campaign(p)
    text = (
        (CAMPAIGNS / "old_tests.toml")
        .read_text(encoding="utf-8")
        .replace("[campaign]\n", '[campaign]\nrecords = "candidate"\n', 1)
    )
    p = tmp_path / "old_tests.toml"
    p.write_text(text, encoding="utf-8")
    assert load_campaign(p).records == "candidate"
    assert load_campaign(CAMPAIGNS / "old_tests.toml").records == "tree"


def _camp(records="candidate"):
    return dataclasses.replace(_campaign(25), name="old_tests", sizing="declared", records=records)


def _main(argv, camp, store, calls):
    def gate(campaign, commit, *, api, max_jobs, staging, replica, candidate=None):
        calls["candidate"] = candidate
        calls["gate"] = True
        return P.Check("launch_gate", True, "text"), D.Limits(max_jobs, 25, 4.87, declared=True)

    def runner(campaign, commit, **kw):
        calls["limits"] = kw["limits"]
        return 0

    return D.main(
        ["c.toml", *argv], load=lambda _f: camp, make_api=lambda: (object(), "t"), head=lambda: COMMIT, runner=runner,
        launch_gate_fn=gate, candidate_store_fn=lambda _c, _a: store,
    )  # fmt: skip


def test_candidate_campaign_without_manifest_is_refused(tmp_path):
    store, _sha = _store(tmp_path)
    calls: dict = {}
    with pytest.raises(SystemExit, match="--candidate-manifest"):
        _main(["launch"], _camp(), store, calls)
    assert calls == {}


def test_manifest_argument_refused_for_other_campaigns(tmp_path):
    store, sha = _store(tmp_path)
    calls: dict = {}
    with pytest.raises(SystemExit, match="records"):
        _main(["launch", "--candidate-manifest", sha], _camp("tree"), store, calls)
    assert calls == {}


def test_launch_with_a_changed_candidate_record_is_refused(tmp_path):
    """The real flow on the local store: `put` the records, keep the manifest sha256, change one record in the store,
    launch with that sha256: refused before any job is submitted."""
    store, sha = _store(tmp_path)
    calls: dict = {}
    assert _main(["launch", "--candidate-manifest", sha], _camp(), store, calls) == 0  # unchanged: it launches
    _tamper(store, "datasets.lock.json", b"{}")
    calls.clear()
    with pytest.raises(SystemExit, match=r"datasets\.lock\.json"):
        _main(["launch", "--candidate-manifest", sha], _camp(), store, calls)
    assert calls == {}  # no gate, no run: nothing submitted


def test_launch_summary_and_job_provenance_record_the_manifest_sha256(tmp_path):
    """The launch summary (the gate text) shows the sha256; the run ledger and each job's arguments carry it; the job
    checks it and records it in its provenance."""
    store, sha = _store(tmp_path)
    calls: dict = {}
    assert _main(["launch", "--candidate-manifest", sha], _camp(), store, calls) == 0
    assert calls["limits"].candidate_manifest == sha and callable(calls["candidate"])
    assert f"candidate records: manifest {sha}" in P.candidate_line(sha, ["costs.toml"])
    led = _Ledger()
    D.record_launch(["rk"], calls["limits"], commit=COMMIT, store_for=lambda _rk: led, now="t")
    assert json.loads(led.data)["candidate_manifest"] == sha
    from scripts.hf_jobs.launch import _run_argv

    argv = _run_argv(_spec(candidate=(COMMIT, sha)))
    i = argv.index("--candidate-manifest")
    assert argv[i + 1] == sha and argv[argv.index("--candidate-source") + 1] == f"/scratch/candidates/{COMMIT}"
    assert K.job_check(store, COMMIT, manifest_sha256=sha) == {"candidate_manifest": sha, "candidate_commit": COMMIT}


def test_job_stops_on_a_record_changed_after_launch(tmp_path):
    store, sha = _store(tmp_path)
    assert K.job_check(store, COMMIT, manifest_sha256=sha)["candidate_manifest"] == sha
    _tamper(store, "costs.toml", b"changed after the launch")
    with pytest.raises(SystemExit, match=r"costs\.toml"):
        K.job_check(store, COMMIT, manifest_sha256=sha)


def test_preflight_check_1_passes_on_a_clean_candidate_with_candidate_records(tmp_path):
    """Check 1 stays as it is (the tree is clean at the pushed candidate); a new line names the candidate records."""
    store, sha = _store(tmp_path)

    def run(argv, **_kw):
        out = {"rev-parse": COMMIT, "status": "", "branch": "  origin/feat\n"}.get(argv[1], "")
        if argv[0] == "gh":
            out = json.dumps([{"status": "completed", "conclusion": "success", "workflowName": "CI"}])
        return type("P", (), {"returncode": 0, "stdout": out})()

    assert P.check_ref(COMMIT, run=run, identity=lambda: COMMIT).ok
    got = P.check_candidates(store, COMMIT, manifest_sha256=sha)
    assert got.ok and got.detail == P.candidate_line(sha, ["costs.toml", "datasets.lock.json"])
    _tamper(store, "costs.toml", b"changed")
    assert not P.check_candidates(store, COMMIT, manifest_sha256=sha).ok


# ---- helpers ----------------------------------------------------------------------------------------------------


def _tamper(store: K.LocalStore, name: str, data: bytes) -> None:
    """Change the stored bytes of the newest manifest's record ``name`` in place (a record changed after the put)."""
    sha = K.latest_sha256(store, COMMIT)
    assert sha is not None
    digest = K.manifest(store, COMMIT, manifest_sha256=sha)["records"][name]
    store.upload_bytes(f"candidates/{COMMIT}/records/{digest}", data)


class _Ledger:
    data = b""

    def read_bytes(self, _rel):
        return self.data or None

    def upload_bytes(self, _rel, data):
        self.data = data


def _spec(*, candidate):
    from scripts.hf_jobs.launch import JobSpec

    return JobSpec(
        campaign="old_tests", commit=COMMIT, run_key="rk", job="old_tests", variant="default", stages=("tests",),
        shard=(0, 1), module="scripts.hf_jobs.old_tests", args=(), bucket="b/x", workers=8, inner_workers=1,
        cap_bytes=None, peak_rss_bytes=None, image="img@sha256:" + "0" * 64, timeout_s=7200, attempts=1, datasets=(),
        extras=(), candidate=candidate,
    )  # fmt: skip


def test_a_job_checks_the_records_before_it_reads_them(tmp_path, capsys):
    """`_stages.main` with the candidate arguments runs `job_check` first: an intact manifest is activated, a record
    changed after the launch stops the job (here on its `--plan`, which runs the same check)."""
    from scripts._stages import main
    from tests.scripts._toy_pipeline import PIPELINE

    store, sha = _store(tmp_path)
    argv = [
        "--store", str(tmp_path / "s"), "--data-root", str(tmp_path / "d"), "--plan",
        "--candidate-source", str(store.root / "candidates" / COMMIT), "--candidate-commit", COMMIT,
        "--candidate-manifest", sha,
    ]  # fmt: skip
    assert main(PIPELINE, argv) == 0 and K.active_record("costs.toml") == _costs_bytes()
    K.activate(None)
    _tamper(store, "costs.toml", b"changed after the launch")
    with pytest.raises(SystemExit, match=r"costs\.toml"):
        main(PIPELINE, argv)


def test_each_job_of_a_candidate_launch_carries_the_manifest(tmp_path):
    from scripts import _stages as s
    from tests.scripts.hf_jobs.test_hf_driver import _COMMIT, _ctx, _inst, _LaunchRecorder, _realplan, _step, _work

    plan = _realplan(_ctx(tmp_path, (s.Stage(name="extract", units=lambda c: ["a"], work=_work()),)))
    rec = _LaunchRecorder()
    lim = D.Limits(max_jobs=25, load=25, ratio=4.87, candidate_manifest="f" * 64)
    _step(
        _campaign(), instances=[_inst()], read_plan=lambda _i: plan, live_records=lambda: [], launch_fn=rec, limits=lim
    )
    assert rec.specs and all(sp.candidate == (_COMMIT, "f" * 64) for sp in rec.specs)
    rec2 = _LaunchRecorder()
    _step(_campaign(), instances=[_inst()], read_plan=lambda _i: plan, live_records=lambda: [], launch_fn=rec2)
    assert rec2.specs and all(sp.candidate is None for sp in rec2.specs)


# ---- review fixes -------------------------------------------------------


def test_the_driver_sizes_by_the_candidate_record(tmp_path, monkeypatch):
    """Under an active manifest the driver's job sizing reads the candidate cost record, as the gate does
    (no monkeypatched record)."""
    store, sha = _store(tmp_path)
    K.activate(K.reader(store, COMMIT, manifest_sha256=sha))
    assert D._cost_record().state == "measured" and ("xshot", "extract") in D._cost_record().stages
    seen: dict = {}
    monkeypatch.setattr(D, "decide", lambda **kw: seen.update(kw))
    state = D._State([], [], {}, (), {}, {}, {}, {}, {}, False)
    D._decide(dataclasses.replace(_campaign(25), name="data_tests"), state, frozenset())
    assert seen["costs"].state == "measured"
    K.activate(None)
    assert D._cost_record().state == "format-only"


def test_step_3_campaigns_read_candidate_records():
    """The measurement run and the data tests run before commit 2 and read the candidate records; the
    driver takes a manifest for the committed measurement file."""
    for name in ("tf46_refit_measure", "data_tests"):
        assert load_campaign(CAMPAIGNS / f"{name}.toml").records == "candidate", name
