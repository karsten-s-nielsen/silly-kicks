"""One job output with more than one artifact (the two corner bundles; the ADR-128 amendment): each
manifest artifact names its folder, and retrieve, verify and the wheel copy read that folder. Fakes only."""

from __future__ import annotations

import json
import math

import pytest

from scripts.hf_jobs import adopt as A
from scripts.hf_jobs import manifest as M

C = "c" * 40
MAN = M.load()
_FOLDERS = {"corners_run_zone": "run_zone", "corners_routine": "routine"}


_CAMPAIGN = """[campaign]
name = "corners_toy"
mode = "refit"
bucket = "karstenskyt/hf-refit-scratch"
concurrency_cap = 1
attempts = 1

[[jobs]]
job = "corner_routines"
tier = "owner"
dataset = "corners"
variants = ["default"]
"""


def _corner_instance(tmp_path):
    """One corner job on the committed declaration and lock record of ``corners``."""
    from scripts.hf_jobs import campaign as Camp

    path = tmp_path / "corners_toy.toml"
    path.write_text(_CAMPAIGN, encoding="utf-8")
    c = Camp.load_campaign(path)
    return c, next(i for i in Camp.instances(c, C) if i.job == "corner_routines")


def test_the_two_corner_artifacts_name_their_folders():
    assert {aid: MAN.artifacts[aid].output_dir for aid in _FOLDERS} == _FOLDERS
    assert all(a.output_dir is None for aid, a in MAN.artifacts.items() if aid not in _FOLDERS)


def _xg_instance():
    """The xG fit of the committed campaign file: the library ships no fitted model, so the manifest has no artifact."""
    from scripts.hf_jobs import campaign as Camp

    c = Camp.load_campaign(A.REPO_ROOT / "scripts/hf_jobs/campaigns/xg_fit.toml")
    return c, next(i for i in Camp.instances(c, C) if (i.job, i.variant) == ("xg", "default"))


def _retrieve(tmp_path, files: dict[str, bytes], job=None):
    from scripts._stages import FileSet, LocalStore, write_result

    c, target = job or _corner_instance(tmp_path)
    store = LocalStore(tmp_path / "bucket")
    write_result(store, "fit/g1/_output", FileSet(files))

    def plan_fn(inst, *, bucket):
        reduced = inst.id == target.id
        return {"output": "fit", "stages": [{"name": "fit", "generation": "fit/g1", "reduced": reduced}]}

    A.retrieve(c, C, staging=tmp_path / "staging", plan_fn=plan_fn, store_fn=lambda _uri: store)
    return tmp_path / "staging" / target.id


def test_retrieve_writes_each_named_folder(tmp_path):
    dest = _retrieve(tmp_path, {"run_zone/model.npz": b"z", "routine/model.npz": b"r"})
    assert (dest / "run_zone" / "model.npz").read_bytes() == b"z"
    assert (dest / "routine" / "model.npz").read_bytes() == b"r"


@pytest.mark.parametrize("name", ["other/model.npz", "run_zone/deeper/model.npz"])
def test_retrieve_refuses_a_folder_that_no_artifact_names(tmp_path, name):
    with pytest.raises(A.AdoptionRefusedError, match="no manifest artifact names its folder"):
        _retrieve(tmp_path, {name: b"x"})


def test_an_output_with_no_artifact_brings_one_level_of_folders(tmp_path):
    job = _xg_instance()
    assert A.artifacts_for(job[1], MAN) == []
    files = {"place/model.json": b"p", "players/model.json": b"q"}
    dest = _retrieve(tmp_path, files, job)
    assert {f.relative_to(dest).as_posix(): f.read_bytes() for f in dest.rglob("*") if f.is_file()} == files
    with pytest.raises(A.AdoptionRefusedError, match="nested output path"):
        _retrieve(tmp_path / "deeper", {"place/deeper/model.json": b"p"}, job)


@pytest.mark.parametrize("name", ["Q:/model.json", "Q:model.json", "place/model.json:x"])
def test_retrieve_refuses_a_name_with_a_colon(tmp_path, monkeypatch, name):
    """A job on Linux can store it. On Windows it is a stream, or a drive, which leaves the folder of the result."""
    from scripts._stages import FileSet

    monkeypatch.setattr("scripts._stages.read_result", lambda _store, _base: FileSet({name: b"x"}))
    for job in (_xg_instance(), None):
        with pytest.raises(A.AdoptionRefusedError, match="has a colon"):
            _retrieve(tmp_path, {"model.json": b"x"}, job)


def test_each_artifact_loads_with_the_class_of_its_folder():
    assert A.loader_for("corner_routines", "run_zone") == "silly_kicks.corners:RunZoneModel"
    assert A.loader_for("corner_routines", "routine") == "silly_kicks.corners:CornerRoutineModel"
    with pytest.raises(KeyError):
        A.loader_for("corner_routines", "other")


def _verified_row(
    tmp_path,
    monkeypatch,
    *,
    mode: str,
    gates: dict[str, bool],
    calls: list[str] | None = None,
    record: bool = False,
    zone_loglik: float = -3.0,
):
    """The verify row of one corner job whose two folders hold a fresh fit with these acceptance gates. Without
    ``record`` the repository is an empty folder, and the manifest has no ``cv_reference``: there is no committed record
    to compare, as for the first fit of a trainer. With it the record is the ``metrics.json`` of the bundled pair."""
    import types

    from scripts.hf_jobs import datasets as D

    _, inst = _corner_instance(tmp_path)
    staging = tmp_path / "staging"
    for aid, folder in _FOLDERS.items():
        assert MAN.artifacts[aid].cv_reference is None  # the precondition: no committed record
        d = staging / inst.id / folder
        d.mkdir(parents=True)
        version = MAN.artifacts[aid].expect["metadata.json:version"]
        (d / "metadata.json").write_text(json.dumps({"training_commit": C, "version": version}), encoding="utf-8")
        metrics = {"n_games": 1229, "verdicts": {"cv": {"zone_loglik": zone_loglik}}, "acceptance": gates}
        (d / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    read = {"token_inputs": {"u1": {"dataset": {"name": "corners", "revision": "r1"}}}}
    A._record_path(staging, inst.id).write_text(json.dumps(read), encoding="utf-8")
    monkeypatch.setattr(D, "locked", lambda name: {"revision": "r1"})
    if not record:
        monkeypatch.setattr(A, "REPO_ROOT", tmp_path / "empty_repo")

    def run(argv, **kw):
        if calls is not None:
            calls.append(argv[-1])
        return types.SimpleNamespace(returncode=0, stderr="", stdout="")

    row = A._verify_one(inst, 1, 1, commit=C, staging=staging, man=MAN, observed={}, run=run, mode=mode)
    assert row is not None
    return row, staging / inst.id


_NO_RECORD = "no metrics.json and no cv_reference"


@pytest.mark.parametrize(("gate", "ok"), [(True, True), (False, False)])
def test_a_refit_with_no_committed_record_reports_the_reason_and_passes_on_its_gates(tmp_path, monkeypatch, gate, ok):
    gates = {"zones_beat_one_zone": True, "routines_beat_rank_one": gate}
    row, _ = _verified_row(tmp_path, monkeypatch, mode="refit", gates=gates)
    assert row["certification"]["basis"] == "refit_fresh_acceptance"
    assert row["certification"]["ok"] is ok and row["ok"] is ok  # the fresh gates decide, both sides
    comparison = row["certification"]["comparison"]
    assert comparison["ok"] is False and _NO_RECORD in comparison["reason"]  # reported, and it stops nothing


def test_a_rematerialize_with_no_committed_record_fails_the_row(tmp_path, monkeypatch):
    gates = {"zones_beat_one_zone": True, "routines_beat_rank_one": True}
    row, _ = _verified_row(tmp_path, monkeypatch, mode="rematerialize", gates=gates)
    assert row["certification"]["ok"] is False and _NO_RECORD in row["certification"]["reason"]
    assert row["ok"] is False  # the comparison is the certification here, and a row with no record fails


@pytest.mark.parametrize(("toward", "ok"), [(-math.inf, False), (None, True), (math.inf, True)])
def test_a_rematerialize_of_the_bundled_pair_stops_on_the_smallest_loss(tmp_path, monkeypatch, toward, ok):
    """The tolerance is zero: an equal or a better value passes, and one step of a float64 below the record stops."""
    bundled = A.REPO_ROOT / MAN.artifacts["corners_run_zone"].path / "metrics.json"
    shipped = json.loads(bundled.read_text(encoding="utf-8"))["verdicts"]["cv"]["zone_loglik"]
    fresh = shipped if toward is None else math.nextafter(shipped, toward)
    gates = {"zones_beat_one_zone": True, "routines_beat_rank_one": True}
    row, _ = _verified_row(tmp_path, monkeypatch, mode="rematerialize", gates=gates, record=True, zone_loglik=fresh)
    assert (row["certification"]["committed"], row["certification"]["fresh"]) == (shipped, fresh)
    assert row["certification"]["ok"] is ok and row["ok"] is ok


def test_verify_reads_each_artifact_in_its_folder_and_passes_a_refit_on_its_gates(tmp_path, monkeypatch):
    calls: list[str] = []
    gates = {"zones_beat_one_zone": True}
    row, staged = _verified_row(tmp_path, monkeypatch, mode="refit", gates=gates, calls=calls)
    staging = staged.parent
    inst_id = staged.name
    assert sorted(calls) == sorted(str(staging / inst_id / f) for f in _FOLDERS.values())
    assert {aid: v["violations"] for aid, v in row["artifacts"].items()} == {aid: [] for aid in _FOLDERS}
    assert row["certification"]["basis"] == "refit_fresh_acceptance" and row["ok"]
    # no committed CV record: the comparison says so, it does not raise
    assert row["certification"]["comparison"]["ok"] is False


@pytest.mark.parametrize(("mode", "noted"), [("refit", False), ("rematerialize", True)])
def test_a_refit_gets_no_note_on_a_faithful_migration(tmp_path, monkeypatch, mode, noted):
    """The note is the evidence that a run gives the committed model again. A refit gives another one, and the note
    said "CV parity FAIL" for each refit on the StatsBomb open data."""
    monkeypatch.setattr(A, "_dataset_kind_of", lambda inst: "statsbomb_open")
    monkeypatch.setattr(A, "coverage_note", lambda *, cv_ok: "the note")
    row, _ = _verified_row(tmp_path, monkeypatch, mode=mode, gates={"zones_beat_one_zone": True})
    assert ("coverage_note" in row) is noted


def test_the_wheel_copy_reads_the_folder_of_each_artifact(tmp_path):
    final = tmp_path / "final"
    for folder in _FOLDERS.values():
        (final / folder).mkdir(parents=True)
        (final / folder / "model.npz").write_bytes(folder.encode())
    root = tmp_path / "repo"
    for aid, folder in _FOLDERS.items():
        a = MAN.artifacts[aid]
        assert A._bundle(a, final, root) == [f"{a.path}/model.npz"]
        assert (root / a.path / "model.npz").read_bytes() == folder.encode()
