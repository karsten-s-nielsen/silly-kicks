"""The upload of the staged store: what it refuses, the one commit, the check after it, and a try after a stop."""

from __future__ import annotations

import hashlib
import json
import pathlib
from types import SimpleNamespace

import pytest

from scripts._driver_sources import CORNER_GK_RECORD, stems_sha256
from scripts.hf_jobs import datasets as D
from scripts.hf_jobs import stage
from scripts.hf_jobs.stage import upload_store

REPO = "karstenskyt/hf-refit-tracking"
MATCHES = ("idsse__1", "skillcorner__2", "statsbomb__3")  # a match of idsse has no keeper input
COMMIT = "c" * 40


def _sha1(data):
    return hashlib.sha1(data, usedforsecurity=False).hexdigest()


class Hub:
    """One repository in memory. It gives what the calls of the client give, and a test can break one of them."""

    def __init__(self):
        self.commits, self.made, self.calls = [], [], []
        self.private = True
        self.broken = {}  # the name of a call: what runs in its place, once

    def _call(self, name):
        self.calls.append(name)
        if name in self.broken:
            self.broken.pop(name)()

    @property
    def files(self):
        return self.commits[-1].files if self.commits else {}

    def add(self, files, message="by hand"):
        oid = _sha1(f"{len(self.commits)}{message}".encode())
        self.commits.append(SimpleNamespace(oid=oid, title=message, files=files, parent=None))
        return self.commits[-1]

    def repo_exists(self, repo_id, *, repo_type):
        self._call("repo_exists")
        assert (repo_id, repo_type) == (REPO, "dataset")
        return bool(self.commits)

    def create_repo(self, repo_id, *, repo_type, private):
        self._call("create_repo")
        self.made.append((repo_id, repo_type, private))
        self.add({".gitattributes": b"*.parquet filter=lfs"}, "initial commit")

    def dataset_info(self, repo_id):
        self._call("dataset_info")
        return SimpleNamespace(sha=self.commits[-1].oid, private=self.private)

    def list_repo_commits(self, repo_id, *, repo_type, revision):
        self._call("list_repo_commits")
        assert revision == self.commits[-1].oid
        return [SimpleNamespace(commit_id=c.oid, title=c.title) for c in reversed(self.commits)]

    def list_repo_tree(self, repo_id, *, recursive, repo_type, revision):
        self._call("list_repo_tree")
        yield SimpleNamespace(path="shards", tree_id="t")
        for path, data in next(c.files for c in self.commits if c.oid == revision).items():
            large, blob = None, data
            if path.endswith(".parquet"):  # git holds a pointer in the place of a large file
                large = SimpleNamespace(sha256=hashlib.sha256(data).hexdigest())
                blob = f"oid sha256:{large.sha256}\nsize {len(data)}\n".encode()
            blob_id = _sha1(b"blob %d\0" % len(blob) + blob)
            yield SimpleNamespace(path=path, size=len(data), blob_id=blob_id, lfs=large)

    def list_repo_files(self, repo_id, *, repo_type, revision):
        return sorted(self.files)

    def create_commit(self, repo_id, operations, *, commit_message, repo_type, parent_commit):
        self._call("create_commit")
        assert parent_commit == self.commits[-1].oid
        files = dict(self.files)
        for op in operations:
            if type(op).__name__ == "CommitOperationDelete":
                assert op.is_folder is False
                del files[op.path_in_repo]
            else:
                files[op.path_in_repo] = pathlib.Path(op.path_or_fileobj).read_bytes()
        if files != self.files:  # the client makes no empty commit
            self.add(files, commit_message).parent = parent_commit
        done = SimpleNamespace(oid=self.commits[-1].oid)
        if "after the commit" in self.broken:
            self.broken.pop("after the commit")()
        return done


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(value if isinstance(value, bytes) else json.dumps(value).encode())


def _change(path, **values):
    _write(path, json.loads(path.read_text(encoding="utf-8")) | values)


def _stage(out, stems=MATCHES, *, generation="g1", text="v1"):
    """What the writer and the keeper-input script leave in a folder."""
    made_by = {"run_commit": COMMIT, "run_tree_dirty": False}
    for stem in stems:
        _write(out / f"shards/{generation}/{stem}.parquet", f"frames {stem} {text}".encode())
        _write(out / f"shards/{generation}/{stem}.sha256", b"working file")
        _write(out / f"_actions/{stem}.parquet", f"actions {stem}".encode())
        _write(out / f"_home/{stem}.json", {"home_team_id": "h", "game_ids": [f"game {stem}"], **made_by})
        if not stem.startswith("idsse"):
            _write(out / f"_corner_gk/{stem}.parquet", f"keepers {stem}".encode())
    _write(out / f"shards/{generation}/.checksummed", b"sha256")
    _write(out / "frames_form.json", {"frames_form": "f"})
    _write(out / "home_teams.json", {f"game {stem}": "h" for stem in stems})
    _write(out / "seasons.json", {stem: ["c", "2024/2025"] for stem in stems})
    for record in ("manifest_all.json", CORNER_GK_RECORD):
        _write(out / record, {**made_by, "stems_sha256": stems_sha256(stems)})
    return out


def _taken(out):
    """The files of the folder that belong into the store."""
    working = ("_home/", "frames_form.json", "manifest_all.json", CORNER_GK_RECORD)
    every = {p.relative_to(out).as_posix(): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    return {n: d for n, d in every.items() if not n.startswith(working) and not n.endswith((".sha256", ".checksummed"))}


@pytest.fixture
def folder(tmp_path):
    return _stage(tmp_path / "out")


@pytest.fixture
def hub():
    return Hub()


@pytest.fixture
def upload(folder, hub, tmp_path):
    def run(approved=(REPO,), out=folder):
        return upload_store(
            "tracking", out, approved=approved, api=hub, lock_path=tmp_path / "lock.json", say=lambda _line: None
        )

    return run


def _tries(tmp_path):
    return json.loads((tmp_path / "uploaded_tracking.json").read_text(encoding="utf-8"))


def _boom():
    raise ConnectionError("the network is down")


def test_with_no_approval_it_uploads_nothing_and_makes_no_repository(upload, hub, folder, tmp_path):
    for approved in ((), ("karstenskyt/another",)):
        got = upload(approved)
        assert hub.commits == hub.made == [] and not (tmp_path / "uploaded_tracking.json").exists()
        size = sum(len(data) for data in _taken(folder).values())
        assert got == {"repo": REPO, "run_commit": COMMIT, "would_upload": 10, "would_leave": [], "bytes": size}


_WRONG = {
    "no frames": lambda f: (f / "shards").rename(f / "other"),
    "unclean tree": lambda f: _change(f / "manifest_all.json", run_tree_dirty=True),
    "two generations": lambda f: _write(f / "shards/g2/idsse__1.parquet", b"x"),
    "another list than the manifest": lambda f: _change(f / "manifest_all.json", stems_sha256=stems_sha256(["a__1"])),
    "a match of another commit": lambda f: _change(f / "_home/idsse__1.json", run_commit="d" * 40),
    "frames with no home team": lambda f: _write(f / "home_teams.json", {"game idsse__1": "h"}),
    "a home team with no frames": lambda f: _change(f / "home_teams.json", more="h"),
    "frames with no actions": lambda f: (f / "_actions/idsse__1.parquet").unlink(),
    "actions with no frames": lambda f: _write(f / "_actions/idsse__9.parquet", b"x"),
    "no keeper input of a skillcorner match": lambda f: (f / "_corner_gk/skillcorner__2.parquet").unlink(),
    "no keeper input of a statsbomb match": lambda f: (f / "_corner_gk/statsbomb__3.parquet").unlink(),
    "no season": lambda f: _write(f / "seasons.json", {"idsse__1": ["c", "s"], "skillcorner__2": ["c", "s"]}),
    "keeper inputs with no record": lambda f: (f / CORNER_GK_RECORD).unlink(),
    "keeper inputs of another commit": lambda f: _change(f / CORNER_GK_RECORD, run_commit="d" * 40),
    "keeper inputs of an unclean tree": lambda f: _change(f / CORNER_GK_RECORD, run_tree_dirty=True),
    "keeper inputs of another list": lambda f: _change(f / CORNER_GK_RECORD, stems_sha256=stems_sha256(["a__1"])),
}


@pytest.mark.parametrize("state", _WRONG)
def test_a_wrong_folder_is_refused(upload, hub, folder, state):
    _WRONG[state](folder)
    with pytest.raises(SystemExit):
        upload()
    assert hub.calls == []  # before the first call


@pytest.mark.parametrize(
    "name, says",
    [
        ("manifest_all.json", "last pass has not ended: start the writer again"),
        ("home_teams.json", "not true: the home teams are those of the frames$"),
        ("seasons.json", "not true: each match has its season$"),
    ],
)
def test_the_refusal_of_a_folder_with_a_missing_file_says_what_to_do(upload, hub, folder, name, says):
    (folder / name).unlink()
    with pytest.raises(SystemExit, match=says):
        upload()
    assert hub.calls == []


def test_a_repository_that_is_not_private_is_refused(upload, hub):
    hub.add({})
    hub.private = False
    with pytest.raises(ValueError, match="must be private"):
        upload()
    assert len(hub.commits) == 1


_OLD, _OTHER = {"old.json": b"1"}, "e" * 40


@pytest.mark.parametrize(
    "files, title, in_lock, ok",
    [
        pytest.param(_OLD, "by hand", "the head", True, id="the head of the lock"),
        pytest.param({}, "", None, True, id="empty, no lock entry"),
        pytest.param(None, "", None, True, id="no repository, no lock entry"),
        pytest.param({".gitattributes": b"1"}, "", None, True, id="only .gitattributes, no lock entry"),
        pytest.param(_OLD, "store tracking: " + "a" * 64, _OTHER, True, id="a head with a hash of the record"),
        pytest.param(_OLD, "store tracking: " + "b" * 64, _OTHER, False, id="a head with a hash that no record names"),
        pytest.param({}, "", _OTHER, False, id="empty, with a lock entry"),
        pytest.param(None, "", _OTHER, False, id="no repository, with a lock entry"),
        pytest.param(_OLD, "by hand", _OTHER, False, id="another head"),
        pytest.param(_OLD, "by hand", None, False, id="files, no lock entry"),
    ],
)
def test_a_try_starts_from_these_states_alone(upload, hub, tmp_path, files, title, in_lock, ok):
    head = hub.add(files, title).oid if files is not None else None
    if in_lock:
        _write(tmp_path / "lock.json", {"tracking": {"revision": head if in_lock == "the head" else in_lock}})
    _write(tmp_path / "uploaded_tracking.json", [{"list_sha256": "a" * 64}])
    before = len(hub.commits)
    if ok:
        assert upload()["unequal"] == []
    else:
        with pytest.raises(SystemExit, match="starts from"):
            upload()
        assert len(hub.commits) == before and hub.made == []


def test_the_first_upload_makes_a_private_repository(upload, hub, folder):
    got = upload()
    assert hub.made == [(REPO, "dataset", True)]
    assert hub.files == {".gitattributes": b"*.parquet filter=lfs", **_taken(folder)}  # and it is no file too many
    assert got["revision"] == hub.commits[-1].oid and got["unequal"] == []
    assert got["files"] == {name: hashlib.sha256(data).hexdigest() for name, data in _taken(folder).items()}


def test_working_files_stay_behind(upload, hub):
    upload()
    assert sorted(name for name in hub.files if name.endswith(".json")) == ["home_teams.json", "seasons.json"]
    assert {name.split("/")[0] for name in hub.files if "/" in name} == {"shards", "_actions", "_corner_gk"}
    assert not [name for name in hub.files if name.endswith((".sha256", ".checksummed"))]


def test_one_commit_holds_everything_and_names_the_head_that_was_checked(upload, hub, tmp_path):
    head = hub.add({}).oid
    got = upload()
    assert [c.parent for c in hub.commits[1:]] == [head] == [got["before"]]
    (last,) = _tries(tmp_path)
    assert hub.commits[-1].title == f"store tracking: {last['list_sha256']}"
    assert (last["repo"], last["run_commit"], last["generation"]) == (REPO, COMMIT, "g1")
    assert last["files"] == got["files"] and last["revision"] == got["revision"]


def test_a_head_that_is_not_the_commit_of_this_try_is_an_error(upload, hub, tmp_path):
    hub.broken["after the commit"] = lambda: hub.add({**hub.files, "theirs.json": b"1"}, "another writer")
    with pytest.raises(SystemExit, match="another writer"):
        upload()
    assert "revision" not in _tries(tmp_path)[-1]


def test_a_commit_that_the_hub_refuses_leaves_the_head_and_the_next_try_starts(upload, hub):
    hub.broken["create_commit"] = _boom
    with pytest.raises(ConnectionError):
        upload()
    assert set(hub.files) == {".gitattributes"}
    assert upload()["unequal"] == [] and len(hub.made) == 1


def _stop_after_the_commit(hub):
    hub.broken["after the commit"] = lambda: hub.broken.update(list_repo_tree=_boom)


def test_a_stop_after_the_commit_leaves_a_state_for_the_next_try(upload, hub, tmp_path):
    _stop_after_the_commit(hub)
    with pytest.raises(ConnectionError):
        upload()
    n = len(hub.commits)
    assert upload()["unequal"] == [] and len(hub.commits) == n  # everything was there
    assert ["revision" in one for one in _tries(tmp_path)] == [False, True]


def test_two_stops_with_two_folders_leave_a_state_for_the_next_try(upload, hub, folder, tmp_path):
    """The head comes from the first try, and the last try in the record is the second one."""
    _stop_after_the_commit(hub)
    with pytest.raises(ConnectionError):
        upload()
    _stage(folder, text="v2")
    hub.broken["create_commit"] = _boom
    with pytest.raises(ConnectionError):
        upload()
    assert upload()["unequal"] == []
    assert hub.files["shards/g1/idsse__1.parquet"] == b"frames idsse__1 v2" and len(_tries(tmp_path)) == 3


def _lock_the_head(hub, tmp_path):
    _write(tmp_path / "lock.json", {"tracking": {"revision": hub.commits[-1].oid}})


def test_a_second_staging_with_one_match_more_leaves_one_generation_and_record_takes_it(
    upload, hub, tmp_path, monkeypatch
):
    upload()
    _lock_the_head(hub, tmp_path)
    upload(out=_stage(tmp_path / "second", (*MATCHES, "idsse__4"), generation="g2"))
    assert {name.split("/")[1] for name in hub.files if name.startswith("shards/")} == {"g2"}
    monkeypatch.setattr(D, "_source_provider", lambda _fs, _path: "sportec")
    monkeypatch.setattr(D, "measure_id_kinds", lambda *_a, **_k: {})
    monkeypatch.setattr(hub, "dataset_info", lambda _repo, revision=None: SimpleNamespace(sha="f" * 40, private=True))
    policy = SimpleNamespace(public_ids=lambda _units: {}, check_provenance=lambda *_a: None)
    entry = D.record("tracking", policy=policy, api=hub, fs=object(), lock_path=tmp_path / "lock.json")
    assert (entry["generation"], entry["n_units"]) == ("g2", 4)


def test_the_files_of_a_match_that_left_are_named_first_and_then_gone(upload, hub, tmp_path):
    upload()
    _lock_the_head(hub, tmp_path)
    fewer = _stage(tmp_path / "second", MATCHES[:2])
    gone = ["_actions/statsbomb__3.parquet", "_corner_gk/statsbomb__3.parquet", "shards/g1/statsbomb__3.parquet"]
    assert upload((), fewer)["would_leave"] == gone and set(gone) < set(hub.files)
    assert upload(out=fewer)["unequal"] == [] and not set(gone) & set(hub.files)


def test_a_file_at_the_root_that_the_folder_does_not_hold_goes_out(upload, hub, tmp_path):
    hub.add({".gitattributes": b"1", "notes.md": b"1"})
    _lock_the_head(hub, tmp_path)
    assert upload(())["would_leave"] == ["notes.md"]
    upload()
    assert "notes.md" not in hub.files and ".gitattributes" in hub.files


def test_a_file_on_the_hub_that_the_folder_does_not_hold_is_an_error(upload, hub):
    hub.broken["after the commit"] = lambda: hub.files.update({"kept.json": b"1"})
    assert upload()["unequal"] == ["kept.json"]


@pytest.mark.parametrize("wrong", ["seasons.json", "shards/g1/idsse__1.parquet"])  # a small file and a large one
def test_an_unequal_hash_is_an_error_and_the_next_try_may_start(upload, hub, tmp_path, wrong):
    hub.broken["after the commit"] = lambda: hub.files.update({wrong: b"other bytes"})
    assert upload()["unequal"] == [wrong] == _tries(tmp_path)[-1]["unequal"]
    assert upload()["unequal"] == []


@pytest.mark.parametrize("unequal, code", [([], 0), (["seasons.json"], 1)])
def test_the_command_ends_with_an_error_when_a_file_is_unequal(monkeypatch, capsys, tmp_path, unequal, code):
    from scripts.hf_jobs import __main__ as entry
    from scripts.hf_jobs.hub_client import HUB_TIMEOUT

    monkeypatch.setitem(HUB_TIMEOUT, "read", 60.0)
    seen = {}

    def fake(name, folder, *, approved, api):
        seen.update(name=name, folder=folder, approved=approved, read=HUB_TIMEOUT["read"])
        return {"repo": REPO, "files": {"a": "1"}, "unequal": unequal}

    monkeypatch.setattr(stage, "upload_store", fake)
    monkeypatch.setattr("scripts.hf_jobs.hub_client.install_timeouts", lambda: None)
    command = ["datasets", "upload", "tracking", "--from", str(tmp_path)]
    assert entry.main([*command, "--i-have-owner-approval", REPO]) == code
    assert seen == {"name": "tracking", "folder": tmp_path, "approved": [REPO], "read": 900.0}
    assert json.loads(capsys.readouterr().out) == {"repo": REPO, "files": 1, "unequal": unequal}
    assert entry.main(command) == code and seen["approved"] == []
