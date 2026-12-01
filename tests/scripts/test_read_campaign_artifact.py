"""The campaign-artifact read kind (refit 4.144.0; spec 12 step 8).

An HF research re-run reads the release campaign's models from that campaign's private bucket: a job declares each
artifact (``[[job.campaign_inputs]]``: bucket, run key, path, sha256); the launcher mounts each source bucket
read-only and hands the declarations to the job (`CAMPAIGN_INPUTS_ENV`); `read_campaign_artifact` reads a declared
artifact through the dataset read gate, checks its sha256 and returns a local copy; the declarations key every stage
token. Fakes only (no network)."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import tempfile

import pytest

from scripts import _driver_sources as D
from scripts._stages import Pipeline, Stage, compute_tokens

_BYTES = b'{"model": 1}'
_SHA = hashlib.sha256(_BYTES).hexdigest()


def _declare(monkeypatch, tmp_path, *, sha256: str = _SHA) -> pathlib.Path:
    root = tmp_path / "campaign_inputs" / "b0"
    (root / "rk1" / "model").mkdir(parents=True)
    (root / "rk1" / "model" / "metadata.json").write_bytes(_BYTES)
    decl = [{"run_key": "rk1", "path": "model/metadata.json", "sha256": sha256, "root": str(root)}]
    monkeypatch.setenv(D.CAMPAIGN_INPUTS_ENV, json.dumps(decl))
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))
    return root


def test_reads_the_declared_artifact(monkeypatch, tmp_path):
    _declare(monkeypatch, tmp_path)
    local = D.read_campaign_artifact("rk1", "model/metadata.json", sha256=_SHA)
    assert local.read_bytes() == _BYTES
    assert local.name == "metadata.json"


def test_sha256_mismatch_raises(monkeypatch, tmp_path):
    _declare(monkeypatch, tmp_path, sha256="0" * 64)
    with pytest.raises(D.ArtifactIntegrityError, match="sha256"):
        D.read_campaign_artifact("rk1", "model/metadata.json", sha256="0" * 64)


# ---- one local copy for every worker of a job (the full-corpus validate_team_coordination run) -----------------------


def _local_tmp(monkeypatch, tmp_path) -> None:
    (tmp_path / "local").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "local"))


def _spy_writes(monkeypatch) -> list[pathlib.Path]:
    """Every path a ``Path.write_bytes`` wrote, in call order."""
    written, real = [], pathlib.Path.write_bytes
    monkeypatch.setattr(pathlib.Path, "write_bytes", lambda self, data: written.append(self) or real(self, data))
    return written


def test_the_local_copy_is_never_written_in_place(monkeypatch, tmp_path):
    """The workers of one job copy the same declared artifact to ONE local path, and every unit of a pass may ask
    again. A reader in another worker must see the whole file at any moment, so the copy is written beside its place
    and moved in, never opened for writing in place. The full-corpus validate_team_coordination run met the race with 16
    workers: one of 966 units read an empty calibration.json (JSONDecodeError)."""
    _declare(monkeypatch, tmp_path)
    _local_tmp(monkeypatch, tmp_path)
    written = _spy_writes(monkeypatch)
    local = D.read_campaign_artifact("rk1", "model/metadata.json", sha256=_SHA)
    assert local.read_bytes() == _BYTES
    assert len(written) == 1 and written[0] != local and written[0].parent == local.parent
    assert not written[0].exists()  # moved in: nothing is left beside the copy


def test_a_local_copy_that_holds_the_artifact_is_left_alone(monkeypatch, tmp_path):
    """The next unit, or another worker, finds the local copy with the declared bytes: no write and no move."""
    _declare(monkeypatch, tmp_path)
    _local_tmp(monkeypatch, tmp_path)
    first = D.read_campaign_artifact("rk1", "model/metadata.json", sha256=_SHA)
    written, moved, real = _spy_writes(monkeypatch), [], os.replace
    monkeypatch.setattr(os, "replace", lambda *a, **kw: moved.append(a) or real(*a, **kw))
    assert D.read_campaign_artifact("rk1", "model/metadata.json", sha256=_SHA) == first
    assert written == [] and moved == [] and first.read_bytes() == _BYTES


def test_a_local_copy_with_other_bytes_is_replaced(monkeypatch, tmp_path):
    """A local copy that holds other bytes (an earlier run under the same key, a damaged file) is no copy of the
    declared artifact: it is replaced."""
    _declare(monkeypatch, tmp_path)
    _local_tmp(monkeypatch, tmp_path)
    local = D.read_campaign_artifact("rk1", "model/metadata.json", sha256=_SHA)
    local.write_bytes(b"other bytes")
    assert D.read_campaign_artifact("rk1", "model/metadata.json", sha256=_SHA).read_bytes() == _BYTES


@pytest.mark.parametrize(
    ("run_key", "path", "sha"),
    [("rk2", "model/metadata.json", _SHA), ("rk1", "model/other.json", _SHA), ("rk1", "model/metadata.json", "1" * 64)],
)
def test_undeclared_artifact_is_refused(monkeypatch, tmp_path, run_key, path, sha):
    _declare(monkeypatch, tmp_path)
    with pytest.raises(D.UndeclaredCampaignArtifactError):
        D.read_campaign_artifact(run_key, path, sha256=sha)


# ---- an artifact that a DECLARED artifact names (refit 4.144.0, the HF move: the first dump's index) -----------------

_FRAMES = b"frames-of-one-match"
_FRAMES_SHA = hashlib.sha256(_FRAMES).hexdigest()


def _declare_index(monkeypatch, tmp_path) -> dict:
    """A declared index (``dump.json``) of run ``rk1`` and, in the same run, a file the index names."""
    root = _declare(monkeypatch, tmp_path)
    (root / "rk1" / "dump" / "frames").mkdir(parents=True)
    (root / "rk1" / "dump" / "frames" / "idsse__1.parquet").write_bytes(_FRAMES)
    import os

    return json.loads(os.environ[D.CAMPAIGN_INPUTS_ENV])[0]


def test_reads_an_artifact_that_a_declared_index_names(monkeypatch, tmp_path):
    """A dump keeps each match's frames in its run's store and declares only its index: the frames are read from
    the SAME run of the SAME bucket, with the sha256 the index gives."""
    index = _declare_index(monkeypatch, tmp_path)
    local = D.read_indexed_campaign_artifact(index, "dump/frames/idsse__1.parquet", sha256=_FRAMES_SHA)
    assert local.read_bytes() == _FRAMES and local.name == "idsse__1.parquet"


def test_an_indexed_artifact_with_other_bytes_is_refused(monkeypatch, tmp_path):
    index = _declare_index(monkeypatch, tmp_path)
    with pytest.raises(D.ArtifactIntegrityError, match="sha256"):
        D.read_indexed_campaign_artifact(index, "dump/frames/idsse__1.parquet", sha256="0" * 64)


def test_an_index_the_job_did_not_declare_is_refused(monkeypatch, tmp_path):
    index = _declare_index(monkeypatch, tmp_path)
    for forged in ({**index, "run_key": "rk2"}, {**index, "sha256": "1" * 64}, {**index, "path": "other.json"}):
        with pytest.raises(D.UndeclaredCampaignArtifactError):
            D.read_indexed_campaign_artifact(forged, "dump/frames/idsse__1.parquet", sha256=_FRAMES_SHA)


@pytest.mark.parametrize("escape", ["../rk2/secret.parquet", "/etc/passwd", "dump/../../rk2/x.parquet"])
def test_an_indexed_path_cannot_leave_the_run(monkeypatch, tmp_path, escape):
    index = _declare_index(monkeypatch, tmp_path)
    with pytest.raises(D.UndeclaredCampaignArtifactError, match="leaves the run"):
        D.read_indexed_campaign_artifact(index, escape, sha256=_FRAMES_SHA)


# ---- the declared files of ONE upstream run (refit 4.144.0, the HF move: a table and its manifest) -------------------


def _declare_run(monkeypatch, tmp_path, files: dict[str, str]) -> None:
    """Declare ``{run_key/path: text}`` as the job's campaign inputs."""
    root = tmp_path / "campaign_inputs" / "b0"
    decl = []
    for rel, text in files.items():
        run_key, _, path = rel.partition("/")
        (root / run_key / path).parent.mkdir(parents=True, exist_ok=True)
        (root / run_key / path).write_bytes(text.encode())
        sha = hashlib.sha256(text.encode()).hexdigest()
        decl.append({"run_key": run_key, "path": path, "sha256": sha, "root": str(root)})
    monkeypatch.setenv(D.CAMPAIGN_INPUTS_ENV, json.dumps(decl))
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))


def test_declared_run_files_gives_the_files_of_one_run(monkeypatch, tmp_path):
    _declare_run(monkeypatch, tmp_path, {"rk1/report/table.parquet": "T", "rk1/report/manifest.json": "M"})
    files = D.declared_run_files(("table.parquet", "manifest.json"), producer="build_x")
    assert {n: p.read_text() for n, p in files.items()} == {"table.parquet": "T", "manifest.json": "M"}


@pytest.mark.parametrize(
    "files",
    [
        {"rk1/report/table.parquet": "T"},  # the table without its manifest
        {"rk1/report/table.parquet": "T", "rk2/report/manifest.json": "M"},  # two runs
        {"rk1/report/table.parquet": "T", "rk1/other/manifest.json": "M"},  # two folders of one run
        {"rk1/report/table.parquet": "T", "rk1/report/manifest.json": "M", "rk1/report/more.json": "X"},  # a third
    ],
)
def test_declared_run_files_refuses_any_other_declaration(monkeypatch, tmp_path, files):
    _declare_run(monkeypatch, tmp_path, files)
    with pytest.raises(ValueError, match=r"table.parquet and manifest.json of ONE build_x run"):
        D.declared_run_files(("table.parquet", "manifest.json"), producer="build_x")


def test_read_gate_covers_campaign_artifacts(monkeypatch, tmp_path):
    """A read through `read_campaign_artifact` is gated; a direct open of the mounted artifact is a violation, so
    the read audit (`tests/scripts/test_dataset_read_audit.py`) catches a read outside the read kind."""
    from tests.scripts.test_dataset_read_audit import _Audit, _install

    root = _declare(monkeypatch, tmp_path)
    audit = _Audit(root)
    _install(audit, monkeypatch)
    D.read_campaign_artifact("rk1", "model/metadata.json", sha256=_SHA)
    with open(root / "rk1" / "model" / "metadata.json", "rb") as fh:  # DIRECT
        fh.read()
    monkeypatch.undo()
    assert audit.reads[None] == {"rk1/model/metadata.json"}  # the gated read
    assert [v[2] for v in audit.violations] == ["rk1/model/metadata.json"]  # the direct one


def _pipeline() -> Pipeline:
    return Pipeline(
        name="toy",
        module="tests.scripts.test_read_campaign_artifact",
        params=(),
        stages=(Stage(name="only", units=lambda ctx: ["only"], work=lambda k, ctx: 0),),
    )


def test_campaign_inputs_change_the_token():
    decl = [{"run_key": "rk1", "path": "model/metadata.json", "sha256": _SHA}]
    other = [{"run_key": "rk1", "path": "model/metadata.json", "sha256": "1" * 64}]
    _, base = compute_tokens(_pipeline(), {}, "c" * 40, None)
    _, none = compute_tokens(_pipeline(), {}, "c" * 40, None, campaign_inputs=())
    _, one = compute_tokens(_pipeline(), {}, "c" * 40, None, campaign_inputs=decl)
    _, two = compute_tokens(_pipeline(), {}, "c" * 40, None, campaign_inputs=other)
    assert base == none  # no declaration: every existing token is unchanged
    assert one["only"] != base["only"] and one["only"] != two["only"]


def _with_inputs(tmp_path, body: str) -> pathlib.Path:
    """cycle1.toml with a ``[[jobs.campaign_inputs]]`` table: its last job is pass_completion, so a sub-table
    appended at the end is that job's own."""
    text = pathlib.Path("scripts/hf_jobs/campaigns/cycle1.toml").read_text(encoding="utf-8")
    p = tmp_path / "c.toml"
    p.write_text(text.rstrip("\n") + "\n\n[[jobs.campaign_inputs]]\n" + body, encoding="utf-8")
    return p


_FIELDS = {
    "bucket": '"karstenskyt/hf-refit-release"',
    "run_key": '"rel-1111111-ghost_gk-owner"',
    "path": '"fit/model.json"',
    "sha256": f'"{_SHA}"',
}


def test_a_job_declares_its_campaign_inputs_and_the_launch_mounts_them(tmp_path):
    from scripts.hf_jobs import campaign as C
    from scripts.hf_jobs import launch as L
    from tests.scripts.hf_jobs.test_launch_typed import _spec

    p = _with_inputs(tmp_path, "".join(f"{k} = {v}\n" for k, v in _FIELDS.items()))
    job = next(j for j in C.load_campaign(p).jobs if j.job == "pass_completion")
    assert job.campaign_inputs == (
        C.CampaignInput("karstenskyt/hf-refit-release", "rel-1111111-ghost_gk-owner", "fit/model.json", _SHA),
    )
    spec = _spec(campaign_inputs=job.campaign_inputs)
    decl = json.loads(L.job_env(spec)[D.CAMPAIGN_INPUTS_ENV])
    assert [(d["run_key"], d["path"], d["sha256"]) for d in decl] == [
        ("rel-1111111-ghost_gk-owner", "fit/model.json", _SHA)
    ]
    vols = [v for v in L.volumes_for(spec) if v.type == "bucket" and v.read_only]
    assert [(v.source, v.mount_path) for v in vols] == [("karstenskyt/hf-refit-release", decl[0]["root"])]


@pytest.mark.parametrize("bad", ['sha256 = "abc"', 'path = "../escape.json"'])
def test_a_bad_campaign_input_declaration_refuses(tmp_path, bad):
    from scripts.hf_jobs import campaign as C

    key, value = bad.split(" = ", 1)
    fields = {**_FIELDS, key: value}
    with pytest.raises(ValueError, match="campaign_inputs"):
        C.load_campaign(_with_inputs(tmp_path, "".join(f"{k} = {v}\n" for k, v in fields.items())))


def test_read_plan_hands_the_declarations_to_the_plan():
    """The controller's ``--plan`` computes the stage tokens the job computes, so it must see the same campaign
    inputs (the token keys on them)."""
    import types

    from scripts.hf_jobs import campaign as C

    inp = C.CampaignInput("karstenskyt/hf-refit-release", "rel-1111111-ghost_gk-owner", "fit/model.json", _SHA)
    inst = C.Instance("pass_completion", "public", "default", "scripts.x", (), (), "rk", campaign_inputs=(inp,))
    seen = {}

    def run(argv, **kw):
        seen.update(kw["env"])
        return types.SimpleNamespace(returncode=0, stdout="{}", stderr="")

    C.read_plan(inst, bucket="silly-kicks/hf-refit-scratch", run=run)
    decl = json.loads(seen[D.CAMPAIGN_INPUTS_ENV])
    assert [(d["run_key"], d["path"], d["sha256"]) for d in decl] == [
        ("rel-1111111-ghost_gk-owner", "fit/model.json", _SHA)
    ]
