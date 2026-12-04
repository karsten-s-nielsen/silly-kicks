"""The ``raw_files`` dataset kind (refit 4.144.0): the private ``raw_provider`` dataset of raw
provider files, read by the moved raw readers on HF.

The staging (`scripts/stage_raw_provider.py`) writes ``<provider>/<match>/<file>`` beside one file table per match
(``shards/<gen>/<provider>__<match>.parquet``). `datasets record` lists each unit's files from the Hub listing (no
download), and `_driver_sources.staged_raw_refs` gives one ref per match whose ``files`` are exactly those files, so a
job reads (and a download job fetches) only them. A driver job can mount a third dataset (``pool_dataset``)."""

from __future__ import annotations

import json
import pathlib
import types

import pandas as pd
import pytest

from scripts.hf_jobs import arm_policy
from scripts.hf_jobs import datasets as D

_BODY = """[datasets.raw]
repo = "silly-kicks/fx-raw"
kind = "raw_files"
access = "mount"
read_concurrency = 4
raw = "restricted"
provenance = "extended"
"""
_FILES = {
    "skillcorner__1874553": ("skillcorner_1874553_events.parquet", "skillcorner_1874553_tracking.parquet"),
    "skillcorner__1021404": ("skillcorner_1021404_events.parquet", "skillcorner_1021404_metadata.json"),
    "idsse__DFL-MAT-J03WMX": ("idsse_DFL-MAT-J03WMX_events.xml", "idsse_DFL-MAT-J03WMX_metadata.xml"),
}


class _Api:
    def dataset_info(self, repo, revision=None, **kw):
        return types.SimpleNamespace(sha="f" * 40, private=True)

    def list_repo_files(self, repo, repo_type=None, revision=None):
        out = ["manifest.json"]
        for stem, names in _FILES.items():
            provider, game = stem.split("__", 1)
            out += [f"shards/g/{stem}.parquet", *(f"{provider}/{game}/{n}" for n in names)]
        return out


def test_record_a_raw_files_dataset_lists_each_units_files(tmp_path, monkeypatch):
    p = tmp_path / "datasets.toml"
    p.write_text(_BODY, encoding="utf-8")
    monkeypatch.setattr(D, "DECLARED", p)

    def _no_parquet(*a, **k):
        raise AssertionError("a raw_files record reads no parquet footer")

    monkeypatch.setattr(D, "_source_provider", _no_parquet)
    monkeypatch.setattr(D, "measure_id_kinds", _no_parquet)
    entry = D.record("raw", policy=arm_policy, api=_Api(), fs=object(), lock_path=tmp_path / "lock.json")
    assert entry["kind"] == "raw_files" and entry["generation"] == "g" and entry["n_units"] == 3
    units = {u["stem"]: u for u in entry["units"]}
    assert units["idsse__DFL-MAT-J03WMX"]["source_provider"] == "sportec"  # the converter name, as flat_tc3 records it
    assert units["skillcorner__1874553"]["source_provider"] == "skillcorner"
    assert {s: tuple(u["files"]) for s, u in units.items()} == {s: tuple(sorted(n)) for s, n in _FILES.items()}
    assert "provider_id_kinds" not in entry
    assert set(json.loads((tmp_path / "lock.json").read_text(encoding="utf-8"))) == {"raw"}


def _local_raw(root: pathlib.Path) -> None:
    for stem, names in _FILES.items():
        provider, game = stem.split("__", 1)
        (root / "shards" / "g").mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"file": list(names)}).to_parquet(root / "shards" / "g" / f"{stem}.parquet")
        for n in names:
            (root / provider / game).mkdir(parents=True, exist_ok=True)
            (root / provider / game / n).write_bytes(b"x")
        (root / provider / game / "unlisted.txt").write_bytes(b"not staged")  # a stray file is never a unit file


def test_staged_raw_refs_from_a_local_tree(tmp_path):
    from scripts._driver_sources import staged_raw_refs

    _local_raw(tmp_path / "raw")
    refs = staged_raw_refs(tmp_path, "raw", provider="skillcorner")
    assert [r.key for r in refs] == [("skillcorner", "1021404"), ("skillcorner", "1874553")]
    assert refs[1].files == (
        "skillcorner/1874553/skillcorner_1874553_events.parquet",
        "skillcorner/1874553/skillcorner_1874553_tracking.parquet",
    )
    assert {r.provider for r in staged_raw_refs(tmp_path, "raw")} == {"skillcorner", "idsse"}


def test_staged_raw_refs_from_the_lock(tmp_path, monkeypatch):
    from scripts import _driver_sources as S

    rec = {
        "kind": "raw_files",
        "generation": "g",
        "units": [
            {"stem": "idsse__X", "source_provider": "sportec", "game": "X", "files": ["idsse_X_events.xml"]},
        ],
    }
    monkeypatch.setattr(S, "_lock_units", lambda name: rec)
    (r,) = S.staged_raw_refs(tmp_path, "raw")
    assert (r.provider, r.game, r.source_provider, r.files) == (
        "idsse",
        "X",
        "sportec",
        ("idsse/X/idsse_X_events.xml",),
    )


def test_a_driver_job_mounts_a_third_dataset(tmp_path):
    from scripts.hf_jobs import campaign as C

    text = pathlib.Path("scripts/hf_jobs/campaigns/cycle1.toml").read_text(encoding="utf-8")
    text += (
        '\n[[jobs]]\njob = "build_corner_routines"\ntier = "owner"\ndataset = "xshot187"\nvariants = ["default"]\n'
        'probe_dataset = "tc3"\npool_dataset = "sb360"\n'
    )
    f = tmp_path / "c.toml"
    f.write_text(text, encoding="utf-8")
    inst = next(i for i in C.instances(C.load_campaign(f), "0" * 40) if i.job == "build_corner_routines")
    args = list(inst.args)
    assert args[args.index("--dataset") + 1] == "xshot187"
    assert args[args.index("--probe-dataset") + 1] == "tc3"
    assert args[args.index("--pool-dataset") + 1] == "sb360"
    assert {m.name for m in inst.datasets} >= {"xshot187", "tc3", "sb360"}


@pytest.mark.parametrize("missing", ["shards"])
def test_staged_raw_refs_refuses_a_tree_without_one_generation(tmp_path, missing):
    from scripts._driver_sources import staged_raw_refs

    (tmp_path / "raw" / "skillcorner" / "1").mkdir(parents=True)
    with pytest.raises((ValueError, FileNotFoundError)):
        staged_raw_refs(tmp_path, "raw")


def test_raw_reads_go_through_the_read_gate(tmp_path, monkeypatch):
    """A raw file (XML, JSON) and a parquet table with nested columns are read whole under the read gate."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from scripts import _dataset_reads
    from scripts._driver_sources import read_dataset_bytes, read_dataset_table

    seen: list[str] = []
    real = _dataset_reads.read_bytes
    monkeypatch.setattr(_dataset_reads, "read_bytes", lambda p: seen.append(pathlib.Path(p).name) or real(p))
    (tmp_path / "m.xml").write_bytes(b"<a/>")
    ball = pa.array([{"x": 1.0, "y": 2.0, "is_detected": True}])
    pq.write_table(pa.table({"frame": [7], "ball_data": ball, "other": ["z"]}), tmp_path / "t.parquet")
    assert read_dataset_bytes(tmp_path / "m.xml") == b"<a/>"
    t = read_dataset_table(tmp_path / "t.parquet", columns=["frame", "ball_data"])
    assert t.column_names == ["frame", "ball_data"] and t["ball_data"].combine_chunks().field("x").to_pylist() == [1.0]
    assert seen == ["m.xml", "t.parquet"]


def _campaign_with(tmp_path, job: str, extra: str = "") -> pathlib.Path:
    text = pathlib.Path("scripts/hf_jobs/campaigns/cycle1.toml").read_text(encoding="utf-8")
    text += f'\n[[jobs]]\njob = "{job}"\ntier = "owner"\nvariants = ["default"]\n{extra}'
    f = tmp_path / "c.toml"
    f.write_text(text, encoding="utf-8")
    return f


def test_a_driver_job_without_a_dataset_mounts_none(tmp_path):
    """A check that reads only a declared campaign input (penalty_wait_check reads sc_penalty_check's
    table) names no dataset: no --dataset argument and no mount."""
    from scripts.hf_jobs import campaign as C

    inst = next(i for i in C.instances(C.load_campaign(_campaign_with(tmp_path, "build_corner_routines")), "0" * 40)
                if i.job == "build_corner_routines")  # fmt: skip
    assert "--dataset" not in inst.args and inst.datasets == ()


def test_a_trainer_job_without_a_dataset_refuses(tmp_path):
    from scripts.hf_jobs import campaign as C

    with pytest.raises(ValueError, match="names no dataset"):
        C.instances(C.load_campaign(_campaign_with(tmp_path, "win_probability")), "0" * 40)


def test_a_local_copy_for_a_path_only_parser(tmp_path, monkeypatch):
    """A parser that takes a path (the DFL XML parsers) reads a whole-file gated copy, never the mounted file."""
    from scripts import _dataset_reads
    from scripts._driver_sources import local_dataset_copy

    seen: list[str] = []
    real = _dataset_reads.read_bytes
    monkeypatch.setattr(_dataset_reads, "read_bytes", lambda p: seen.append(pathlib.Path(p).name) or real(p))
    src = tmp_path / "mount" / "idsse" / "X" / "idsse_X_events.xml"
    src.parent.mkdir(parents=True)
    src.write_bytes(b"<Event/>")
    local = local_dataset_copy(src)
    assert local != src and local.read_bytes() == b"<Event/>" and local.name == src.name and seen == [src.name]
