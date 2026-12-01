"""The data-test source seam (`tests/_staged_source.py`; refit 4.144.0, owner ruling 72).

An e2e test that needs real matches asks the seam. In the data-test job (``SILLY_KICKS_STAGED_DATA_ROOT`` set) the
seam reads the staged datasets under their canonical names; elsewhere it is the pining loader, as before. These tests
stage toy datasets under a root and check that each seam function reads them, and that without a root each one is the
pining loader's own call."""

from __future__ import annotations

import shutil

import pandas as pd
import pytest

from tests import _staged_source as S


@pytest.fixture()
def root(tmp_path, monkeypatch):
    """A staged root with a toy tracking corpus (2 Gradient Sports + 2 idsse games), the SB360 slice and the raw toy."""
    from scripts._toy_corpora import _g1_dump_toy, _sb360_fixture_toy, build_flat_corpus, stage_homes

    data = tmp_path / "data"
    stage_homes(build_flat_corpus(data / S.TRACKING, n_games=4, providers=("gradientsports", "idsse")))
    _sb360_fixture_toy(tmp_path / "sb")
    shutil.move(str(tmp_path / "sb" / "toysb"), str(data / S.SB360))
    _g1_dump_toy(tmp_path / "raw")
    shutil.move(str(tmp_path / "raw" / "toyg1raw"), str(data / S.RAW))
    monkeypatch.setenv(S.ROOT_ENV, str(data))
    return data


def test_with_a_root_load_matches_reads_the_staged_tracking_corpus(root):
    rows = list(S.load_matches(providers=["gradientsports"]))
    assert len(rows) == 2 and {r[0] for r in rows} == {"gradientsports"}
    _provider, match_id, actions, frames, home = rows[0]
    assert len(actions) and len(frames) and home is not None and isinstance(match_id, str)
    one = list(S.load_matches(providers=["gradientsports", "idsse"], max_per_provider=1))
    assert [r[0] for r in one] == ["gradientsports", "idsse"]  # the first per provider, in stem order
    picked = list(S.load_matches(providers=["idsse"], match_ids={"idsse": [rows[0][1]]}))
    assert picked == []  # a Gradient Sports id names no idsse match
    capped = next(iter(S.load_matches(providers=["gradientsports"], tracking_limit=3)))[3]
    assert capped["frame_id"].nunique() <= 3


def test_with_a_root_load_match_reads_one_staged_match(root):
    first = next(iter(S.load_matches(providers=["idsse"])))
    m = S.load_match("idsse", first[1])
    assert (m.provider, m.match_id) == ("idsse", first[1])
    assert m.frames is not None
    pd.testing.assert_frame_equal(m.frames, first[3])
    with pytest.raises(LookupError, match="no staged"):
        S.load_match("idsse", "not-a-match")


def test_with_a_root_load_statsbomb_matches_reads_the_staged_sb360_corpus(root):
    rows = list(S.load_statsbomb_matches(max_matches=5))
    assert [r[:2] for r in rows] == [("statsbomb", "3893795")]
    _p, _m, actions, frames, _home, area = rows[0]
    assert len(actions) and len(frames) and area is not None and len(area)


def test_with_a_root_raw_files_gives_the_staged_raw_paths(root):
    staged = S.raw_files("idsse", roles=("events", "metadata", "tracking"))
    assert staged is not None
    match_id, paths = staged
    assert match_id == "DFL-MAT-J03WMX" and set(paths) == {"events", "metadata", "tracking"}
    assert all(p.is_file() for p in paths.values())
    with pytest.raises(LookupError, match="no staged raw"):
        S.raw_files("idsse", match_id="DFL-MAT-NOTRACK", roles=("tracking",))


def test_without_a_root_each_function_is_the_pining_loaders_call(monkeypatch):
    import scripts._loader_pining as loader

    monkeypatch.delenv(S.ROOT_ENV, raising=False)
    seen = []
    monkeypatch.setattr(loader, "load_matches", lambda **kw: seen.append(("matches", kw)) or iter([("p", "1")]))
    monkeypatch.setattr(loader, "load_statsbomb_matches", lambda **kw: seen.append(("sb", kw)) or iter([("s", "2")]))
    assert list(S.load_matches(providers=["gradientsports"], max_per_provider=2)) == [("p", "1")]
    assert list(S.load_matches(providers=["skillcorner"], token="public")) == [("p", "1")]  # pining's public token
    assert list(S.load_statsbomb_matches(max_matches=3)) == [("s", "2")]
    common = {"match_ids": None, "tracking_limit": None}
    assert seen == [
        ("matches", {"providers": ["gradientsports"], "max_per_provider": 2, "token": None, **common}),
        ("matches", {"providers": ["skillcorner"], "max_per_provider": None, "token": "public", **common}),
        ("sb", {"max_matches": 3}),
    ]
    assert S.raw_files("idsse", roles=("events",)) is None  # no root: the test takes its own pining download


def test_raw_json_reads_the_staged_file_else_the_pining_download(tmp_path, monkeypatch):
    """One match's raw JSON file (owner rulings 72, 79): the staged raw file in the job, else pining's download."""
    import json

    import scripts._loader_pining as loader

    staged = tmp_path / "gradientsports_10502_events.json"
    staged.write_text(json.dumps([{"from": "staged"}]), encoding="utf-8")
    asked = []
    monkeypatch.setattr(S, "raw_files", lambda p, *, match_id=None, roles: asked.append((p, match_id, roles)) or (
        match_id, {roles[0]: staged}))  # fmt: skip
    assert S.raw_json("gradientsports", "10502", "events") == [{"from": "staged"}]
    assert asked == [("gradientsports", "10502", ("events",))]

    def _download(provider, match_id, key, token, base, dest):
        out = dest / f"{provider}_{match_id}_{key}.json"
        out.write_text(json.dumps([{"from": "pining", "token": token, "base": base}]), encoding="utf-8")
        return out

    monkeypatch.setattr(S, "raw_files", lambda *_a, **_k: None)  # no staged root
    monkeypatch.setattr(loader, "_download_to_temp", _download)
    monkeypatch.setattr(loader, "_resolve_token", lambda _t: "tok")
    monkeypatch.setattr(loader, "_base_url", lambda: "https://p")
    assert S.raw_json("gradientsports", "3853", "events") == [{"from": "pining", "token": "tok", "base": "https://p"}]


def test_the_skillcorner_sample_reads_the_staged_raw_files_else_the_local_folder(tmp_path, monkeypatch):
    """Owner ruling 79: a sample match's role files are the staged raw files in the job (a match without every role is
    no sample match there), else the local sample folder."""
    from tests import _skillcorner_sample as sample

    mid = sample.MATCH_IDS[0]
    staged = {"metadata": tmp_path / f"skillcorner_{mid}_metadata.json", "tracking": tmp_path / "t.parquet"}

    def _raw(provider, *, match_id=None, roles):
        if match_id != mid:
            raise LookupError(f"no staged raw {provider} match {match_id}")
        return match_id, {r: staged[r] for r in roles}

    monkeypatch.setenv(S.ROOT_ENV, str(tmp_path))
    monkeypatch.setattr(S, "raw_files", _raw)
    assert sample.sample_paths(mid, ("metadata", "tracking")) == staged
    assert sample.sample_matches(("metadata", "tracking")) == [mid]

    monkeypatch.delenv(S.ROOT_ENV)
    local = tmp_path / "local"
    (local / mid).mkdir(parents=True)
    (local / mid / f"{mid}_match.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(sample, "SAMPLE_DIR", local)
    assert sample.sample_paths(mid, ("metadata",)) == {"metadata": local / mid / f"{mid}_match.json"}
    assert sample.sample_paths(mid, ("metadata", "tracking")) is None  # no local tracking file
    assert sample.sample_matches(("metadata",)) == [mid]


def test_available_names_the_missing_source(monkeypatch):
    monkeypatch.delenv(S.ROOT_ENV, raising=False)
    monkeypatch.delenv("PINING_FOR_THE_DATA_TOKEN", raising=False)
    assert "SILLY_KICKS_STAGED_DATA_ROOT" in (S.unavailable() or "")
    monkeypatch.setenv("PINING_FOR_THE_DATA_TOKEN", "t")
    assert S.unavailable() is None
    monkeypatch.delenv("PINING_FOR_THE_DATA_TOKEN")
    monkeypatch.setenv(S.ROOT_ENV, "/x")
    assert S.unavailable() is None
