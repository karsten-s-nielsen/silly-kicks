"""The World Cup 2018 file and its script. Match 7584 stands for the 64: its raw file is committed."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import cast

import pandas as pd
import pytest
import tables

from scripts import build_worldcup_fixture as builder
from scripts._toy_corpora import build_open_data
from scripts.hf_jobs import datasets


@pytest.fixture
def cache(tmp_path: Path) -> Path:
    """The cache of the script, outside the repository, with match 7584 alone."""
    build_open_data(tmp_path, match_ids=("7584",), heavy_first=False)
    data = tmp_path / "data"
    (data / "manifest-43-3.json").write_bytes((data / "matches" / "43" / "106.json").read_bytes())
    return data


def _run(monkeypatch: pytest.MonkeyPatch, cache: Path, output: Path, *, pandas: str = "2.3.3") -> int:
    monkeypatch.setattr(pd, "__version__", pandas)
    monkeypatch.setattr("sys.argv", ["build", "--quiet", "--cache-dir", str(cache), "--output", str(output)])
    return builder.main()


def test_the_worldcup_file_holds_what_the_converter_gives(sb_worldcup_data: pd.HDFStore, cache: Path) -> None:
    match = json.loads((cache / "manifest-43-3.json").read_text(encoding="utf-8"))[0]
    _, made = builder._convert_match(match, cache, no_cache=False, verbose=False, quiet=True)
    stored = cast(pd.DataFrame, sb_worldcup_data["actions/game_7584"])
    # The committed raw file has the event ids of another open-data revision.
    pd.testing.assert_frame_equal(made.drop(columns="original_event_id"), stored.drop(columns="original_event_id"))


@pytest.mark.skipif(int(tables.hdf5_version.partition(".")[0]) > 1, reason="the script refuses HDF5 2")
def test_two_runs_write_the_same_bytes(monkeypatch: pytest.MonkeyPatch, cache: Path, tmp_path: Path) -> None:
    first, second = tmp_path / "first.h5", tmp_path / "second.h5"
    assert _run(monkeypatch, cache, first) == 0
    time.sleep(1.1)  # HDF5 stores a time in whole seconds
    assert _run(monkeypatch, cache, second) == 0
    assert first.read_bytes() == second.read_bytes()


def test_the_script_refuses_pandas_3(
    monkeypatch: pytest.MonkeyPatch, cache: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        _run(monkeypatch, cache, tmp_path / "never.h5", pandas="3.1.2")
    assert "run this script on pandas 2" in capsys.readouterr().err
    assert not (tmp_path / "never.h5").exists()


def test_the_script_refuses_hdf5_2(
    monkeypatch: pytest.MonkeyPatch, cache: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(tables, "hdf5_version", "2.2.0")
    with pytest.raises(SystemExit):
        _run(monkeypatch, cache, tmp_path / "never.h5")
    assert "run this script on HDF5 1" in capsys.readouterr().err
    assert not (tmp_path / "never.h5").exists()


def test_the_script_reads_the_open_data_revision_of_the_campaigns() -> None:
    assert builder._OPEN_DATA_REVISION == datasets.declared()["sb_open"].revision
    assert f"/{builder._OPEN_DATA_REVISION}/" in builder._MANIFEST_URL


def test_the_script_reads_a_stored_match_list_of_any_age(monkeypatch: pytest.MonkeyPatch, cache: Path) -> None:
    """The revision is fixed, so a stored list stays right. No request goes out for it."""
    stored = cache / "manifest-43-3.json"
    os.utime(stored, (0, 0))
    monkeypatch.delattr(builder, "_fetch_url")
    got = builder._fetch_manifest(cache, no_cache=False, verbose=False, quiet=True)
    assert got == json.loads(stored.read_text(encoding="utf-8"))
