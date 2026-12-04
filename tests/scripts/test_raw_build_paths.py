"""A job that BUILDS matches from the staged raw provider files (refit 4.144.0).

The loader's builders (`scripts/_raw_build.py`) take file paths by build role (``events``, ``metadata``, ``roster``,
``tracking``). `raw_role` names the role of a staged raw file from its cache name; `staged_raw_refs(roles=...)` keeps
only the files of the roles a stage reads (so a job fetches only those); `raw_build_paths` gives the builders local
copies, each read whole under the dataset read gate.
"""

from __future__ import annotations

import pytest

from scripts._driver_sources import raw_build_paths, staged_raw_refs
from scripts._raw_build import RAW_SUFFIXES, raw_role, raw_role_files


def _tree(root):
    from scripts._toy_corpora import stage_raw_match

    stage_raw_match(
        root / "raw",
        "skillcorner",
        "7",
        {
            "skillcorner_7_events.parquet": b"events-parquet",
            "skillcorner_7_dynamic_events.csv": b"events-csv",
            "skillcorner_7_metadata.json": b"{}",
            "skillcorner_7_tracking.parquet": b"tracking",
        },
    )
    stage_raw_match(
        root / "raw",
        "skillcorner",
        "8",
        {"skillcorner_8_dynamic_events.csv": b"events-csv-8", "skillcorner_8_match.json": b'{"id": 8}'},
    )
    stage_raw_match(
        root / "raw",
        "gradientsports",
        "9",
        {
            "gradientsports_9_events.json": b"[]",
            "gradientsports_9_metadata.json": b"{}",
            "gradientsports_9_roster.json": b"[]",
            "gradientsports_9_tracking.jsonl.bz2": b"bz",
        },
    )
    return root


@pytest.mark.parametrize(
    "provider, name, role",
    [
        ("skillcorner", "skillcorner_7_events.parquet", "events"),
        ("skillcorner", "skillcorner_7_dynamic_events.csv", "events"),
        ("skillcorner", "skillcorner_7_metadata.json", "metadata"),
        ("skillcorner", "skillcorner_7_match.json", "metadata"),
        ("skillcorner", "skillcorner_7_tracking_extrapolated.jsonl", "tracking"),
        ("idsse", "idsse_DFL-MAT-X_events.xml", "events"),
        ("idsse", "idsse_DFL-MAT-X_metadata.xml", "metadata"),
        ("idsse", "idsse_DFL-MAT-X_tracking.xml", "tracking"),
        ("gradientsports", "gradientsports_9_roster.json", "roster"),
        ("gradientsports", "gradientsports_9_tracking.jsonl.bz2", "tracking"),
        ("gradientsports", "gradientsports_9_notes.txt", None),
        ("idsse", "skillcorner_7_events.parquet", None),  # another provider's name is no role of this one
    ],
)
def test_a_staged_raw_file_has_one_build_role(provider, name, role):
    assert raw_role(provider, name) == role


def test_every_suffix_of_the_table_names_its_own_role():
    for (provider, role), suffixes in RAW_SUFFIXES.items():
        for suffix in suffixes:
            assert raw_role(provider, f"{provider}_1{suffix}") == role, (provider, role, suffix)


def test_a_role_with_two_files_takes_the_first_suffix_of_the_table():
    """The loader's reader order: the SkillCorner events parquet when the match has one, else the open-data CSV."""
    names = ["skillcorner_7_dynamic_events.csv", "skillcorner_7_events.parquet", "skillcorner_7_metadata.json"]
    assert raw_role_files("skillcorner", names, ("events", "metadata")) == {
        "events": "skillcorner_7_events.parquet",
        "metadata": "skillcorner_7_metadata.json",
    }
    assert raw_role_files("skillcorner", names[:1], ("events", "metadata")) == {
        "events": "skillcorner_7_dynamic_events.csv"
    }


def test_refs_keep_only_the_files_of_the_roles_a_stage_reads(tmp_path):
    _tree(tmp_path)
    by_stem = {
        r.stem: r.files for r in staged_raw_refs(tmp_path, "raw", provider="skillcorner", roles=("events", "metadata"))
    }
    assert by_stem == {
        "skillcorner__7": ("skillcorner/7/skillcorner_7_events.parquet", "skillcorner/7/skillcorner_7_metadata.json"),
        "skillcorner__8": ("skillcorner/8/skillcorner_8_dynamic_events.csv", "skillcorner/8/skillcorner_8_match.json"),
    }
    every = {r.stem: len(r.files) for r in staged_raw_refs(tmp_path, "raw")}  # no roles: every listed file
    assert every == {"gradientsports__9": 4, "skillcorner__7": 4, "skillcorner__8": 2}


def test_build_paths_are_local_copies_read_under_the_gate(tmp_path, monkeypatch):
    from scripts import _dataset_reads

    _tree(tmp_path)
    (ref,) = [r for r in staged_raw_refs(tmp_path, "raw", provider="skillcorner") if r.game == "7"]
    read = []  # the reads of `raw_build_paths` alone (the refs above read the file tables)
    real = _dataset_reads.read_bytes
    monkeypatch.setattr(_dataset_reads, "read_bytes", lambda p: (read.append(str(p)), real(p))[1])
    paths = raw_build_paths(tmp_path, "raw", ref, roles=("events", "metadata"))
    assert sorted(paths) == ["events", "metadata"]
    assert paths["events"].read_bytes() == b"events-parquet" and paths["events"].name == "skillcorner_7_events.parquet"
    assert paths["metadata"].read_bytes() == b"{}"
    assert len(read) == 2 and all("skillcorner_7_tracking" not in p for p in read)  # only the two roles, once each
    assert not str(paths["events"]).startswith(str(tmp_path / "raw"))  # a copy: the staged file is not reopened


def test_a_missing_role_is_named(tmp_path):
    _tree(tmp_path)
    (ref,) = [r for r in staged_raw_refs(tmp_path, "raw", provider="skillcorner") if r.game == "8"]
    with pytest.raises(FileNotFoundError, match=r"skillcorner__8: no staged raw file for role\(s\) \['tracking'\]"):
        raw_build_paths(tmp_path, "raw", ref, roles=("events", "metadata", "tracking"))
