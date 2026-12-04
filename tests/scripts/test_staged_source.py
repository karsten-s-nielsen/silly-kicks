"""The staged match source (refit 4.144.0): a staged dataset gives a moved driver the same items its
pining source gave it on the DGX.

`_driver_sources.staged_source(data_root, dataset, ...)` returns ``(refs, load)``: ``refs`` are the staged units
(filtered by provider, match ids and a per-provider cap as `list_match_refs` filters), and ``load(ref)`` is the
`LoadedMatch` of that unit read under the read gate: the tracking corpus gives frames, actions, home team and the
SkillCorner report; the events corpus the events-only load (no frames); the SB360 corpus frames, actions and the
visible-area polygons. Round trip: a match staged by its stager loads back equal to the load it was staged from."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts._driver_sources import LoadedMatch, staged_source
from tests.scripts._stage_harness import strings_as_object
from tests.scripts.test_stage_new_datasets import _area, _frames, _match, _roster, _source


def _stage(module: str, root, matches: dict, **kw) -> None:
    import importlib

    m = importlib.import_module(f"scripts.{module}")
    refs, load = _source(matches)
    m.stage(refs, load, out=root, roster=_roster(matches), **kw)


def _equal(a: LoadedMatch, b: LoadedMatch, *, frames: bool = True) -> None:
    assert (a.provider, a.match_id, str(a.home_team_id)) == (b.provider, b.match_id, str(b.home_team_id))
    # a staged read under pandas 3 gives `str` where the in-memory load keeps `object` (strings_as_object)
    a_actions, b_actions = (strings_as_object(m.actions.reset_index(drop=True)) for m in (a, b))
    pd.testing.assert_frame_equal(a_actions, b_actions)
    if frames:
        a_frames, b_frames = (strings_as_object(_frames(m).reset_index(drop=True)) for m in (a, b))
        pd.testing.assert_frame_equal(a_frames, b_frames)
    else:
        assert a.frames is None and b.frames is None


def test_a_tracking_corpus_unit_loads_as_the_full_load(tmp_path):
    from scripts.stage_tracking_corpus import assemble

    matches = {
        ("skillcorner", "11"): _match("skillcorner", "11"),
        ("gradientsports", "12"): _match("gradientsports", "12"),
    }
    _stage("stage_tracking_corpus", tmp_path / "tc", matches)
    assemble(tmp_path / "tc")
    refs, load = staged_source(tmp_path, "tc")
    got = {r.key: load(r) for r in refs}
    assert set(got) == set(matches)
    for k, m in matches.items():
        _equal(got[k], m)
    assert got[("skillcorner", "11")].report == matches[("skillcorner", "11")].report
    assert got[("gradientsports", "12")].report is None


def test_the_frame_cap_keeps_the_first_frames_of_the_unit(tmp_path):
    """``tracking_limit`` (the pining loader's per-match dev cap) keeps every row of the first N frame ids and nothing
    else; None keeps the whole match."""
    from scripts._driver_sources import staged_load
    from scripts.stage_tracking_corpus import assemble

    matches = {("gradientsports", "12"): _match("gradientsports", "12")}
    _stage("stage_tracking_corpus", tmp_path / "tc", matches)
    assemble(tmp_path / "tc")
    (ref,) = staged_source(tmp_path, "tc")[0]
    full = _frames(staged_load(tmp_path, "tc", ref))
    first = sorted(full["frame_id"].unique())[:2]
    assert len(first) == 2 and full["frame_id"].nunique() > 2  # the cap removes something
    capped = _frames(staged_load(tmp_path, "tc", ref, tracking_limit=2))
    pd.testing.assert_frame_equal(capped, full[full["frame_id"].isin(first)])
    pd.testing.assert_frame_equal(_frames(staged_load(tmp_path, "tc", ref, tracking_limit=None)), full)


def test_an_events_corpus_unit_loads_as_the_events_only_load(tmp_path):
    matches = {("statsbomb", "21"): _match("statsbomb", "21", events_only=True)}
    _stage("stage_events_corpus", tmp_path / "ev", matches)
    refs, load = staged_source(tmp_path, "ev", events_only=True)
    (got,) = [load(r) for r in refs]
    _equal(got, matches[("statsbomb", "21")], frames=False)


def test_an_sb360_corpus_unit_loads_its_visible_area(tmp_path):
    matches = {("statsbomb", "31"): _match("statsbomb", "31")}
    _stage("stage_sb360_corpus", tmp_path / "sb", matches)
    refs, load = staged_source(tmp_path, "sb")
    (got,) = [load(r) for r in refs]
    _equal(got, matches[("statsbomb", "31")])
    want = _area(matches[("statsbomb", "31")])
    assert _area(got)["action_id"].tolist() == want["action_id"].tolist()
    for g, w in zip(_area(got)["polygon"], want["polygon"], strict=True):  # the loader's (n, 2) float arrays
        assert isinstance(g, np.ndarray) and g.dtype == np.float64 and g.shape == w.shape and np.array_equal(g, w)


def test_an_sb360_unit_declares_its_visible_area_file(tmp_path):
    """A job fetches only the files its units' refs declare (`datasets.stage_files`). An SB360 unit that did not
    declare its visible-area table would run on HF without it: the FOV gate would be off, with no error (found by
    the read audit, 2026-11-22)."""
    _stage("stage_sb360_corpus", tmp_path / "sb", {("statsbomb", "31"): _match("statsbomb", "31")})
    refs, _load = staged_source(tmp_path, "sb")
    files = refs[0].files
    assert files[0].startswith("shards/") and files[1] == "_actions/statsbomb__31.parquet"  # frames, then actions
    assert files[2:] == ("_visible_area/statsbomb__31.parquet", "_home/statsbomb__31.json")


def test_a_corpus_without_visible_areas_declares_none(tmp_path):
    _stage("stage_tracking_corpus", tmp_path / "tc", {("skillcorner", "11"): _match("skillcorner", "11")})
    refs, load = staged_source(tmp_path, "tc")
    assert not any(f.startswith("_visible_area/") for f in refs[0].files)
    assert load(refs[0]).visible_area is None


def test_a_unit_without_its_declared_visible_area_refuses(tmp_path):
    """No silent None: a corpus that holds visible areas holds one for every unit."""
    _stage("stage_sb360_corpus", tmp_path / "sb", {("statsbomb", "31"): _match("statsbomb", "31")})
    refs, load = staged_source(tmp_path, "sb")
    (tmp_path / "sb" / "_visible_area" / "statsbomb__31.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="visible-area"):
        load(refs[0])


def test_the_lock_says_whether_units_have_a_visible_area(tmp_path, monkeypatch):
    """In a job the units come from the lock (no file is read to enumerate), so the lock record carries the fact."""
    import scripts._driver_sources as S

    rec = {"generation": "g", "units": [{"stem": "statsbomb__1", "source_provider": "statsbomb"}], "visible_area": True}
    monkeypatch.setattr(S, "_lock_units", lambda ds: rec)
    assert staged_source(tmp_path, "sb")[0][0].files == (
        "shards/g/statsbomb__1.parquet",
        "_actions/statsbomb__1.parquet",
        "_visible_area/statsbomb__1.parquet",
        "_home/statsbomb__1.json",
    )
    assert staged_source(tmp_path, "sb", events_only=True)[0][0].files == (
        "shards/g/statsbomb__1.parquet",
        "_home/statsbomb__1.json",
    )
    del rec["visible_area"]  # a record made before the field, or a corpus without visible areas
    assert staged_source(tmp_path, "sb")[0][0].files == (
        "shards/g/statsbomb__1.parquet",
        "_actions/statsbomb__1.parquet",
        "_home/statsbomb__1.json",
    )


def test_the_s1_records_of_a_tracking_corpus_read_back(tmp_path):
    """The report row of each passing SkillCorner match and the marker of each excluded one (its S1 rates), each
    from ONE dataset-level file."""
    import importlib

    from scripts._driver_sources import staged_exclusions, staged_reports
    from scripts._loader_pining import MatchExcluded
    from scripts._tracking_reports import report_from_row

    rates = {"player_off_pitch_rate": 0.31, "ball_off_pitch_rate": 0.42}
    matches = {
        ("skillcorner", "903"): _match("skillcorner", "903"),
        ("skillcorner", "904"): MatchExcluded("S1 geometry gate", details=rates),
        ("idsse", "902"): _match("idsse", "902"),
    }
    _stage("stage_tracking_corpus", tmp_path / "tc", matches)
    importlib.import_module("scripts.stage_tracking_corpus").assemble(tmp_path / "tc")
    assert staged_exclusions(tmp_path, "tc") == {"skillcorner__904": {"reason": "S1 geometry gate", "details": rates}}
    reports = staged_reports(tmp_path, "tc")
    assert sorted(reports) == ["skillcorner__903"]  # SkillCorner only; an excluded match has no report
    assert report_from_row(reports["skillcorner__903"]) == matches[("skillcorner", "903")].report


def test_a_tracking_corpus_without_its_exclusion_table_refuses(tmp_path):
    """Never an empty answer for a corpus that was not assembled: "no exclusions" must be a recorded fact."""
    from scripts._driver_sources import staged_exclusions

    _stage("stage_tracking_corpus", tmp_path / "tc", {("idsse", "902"): _match("idsse", "902")})
    with pytest.raises(FileNotFoundError, match="--assemble"):
        staged_exclusions(tmp_path, "tc")


def test_the_refs_filter_as_the_pining_listing_filters(tmp_path):
    matches = {(p, g): _match(p, g, events_only=True) for p, g in
               (("skillcorner", "1"), ("skillcorner", "2"), ("skillcorner", "3"), ("idsse", "X"))}  # fmt: skip
    _stage("stage_events_corpus", tmp_path / "ev", matches)
    keys = [r.key for r in staged_source(tmp_path, "ev", events_only=True, providers=["skillcorner"])[0]]
    assert keys == [("skillcorner", "1"), ("skillcorner", "2"), ("skillcorner", "3")]
    capped = staged_source(tmp_path, "ev", events_only=True, max_per_provider=2)[0]
    assert [r.key for r in capped] == [("idsse", "X"), ("skillcorner", "1"), ("skillcorner", "2")]
    picked = staged_source(tmp_path, "ev", events_only=True, match_ids={"skillcorner": ["3"]})[0]
    assert [r.key for r in picked] == [("skillcorner", "3")]


def test_the_report_codec_is_one_module():
    import inspect

    import scripts.stage_tracking_corpus as stager
    from scripts import _tracking_reports

    assert stager.report_row is _tracking_reports.report_row
    assert "_loader_pining" not in inspect.getsource(_tracking_reports)


def test_a_unit_without_its_home_team_refuses(tmp_path):
    matches = {("statsbomb", "21"): _match("statsbomb", "21", events_only=True)}
    _stage("stage_events_corpus", tmp_path / "ev", matches)
    for p in (tmp_path / "ev" / "_home").glob("*.json"):
        p.unlink()
    refs, load = staged_source(tmp_path, "ev", events_only=True)
    with pytest.raises(FileNotFoundError):
        load(refs[0])
