"""Open-data loader: `list_open_data_refs`, `load_open_data_match`, the shared cache, wrapper parity.

tests/scripts/ has NO __init__.py; conftest puts scripts/ on sys.path.
"""

from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

import _sb_open_data as sbod
import pandas as pd
import pytest

from scripts import _write_confirm
from tests._sb_raw import with_a_made_shot, with_shots_with_no_xg

_360 = Path(__file__).resolve().parents[1] / "datasets" / "statsbomb" / "three-sixty"
_EVENTS = json.loads((_360 / "events.json").read_text(encoding="utf-8"))
if isinstance(_EVENTS, dict):
    _EVENTS = list(_EVENTS.values())
_SLICE, _EVENTS = _EVENTS, with_a_made_shot(_EVENTS)
_META = json.loads((_360 / "metadata.json").read_text(encoding="utf-8"))
_HOME = _META["home_team"]["home_team_id"]


def _match(match_id: int, date: str) -> dict:
    return {**_META, "match_id": match_id, "match_date": date}


class _FakeSb:
    """A statsbombpy stand-in over the committed slice: counts events() fetches (cache round-trip)."""

    def __init__(self):
        self.event_calls: list[int] = []
        self.frame_calls: list[int] = []
        self.manifests = {
            (43, 106): {101: _match(101, "2022-11-20"), 102: _match(102, "2022-11-21")},
            (55, 43): {201: _match(201, "2021-06-11")},
        }

    def matches(self, *, competition_id, season_id, fmt):
        assert fmt == "dict"
        return self.manifests[(competition_id, season_id)]

    def events(self, *, match_id, fmt):
        assert fmt == "dict"
        self.event_calls.append(match_id)
        return {e["id"]: {**e, "match_id": match_id} for e in _EVENTS}

    def frames(self, *, match_id, fmt):
        assert fmt == "dict"
        self.frame_calls.append(match_id)
        return [{"event_uuid": "u1", "visible_area": [], "freeze_frame": []}]


@pytest.fixture
def fake_sb(monkeypatch):
    monkeypatch.delenv("SB_USERNAME", raising=False)
    monkeypatch.delenv("SB_PASSWORD", raising=False)
    monkeypatch.delenv("SILLY_KICKS_CORPUS_CACHE_DIR", raising=False)
    sb = _FakeSb()
    monkeypatch.setitem(sys.modules, "statsbombpy", types.SimpleNamespace(sb=sb))
    return sb


# ---- list_open_data_refs -------------------------------------------------------------------------


def test_refs_walk_competitions_in_order_with_a_GLOBAL_cap(fake_sb):
    refs = sbod.list_open_data_refs([(43, 106), (55, 43)])
    assert [r.key for r in refs] == [("statsbomb", "101"), ("statsbomb", "102"), ("statsbomb", "201")]
    assert refs[0] == sbod.OpenDataRef(43, 106, "101", _HOME, "2022-11-20")
    capped = sbod.list_open_data_refs([(43, 106), (55, 43)], max_matches=2)
    assert [r.key for r in capped] == [("statsbomb", "101"), ("statsbomb", "102")], "cap is GLOBAL"


def test_refs_filter_by_match_ids_across_competitions(fake_sb):
    refs = sbod.list_open_data_refs([(43, 106), (55, 43)], match_ids=["201", "102"])
    assert [r.match_id for r in refs] == ["102", "201"], "manifest order, not request order"


def test_a_ref_compares_on_key_fields_not_date():
    assert sbod.OpenDataRef(43, 106, "101", 1, "a") == sbod.OpenDataRef(43, 106, "101", 1, "b")


def test_refs_fail_closed_on_credentials(fake_sb, monkeypatch):
    monkeypatch.setenv("SB_PASSWORD", "secret")
    with pytest.raises(SystemExit, match="public-only"):
        sbod.list_open_data_refs([(43, 106)])


# ---- load_open_data_match ------------------------------------------------------------------------


def test_load_open_data_match_is_event_only_with_names_and_xg(fake_sb):
    ref = sbod.list_open_data_refs([(43, 106)])[0]
    m = sbod.load_open_data_match(ref, preserve_native=("possession",))
    assert (m.provider, m.match_id, m.home_team_id, m.visible_area, m.report) == (
        "statsbomb",
        "101",
        str(_HOME),
        None,
        None,
    )
    assert m.frames is not None and m.frames.empty  # event-only: empty DataFrame
    names = {str(e["player"]["id"]): e["player"]["name"] for e in _EVENTS if e.get("player")}
    xg = {e["id"]: e["shot"]["statsbomb_xg"] for e in _EVENTS if e.get("shot")}
    assert m.actions["player_name"].tolist() == m.actions["player_id"].map(names).tolist() and len(m.actions) > 0
    pd.testing.assert_series_equal(m.actions["xg"], m.actions["original_event_id"].map(xg), check_names=False)
    assert m.actions["xg"].notna().any()
    possession = {e["id"]: e["possession"] for e in _EVENTS}
    assert m.actions["possession"].tolist() == m.actions["original_event_id"].map(possession).tolist()


def _load_with_events(folder: Path, events: list[dict]) -> pd.DataFrame:
    """The actions of match 101 when its cache file holds these events."""
    path = folder / "statsbomb_open" / "101.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps([{**e, "match_id": 101} for e in events]), encoding="utf-8")
    return sbod.load_open_data_match(sbod.list_open_data_refs([(43, 106)])[0], cache_dir=folder).actions


def test_a_file_that_holds_one_shot_two_times_loads(fake_sb, tmp_path):
    """The first row of the id gives both actions the xG and the name of the player."""
    shot = _EVENTS[-1]
    actions = _load_with_events(tmp_path, [*_EVENTS, shot])
    shots = actions[actions["original_event_id"] == "made-shot"]
    assert shots["xg"].tolist() == [0.1, 0.1]
    assert shots["player_name"].tolist() == [shot["player"]["name"]] * 2


def test_a_shot_with_no_xg_and_a_player_with_no_name(fake_sb, tmp_path):
    """What the file does not hold is missing in the actions."""
    events = json.loads(json.dumps(with_shots_with_no_xg(_SLICE)))  # a copy: the slice stays as it is
    nameless = events[-1]["player"]["id"]
    for player in (e["player"] for e in events if e.get("player")):
        player["name"] = None if player["id"] == nameless else player["name"]
    actions = _load_with_events(tmp_path, events)
    xg = actions.set_index("original_event_id")["xg"]
    assert xg["made-shot"] == 0.1 and xg[["null-shot", "no-shot"]].isna().all()
    named = actions["player_name"].notna()
    assert named.any() and named.tolist() == actions["player_id"].ne(str(nameless)).tolist()


def test_the_cache_fetches_once(fake_sb, tmp_path):
    ref = sbod.list_open_data_refs([(43, 106)])[0]
    first = sbod.load_open_data_match(ref, cache_dir=tmp_path)
    second = sbod.load_open_data_match(ref, cache_dir=tmp_path)
    assert fake_sb.event_calls == [101], "the second load reads the cached file"
    assert (tmp_path / "statsbomb_open" / "101.json").is_file()
    pd.testing.assert_frame_equal(first.actions, second.actions)


def test_two_loads_may_write_one_match_list_at_the_same_time(tmp_path, monkeypatch):
    """Each load reads the match list of its competition, and parallel loads start on an empty cache together."""
    real, second = os.replace, []

    def replace(src, dst):
        if not second:  # the second load runs whole between the write and the rename of the first
            second.append([])
            second[0] = sbod._cached_json(tmp_path, "matches/1_1.json", lambda: [[1, {}]])
        real(src, dst)

    monkeypatch.setattr(os, "replace", replace)
    assert sbod._cached_json(tmp_path, "matches/1_1.json", lambda: [[1, {}]]) == [[1, {}]] == second[0]


def test_a_load_with_no_cache_folder_leaves_no_file_to_confirm(fake_sb):
    """Its files live for the one load. The check at the end of a process must not look for them."""
    _write_confirm.clear()
    sbod.load_open_data_match(sbod.list_open_data_refs([(43, 106)])[0])
    assert _write_confirm.confirm_writes(settle_s=0) == 0


def test_the_env_var_is_the_cache_when_no_argument(fake_sb, tmp_path, monkeypatch):
    monkeypatch.setenv("SILLY_KICKS_CORPUS_CACHE_DIR", str(tmp_path))
    ref = sbod.list_open_data_refs([(43, 106)])[0]
    sbod.load_open_data_match(ref)
    sbod.load_open_data_match(ref)
    assert fake_sb.event_calls == [101]


def test_no_cache_fetches_every_time_and_writes_nothing(fake_sb, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ref = sbod.list_open_data_refs([(43, 106)])[0]
    sbod.load_open_data_match(ref)
    sbod.load_open_data_match(ref)
    assert fake_sb.event_calls == [101, 101]


# ---- fetch_open_360_raw (the raw events + 360 fetch for build_sb360_coverage) --------------------


def test_fetch_open_360_raw_returns_both_and_caches_each_once(fake_sb, tmp_path):
    events, frames_raw = sbod.fetch_open_360_raw(101, cache_dir=tmp_path)
    assert isinstance(events, list) and events and isinstance(events[0], dict)
    assert isinstance(frames_raw, list) and "visible_area" in frames_raw[0]
    # a second call reads BOTH from the (distinct-filename) cache -- no re-fetch of either.
    sbod.fetch_open_360_raw(101, cache_dir=tmp_path)
    assert fake_sb.event_calls == [101] and fake_sb.frame_calls == [101]
    assert (tmp_path / "statsbomb_open" / "101.json").is_file()
    assert (tmp_path / "statsbomb_open" / "101.360.json").is_file()


def test_fetch_open_360_raw_fails_closed_on_credentials(fake_sb, monkeypatch, tmp_path):
    monkeypatch.setenv("SB_USERNAME", "u")
    with pytest.raises(SystemExit, match="public-only"):
        sbod.fetch_open_360_raw(101, cache_dir=tmp_path)
    assert not list(tmp_path.rglob("*.json"))  # refused before any fetch -> nothing cached


# ---- wrapper parity ------------------------------------------------------------------------------


@pytest.mark.parametrize("kw", [{}, {"match_ids": ["102"]}, {"max_matches": 1}])
def test_load_open_data_matches_wrapper_is_4ac26d0_with_text_ids(fake_sb, kw):
    from _frozen_loader_4ac26d0 import load_open_data_matches_4ac26d0

    live = list(sbod.load_open_data_matches(competition_id=43, season_id=106, **kw))
    frozen = list(load_open_data_matches_4ac26d0(competition_id=43, season_id=106, **kw))
    assert [(p, m, h) for p, m, _a, _f, h in live] == [(p, m, str(h)) for p, m, _a, _f, h in frozen]
    assert len(live) == len(frozen) and len(live) > 0
    for (_p, _m, a_live, f_live, _h), (_p2, _m2, a_frozen, f_frozen, _h2) in zip(live, frozen, strict=True):
        ids = {column: a_frozen[column].map(str).astype(object) for column in ("game_id", "team_id", "player_id")}
        pd.testing.assert_frame_equal(a_live, a_frozen.assign(**ids))
        assert f_live.empty and f_frozen.empty
