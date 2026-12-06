"""`scripts/stage_corners.py` (refit 4.144.0): the corner dataset the corner jobs read.

The stage writes the frames the jobs rebuilt from pining (same columns, same values), the derived GI table of the
fields the jobs read, and a K-worker run lands ONE generation. Fakes only (no pining)."""

from __future__ import annotations

import types

import pandas as pd
import pytest

from scripts import stage_corners as S
from scripts._toy_corpora import corner_game
from scripts.validate_corners import gi_possession_times
from tests.scripts._stage_harness import strings_as_object

#: The frame columns the corner jobs read (identify, windows, contacts, snapshots).
_CORNER_FRAME_COLUMNS = (
    "game_id", "period_id", "frame_id", "time_seconds", "player_id", "team_id", "is_ball", "is_goalkeeper",
    "x", "y", "z", "z_source", "source_provider",
)  # fmt: skip


def _source(games: dict[str, str]):
    """A fake raw source: ``refs`` and ``load`` for the given ``{match: provider}``, like ``pining_source``."""
    built = {m: corner_game(m, p) for m, p in games.items()}
    refs = [types.SimpleNamespace(key=f"{p}__{m}", provider=p, match_id=m) for m, p in sorted(games.items())]

    def load(ref):
        frames, actions, _gi = built[ref.match_id]
        return (ref.provider, ref.match_id, actions, frames, "1")

    return refs, load, built


def _stage(tmp_path, games, *, roster=None, worker="all"):
    refs, load, built = _source(games)
    roster = roster or {p: sorted(m for m, q in games.items() if q == p) for p in sorted(set(games.values()))}
    res = S.stage(
        refs,
        load,
        out=tmp_path,
        roster=roster,
        gi_events=lambda item: built[item[1]][2] if item[0] == "skillcorner" else None,
        season_of=lambda item: "2023/2024",
        worker=worker,
    )
    return res, built


def test_stage_corners_frames_equal_the_raw_rebuild_columns(tmp_path):
    res, built = _stage(tmp_path, {"901": "idsse", "902": "skillcorner"})
    for match, provider in (("901", "idsse"), ("902", "skillcorner")):
        staged = strings_as_object(pd.read_parquet(res.shard_dir / f"{provider}__{match}.parquet"))
        raw = strings_as_object(built[match][0])  # under pandas 3 either side may type a string column `str`
        for col in _CORNER_FRAME_COLUMNS:
            pd.testing.assert_series_equal(staged[col], raw[col], check_names=True)
        actions = strings_as_object(pd.read_parquet(tmp_path / "_actions" / f"{provider}__{match}.parquet"))
        pd.testing.assert_frame_equal(actions, strings_as_object(built[match][1]))


def test_stage_corners_gi_events_equal_the_raw_fields(tmp_path):
    _res, built = _stage(tmp_path, {"902": "skillcorner", "901": "idsse"})
    raw = built["902"][2]
    derived = pd.read_parquet(tmp_path / "_gi_events" / "skillcorner__902.parquet")
    assert tuple(derived.columns) == S.GI_FIELDS
    pd.testing.assert_frame_equal(derived, raw[list(S.GI_FIELDS)].reset_index(drop=True))
    assert not (tmp_path / "_gi_events" / "idsse__901.parquet").exists()  # no GI for a provider without one


def test_corner_jobs_read_only_the_derived_gi_fields():
    raw = corner_game("903", "skillcorner")[2]
    pd.testing.assert_frame_equal(gi_possession_times(S.derive_gi_events(raw)), gi_possession_times(raw))


def test_stage_corners_writes_the_match_record(tmp_path):
    _stage(tmp_path, {"901": "idsse"})
    import json

    rec = json.loads((tmp_path / "_matches" / "idsse__901.json").read_text(encoding="utf-8"))
    assert rec == S.match_record("idsse", "901", season="2023/2024")


def test_stage_corners_uses_k_disjoint_workers_into_one_generation(tmp_path):
    games = {"901": "idsse", "902": "skillcorner", "903": "idsse", "904": "skillcorner"}
    roster = {"idsse": ["901", "903"], "skillcorner": ["902", "904"]}
    r1, _ = _stage(tmp_path, {"901": "idsse", "902": "skillcorner"}, roster=roster, worker="w0")
    r2, _ = _stage(tmp_path, {"903": "idsse", "904": "skillcorner"}, roster=roster, worker="w1")
    assert r1.shard_dir == r2.shard_dir  # the generation is keyed on the full roster, never the slice
    gens = [p for p in (tmp_path / "shards").iterdir() if p.is_dir()]
    assert len(gens) == 1
    assert sorted(p.stem for p in gens[0].glob("*.parquet")) == sorted(f"{p}__{m}" for m, p in games.items())
    other, _ = _stage(tmp_path / "other", {"901": "idsse"}, roster={"idsse": ["901"]})
    assert other.shard_dir.name != r1.shard_dir.name  # another roster, another generation


@pytest.mark.parametrize("extra", ["time_start", "player_name", "event_id"])
def test_derived_gi_table_drops_the_fields_the_jobs_do_not_read(extra):
    raw = corner_game("904", "skillcorner")[2]
    assert extra in raw.columns and extra not in S.derive_gi_events(raw).columns


def test_stage_corners_downloads_the_first_gi_events_artifact_it_finds(tmp_path, monkeypatch):
    """`main`'s GI events download is stage_corners' own: main's `validate_gk_decision` helpers move with their last
    user (the refit's conversion of that driver removed them, so `main` raised ImportError on a staging run). The
    first (suffix, role) candidate that names an artifact is downloaded once, then read from disk."""
    import scripts._loader_pining as L

    calls = []

    def fake_download(provider, match_id, key, tok, base, dest):
        calls.append((provider, match_id, key))
        path = dest / "download.tmp"
        path.write_text("x\n1\n", encoding="utf-8")
        return path

    monkeypatch.setattr(L, "_download_to_temp", fake_download)
    artifacts = {"events": "1886347_dynamic_events.csv", "metadata": "1886347_match.json"}
    first = S._download_first(tmp_path, artifacts, S._GI_EV_TRIES, tok="t", base="b", mid="1886347")
    again = S._download_first(tmp_path, artifacts, S._GI_EV_TRIES, tok="t", base="b", mid="1886347")
    assert first == again == tmp_path / "1886347_dynamic_events.csv"
    assert calls == [("skillcorner", "1886347", "events")]
