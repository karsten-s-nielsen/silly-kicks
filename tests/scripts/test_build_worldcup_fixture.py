"""`scripts/build_worldcup_fixture.py` as an ADR-128 pipeline (refit 4.144.0: the HF move).

The pipeline builds the WorldCup-2018 SPADL fixture from the pinned open-data snapshot (competition 43, season 3):
one unit per match converts its raw events as the old main did; the report writes ``games.parquet`` and
``actions.parquet``. Parquet, not the old HDF5 store (owner ruling 2026-11-23): the converter emits nullable
``boolean`` columns that HDF5 cannot hold, so the current main crashed. `tests/_worldcup_fixture.WorldCupFixture`
gives the store's reads over the two files. The run never writes into the repository."""

from __future__ import annotations

import json

import pandas as pd
import pytest

MODULE = "scripts.build_worldcup_fixture"


def _run(tmp_path, monkeypatch, *args):
    pytest.importorskip("statsbombpy")  # the open-data pin needs it (the hfjobs group: CI goldens job, HF)
    import scripts.build_worldcup_fixture as W
    from scripts._toy_corpora import toy_session
    from tests._statsbombpy_guard import preserved_open_data_paths
    from tests.scripts._stage_harness import export, run_in_process

    with preserved_open_data_paths(), toy_session(MODULE, tmp_path / "data") as (data, env):
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        ctx = run_in_process(W.PIPELINE, list(args), store=tmp_path / "store", data_root=data)
        return export(ctx, tmp_path / "out")


def test_the_pipeline_writes_the_games_and_every_match(tmp_path, monkeypatch):
    import scripts.build_worldcup_fixture as W
    from tests._worldcup_fixture import WorldCupFixture

    existed = W.FIXTURE_DIR.exists()
    out = _run(tmp_path, monkeypatch)
    assert sorted(f.name for f in out.iterdir()) == ["actions.parquet", "games.parquet"]
    fx = WorldCupFixture(out)
    games = fx["games"]
    assert len(games) >= 3 and set(games["season_id"]) == {3} and set(games["competition_id"]) == {43}
    assert games["game_id"].is_monotonic_increasing
    assert fx.keys() == ["/games", *(f"/actions/game_{g}" for g in games["game_id"])]
    first = fx[f"actions/game_{games['game_id'].iloc[0]}"]
    assert len(first) >= W._MIN_ACTIONS_PER_MATCH and "possession" in first.columns  # the native column kept
    assert str(first["shot_blocked"].dtype) == "boolean"  # what HDF5 could not hold
    assert W.FIXTURE_DIR.exists() == existed  # the run writes nothing into the repository


def test_each_match_reads_back_as_its_own_conversion(tmp_path, monkeypatch):
    """The adapter's per-match read is the frame the unit converted: same rows, columns, dtypes and a fresh index."""
    import scripts.build_worldcup_fixture as W
    from scripts._toy_corpora import _SB_RAW_EVENTS
    from tests._worldcup_fixture import WorldCupFixture

    fx = WorldCupFixture(_run(tmp_path, monkeypatch))
    game = fx["games"].iloc[-1]
    events = json.loads((_SB_RAW_EVENTS / f"{game.game_id}.json").read_text(encoding="utf-8"))
    want = W.convert_events(int(game.game_id), events, int(game.home_team_id))
    pd.testing.assert_frame_equal(fx.get(f"/actions/game_{game.game_id}"), want.reset_index(drop=True))


def test_a_match_that_fails_to_convert_stops_the_build(tmp_path, monkeypatch):
    """As before the move: one failed match fails the build (the old main returned 1), never a partial fixture."""
    import scripts.build_worldcup_fixture as W
    from tests.scripts._stage_harness import StageIncompleteError

    def boom(match_id, events, home_team_id):
        raise ValueError("planted conversion failure")

    monkeypatch.setattr(W, "convert_events", boom)
    with pytest.raises(StageIncompleteError, match="matches"):
        _run(tmp_path, monkeypatch)
    errors = [json.loads(f.read_text(encoding="utf-8"))["error"] for f in (tmp_path / "store").rglob("*.failed.json")]
    assert errors and all("planted conversion failure" in e for e in errors)


def test_the_adapter_reads_like_the_store(tmp_path):
    """The reads the fixture's 66 test uses make on the old HDFStore: ``[key]`` with or without the leading slash,
    ``get``, ``keys`` (``/games`` first, then the matches in game-id order, as the store listed them), and a
    KeyError for a key it does not hold."""
    from tests._worldcup_fixture import WorldCupFixture

    games = pd.DataFrame({"game_id": [7, 30], "home_team_id": [1, 2]})
    actions = pd.DataFrame({"game_id": [7, 7, 30], "type_id": [0, 1, 2], "x": [1.0, 2.0, 3.0]})
    games.to_parquet(tmp_path / "games.parquet", index=False)
    actions.to_parquet(tmp_path / "actions.parquet", index=False)
    fx = WorldCupFixture(tmp_path)
    assert fx.keys() == ["/games", "/actions/game_7", "/actions/game_30"]
    pd.testing.assert_frame_equal(fx["games"], games)
    pd.testing.assert_frame_equal(fx["/actions/game_30"], actions.iloc[[2]].reset_index(drop=True))
    pd.testing.assert_frame_equal(fx.get("actions/game_7"), actions.iloc[[0, 1]])
    fx["games"].loc[0, "home_team_id"] = 99  # a read is a copy: the fixture does not change
    assert fx["games"].loc[0, "home_team_id"] == 1
    for missing in ("actions/game_8", "nope"):
        with pytest.raises(KeyError):
            fx[missing]


def test_games_metadata_keeps_its_columns():
    import scripts.build_worldcup_fixture as W

    match = {
        "match_id": 9,
        "home_team": {"home_team_id": 1},
        "away_team": {"away_team_id": 2},
        "home_score": None,
        "away_score": 3,
        "kick_off": "16:00",
        "match_date": "2018-06-14",
        "competition": {"competition_id": 43, "competition_name": "FIFA World Cup"},
        "season": {"season_id": 3},
    }
    games = W._build_games_metadata_df([match])
    assert games.to_dict("records") == [
        {
            "game_id": 9,
            "home_team_id": 1,
            "away_team_id": 2,
            "home_score": 0,
            "away_score": 3,
            "kick_off": "16:00",
            "match_date": "2018-06-14",
            "competition_id": 43,
            "season_id": 3,
            "competition_name": "FIFA World Cup",
        }
    ]
