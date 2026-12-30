"""The staging of the extra inputs of ``validate_corner_gk``: which match gets a file, and what stops the run."""

from __future__ import annotations

import json
import shutil
from datetime import timedelta

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from scripts import stage_corner_gk_inputs as S
from scripts._driver_sources import CORNER_GK_RECORD, stems_sha256
from scripts._toy_corpora import CORNER_TOY_PROVIDERS, build_corner_corpus


@pytest.fixture
def staged(tmp_path, monkeypatch):
    """The corner toy: two matches of each of three providers, with a pining listing and made tables."""
    out = build_corner_corpus(tmp_path / "corners")
    games = {
        p: [f.stem.split("__")[1] for f in sorted((out / "_actions").glob(f"{p}__*"))] for p in CORNER_TOY_PROVIDERS
    }
    listed = {p: [{"id": g, "date": "2024-10-05", "competition_name": p.upper()} for g in games[p]] for p in games}
    monkeypatch.setattr(S.lp, "_resolve_token", lambda _t: "none")
    monkeypatch.setattr(S.lp, "_list_matches", lambda p, _token, _base: listed[p])
    monkeypatch.setattr(
        S.lp,
        "list_match_refs",
        lambda *, providers, match_ids: [S.lp.MatchRef(p, g) for p in providers for g in match_ids[p]],
    )
    monkeypatch.setattr(S, "side_table", lambda ref, _root: pd.DataFrame({"game_id": [ref.match_id]}))
    return out, listed


def _statsbomb_tables():
    """Team 1: its keeper 11 is replaced by 12 after 60.5 s of period 2. Team 2: its keeper 21 goes off after 100 s of
    period 1, and a tactical shift after 130.25 s names player 25 as the keeper. The rows are not in time order: a
    shift that names keeper 12 stands before his change, which is on the same second and has the lower sequence."""
    events = [
        ("names", 10, 2, 60.5, "1", None, "Tactical Shift"),
        ("off", 5, 1, 100.0, "2", "21", "Player Off"),
        ("shift", 6, 1, 130.25, "2", None, "Tactical Shift"),
        ("one", 1, 1, 0.0, "1", None, "Starting XI"),
        ("two", 2, 1, 0.0, "2", None, "Starting XI"),
        ("pass", 3, 1, 1.0, "1", "11", "Pass"),
        ("out", 8, 2, 60.0, "1", "15", "Substitution"),  # no keeper
        ("change", 9, 2, 60.5, "1", "11", "Substitution"),
    ]
    names = ("event_id", "sequence", "period_id", "timestamp", "team_id", "player_id", "type")
    rows = [dict(zip(names, e, strict=True)) | {"copy_index": 0, "timestamp": timedelta(seconds=e[3])} for e in events]
    replaced = {"out": "16", "change": "12"}
    lineup = [
        ("one", 2, "15", "Left Back"),
        ("one", 1, "11", "Goalkeeper"),
        ("two", 1, "21", "Goalkeeper"),
        ("two", 2, "25", "Left Back"),
        ("shift", 1, "25", "Goalkeeper"),
        ("names", 1, "12", "Goalkeeper"),
    ]
    slots = ("event_id", "index", "player.id", "position.name")
    return {
        "events": pa.Table.from_pylist(rows),
        "events_statsbomb": pa.Table.from_pylist(
            [{"event_id": e[0], "copy_index": 0, "substitution.replacement.id": replaced.get(e[0])} for e in events]
        ),
        "tactics_lineup_players_statsbomb": pa.Table.from_pylist(
            [dict(zip(slots, slot, strict=True)) | {"copy_index": 0} for slot in lineup]
        ),
    }


def test_the_keepers_of_a_statsbomb_match_come_from_its_typed_tables(monkeypatch, tmp_path):
    asked = []
    monkeypatch.setattr(S.lp, "_resolve_token", lambda _t: "none")
    monkeypatch.setattr(S.lp, "_download_artifacts", lambda *_a, **_k: {"events": "e", "metadata": "m"})
    monkeypatch.setattr(
        S.lp, "typed_tables", lambda provider, paths, *, store: asked.append(provider) or _statsbomb_tables()
    )
    got = S.side_table(S.lp.MatchRef("statsbomb", "9", {}), tmp_path)
    assert asked == ["statsbomb"]
    columns = ["team_id", "player_id", "period_id", "start_time_seconds", "end_time_seconds", "source"]
    assert sorted(got[columns].to_numpy().tolist()) == [
        ["1", "11", 1, 0.0, np.inf, "starting_xi"],
        ["1", "11", 2, 0.0, 60.5, "starting_xi"],
        ["1", "12", 2, 60.5, np.inf, "sub_events"],
        ["2", "21", 1, 0.0, 100.0, "starting_xi"],
        ["2", "25", 1, 130.25, np.inf, "emergency_keeper"],
        ["2", "25", 2, 0.0, np.inf, "emergency_keeper"],
    ]
    assert set(got["game_id"]) == {"9"}


def _run(out, tmp_path):
    S.main(["--out", str(out), "--cache-dir", str(tmp_path), "--allow-dirty"])


def test_each_match_gets_its_season_and_a_dfl_match_gets_no_table(staged, tmp_path):
    out, _listed = staged
    _run(out, tmp_path)
    units = {p.stem for p in (out / "_actions").iterdir()}
    assert {p.stem for p in (out / S.SIDE).iterdir()} == {u for u in units if not u.startswith("idsse")} != units
    seasons = json.loads((out / S.SEASONS).read_text(encoding="utf-8"))
    assert seasons == {u: [u.split("__")[0].upper(), "2024/2025"] for u in units}


def test_a_staged_match_that_is_not_listed_stops_the_run(staged, tmp_path):
    out, listed = staged
    listed["skillcorner"].pop()
    with pytest.raises(KeyError):
        _run(out, tmp_path)


def test_a_match_with_no_table_stops_the_run(staged, tmp_path, monkeypatch):
    out, _listed = staged
    asked = S.lp.list_match_refs
    monkeypatch.setattr(S.lp, "list_match_refs", lambda **kwargs: asked(**kwargs)[1:])
    with pytest.raises(SystemExit, match="1 staged matches have no file"):
        _run(out, tmp_path)


@pytest.fixture
def at_commit(monkeypatch):
    """Set the commit and the state of the tree that the next run names. Its tables hold both."""

    def at(commit, dirty=False):
        monkeypatch.setattr(S, "git_provenance", lambda: {"commit": commit, "dirty": dirty})
        monkeypatch.setattr(S, "side_table", lambda _ref, _root: pd.DataFrame({"by": [f"{commit} {dirty}"]}))

    return at


def _made_by(out):
    return [pd.read_parquet(p)["by"].item() for p in sorted((out / S.SIDE).iterdir())]


def test_each_file_is_of_the_commit_and_the_tree_that_the_record_names(staged, tmp_path, capsys, at_commit):
    out, _listed = staged
    made = []
    for commit, dirty in (("a", True), ("a", False), ("a", False), ("b", False), ("a", False)):
        at_commit(commit, dirty)
        _run(out, tmp_path)
        made.append(json.loads(capsys.readouterr().out.splitlines()[-1])["n_attempted"])
        record = json.loads((out / CORNER_GK_RECORD).read_text(encoding="utf-8"))
        assert _made_by(out) == [f"{commit} {dirty}"] * 4  # two matches of each of two providers
        assert (record["run_commit"], record["run_tree_dirty"]) == (commit, dirty)
    assert made == [4, 4, 0, 4, 0]


def test_a_new_folder_at_the_same_commit_gets_its_files(staged, tmp_path, at_commit):
    out, _listed = staged
    shutil.copytree(out, out.with_name("again"))
    at_commit("a")
    for folder in (out, out.with_name("again")):
        _run(folder, tmp_path)
        assert _made_by(folder) == ["a False"] * 4


def test_a_match_that_fails_leaves_no_record(staged, tmp_path, monkeypatch, at_commit):
    out, _listed = staged
    at_commit("a")
    _run(out, tmp_path)
    at_commit("b")
    made, calls = S.side_table, iter(range(4))
    monkeypatch.setattr(S, "side_table", lambda ref, root: made(ref, root) if next(calls) else 1 / 0)
    with pytest.raises(SystemExit, match="1 staged matches have no file"):
        _run(out, tmp_path)
    assert not (out / CORNER_GK_RECORD).exists()


def test_the_record_names_the_commit_the_tree_and_the_list(staged, tmp_path, at_commit):
    out, _listed = staged
    at_commit("a" * 40)
    _run(out, tmp_path)
    record = json.loads((out / CORNER_GK_RECORD).read_text(encoding="utf-8"))
    units = [p.stem for p in (out / "_actions").iterdir()]
    assert record == {"run_commit": "a" * 40, "run_tree_dirty": False, "stems_sha256": stems_sha256(units)}


def test_a_run_that_stops_leaves_no_record_of_an_earlier_one(staged, tmp_path):
    out, listed = staged
    _run(out, tmp_path)
    assert (out / CORNER_GK_RECORD).exists()
    listed["skillcorner"].pop()
    with pytest.raises(KeyError):
        _run(out, tmp_path)
    assert not (out / CORNER_GK_RECORD).exists()
