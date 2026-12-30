"""TF-65 C2: the xcross loader's home override.

xcross signs ``score_differential`` from HOME's perspective, so the first-non-ball ``team_id``
heuristic flips the sign on a match whose frames lead with the away team. A staged flat dataset carries
no meta.json, so its ``home_teams.json`` (a ``{game_id: home_team_id}`` map) must override the heuristic.
Falls back to the first team when the map is absent or lacks the game. ADR-128: the loader is the
``extract`` stage's `_load_match`; the held-out probe pass takes the map of its own data set.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from scripts import train_xcross_attempt as xc
from scripts._toy_corpora import TOY_GENERATION


def _write_game(
    root: Path, *, home_map: dict | None, game_id: str = "g7", stoppage: bool = True, provider: str = "skillcorner"
) -> None:
    shards = root / "shards" / TOY_GENERATION
    shards.mkdir(parents=True, exist_ok=True)
    (root / "_actions").mkdir(parents=True, exist_ok=True)
    # first non-ball team_id is AWAY -> the first-team fallback would pick AWAY
    frames = pd.DataFrame(
        {
            "game_id": [game_id, game_id, game_id],
            "is_ball": [True, False, False],
            "team_id": [pd.NA, "AWAY", "HOME"],
            "source_provider": [provider] * 3,
            "x": [0.0, 1.0, 2.0],
            "y": [0.0, 3.0, 4.0],
        }
    )
    if stoppage:  # ADR-130: a dataset staged with the stoppage columns (tc3-frames-4)
        frames = frames.assign(stoppage_state="live", stoppage_source="events")
    frames.to_parquet(shards / f"{provider}__{game_id}.parquet")
    cross = {"game_id": [game_id], "type_name": ["cross"], "time_seconds": [1.0], "time_source": ["event"]}
    pd.DataFrame(cross).to_parquet(root / "_actions" / f"{provider}__{game_id}.parquet")
    if home_map is not None:
        (root / "home_teams.json").write_text(json.dumps(home_map), encoding="utf-8")


def _loaded(tmp_path: Path, home_map: dict | None, **game):
    from scripts._stages import LocalStore, make_context
    from tests.scripts._stage_harness import PROV, params_from_args

    _write_game(tmp_path / "data" / "toy", home_map=home_map, **game)
    args = ["--dataset", "toy", "--probe-dataset", "probe", "--arms-json", '{"arms": {"public": ["x"]}}']
    ctx = make_context(
        xc.PIPELINE,
        params_from_args(xc.PIPELINE, args),
        PROV,
        store=LocalStore(tmp_path / "s"),
        data_root=tmp_path / "data",
    )
    (ref,) = xc._extract_refs(ctx)
    return xc._load_match(ref, ctx)


def test_home_map_overrides_first_team(tmp_path):
    prov, mid, *_, home = _loaded(tmp_path, {"g7": "HOME"})
    assert prov == "skillcorner"
    assert mid == "skillcorner-g7"  # provider and game with a dash (the legacy `_source_key` match id)
    assert home == "HOME"


@pytest.mark.parametrize("provider", ["skillcorner", "gradientsports"])
def test_a_match_without_stoppage_columns_is_refused_for_an_unobserved_provider(tmp_path, provider):
    # ADR-130: the load serves the extract and the probe stages, so both refuse such a dataset.
    with pytest.raises(ValueError, match="stoppage_state"):
        _loaded(tmp_path, None, stoppage=False, provider=provider)


def test_a_match_of_an_observed_provider_needs_no_stoppage_columns(tmp_path):
    prov, *_ = _loaded(tmp_path, None, stoppage=False, provider="sportec")
    assert prov == "sportec"


def test_falls_back_to_first_team_without_map(tmp_path):
    *_, home = _loaded(tmp_path, None)
    assert home == "AWAY"


def test_falls_back_when_game_absent_from_map(tmp_path):
    *_, home = _loaded(tmp_path, {"other": "X"})
    assert home == "AWAY"


def _probe(tmp_path: Path):
    """The toy probe of two matches, and a context that reads it."""
    from scripts._stages import LocalStore, make_context
    from scripts._toy_corpora import build_xcross_probe_corpus
    from tests.scripts._stage_harness import PROV, params_from_args

    probe = build_xcross_probe_corpus(tmp_path / "data" / "probe", n_games=2, episodes=1)
    args = ["--dataset", "toy", "--probe-dataset", "probe", "--arms-json", '{"arms": {"public": ["x"]}}']
    params = params_from_args(xc.PIPELINE, args)
    ctx = make_context(xc.PIPELINE, params, PROV, store=LocalStore(tmp_path / "s"), data_root=tmp_path / "data")
    return probe, ctx


def test_the_probe_dataset_skips_dot_directories(tmp_path):
    """The 4.138.0 crash: an ``hf download`` ``.cache/`` beside the probe game dirs became a "game"."""
    probe, ctx = _probe(tmp_path)
    (probe / ".cache" / "huggingface").mkdir(parents=True)
    (probe / ".cache" / "frames.parquet").write_bytes(b"not a parquet")
    (probe / "shards" / ".cache").mkdir()
    assert [r.mid for r in xc._probe_refs(ctx)] == ["gradientsports-200", "gradientsports-201"]


def test_the_probe_rows_of_the_flat_layout_are_those_of_the_old_one(tmp_path):
    """The hashes come from the layout of one folder for each match, at the commit before it went. They are over the
    text of the values, so one hash holds on both pandas."""

    def digest(df) -> str:
        text = df.reindex(sorted(df.columns), axis=1).to_csv(index=False, lineterminator="\n")
        return hashlib.sha256(text.encode()).hexdigest()[:16]

    probe, ctx = _probe(tmp_path)
    assert (probe / "home_teams.json").is_file() and len(list((probe / "shards").glob("*/*.parquet"))) == 2
    got = {}
    for ref in xc._probe_refs(ctx):
        item = xc._load_match(ref, ctx)
        got[ref.mid] = (item[4], digest(xc._extract_work(item, ctx)), digest(xc._probe_work(item, ctx)))
    assert got == {
        "gradientsports-200": ("1", "a7b9638c2f8cdb0b", "1aca5532c1da7c92"),
        "gradientsports-201": ("1", "a498dfcfbce7df2e", "b5afff687a373f3d"),
    }


def test_a_probe_match_takes_the_home_team_of_the_map_of_its_own_data_set(tmp_path):
    probe, ctx = _probe(tmp_path)
    (tmp_path / "data" / "toy").mkdir()
    (tmp_path / "data" / "toy" / "home_teams.json").write_text('{"200": "T"}', encoding="utf-8")
    (probe / "home_teams.json").write_text('{"200": "P"}', encoding="utf-8")
    assert [xc._load_match(ref, ctx)[4] for ref in xc._probe_refs(ctx)] == ["P", "1"]
