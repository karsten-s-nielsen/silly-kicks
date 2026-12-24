"""A match that cannot be read stops a fit (ADR-128).

The six trainers of this file fitted on the matches that were left, and only the counters of ``metrics.json`` showed the
loss. The stage that reads the rows of the matches now does not start, and the same command tries the match again.
"""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path

import pandas as pd
import pytest

import scripts._sb_open_data as sbod
from scripts._driver_sources import LoadedMatch
from scripts._toy_corpora import build_open_data, build_outfield_corpus, serve_open_data
from tests.match_outcome._helpers import FAIL, PASS, SHOT, make_actions
from tests.scripts._parity import cli
from tests.scripts._stage_harness import StageIncompleteError, run_in_process
from tests.scripts.test_train_receiver_model import _BASE, _gs_match, _match, _public_bundle, _stage


def _assert_it_stops(module: str, args: list[str], tmp_path: Path, *, stage: str, key: str) -> None:
    """The run ends at ``stage`` with the name of the one match that failed."""
    pipeline = importlib.import_module(f"scripts.{module}").PIPELINE
    with pytest.raises(StageIncompleteError, match=rf"/{stage}: 1 unit\(s\) failed \(tolerance 0\): \['{key}'\]"):
        run_in_process(pipeline, args, store=tmp_path / "store", data_root=tmp_path / "data")


@pytest.mark.parametrize(
    "module", ["train_match_outcome_dependence", "train_pass_completion", "train_win_probability", "train_xsuccess"]
)
def test_an_open_match_that_does_not_load_stops_the_fit(module, tmp_path, monkeypatch):
    """The four trainers on the open data of StatsBomb."""
    kick = {"xg": 0.2, "result_id": FAIL, "bodypart_id": 0}
    kicks = [kick | {"team_id": team, "type_id": kind} for team in (1, 2) for kind in (PASS, SHOT)]

    def load(ref, *, preserve_native=(), cache_dir=None):
        if ref.match_id == "102":
            raise ValueError("a damaged file")
        actions = make_actions(kicks, game_id=int(ref.match_id))
        return LoadedMatch("statsbomb", ref.match_id, actions, pd.DataFrame(), 1, None, None)

    refs = [sbod.OpenDataRef(43, 106, match_id, 1, "2022-12-18") for match_id in ("101", "102")]
    monkeypatch.setattr(sbod, "assert_statsbomb_open_data_mode", lambda: None)
    monkeypatch.setattr(sbod, "all_open_competitions", lambda: [(43, 106)])
    monkeypatch.setattr(sbod, "list_open_data_refs", lambda comps, **caps: refs)
    monkeypatch.setattr(sbod, "load_open_data_match", load)
    _assert_it_stops(module, [], tmp_path, stage="extract", key="statsbomb__102")


def _damage(dataset: Path, stem: str) -> None:
    """The frame file of one match loses all but its provider, which the list of the matches reads."""
    (path,) = dataset.glob(f"shards/*/{stem}.parquet")
    pd.DataFrame({"source_provider": [stem.partition("__")[0]]}).to_parquet(path, index=False)


@pytest.mark.parametrize(
    ("stage", "dataset", "stem"),
    [("extract", "sb", "statsbomb__2"), ("pool", "gs", "gradientsports__2"), ("deploy", "gs2", "gradientsports__2")],
)
def test_a_damaged_staged_match_stops_the_fit_of_the_receiver(stage, dataset, stem, tmp_path):
    """Its training matches, the matches of its pool, and the matches of its deployment check."""
    data = tmp_path / "data"
    _stage(data, "sb", [_match(1), _match(2)])
    for name in ("gs", "gs2"):
        _stage(data, name, [_gs_match(1), _gs_match(2)])
    _damage(data / dataset, stem)
    owner = ["--dataset", "gs", "--provider", "gradientsports", "--feature-set", "owner", "--deployment-dataset", "gs2"]
    args = {
        "extract": ["--dataset", "sb"],
        "pool": ["--dataset", "sb", "--pool-dataset", "gs", "--pool-provider", "gradientsports"],
        "deploy": [*owner, "--public-bundle", str(_public_bundle(tmp_path / "public"))],
    }[stage]
    _assert_it_stops("train_receiver_model", [*args, *_BASE], tmp_path, stage=stage, key=stem)


def test_a_damaged_staged_match_stops_the_fit_of_the_outfield_ghost(tmp_path):
    corpus = build_outfield_corpus(tmp_path / "data" / "toy", n_games=4, heavy_frames=25)
    _damage(corpus, "gradientsports__102")
    args = ["--dataset", "toy", "--variant", "default", "--n-estimators", "20", "--max-depth", "3", "--cv-folds", "2"]
    _assert_it_stops("train_ghost_outfield", args, tmp_path, stage="extract", key="gradientsports__102")


@pytest.mark.slow  # slow: two runs of the real command on the toy open data (ADR-023)
def test_the_same_command_reads_a_repaired_match_again_and_the_fit_ends(tmp_path):
    """The store of the first run stays. The second run tries the match that failed, and fits on all four."""
    pytest.importorskip("statsbombpy")
    events = build_open_data(tmp_path / "od") / "data" / "events"
    lost = (events / "7298.json").rename(tmp_path / "7298.json")
    out = tmp_path / "out"
    args = ["--competition-id", "43", "--season-id", "106", "--run-all", "--workers", "1", "--out", str(out)]
    with serve_open_data(tmp_path / "od") as url:
        env = {**os.environ, "SILLY_KICKS_OPEN_DATA_BASE": url}
        where = ("scripts.train_pass_completion", tmp_path / "store", tmp_path / "data")
        first = cli(*where, args, check=False, env=env)
        lost.rename(events / "7298.json")
        second = cli(*where, args, check=False, env=env)
    assert first.returncode == 3 and "incomplete: 0 pending, 1 failed (tolerance 0)" in first.stderr, first.stderr
    assert second.returncode == 0, second.stderr
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert (metrics["n_attempted"], metrics["n_failed"]) == (4, 0)
