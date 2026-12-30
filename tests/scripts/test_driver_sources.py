"""Neutral loader port (ADR-052 D14 / ADR-128): refs read the lock (HF) or the local tree (dev/toy)."""

from __future__ import annotations

import ast
import importlib
import json
import pathlib
import sys

import pandas as pd
import pytest

from scripts import _driver_sources as S
from scripts._toy_corpora import build_flat_corpus


def test_flat_refs_list_units_and_their_files(tmp_path):
    # A toy dataset name is never in datasets.lock.json: the lock answers for a recorded name.
    root = build_flat_corpus(tmp_path / "toyflat", n_games=3, providers=("skillcorner",))
    refs = S.staged_flat_refs(tmp_path, "toyflat")
    assert [r.stem for r in refs] == sorted(r.stem for r in refs)
    gen = next((root / "shards").iterdir()).name
    assert refs[0].files == (f"shards/{gen}/{refs[0].stem}.parquet", f"_actions/{refs[0].stem}.parquet")
    assert refs[0].source_provider == "skillcorner" and refs[0].key == (refs[0].provider, refs[0].game)


def test_a_selection_is_read_from_the_folder_of_its_store(one_store):
    assert S.dataset_dir("/d", "part") == S.dataset_dir("/d", "store") == pathlib.Path("/d/store")
    refs = S.staged_flat_refs("/d", "part")  # its own matches, in the generation of the store
    assert [r.files[0] for r in refs] == ["shards/g/skillcorner__1.parquet", "shards/g/skillcorner__2.parquet"]


def test_a_dataset_with_no_record_keeps_its_own_folder(one_store):
    assert S.dataset_dir("/d", "toy") == pathlib.Path("/d/toy") and S.dataset_dir("/d", None) == pathlib.Path("/d")


@pytest.mark.repo_guard
def test_driver_sources_carries_no_visibility_concept():
    src = pathlib.Path(S.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    mods = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert "scripts._loader_pining" not in mods and "scripts._corpus" not in mods


def test_loader_pining_still_exports_the_moved_names():
    from scripts import _loader_pining as P

    assert P.LoadedMatch is S.LoadedMatch and P.resolve_cache_dir is S.resolve_cache_dir
    assert P.CORPUS_CACHE_ENV == S.CORPUS_CACHE_ENV


def _tree(root, frame=b"frame", action=b"action", home=b"home", name="skillcorner__1"):
    for rel, data in (
        (f"shards/tok/{name}.parquet", frame),
        (f"_actions/{name}.parquet", action),
        (f"_home/{name}.json", home),
    ):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data)
    return S.tree_identity(root, sorted(root.glob("shards/**/*.parquet")))


def test_a_stored_tree_is_named_by_what_its_readers_take(tmp_path):
    """A copy has the same name. Another content of the same size, or another file name, gives another one. A file
    that no reader takes (a run's own output in the tree) changes nothing."""
    base = _tree(tmp_path / "a")
    assert _tree(tmp_path / "b") == base
    (tmp_path / "b" / "_shards").mkdir()
    (tmp_path / "b" / "_shards" / "out.parquet").write_bytes(b"result")
    assert _tree(tmp_path / "b") == base
    others = [
        _tree(tmp_path / "c", frame=b"FRAME"),
        _tree(tmp_path / "d", action=b"ACTION"),
        _tree(tmp_path / "e", home=b"HOME"),
        _tree(tmp_path / "f", name="skillcorner__2"),
    ]
    assert len({base, *others}) == 5


@pytest.mark.parametrize("driver", ["check_stage1_argmax", "measure_box_constant_delta", "measure_f1b_feature_delta"])
def test_a_second_tree_never_reuses_the_shards_of_the_first(driver, tmp_path, monkeypatch):
    """The driver's own token on two trees with the same file names: without the tree in it, the second run skipped
    each match and reported the first tree's results."""
    mod = importlib.import_module(f"scripts.{driver}")
    tokens = []

    class _StopError(Exception):
        pass

    def spy(*_args, token_inputs, **_kwargs):
        tokens.append(json.dumps(token_inputs, sort_keys=True, default=str))
        raise _StopError

    monkeypatch.setattr(mod, "for_each", spy)
    (tmp_path / "carrier_best.json").write_text(json.dumps({"beta": 0.0, "gamma": 0.25}), encoding="utf-8")
    extra = ["--actions-dir", "x", "--home-teams", "x", "--store", str(tmp_path / "s1.db")]
    for tree, frame in (("a", b"frame"), ("b", b"FRAME"), ("a", b"frame")):
        _tree(tmp_path / tree, frame=frame)
        argv = [driver, "--data-dir", str(tmp_path / tree), "--out", str(tmp_path / "out"), "--allow-dirty"]
        monkeypatch.setattr(sys, "argv", argv + (extra if driver == "check_stage1_argmax" else []))
        with pytest.raises(_StopError):
            mod.main()
    assert tokens[0] != tokens[1] and tokens[0] == tokens[2]


def test_a_staged_table_comes_in_the_one_id_form(tmp_path):
    """A store of an earlier release holds the event id of Gradient Sports as a number."""
    path = tmp_path / "gradientsports__1.parquet"
    pd.DataFrame({"game_id": ["1", "1"], "original_event_id": [71, 72], "action_id": [0, 1]}).to_parquet(path)
    table = S.read_dataset_parquet(path)
    assert table.to_dict("list") == {"game_id": ["1", "1"], "original_event_id": ["71", "72"], "action_id": [0, 1]}
