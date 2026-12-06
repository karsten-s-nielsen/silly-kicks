"""The xCross TF-19 paths that the toy parity test does not run (cycle 3a, Q7): the refusals and the probe admission.

`_tf19_block` runs on a hand-made probe sample; the store read and the three heavy validations are replaced, so
the test needs no corpus and no fitted model. It ran unchanged on the tree before cycle 3a and runs on the tree after.
"""

from __future__ import annotations

import json
import shutil
import types

import numpy as np
import pandas as pd
import pytest

import scripts._stages as stages
import scripts.train_xcross_attempt as trainer


class _Validations:
    """The three XCROSS_TRAINING calls of `_tf19_block`, with no fit; it records the probe's games."""

    def __init__(self):
        self.probe_games = None

    def gk_block_ablation(self, *_a, **_k):
        return {}

    def permutation_importance_report(self, *_a, **_k):
        return {}

    def gk_substitution_probe(self, _model, pf, **_k):
        self.probe_games = sorted(pf["game_id"])
        return {"tf19_ready": True}


def _block(monkeypatch, tmp_path, *, paired, probe_game_groups, train_games, frame_games, validations=None):
    sample = tmp_path / "sample"
    sample.mkdir()
    if frame_games is not None:  # None: the probe stage captured no cohort (an empty FileSet)
        pd.DataFrame({"game_id": frame_games}).to_parquet(sample / "frames.parquet")
        pd.DataFrame({"game_id": frame_games}).to_parquet(sample / "actions.parquet")
        meta = {
            "home_team_id": "1",
            "probe_matches": [["gradientsports", "m1"]],
            "match_groups": {"m1": probe_game_groups},
        }
        (sample / "meta.json").write_text(json.dumps(meta))
    monkeypatch.setattr(stages, "materialize_fileset", lambda _ctx, _st, _key, dest: shutil.copytree(sample, dest))
    monkeypatch.setattr(trainer, "XCROSS_TRAINING", validations or _Validations())
    n = len(train_games)
    cfg = {"negative_subsample": None, "seed": 0, "run_paired": paired, "score_differential_range_probe": None}
    inp = types.SimpleNamespace(
        config=cfg,
        X=pd.DataFrame({"f": np.zeros(n)}),
        y=np.zeros(n, int),
        groups=np.array(train_games, dtype=object),
        arms={"a": np.ones(n, bool)},
    )
    return trainer._tf19_block(None, inp, None, "a", {"a": {"params": {}, "providers": ["gradientsports"]}})


def test_no_probe_cohort_refuses(monkeypatch, tmp_path):
    # lines 591-595
    with pytest.raises(RuntimeError, match="captured no cohort"):
        _block(monkeypatch, tmp_path, paired=False, probe_game_groups=[], train_games=["g1"], frame_games=None)


def test_admitted_probe_keeps_only_held_out_frames(monkeypatch, tmp_path):
    # lines 614-617: g9 is held out and g1 is in training, so the probe sees g9's frames only
    v = _Validations()
    out = _block(
        monkeypatch,
        tmp_path,
        paired=True,
        probe_game_groups=["g9"],
        train_games=["g1"],
        frame_games=["g1", "g9"],
        validations=v,
    )
    assert v.probe_games == ["g9"]
    assert out["probe_gated_on_held_out"] is True


def test_admitted_probe_in_training_refuses_as_a_unit_failure(monkeypatch, tmp_path):
    # lines 611-612: the M6 refusal (a SystemExit) becomes a RuntimeError, so a stage unit fails and never exits
    with pytest.raises(RuntimeError, match="in-sample"):
        _block(monkeypatch, tmp_path, paired=True, probe_game_groups=["g1"], train_games=["g1"], frame_games=["g1"])


def test_admitted_held_out_games_with_no_frames_refuse(monkeypatch, tmp_path):
    # lines 618-621: the held-out game g9 has no frame in the sample
    with pytest.raises(RuntimeError, match="ZERO frames"):
        _block(monkeypatch, tmp_path, paired=True, probe_game_groups=["g9"], train_games=["g1"], frame_games=["g5"])


def test_single_candidate_probe_in_training_ships_with_a_note(monkeypatch, tmp_path, capsys):
    # lines 623-627: not admitted, every probe game in training -> a loud note, and the record says so
    out = _block(monkeypatch, tmp_path, paired=False, probe_game_groups=["g1"], train_games=["g1"], frame_games=["g1"])
    assert "NOT held-out" in capsys.readouterr().err
    assert out["probe_gated_on_held_out"] is False
    assert out["probe_sample_in_training_folds"] == {"m1": True}
