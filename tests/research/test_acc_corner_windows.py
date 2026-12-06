"""`acc_corner_windows` (spec r15 sections 5.2 and 8): the corner readers on the corners with no kick time.

For the SkillCorner matches of a stage: ``identify_corners`` -> ``add_corner_windows`` -> the run encoding, the routine
features, the chance quality, and the two drivers' snapshot rows. Over the corners with no kick time, each count of
non-missing values (and of snapshot rows) must be 0. Contacts are detected ONCE per match and passed to every reader."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from scripts._toy_corpora import build_corner_corpus
from tests.research._atr_fixtures import atr, run

M = atr("acc_corner_windows")


def _skillcorner_unit(tmp_path, placeholder: bool):
    root = build_corner_corpus(tmp_path / "corners", n_games=2, providers=("skillcorner",))
    stem = sorted(p.stem for p in (root / "_actions").glob("skillcorner__*.parquet"))[0]
    actions = pd.read_parquet(root / "_actions" / f"{stem}.parquet")
    frames = pd.read_parquet(next((root / "shards").glob(f"*/{stem}.parquet")))
    actions["time_source"] = pd.array(["event"] * len(actions), dtype="string")
    if placeholder:  # a derived corner with no measured time: no kick time, every reader must leave it empty
        first_corner = actions.index[actions["type_id"].isin([5, 6])][0]
        actions.loc[first_corner, "time_source"] = "placeholder"
    return frames, actions, f"{stem}.parquet"


def test_the_readers_leave_a_no_kick_corner_empty(tmp_path):
    frames, actions, _name = _skillcorner_unit(tmp_path, placeholder=True)
    m = M.match_counts(frames, actions)
    assert m["no_kick"] >= 1
    assert (m["run_vals"], m["routine_vals"], m["dom_not_minus1"], m["chance_vals"], m["snapshot_rows"]) == (
        0,
        0,
        0,
        0,
        0,
    )


def test_a_reader_that_fills_a_no_kick_corner_is_counted(tmp_path, monkeypatch):
    frames, actions, _name = _skillcorner_unit(tmp_path, placeholder=True)
    real = M.compute_corner_run_encoding

    def leaky(windowed, frames_, model):
        enc = real(windowed, frames_, model=model)
        run_cols = [c for c in enc.columns if c.startswith("run_")]
        enc[run_cols] = enc[run_cols].fillna(1.0)  # the defect: a value on a corner with no kick time
        return enc

    monkeypatch.setattr(M, "compute_corner_run_encoding", leaky)
    assert M.match_counts(frames, actions)["run_vals"] > 0


def test_contacts_are_detected_once_per_match(tmp_path, monkeypatch):
    from silly_kicks.tracking import _ball_contact

    frames, actions, _name = _skillcorner_unit(tmp_path, placeholder=True)
    calls = []
    real = _ball_contact.detect_ball_contacts
    monkeypatch.setattr(_ball_contact, "detect_ball_contacts", lambda f, *a, **k: calls.append(1) or real(f, *a, **k))
    M.match_counts(frames, actions)
    assert len(calls) == 1


def test_the_pipeline_passes_on_the_toy_stage(tmp_path):
    data = tmp_path / "data"
    root = build_corner_corpus(data / "stage", n_games=2, providers=("skillcorner",))
    for p in (root / "_actions").glob("*.parquet"):
        a = pd.read_parquet(p)
        a["time_source"] = pd.array(["placeholder" if t in (5, 6) else "event" for t in a["type_id"]], dtype="string")
        a.to_parquet(p, index=False)
    out = run("acc_corner_windows", tmp_path, data, ["--dataset", "stage"])
    values = json.loads((out / "acc_corner_windows.json").read_text(encoding="utf-8"))
    assert values["result"] == "PASS" and values["total"]["no_kick"] >= 1
    assert "RESULT PASS" in (out / "acc_corner_windows.out").read_text(encoding="utf-8")


@pytest.mark.parametrize("module", ["scripts.build_corner_routines", "scripts.validate_corners"])
def test_the_driver_readers_take_precomputed_contacts(tmp_path, module):
    import importlib
    import types

    from silly_kicks.tracking._ball_contact import detect_ball_contacts

    frames, actions, _name = _skillcorner_unit(tmp_path, placeholder=False)
    item = types.SimpleNamespace(actions=actions, frames=frames, provider="skillcorner")
    mod = importlib.import_module(module)
    if module.endswith("build_corner_routines"):
        a, b = mod._snapshot_rows(item), mod._snapshot_rows(item, contacts=detect_ball_contacts(frames))
    else:
        zone = M.bundled_models()[0]
        a, b = mod._divergence_rows(item, zone), mod._divergence_rows(item, zone, contacts=detect_ball_contacts(frames))
    pd.testing.assert_frame_equal(a, b)
    assert np.isfinite(len(a))
