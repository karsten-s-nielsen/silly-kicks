"""`scripts/calibrate_tracking_defaults.py` as an ADR-128 pipeline (refit 4.144.0: the HF move).

The fold (the Optuna objective's INPUT: every selected tracking unit's actions, frames and home team) is loaded in
the one ``study`` unit from the staged ``tracking_corpus``; Stage 2's frozen xT is fit on a HELD-OUT events corpus
(``events_corpus``: at most 8 units per provider, none of the calibration matches) and its carrier params come from
the Stage-1 selection artifact, a declared campaign input (``carrier_selected.json``). Stage 1 also writes
``carrier_best.json`` (the raw sweep best). Toy: staged synthetic carrier matches."""

from __future__ import annotations

import json

import pytest

MODULE = "scripts.calibrate_tracking_defaults"


def _run(tmp_path, monkeypatch, *args, env=None):
    from scripts import calibrate_tracking_defaults as C
    from scripts._toy_corpora import TOY_PARAMS, build_toy_for
    from tests.scripts._stage_harness import export, run_in_process

    for k, v in (env or {}).items():
        monkeypatch.setenv(k, v)
    data = build_toy_for(MODULE, tmp_path / "data")
    argv = list(args) or list(TOY_PARAMS[MODULE])
    ctx = run_in_process(C.PIPELINE, argv, store=tmp_path / "store", data_root=data)
    return export(ctx, tmp_path / "out"), data


def test_stage1_writes_the_report_and_the_raw_best(tmp_path, monkeypatch):
    out, _data = _run(tmp_path, monkeypatch)
    names = sorted(f.name for f in out.iterdir())
    assert names == ["calibration_report.json", "calibration_report.md", "carrier_best.json", "stage1_trials.json"]
    report = json.loads((out / "calibration_report.json").read_text(encoding="utf-8"))
    manifest = report["calibration_manifest"]
    assert manifest["stage"] == "1" and manifest["source"] == "tracking_corpus"
    assert sorted(manifest["match_ids"]) == ["skillcorner"] and len(manifest["match_ids"]["skillcorner"]) == 3
    assert report["run_commit"] and "run_tree_dirty" in report
    best = json.loads((out / "carrier_best.json").read_text(encoding="utf-8"))
    assert sorted(best) == ["beta", "gamma"]
    # the completed trials check_stage1_argmax reads (the sqlite store is a temporary file of the unit)
    trials = json.loads((out / "stage1_trials.json").read_text(encoding="utf-8"))
    assert [t["number"] for t in trials] == sorted(t["number"] for t in trials) and len(trials) == 2
    assert all(sorted(t) == ["beta", "gamma", "number", "value"] for t in trials)
    assert {"beta": best["beta"], "gamma": best["gamma"]} in [{"beta": t["beta"], "gamma": t["gamma"]} for t in trials]


def test_the_held_out_xt_corpus_excludes_the_calibration_matches_and_caps_each_provider():
    import types

    from scripts import calibrate_tracking_defaults as C

    refs = [types.SimpleNamespace(provider=p, game=str(m), key=(p, str(m))) for p in ("a", "b") for m in range(12)]
    held = C._held_out_refs(refs, calib_ids={"0", "1"}, per_provider_cap=8)
    assert [r.game for r in held if r.provider == "a"] == [str(m) for m in range(2, 10)]
    assert len([r for r in held if r.provider == "b"]) == 8
    assert not {r.game for r in held} & {"0", "1"}


def test_stage2_fits_the_held_out_xt_and_reads_the_declared_carrier_selection(tmp_path, monkeypatch):
    """The Stage-2 wiring with the objective stubbed (its numerics are `run_stage`'s tests): the frozen xT comes
    from the held-out events units, the carrier params from the declared selection, and both reach `run_stage`."""
    import hashlib

    from scripts import _driver_sources as dsrc
    from scripts import calibrate_tracking_defaults as C

    seen = {}
    real_run_stage = C.run_stage

    def spy(**kw):
        seen.update(kw)
        kw["n_trials"] = 1
        return real_run_stage(**{**kw, "stage": 1, "xt": None, "carrier_params": None})

    monkeypatch.setattr(C, "run_stage", spy)
    sel = tmp_path / "campaign" / "rk1" / "select" / "g1" / "_output.files"
    sel.mkdir(parents=True)
    payload = json.dumps({"beta": 0.4, "gamma": 1.5, "run_commit": "a" * 40, "run_tree_dirty": False}).encode()
    (sel / "carrier_selected.json").write_bytes(payload)
    decl = [
        {
            "root": str(tmp_path / "campaign"),
            "run_key": "rk1",
            "path": "select/g1/_output.files/carrier_selected.json",
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    ]
    out, _data = _run(
        tmp_path,
        monkeypatch,
        "--dataset", "toyctd", "--probe-dataset", "toyctdev", "--stage", "2", "--providers", "skillcorner",
        "--n-trials", "1",
        env={dsrc.CAMPAIGN_INPUTS_ENV: json.dumps(decl), "TMPDIR": str(tmp_path / "tmp")},
    )  # fmt: skip
    assert seen["stage"] == 2 and seen["carrier_params"]["beta"] == 0.4 and seen["carrier_params"]["gamma"] == 1.5
    assert seen["xt"].manifest()["source"] == "events_corpus:held-out"
    assert "calibration_xt.npz" in {f.name for f in out.iterdir()}


def test_stage2_refuses_without_the_carrier_selection(tmp_path, monkeypatch):
    from scripts import _driver_sources as dsrc
    from tests.scripts._stage_harness import StageIncompleteError

    with pytest.raises(StageIncompleteError):
        _run(
            tmp_path,
            monkeypatch,
            "--dataset", "toyctd", "--probe-dataset", "toyctdev", "--stage", "2", "--providers", "skillcorner",
            env={dsrc.CAMPAIGN_INPUTS_ENV: "[]"},
        )  # fmt: skip


def test_the_fold_loads_each_selected_unit_with_the_frame_cap(tmp_path, monkeypatch):
    """`--max-matches-per-provider` narrows the listing; `--tracking-limit` reaches every unit's load."""
    import scripts._driver_sources as dsrc

    seen_limits = []
    real = dsrc.staged_load

    def spy(data_root, dataset, ref, **kw):
        seen_limits.append(kw.get("tracking_limit"))
        return real(data_root, dataset, ref, **kw)

    monkeypatch.setattr(dsrc, "staged_load", spy)
    out, _data = _run(
        tmp_path,
        monkeypatch,
        "--dataset", "toyctd", "--probe-dataset", "toyctdev", "--stage", "1", "--providers", "skillcorner",
        "--n-trials", "1", "--max-matches-per-provider", "2", "--tracking-limit", "7",
    )  # fmt: skip
    manifest = json.loads((out / "calibration_report.json").read_text(encoding="utf-8"))["calibration_manifest"]
    assert len(manifest["match_ids"]["skillcorner"]) == 2 and seen_limits == [7, 7]
