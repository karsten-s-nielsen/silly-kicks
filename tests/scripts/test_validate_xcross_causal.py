"""The xCross causal validator as an ADR-128 pipeline (refit 4.144.0, the HF move): one unit per staged match,
resumable.

tests/scripts/ has NO __init__.py; conftest puts scripts/ on sys.path.
"""

from __future__ import annotations

import json

import pandas as pd

import scripts.validate_xcross_causal as mod


def test_the_pipeline_walks_each_staged_match_once_and_resumes(tmp_path, monkeypatch):
    import silly_kicks.causal.opportunities as opp
    from scripts._toy_corpora import build_flat_corpus, stage_homes
    from tests.scripts._stage_harness import export, run_in_process

    calls: list[str] = []

    def spy(frames, actions, **k):
        # A cheap opportunity stub whose carrier coverage is below the gate -> the run takes the
        # `no_eligible_provider` branch and never reaches the (heavy) causal analysis.
        calls.append("build")
        return pd.DataFrame({"carrier_resolved": [False]})

    monkeypatch.setattr(opp, "build_opportunities", spy)
    data = tmp_path / "data"
    stage_homes(build_flat_corpus(data / "tc", n_games=2, providers=("gradientsports",), n_frames=4))
    args = ["--dataset", "tc", "--providers", "gradientsports"]

    ctx = run_in_process(mod.PIPELINE, args, store=tmp_path / "store", data_root=data)
    m = json.loads((export(ctx, tmp_path / "out") / "metrics.json").read_text(encoding="utf-8"))
    assert m["status"] == "no_eligible_provider"
    assert calls == ["build", "build"]  # one unit per match

    run_in_process(mod.PIPELINE, args, store=tmp_path / "store", data_root=data)
    assert calls == ["build", "build"], "resume re-built a match whose unit was already done"
