"""The sigma-sweep tuner as an ADR-128 pipeline (refit 4.144.0, the HF move): one unit per staged match, resumable.

tests/scripts/ has NO __init__.py; conftest puts scripts/ on sys.path.
"""

from __future__ import annotations

import pandas as pd

import scripts.tune_structural_pass_sigma as mod


def test_the_pipeline_loads_each_match_once_and_resumes(tmp_path, monkeypatch):
    import scripts._driver_sources as sources
    from scripts._toy_corpora import build_flat_corpus, stage_homes
    from tests.scripts._stage_harness import export, run_in_process

    calls: list[str] = []
    real_load = sources.staged_load

    def load(*a, **k):
        calls.append("load")
        return real_load(*a, **k)

    monkeypatch.setattr(sources, "staged_load", load)
    # Stub the per-match sweep + the report table so the test exercises the units, not the sigma kernel.
    monkeypatch.setattr(mod, "_match_records", lambda item: pd.DataFrame({"sigma": [15.0], "sgm": [1.0]}))
    monkeypatch.setattr(mod, "report", lambda df: [f"rows={len(df)}"])
    data = tmp_path / "data"
    stage_homes(build_flat_corpus(data / "tc", n_games=2, providers=("gradientsports",), n_frames=4))
    args = ["--dataset", "tc", "--n-matches", "2"]

    ctx = run_in_process(mod.PIPELINE, args, store=tmp_path / "store", data_root=data)
    assert calls == ["load", "load"]  # one load per match
    out = export(ctx, tmp_path / "out")
    assert (out / "tune_structural_pass_sigma.out").read_text(encoding="utf-8").splitlines() == ["rows=2"]
    run_in_process(mod.PIPELINE, args, store=tmp_path / "store", data_root=data)
    assert calls == ["load", "load"], "resume re-loaded a match whose unit was already done"
