"""TF-19 sign-off package: the Layer 2 spells pass feeding the ATT power leg.

Since refit 4.144.0 it is an ADR-128 pipeline over the staged tracking corpus: one unit per match, then the
report unit (the spells table and the corpus manifest, aggregated by `_aggregate_manifests`). The executor shards
and resumes the units, so the DGX partition flags (`--match-ids-json` slices, `--reduce-only`, `--list-matches`) and
their per-worker manifests are gone; what they protected -- each match counted once, a resume that recomputes
nothing -- is pinned below on the pipeline."""

from __future__ import annotations

import json

import pytest

import scripts.build_layer2_spells as mod  # bare import: tests/scripts/ has NO __init__.py


def _write(dest, name, payload):
    (dest / f"manifest_{name}.json").write_text(json.dumps(payload), encoding="utf-8")


def test_treated_prevalence_is_reported_at_CORPUS_scope(tmp_path):
    """A rare treatment is invisible per match -- one match can legitimately contain zero treated
    spells -- but it decides the entire power curve, because cluster resamples drawn from a corpus
    with almost no treated units carry a single treatment class and are not estimable at all."""
    _write(tmp_path, "p0", {"n_matches": 8, "n_spells": 4000, "n_treated": 10})
    _write(tmp_path, "p1", {"n_matches": 8, "n_spells": 6000, "n_treated": 30})
    got = mod._aggregate_manifests(tmp_path)
    assert got["n_spells"] == 10000
    assert got["n_treated"] == 40
    assert got["treated_prevalence"] == pytest.approx(0.004)


def test_prevalence_of_an_empty_corpus_is_None_not_a_zero_division(tmp_path):
    """None says "no spells were built"; 0.0 would say "spells were built and none were treated"."""
    got = mod._aggregate_manifests(tmp_path)
    assert got["treated_prevalence"] is None
    assert got["n_spells"] == 0


def test_a_ZERO_prevalence_corpus_reports_0_not_None(tmp_path):
    """The other side of the test above: spells exist, none treated. That is a real, reportable
    finding (the design never fires) and must be distinguishable from "nothing ran"."""
    _write(tmp_path, "p0", {"n_matches": 4, "n_spells": 500, "n_treated": 0})
    got = mod._aggregate_manifests(tmp_path)
    assert got["treated_prevalence"] == 0.0
    assert got["n_spells"] == 500


def _stub_spells(monkeypatch, calls: list[str]):
    """The spell builder and its confounder join replaced by a two-spell stub (one treated); every load is
    recorded in ``calls``."""
    import pandas as pd

    import scripts._driver_sources as sources
    import silly_kicks.causal as causal
    import silly_kicks.causal._confounders as conf

    spells = pd.DataFrame({"Z": [0, 1], "r": [1.0, 2.0], "theta": [0.1, 0.2]})
    real_load = sources.staged_load

    def load(*a, **k):
        calls.append("load")
        return real_load(*a, **k)

    monkeypatch.setattr(sources, "staged_load", load)
    monkeypatch.setattr(causal, "build_opportunities", lambda *a, **k: spells.copy())
    monkeypatch.setattr(causal, "layer2_config", lambda *a, **k: object())
    monkeypatch.setattr(conf, "join_layer2_confounders", lambda sp, **k: sp)


def _run(tmp_path, n_games: int = 1):
    """The pipeline in process on ``n_games`` staged Gradient Sports matches (the corpus built once)."""
    from scripts._toy_corpora import build_flat_corpus, stage_homes
    from tests.scripts._stage_harness import export, run_in_process

    data = tmp_path / "data"
    if not data.exists():
        stage_homes(build_flat_corpus(data / "tc", n_games=n_games, providers=("gradientsports",), n_frames=4))
    ctx = run_in_process(mod.PIPELINE, ["--dataset", "tc"], store=tmp_path / "store", data_root=data)
    return export(ctx, tmp_path / "out")


def test_the_pipeline_walks_a_match_end_to_end_and_writes_its_table(tmp_path, monkeypatch):
    """Executes the real control flow: unit work, counters, the report's corpus aggregate and both files.

    This exists because a refactor once moved the per-match shard write onto a `tag` bound AFTER the
    loop -- a NameError on the first match, invisible to compile checks, to lint, and to every unit
    test of the helpers. Only running the whole pipeline catches that shape."""
    import pandas as pd

    _stub_spells(monkeypatch, [])
    out = _run(tmp_path)
    table = pd.read_parquet(out / "layer2_spells.parquet")
    assert len(table) == 2 and set(table["provider"]) == {"gradientsports"}
    corpus = json.loads((out / "layer2_spells_manifest.json").read_text(encoding="utf-8"))
    assert (corpus["n_matches"], corpus["n_spells"], corpus["n_treated"]) == (1, 2, 1)
    assert corpus["spells_path"] == "layer2_spells.parquet" and corpus["n_rows_written"] == 2


def test_a_resume_reloads_no_finished_match_and_counts_each_match_ONCE(tmp_path, monkeypatch):
    """resume-before-load (spec section 4.3): a done unit is never handed to `load` again. And the counts of a
    resumed run are the corpus once -- MEASURED on the DGX (combined-cycle Phase B): a counting pass over two
    finished workers reported ``n_matches: 128`` for a 64-match corpus."""
    calls: list[str] = []
    _stub_spells(monkeypatch, calls)
    first = json.loads((_run(tmp_path, n_games=2) / "layer2_spells_manifest.json").read_text(encoding="utf-8"))
    assert calls == ["load", "load"]
    second = json.loads((_run(tmp_path, n_games=2) / "layer2_spells_manifest.json").read_text(encoding="utf-8"))
    assert calls == ["load", "load"], "resume re-loaded a match whose unit was already done"
    for corpus in (first, second):
        assert (corpus["n_matches"], corpus["n_spells"], corpus["n_treated"]) == (2, 4, 2)
        assert corpus["commit_consistent"] is True and corpus["n_counters_unrecorded"] == 0
