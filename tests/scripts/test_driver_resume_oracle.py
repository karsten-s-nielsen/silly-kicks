"""The double-invocation oracle: run a driver twice, prove the second run does no work.

WHY THIS EXISTS. Before this file, no test on any of the three resumable drivers exercised the
resume branch. `test_build_layer2_spells.py` runs `main()` once and asserts the shard exists, never
re-running to reach `if shard.is_file(): continue`; `test_build_gkdv_arm_values.py`'s tests never
touch the shard loop; and `test_an_EMPTY_shard_is_distinct_from_an_ABSENT_one` tests the resume
check's PRECONDITION rather than the skip. So the safety net covered writes and aggregation and was
blind to resume -- while the migration changes shard paths.

The empty-shard round trip is included deliberately. Losing it is invisible except as a slow resume,
and it is currently pinned for only one of the three drivers.

Built BEFORE any driver is touched, so it characterises today's correct behaviour and the migration
has to preserve it. A test written after the change would only describe the change.

Refit 4.144.0 moved `build_layer2_spells` onto an ADR-128 pipeline (one unit per staged match, then a report
unit); the oracle now runs the pipeline twice over one store and holds it to the same six properties. A unit's
result and its counters sidecar live in the store under the stage's generation.
"""

from __future__ import annotations

import shutil

import pandas as pd
import pytest

import scripts.build_layer2_spells as layer2


@pytest.fixture()
def stub_layer2(monkeypatch):
    """Stub the expensive builders; count entries into the real work. The second staged match is BARREN (its unit
    returns an empty frame)."""
    entered: list[str] = []

    import silly_kicks.causal as causal
    import silly_kicks.causal._confounders as conf

    def _build(frames, actions, **_kw):
        entered.append("build")
        return pd.DataFrame() if len(entered) % 2 == 0 else pd.DataFrame({"Z": [0, 1], "r": [1.0, 2.0]})

    monkeypatch.setattr(causal, "build_opportunities", _build)
    monkeypatch.setattr(causal, "layer2_config", lambda *a, **k: object())
    monkeypatch.setattr(conf, "join_layer2_confounders", lambda sp, **k: sp)
    return entered


def _run(tmp_path):
    """The pipeline over two staged matches (the corpus built once), its outputs exported to ``out``."""
    from scripts._toy_corpora import build_flat_corpus, stage_homes
    from tests.scripts._stage_harness import export, run_in_process

    data = tmp_path / "data"
    if not data.exists():
        stage_homes(build_flat_corpus(data / "tc", n_games=2, providers=("gradientsports",), n_frames=4))
    ctx = run_in_process(layer2.PIPELINE, ["--dataset", "tc"], store=tmp_path / "store", data_root=data)
    export(ctx, tmp_path / "out")
    return ctx


def _generation(tmp_path, ctx, stage: str):
    return tmp_path / "store" / ctx.generation(stage)


def test_layer2_second_run_does_NO_work(tmp_path, stub_layer2):
    _run(tmp_path)
    first = len(stub_layer2)
    assert first == 2, "the first run should have built both matches"

    _run(tmp_path)

    assert len(stub_layer2) == first, "the second run re-entered the expensive builder"


def test_layer2_second_run_produces_an_IDENTICAL_table(tmp_path, stub_layer2):
    _run(tmp_path)
    before = (tmp_path / "out" / "layer2_spells.parquet").read_bytes()
    _run(tmp_path)
    assert (tmp_path / "out" / "layer2_spells.parquet").read_bytes() == before


def test_layer2_a_BARREN_match_is_not_recomputed(tmp_path, stub_layer2):
    """The empty-unit round trip. A match producing zero rows must leave a DONE unit behind and be
    skipped on re-run -- otherwise every barren match recomputes forever, which is the exact cost
    this cycle exists to remove."""
    ctx = _run(tmp_path)
    assert ctx.summary("matches")["n_done"] == 2, "the barren match left no done unit, so a resume recomputes it"

    _run(tmp_path)

    assert len(stub_layer2) == 2, "the barren match was recomputed on resume"


def test_the_oracle_would_CATCH_a_broken_resume(tmp_path, stub_layer2):
    """Non-vacuity: with the unit results gone, the oracle must fail. Without this, a green
    oracle is indistinguishable from one that never exercised resume at all."""
    ctx = _run(tmp_path)
    first = len(stub_layer2)
    shutil.rmtree(_generation(tmp_path, ctx, "matches"))  # simulate a migration that lost resume

    _run(tmp_path)

    assert len(stub_layer2) > first, "the oracle cannot detect a lost resume -- it is vacuous"


def _manifest(tmp_path) -> dict:
    import json

    return json.loads((tmp_path / "out" / "layer2_spells_manifest.json").read_text(encoding="utf-8"))


def test_layer2_manifest_REPORTS_counters_it_could_not_replay(tmp_path, stub_layer2):
    """Corpus totals come from the per-unit counters sidecars. When a sidecar is absent -- one truncated by a
    kill -- the manifest has to SAY the totals under-report the corpus, instead of printing a smaller number
    that reads as complete.

    The report unit is re-run with its generation removed (a done report is otherwise reused as it is)."""
    ctx = _run(tmp_path)
    clean = _manifest(tmp_path)
    assert clean["n_counters_unrecorded"] == 0
    assert clean["n_matches"] == 2, "the first pass ran both, so its totals are complete"

    for sidecar in _generation(tmp_path, ctx, "matches").rglob("*.counters.json"):
        sidecar.unlink()
    shutil.rmtree(_generation(tmp_path, ctx, "report"))
    _run(tmp_path)

    resumed = _manifest(tmp_path)
    assert resumed["n_counters_unrecorded"] == 2, "the manifest hid that it could replay neither"
    # And the totals it does print are honestly ABSENT rather than a smaller-looking corpus.
    assert resumed.get("n_matches", 0) == 0


def test_the_sidecar_replay_is_what_keeps_a_resumed_manifest_complete(tmp_path, stub_layer2):
    """The other side. Leave the sidecars in place and the SAME re-run report -- whose units are all
    resumed, none rebuilt -- still reports the full corpus. Without this half, the test above passes on a
    build that lost counter replay entirely."""
    ctx = _run(tmp_path)
    shutil.rmtree(_generation(tmp_path, ctx, "report"))
    _run(tmp_path)

    resumed = _manifest(tmp_path)
    assert resumed["n_counters_unrecorded"] == 0
    assert resumed["n_matches"] == 2, "a fully resumed pass lost the corpus totals"
    assert len(stub_layer2) == 2, "and it rebuilt nothing"
