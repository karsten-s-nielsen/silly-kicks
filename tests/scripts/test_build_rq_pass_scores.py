"""Task 3/4: the corpus-pass driver `scripts/build_rq_pass_scores.py` (an ADR-128 pipeline since refit 4.144.0)."""

from __future__ import annotations

from scripts import build_rq_pass_scores as B


def test_shard_has_declared_columns(mini_actions, mini_frames):
    out = B.score_match(mini_actions, mini_frames)
    # keys the rows ACTUALLY carry, not a selection to the declaration
    assert set(out.columns) == set(B._EMITTED_SHARD_COLUMNS)
    assert (out["p_blocked_mean"] >= 0.0).all()  # p_blocked is an unbounded blocking intensity, not [0,1]
    assert (out["p_received_center"] >= 0.0).all()  # per-lane survival, stored for the margin score
    assert out["n_blocked"].isin([0, 1, 2, 3]).all()  # the per-lane p_blocked>p_received count
    assert out["control"].between(0.0, 1.0).all()


def test_assert_emitted_schema_rejects_drift():
    """M5: the shard-schema check compares the keys the rows ACTUALLY carry, so a dropped/renamed/added
    key FAILS at the first shard -- it is NOT a selection to the declaration (which would mask drift)."""
    import pandas as pd
    import pytest

    ok = pd.DataFrame([{c: 0 for c in B._EMITTED_SHARD_COLUMNS}])
    B._assert_emitted_schema(ok, B._EMITTED_SHARD_COLUMNS)  # exact match: no raise
    dropped = pd.DataFrame([{c: 0 for c in B._EMITTED_SHARD_COLUMNS if c != "control"}])
    with pytest.raises(AssertionError):
        B._assert_emitted_schema(dropped, B._EMITTED_SHARD_COLUMNS)
    extra = pd.DataFrame([{**{c: 0 for c in B._EMITTED_SHARD_COLUMNS}, "surprise": 1}])
    with pytest.raises(AssertionError):
        B._assert_emitted_schema(extra, B._EMITTED_SHARD_COLUMNS)


def test_lane_scoring_non_degenerate(mini_actions, mini_frames):
    out = B.score_match(mini_actions, mini_frames)
    # action 0: away defender 20 at (45,34) sits on the (30,34)->(58,34) lane -> non-zero block
    a0 = out[out["action_id"] == 0].iloc[0]
    assert a0["p_blocked_max"] > 0.0


def _run_pipeline(tmp_path, actions, frames, *extra):
    """The pipeline in process on one staged Gradient Sports match (the mini fixture); its manifest."""
    import json

    from scripts._toy_corpora import stage_match
    from tests.scripts._stage_harness import export, run_in_process

    stage_match(tmp_path / "data" / "tc", "gradientsports", "m1", frames, actions, 1)
    args = ["--dataset", "tc", "--min-passes", "1", "--min-completed", "1", *extra]
    ctx = run_in_process(B.PIPELINE, args, store=tmp_path / "store", data_root=tmp_path / "data")
    out = export(ctx, tmp_path / "out")
    assert (out / "pass_scores.parquet").is_file()
    return json.loads((out / "manifest.json").read_text(encoding="utf-8"))


def test_the_pipeline_writes_pass_scores_and_stamps_provenance(tmp_path, mini_actions, mini_frames):
    man = _run_pipeline(tmp_path, mini_actions, mini_frames)
    assert man["schema"] == "rq-scores-2" and man["n_passes"] > 0
    assert isinstance(man["run_tree_dirty"], bool) and man["run_commit"]


def test_the_deleak_wiring_runs_with_receiver_model(tmp_path, monkeypatch, mini_actions, mini_frames):
    """L1: exercise the --receiver-model wiring end-to-end (from_variant -> threaded into score_match ->
    the receiver_model generation token). The de-leak SEMANTICS are unit-tested in test_rq_corpus_deleak;
    this pins that the pipeline path itself runs and writes output."""
    import numpy as np
    import pandas as pd

    from silly_kicks.tracking._receiver import ReceiverModel

    intended = pd.DataFrame({"ball_dist": [15.0] * 12, "lane_pressure": [0.0] * 12, "space": [12.0] * 12})
    others = pd.DataFrame({"ball_dist": [15.0] * 12, "lane_pressure": [1.5] * 12, "space": [4.0] * 12})
    fitted = ReceiverModel("public").fit(
        pd.concat([intended, others], ignore_index=True), np.array([1] * 12 + [0] * 12)
    )
    monkeypatch.setattr(ReceiverModel, "from_variant", classmethod(lambda cls, key: fitted))
    B._receiver.cache_clear()  # the variant cache must not serve (or keep) the stub across tests
    try:
        man = _run_pipeline(tmp_path, mini_actions, mini_frames, "--receiver-model", "gs_owner")
    finally:
        B._receiver.cache_clear()
    assert man["n_passes"] > 0  # the --receiver-model wiring executed without error and scored passes


def test_help_parses_and_exits_zero():
    import pytest

    from scripts._stages import main

    with pytest.raises(SystemExit) as exc:
        main(B.PIPELINE, ["--help"])
    assert exc.value.code == 0
