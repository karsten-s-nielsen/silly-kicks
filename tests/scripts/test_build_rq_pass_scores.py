"""Task 3/4: the corpus-pass driver `scripts/build_rq_pass_scores.py`."""

from __future__ import annotations

import pytest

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


@pytest.mark.repo_guard
def test_main_writes_pass_scores_and_stamps_provenance(tmp_path, monkeypatch, mini_actions, mini_frames):
    import json
    import sys

    from _fake_corpus import SpyLoader, install_fake_corpus, make_loaded, make_ref

    install_fake_corpus(
        monkeypatch,
        B,
        refs=[make_ref("gradientsports", "m1")],
        loader=SpyLoader(
            {("gradientsports", "m1"): make_loaded("gradientsports", "m1", actions=mini_actions, frames=mini_frames)}
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_rq_pass_scores.py",
            "--out",
            str(tmp_path / "out"),
            "--shard-root",
            str(tmp_path / "sh"),
            "--allow-dirty",
            "--min-passes",
            "1",
            "--min-completed",
            "1",
        ],
    )
    B.main()
    man = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert man["schema"] == "rq-scores-4" and man["n_passes"] > 0
    assert isinstance(man["run_tree_dirty"], bool) and man["run_commit"]


@pytest.mark.repo_guard
def test_main_deleak_wiring_runs_with_receiver_model(tmp_path, monkeypatch, mini_actions, mini_frames):
    """L1: exercise the --receiver-model wiring end-to-end (from_variant -> threaded into score_match ->
    the receiver_model generation token). The de-leak SEMANTICS are unit-tested in test_rq_corpus_deleak;
    this pins that the driver path itself runs and writes output."""
    import json
    import sys

    import numpy as np
    import pandas as pd

    from silly_kicks.tracking._receiver import ReceiverModel

    intended = pd.DataFrame({"ball_dist": [15.0] * 12, "lane_pressure": [0.0] * 12, "space": [12.0] * 12})
    others = pd.DataFrame({"ball_dist": [15.0] * 12, "lane_pressure": [1.5] * 12, "space": [4.0] * 12})
    fitted = ReceiverModel("public").fit(
        pd.concat([intended, others], ignore_index=True), np.array([1] * 12 + [0] * 12)
    )
    monkeypatch.setattr(ReceiverModel, "from_variant", classmethod(lambda cls, key: fitted))

    from _fake_corpus import SpyLoader, install_fake_corpus, make_loaded, make_ref

    install_fake_corpus(
        monkeypatch,
        B,
        refs=[make_ref("gradientsports", "m1")],
        loader=SpyLoader(
            {("gradientsports", "m1"): make_loaded("gradientsports", "m1", actions=mini_actions, frames=mini_frames)}
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_rq_pass_scores.py",
            "--out",
            str(tmp_path / "out"),
            "--shard-root",
            str(tmp_path / "sh"),
            "--receiver-model",
            "gs_owner",
            "--allow-dirty",
            "--min-passes",
            "1",
            "--min-completed",
            "1",
        ],
    )
    B.main()
    man = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert man["n_passes"] > 0  # the --receiver-model wiring executed without error and scored passes


def test_help_parses_and_exits_zero():
    import sys

    import pytest

    with pytest.raises(SystemExit) as exc:
        old = sys.argv
        sys.argv = ["build_rq_pass_scores.py", "--help"]
        try:
            B.main()
        finally:
            sys.argv = old
    assert exc.value.code == 0


def _lane_result(nan_lane: bool):
    from silly_kicks.tracking import LaneControlResult

    b = float("nan") if nan_lane else 0.6
    return LaneControlResult(b, 0.6, 0.6, 0.4, 0.4, 0.4, True, True, True)


def test_an_incomplete_frame_keeps_the_pass_with_every_lane_value_missing(monkeypatch, mini_actions, mini_frames):
    """ADR-143 point 7: on IncompleteFrameError the pass keeps its row; the six lane values are NaN and
    `n_blocked` / `is_blocked_majority` are <NA> in nullable columns, never 0 / False."""
    import pandas as pd

    from silly_kicks.tracking import IncompleteFrameError

    def incomplete(*_args, **_kwargs):
        raise IncompleteFrameError("lane_control: a needed row is incomplete (player_id 11: no position)")

    complete = B.score_match(mini_actions, mini_frames)
    monkeypatch.setattr(B, "lane_control", incomplete)
    out = B.score_match(mini_actions, mini_frames)
    assert len(out) == len(complete) > 0  # every pass keeps its row
    lane = ["p_blocked_center", "p_blocked_mean", "p_blocked_max", "p_received_center", "p_received_left"]
    assert out[[*lane, "p_received_right"]].isna().all().all()
    assert out["n_blocked"].dtype == "Int64" and out["n_blocked"].isna().all()
    assert out["is_blocked_majority"].dtype == "boolean" and out["is_blocked_majority"].isna().all()
    pd.testing.assert_series_equal(out["control"], complete["control"])  # the pitch control is not a lane value


def test_a_nan_lane_probability_gives_a_missing_count_not_zero(monkeypatch, mini_actions, mini_frames):
    """A NaN probability compares False: the count and the majority are <NA>, not 0 / False (ADR-143 point 7).
    The complete result keeps its count (both sides)."""
    monkeypatch.setattr(B, "lane_control", lambda *_a, **_k: _lane_result(nan_lane=True))
    out = B.score_match(mini_actions, mini_frames)
    assert out["n_blocked"].isna().all() and out["is_blocked_majority"].isna().all()
    monkeypatch.setattr(B, "lane_control", lambda *_a, **_k: _lane_result(nan_lane=False))
    out = B.score_match(mini_actions, mini_frames)
    assert (out["n_blocked"] == 3).all() and out["is_blocked_majority"].all()


def test_a_goal_end_unresolved_error_still_stops_the_match(monkeypatch, mini_actions, mini_frames):
    """The driver catches IncompleteFrameError only: a GoalEndUnresolvedError (also a ValueError) stops the match."""
    from silly_kicks.tracking import GoalEndUnresolvedError

    def unresolved(*_args, **_kwargs):
        raise GoalEndUnresolvedError("lane_control: the attacked goal is unresolved")

    monkeypatch.setattr(B, "lane_control", unresolved)
    with pytest.raises(GoalEndUnresolvedError):
        B.score_match(mini_actions, mini_frames)
