"""Task 6: the SB360 public-receiver training driver."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import scripts.train_receiver_model as TRM
from scripts.train_receiver_model import _R, _T


def _stage(root, name, matches):
    """Write ``matches`` (the old loader tuples ``(provider, mid, actions, frames, home[, visible_area])``)
    as ONE staged flat dataset ``root/name`` (``shards/<gen>/<provider>__<mid>.parquet`` + ``_actions/``):
    the layout every HF receiver job reads (ADR-123 Amendment B, ADR-128 decision P17)."""
    shards = root / name / "shards" / "g"
    acts = root / name / "_actions"
    shards.mkdir(parents=True, exist_ok=True)
    acts.mkdir(parents=True, exist_ok=True)
    for m in matches:
        prov, mid, actions, frames = m[0], m[1], m[2], m[3]
        frames.to_parquet(shards / f"{prov}__{mid}.parquet", index=False)
        actions.to_parquet(acts / f"{prov}__{mid}.parquet", index=False)
    if not matches:  # an empty dataset still has its one generation directory
        shards.mkdir(parents=True, exist_ok=True)
    return root


def _run(tmp_path, *args):
    """Run the receiver pipeline in-process over ``tmp_path/data``; return (ctx, exported metrics)."""
    from tests.scripts._stage_harness import export, run_in_process

    ctx = run_in_process(TRM.PIPELINE, list(args), store=tmp_path / "store", data_root=tmp_path / "data")
    out = export(ctx, tmp_path / "out")
    return ctx, json.loads((out / "metrics.json").read_text())


_BASE = ["--min-rows", "1", "--min-passes", "1", "--corpus-visibility", "restricted", "--corpus-n-matches", "2"]


_ACT_COLS = [
    "action_id",
    "game_id",
    "period_id",
    "time_seconds",
    "team_id",
    "player_id",
    "type_id",
    "result_id",
    "start_x",
    "start_y",
    "end_x",
    "end_y",
]


def _match(game_id: int):
    """3 SB360-style completed passes: the intended receiver sits ON the release->reception ray (so the
    TRAJECTORY strategy labels it, statsbomb -> trajectory) with off-ray teammates as negatives. The
    synthesis lives in ``scripts/_toy_corpora.receiver_match`` (ADR-128), shared with the toy corpus."""
    from scripts._toy_corpora import receiver_match

    actions, frames = receiver_match(game_id)
    return ("statsbomb", game_id, actions, frames, 1, None)


def test_main_trains_bundle_with_provenance_and_m2_distribution(tmp_path):
    _stage(tmp_path / "data", "sb", [_match(1), _match(2)])
    _ctx, man = _run(tmp_path, "--dataset", "sb", *_BASE)
    assert man["feature_set"] == "public" and man["n_matches"] == 2 and man["n_passes"] == 6
    assert man["run_commit"] and isinstance(man["run_tree_dirty"], bool)
    assert "mean" in man["candidate_count_distribution"]  # M2 shift-measurement
    # the bundle loads back through the full ADR-011 integrity path
    from silly_kicks.tracking._receiver import ReceiverModel

    m = ReceiverModel.load(tmp_path / "out")
    assert m.feature_set == "public"


def _gs_match(game_id: int):
    """A GS-style match: REAL tracking frames WITH velocity (the owner variant requires it), completed
    passes only. `--provider gradientsports` must route here via load_matches, NOT to SB360."""
    P, S = _T["pass"], _R["success"]
    acts, frames = [], []
    aid, t, fid = 1, 10.0, game_id * 1000
    for k in range(3):
        receiver = 10 + k
        acts.append((aid, game_id, 1, t, 1, 9, P, S, 50, 34, 60 + 3 * k, 34 + 6 * k))
        acts.append((aid + 1, game_id, 1, t + 0.5, 1, receiver, P, S, 60, 40, 30, 40))
        rows = [
            (True, pd.NA, pd.NA, False, 50.0, 34.0, 4.0, 0.0),  # ball moving +x
            (False, 9, 1, False, 50.0, 34.0, 0.0, 0.0),
            (False, 10, 1, False, 70.0, 30.0, 1.0, 0.0),
            (False, 11, 1, False, 60.0, 52.0, 0.0, 1.0),
            (False, 12, 1, False, 62.0, 16.0, 0.0, -1.0),
            (False, 20, 2, False, 58.0, 34.0, 0.0, 0.0),
            (False, 21, 2, False, 55.0, 45.0, 0.0, 0.0),
            (False, 30, 2, True, 100.0, 34.0, 0.0, 0.0),
        ]
        fr = pd.DataFrame(rows, columns=["is_ball", "player_id", "team_id", "is_goalkeeper", "x", "y", "vx", "vy"])
        fr["game_id"], fr["period_id"], fr["time_seconds"], fr["frame_id"] = game_id, 1, t, fid
        fr["source_provider"] = "gradientsports"
        frames.append(fr.astype({"player_id": "Int64", "team_id": "Int64"}))
        aid, t, fid = aid + 2, t + 5.0, fid + 1
    return ("gradientsports", game_id, pd.DataFrame(acts, columns=_ACT_COLS), pd.concat(frames, ignore_index=True), 1)


def _public_bundle(path):
    import numpy as np

    from silly_kicks.tracking._receiver import ReceiverModel

    X = pd.DataFrame({"ball_dist": [15.0] * 8, "lane_pressure": [0.0, 1.5] * 4, "space": [12.0, 4.0] * 4})
    ReceiverModel("public").fit(X, np.array([1, 0] * 4)).save(path)
    return path


def test_owner_run_records_m_a_resolution(tmp_path):
    """The owner (GS) variant records the M-A resolution in its provenanced manifest: velocity ablation
    (i, real) + -- given a public bundle and a deployment dataset -- the REAL deployment gate (ii), run as
    the ``deploy`` stage. Also pins that owner extraction runs on velocity frames end-to-end."""
    _stage(tmp_path / "data", "gs", [_gs_match(1), _gs_match(2)])
    pub = _public_bundle(tmp_path / "pub")
    args = ["--dataset", "gs", "--feature-set", "owner", "--provider", "gradientsports"]
    args += ["--public-bundle", str(pub), "--deployment-dataset", "gs", *_BASE]
    _ctx, man = _run(tmp_path, *args)
    assert man["feature_set"] == "owner" and man["provider"] == "gradientsports"
    assert "velocity_ablation" in man and "velocity_delta" in man["velocity_ablation"]  # M-A(i) real
    assert man["deployment"]["decisive"] is False  # M-A(ii): a completed-only corpus scores no failed pass


def test_resolve_deployment_runs_the_real_second_pass(tmp_path):
    """Exercise the REAL M-A(ii) plumbing (deploy[match] -> _deployment_counts_for_match -> pooled), not a
    mock. A completed-only corpus scores nothing on the FAILED subset -> non-decisive, but the second
    sharded pass runs end-to-end and persists one shard per match."""
    _stage(tmp_path / "data", "gs", [_gs_match(1)])
    pub = _public_bundle(tmp_path / "pub")
    args = ["--dataset", "gs", "--feature-set", "owner", "--provider", "gradientsports"]
    args += ["--public-bundle", str(pub), "--deployment-dataset", "gs", *_BASE]
    ctx, man = _run(tmp_path, *args)
    decision = man["deployment"]
    assert {"decisive", "margin", "public_top1", "owner_top1", "coverage"} <= set(decision)
    assert decision["decisive"] is False  # completed-only corpus -> nothing scored on the failed subset
    gen = tmp_path / "store" / ctx.generation("deploy")
    assert list(gen.glob("gradientsports__1.parquet"))  # the second pass persisted its shard


def _one_pass_match(*, receiver_in_frame: bool):
    """A single completed pass (real ids) whose next-touch receiver (player 10) is present or ABSENT in the
    frame -- for the id-strategy label / drop-on-no-match test (Q4)."""
    P, S = _T["pass"], _R["success"]
    rx = 10 if receiver_in_frame else 99
    acts = [
        (1, 7, 1, 10.0, 1, 9, P, S, 50, 34, 70, 34),
        (2, 7, 1, 10.5, 1, rx, P, S, 70, 34, 40, 34),  # receiver's next touch (id = rx)
    ]
    rows = [
        (True, pd.NA, pd.NA, False, 50.0, 34.0, 4.0, 0.0),
        (False, 9, 1, False, 50.0, 34.0, 0.0, 0.0),
        (False, 10, 1, False, 70.0, 34.0, 1.0, 0.0),
        (False, 11, 1, False, 55.0, 52.0, 0.0, 0.0),
        (False, 20, 2, False, 62.0, 34.0, 0.0, 0.0),
        (False, 30, 2, True, 100.0, 34.0, 0.0, 0.0),
    ]
    fr = pd.DataFrame(rows, columns=["is_ball", "player_id", "team_id", "is_goalkeeper", "x", "y", "vx", "vy"])
    fr["game_id"], fr["period_id"], fr["time_seconds"], fr["frame_id"] = 7, 1, 10.0, 700
    fr["source_provider"] = "gradientsports"
    return pd.DataFrame(acts, columns=_ACT_COLS), fr.astype({"player_id": "Int64", "team_id": "Int64"})


def _traj_match(*, receiver_on_ray: bool):
    """SB360-style SYNTHETIC-id frame (candidate ids never match the real action receiver id). Reception
    is on teammate 112's ray (on-ray) or up-field near nobody (ambiguous) -- for the trajectory-strategy
    label / drop-on-ambiguous test (Q1/Q2)."""
    P, S = _T["pass"], _R["success"]
    rec_x, rec_y = (70, 34) if receiver_on_ray else (50, 60)
    acts = [
        (1, 8, 1, 10.0, 1, 900, P, S, 50, 34, rec_x, rec_y),
        (2, 8, 1, 10.5, 1, 901, P, S, rec_x, rec_y, 30, 40),  # receiver real id 901, NOT in the frame
    ]
    rows = [
        (True, pd.NA, pd.NA, False, 50.0, 34.0),
        (False, 111, 1, False, 50.0, 34.0),  # passer (synthetic id)
        (False, 112, 1, False, 70.0, 34.0),  # on the +x ray
        (False, 113, 1, False, 55.0, 20.0),  # off-ray
        (False, 120, 2, False, 62.0, 34.0),
        (False, 130, 2, True, 100.0, 34.0),
    ]
    fr = pd.DataFrame(rows, columns=["is_ball", "player_id", "team_id", "is_goalkeeper", "x", "y"])
    fr["game_id"], fr["period_id"], fr["time_seconds"], fr["frame_id"] = 8, 1, 10.0, 800
    fr["source_provider"] = "statsbomb"
    return pd.DataFrame(acts, columns=_ACT_COLS), fr.astype({"player_id": "Int64", "team_id": "Int64"})


def test_labeling_strategy_for_provider():
    from scripts.train_receiver_model import labeling_strategy_for_provider as strat

    assert strat("statsbomb") == "trajectory"  # identity-less freeze frames
    assert strat("gradientsports") == "id"  # real tracking identity
    assert strat("skillcorner") == "id"


def test_extract_candidate_rows_checks_the_rows_against_the_token_columns(monkeypatch):
    # 4.77.1: the stage token declares `_emitted_columns`; the rows that the library port emits must carry exactly
    # those keys, or the run fails at the first shard (a changed row schema must never reuse old shards).
    a, fr = _one_pass_match(receiver_in_frame=True)
    declared = TRM._emitted_columns("public")
    monkeypatch.setattr(TRM, "_emitted_columns", lambda feature_set: [*declared, "a_column_the_rows_lack"])
    with pytest.raises(AssertionError, match=r"shard schema drift: missing \['a_column_the_rows_lack'\]"):
        TRM.extract_candidate_rows(a, fr, feature_set="public", labeling_strategy="id")


def test_id_strategy_labels_receiver_and_drops_off_frame_receiver():
    from scripts.train_receiver_model import extract_candidate_rows

    a, fr = _one_pass_match(receiver_in_frame=True)
    rows = extract_candidate_rows(a, fr, feature_set="public", labeling_strategy="id")
    assert int(rows["label"].sum()) == 1
    assert rows.loc[rows["label"] == 1, "candidate_id"].iloc[0] == "10"
    a2, fr2 = _one_pass_match(receiver_in_frame=False)  # receiver off-frame -> Q4 DROP, never trajectory-guess
    assert len(extract_candidate_rows(a2, fr2, feature_set="public", labeling_strategy="id")) == 0


def test_trajectory_strategy_labels_on_ray_and_drops_ambiguous():
    from scripts.train_receiver_model import extract_candidate_rows

    a, fr = _traj_match(receiver_on_ray=True)
    rows = extract_candidate_rows(a, fr, feature_set="public", labeling_strategy="trajectory")
    assert int(rows["label"].sum()) == 1
    assert rows.loc[rows["label"] == 1, "candidate_id"].iloc[0] == "112"  # the on-ray teammate
    a2, fr2 = _traj_match(receiver_on_ray=False)  # no teammate clearly on the ray -> Q2 DROP (not all-zero)
    assert len(extract_candidate_rows(a2, fr2, feature_set="public", labeling_strategy="trajectory")) == 0


def test_trajectory_winner_unit():
    from silly_kicks.tracking._receiver import _LABEL_LANE_WIDTH_M, _trajectory_winner

    tm = pd.DataFrame({"player_id": [112, 113], "x": [70.0, 55.0], "y": [34.0, 20.0]}).astype({"player_id": "Int64"})
    rel = np.array([50.0, 34.0])
    assert _trajectory_winner(tm, rel, np.array([70.0, 34.0]), _LABEL_LANE_WIDTH_M) == "112"
    assert _trajectory_winner(tm, rel, np.array([50.0, 60.0]), _LABEL_LANE_WIDTH_M) is None  # ambiguous -> drop


def _cand_rows(games, *, invert=False):
    """Separable public candidate rows: the receiver (cid1) has HIGH space; ``invert`` gives the receiver
    LOW space instead -- a cleanly-OPPOSITE space->label mapping that must fail the pooling gate (the
    pooled model would then predict the wrong candidate on the primary held-out)."""
    rows = []
    for g in games:
        for act in range(6):
            for cid, is_rx in [(1, True), (2, False), (3, False)]:
                sp = (12.0 if is_rx else 4.0) if not invert else (4.0 if is_rx else 12.0)
                rows.append(
                    {
                        "ball_dist": 15.0,
                        "lane_pressure": 0.5,
                        "space": sp,
                        "candidate_id": str(cid),
                        "label": int(is_rx),
                        "game_id": g,
                        "action_id": act,
                        "n_candidates": 3,
                    }
                )
    return pd.DataFrame(rows)


def test_pooling_gate_keeps_agreeing_pool_and_drops_contradictory_pool():
    """Q3: the pool earns inclusion ONLY if it does not regress the PRIMARY held-out top-1."""
    from scripts.train_receiver_model import pooling_gate

    primary = _cand_rows([1, 2])
    keep = pooling_gate(primary, _cand_rows([3, 4]), "public")  # pool agrees -> no regression -> keep
    assert keep["keep_pool"] is True
    drop = pooling_gate(primary, _cand_rows([3, 4], invert=True), "public")  # OPPOSITE mapping -> regression
    assert drop["keep_pool"] is False
    assert set(drop) >= {"primary_only_top1", "pooled_top1", "margin", "keep_pool"}


def test_main_pooled_records_the_gate_and_coverage(tmp_path):
    """Q3 end-to-end: --pool-dataset extracts the pool (GS/id), runs the earned-inclusion gate, and
    RECORDS it + label coverage in the provenanced manifest. The primary (statsbomb/trajectory) is the
    serve target."""
    _stage(tmp_path / "data", "sb", [_match(1), _match(2)])
    _stage(tmp_path / "data", "gs", [_gs_match(1), _gs_match(2)])
    args = ["--dataset", "sb", "--provider", "statsbomb", "--pool-dataset", "gs", "--pool-provider", "gradientsports"]
    _ctx, man = _run(tmp_path, *args, *_BASE)
    assert man["pooling_gate"]["pool_provider"] == "gradientsports"
    assert isinstance(man["pooling_gate"]["keep_pool"], bool)
    assert set(man["providers_trained"]) <= {"statsbomb", "gradientsports"}
    assert man["labeling_strategy"] == "trajectory"  # the primary's strategy
    assert "n_completed_passes" in man["label_coverage"] and "n_kept_passes" in man["label_coverage"]


def test_labels_read_the_outcome_but_features_do_not():
    """Driver-layer leakage guard (Q1 put the outcome-reader in the driver): perturbing the reception
    anchor (the next-touch start) MOVES the trajectory label but leaves the FEATURE columns byte-identical
    -- labels may read the outcome, features must not."""
    from scripts.train_receiver_model import extract_candidate_rows

    a, fr = _traj_match(receiver_on_ray=True)  # reception (70,34) -> winner 112
    base = extract_candidate_rows(a, fr, feature_set="public", labeling_strategy="trajectory")
    a2 = a.copy()
    a2.loc[a2["action_id"] == 2, ["start_x", "start_y"]] = [55.0, 20.0]  # move the reception toward teammate 113
    moved = extract_candidate_rows(a2, fr, feature_set="public", labeling_strategy="trajectory")
    feat_cols = ["candidate_id", "ball_dist", "lane_pressure", "space"]
    pd.testing.assert_frame_equal(base[feat_cols].reset_index(drop=True), moved[feat_cols].reset_index(drop=True))
    assert not base["label"].reset_index(drop=True).equals(moved["label"].reset_index(drop=True))  # label moved


def test_trajectory_excludes_actor_candidate_on_identity_less_frame():
    """A-F1: on an identity-less (SB360) frame the passer's real id can't match a synthetic frame id, so
    the ACTOR survives at the release, ~on the pass ray -- a spurious candidate that (if annotated forward)
    could win a trajectory label. It is excluded on identity-less frames; on an identity frame id-exclusion
    already removed the passer, so no position-exclusion fires. (Measured: on real SB360 the actor sits at
    the release exactly -- displacement 0.0 -- so this is data-cleanliness + defence, not an active bug.)"""
    from scripts.train_receiver_model import extract_candidate_rows

    a, fr = _traj_match(receiver_on_ray=True)  # synthetic passer id 111 at (50,34)=release; action passer id 900
    rows = extract_candidate_rows(a, fr, feature_set="public", labeling_strategy="trajectory")
    assert "111" not in set(rows["candidate_id"])  # the actor-at-release is excluded (identity-less)
    a2, fr2 = _one_pass_match(receiver_in_frame=True)  # real ids: passer id 9 excluded by id, not by position
    rows2 = extract_candidate_rows(a2, fr2, feature_set="public", labeling_strategy="id")
    assert "9" not in set(rows2["candidate_id"])


def test_empty_pool_does_not_flip_providers_trained(tmp_path):
    """B-F1: a pool provider that yields nothing ties the gate (margin 0 -> keep_pool True) but contributed
    ZERO rows -- it must NOT be stamped into providers_trained / corpus_visibility."""
    _stage(tmp_path / "data", "sb", [_match(1), _match(2)])
    _stage(tmp_path / "data", "gs", [])  # an EMPTY gradientsports pool dataset
    args = ["--dataset", "sb", "--provider", "statsbomb", "--pool-dataset", "gs", "--pool-provider", "gradientsports"]
    _ctx, man = _run(tmp_path, *args, *_BASE)
    assert man["providers_trained"] == ["statsbomb"]  # GS contributed nothing -> not stamped


def test_empty_primary_exits_cleanly_not_keyerror(tmp_path):
    """B-F2: a primary that produces no candidate rows (a column-less frame) must fail the fit unit with
    'vacuous training set', not a KeyError on rows['label']."""
    from tests.scripts._stage_harness import StageIncompleteError, failure_of, params_from_args

    no_pass = _match(1)
    no_pass = (*no_pass[:2], no_pass[2].iloc[0:0], *no_pass[3:])  # zero actions -> zero candidate rows
    _stage(tmp_path / "data", "sb", [no_pass])
    from scripts._stages import LocalStore, make_context

    with pytest.raises(StageIncompleteError, match="failed"):
        _run(tmp_path, "--dataset", "sb", *_BASE)
    ctx = make_context(
        TRM.PIPELINE,
        params_from_args(TRM.PIPELINE, ["--dataset", "sb", *_BASE]),
        {"commit": "t" * 40, "tree_state": "clean", "dirty": False, "code_identity": "t" * 40},
        store=LocalStore(tmp_path / "store"),
        data_root=tmp_path / "data",
    )
    err = failure_of(ctx, "fit")
    assert "vacuous training set" in err and "KeyError" not in err


def _owner_cand_rows():
    """Pre-extracted owner (velocity) candidate rows: both classes, 2 namespaced games, separable."""
    rows = []
    for g in (1, 2):
        for a in range(4):
            for cid, is_rx in [(1, 1), (2, 0), (3, 0)]:
                rows.append(
                    {
                        "ball_dist": 15.0,
                        "lane_pressure": 0.5,
                        "space": 12.0 if is_rx else 4.0,
                        "release_dir_align": 0.9 if is_rx else 0.1,
                        "closing_speed": 3.0 if is_rx else 0.0,
                        "candidate_id": str(cid),
                        "label": is_rx,
                        # RAW id, exactly as reconcile writes the per-provider parquet (the namespacing is
                        # applied in-memory on read, not persisted).
                        "game_id": str(g),
                        "action_id": a,
                        "n_candidates": 3,
                    }
                )
    return pd.DataFrame(rows)


def test_namespace_game_ids_bijective_and_empty_safe():
    """F3 namespacing is a bijective provider prefix on RAW ids, and no-ops on an empty frame -- so the
    --owner-rows lean path reproduces the normal extract path's in-memory rows exactly."""
    raw = pd.DataFrame({"game_id": ["10502", "10517", "10502"], "action_id": [0, 1, 2]})
    out = TRM._namespace_game_ids(raw, "gradientsports")
    assert list(out["game_id"]) == ["gradientsports:10502", "gradientsports:10517", "gradientsports:10502"]
    assert out["game_id"].nunique() == raw["game_id"].nunique()  # bijective -> grouping unchanged
    empty = pd.DataFrame({"game_id": [], "action_id": []})
    assert len(TRM._namespace_game_ids(empty, "gradientsports")) == 0  # empty-safe


def test_help_exits_zero():
    from scripts._stages import main

    with pytest.raises(SystemExit) as exc:
        main(TRM.PIPELINE, ["--help"])
    assert exc.value.code == 0


def test_campaign_passes_the_declared_visibility_not_the_provider_name():
    """ADR-038 / decision P5: statsbomb is not public BY NAME. The visibility the receiver records comes
    from the dataset's DECLARATION (datasets.toml: sb360 = restricted), passed by the off-HF controller --
    never computed in-job and never from the provider name."""
    import pathlib

    from scripts.hf_jobs import campaign as C
    from scripts.hf_jobs.datasets import declared, locked

    insts = C.instances(C.load_campaign(pathlib.Path("scripts/hf_jobs/campaigns/cycle1.toml")), "0" * 40)
    recv = next(i for i in insts if i.job == "receiver_model")
    args = list(recv.args)
    # ADR-132: the CLI value maps from the dataset provenance (extended -> restricted)
    assert declared()["sb360"].provenance == "extended"
    assert args[args.index("--corpus-visibility") + 1] == TRM.corpus_visibility_arg(declared()["sb360"]) == "restricted"
    assert args[args.index("--corpus-n-matches") + 1] == str(locked("sb360")["n_units"])


def test_match_ids_json_filters_the_primary_units(tmp_path):
    """The allowlist (the 30-match fallback re-fit shape) keeps only the named PRIMARY units."""
    _stage(tmp_path / "data", "sb", [_match(1), _match(2)])
    _ctx, man = _run(tmp_path, "--dataset", "sb", "--match-ids-json", '["statsbomb__2"]', *_BASE)
    assert man["n_matches"] == 1 and man["n_passes"] == 3


@pytest.mark.parametrize(("vis", "want"), [("public", "public"), ("restricted", "restricted")])
def test_main_labels_the_bundle_from_the_declared_visibility(tmp_path, vis, want):
    """D7: the same statsbomb corpus is `public` or `restricted` by its declared visibility alone."""
    _stage(tmp_path / "data", "sb", [_match(1), _match(2)])
    args = ["--dataset", "sb", "--min-rows", "1", "--min-passes", "1", "--corpus-visibility", vis]
    _ctx, man = _run(tmp_path, *args, "--corpus-n-matches", "2")
    assert man["corpus_visibility"] == want and man["corpus_n_matches"] == 2


@pytest.mark.parametrize(("top1", "ok"), [(0.38, True), (0.375, False), (float("nan"), False)])
def test_the_acceptance_gate_of_a_refit_is_a_random_choice(top1, ok):
    # one pass with two candidates and one with four: a random choice is right on (1/2 + 1/4) / 2 of the passes
    rows = pd.DataFrame({"game_id": "g", "action_id": [1] * 2 + [2] * 4, "n_candidates": [2] * 2 + [4] * 4})
    assert TRM.acceptance(rows, top1) == {"top1_beats_random_choice": ok}


@pytest.mark.parametrize(
    "match", [("statsbomb", 8, *_traj_match(receiver_on_ray=True)), _gs_match(1)], ids=lambda m: m[0]
)
def test_the_comparison_tool_gives_the_rows_of_the_trainer(match, tmp_path):
    """``build_eval`` labels a pass by the rule of the trainer: a StatsBomb picture has no player ids, a Gradient Sports
    frame has them."""
    from scripts.hf_jobs.headtohead import build_eval

    data = _stage(tmp_path / "data", "eval", [match])
    ctx, _man = _run(tmp_path, "--dataset", "eval", "--provider", match[0], *_BASE)
    rows = build_eval("receiver_model", data / "eval", certification="owner")["rows"]
    assert rows["label"].sum() > 0
    pd.testing.assert_frame_equal(rows, ctx.upstream("extract"), check_dtype=False)
