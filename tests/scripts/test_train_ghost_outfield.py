"""TF-60 PR5 --- ghost-outfield trainer tests.

Component-level (non-slow): CLI args, feature_set threading, the stale-shard-token proof
(feature_set keys the shard generation), and a tiny-corpus-well-formed check (runnable on any
sklearn). PLUS one @slow end-to-end ``main()`` smoke that fits a real model and is therefore SKIPPED
where sklearn is outside the supported fit range [1.9, 2) -- it runs on CI's primary leg and skips on
a stale dev env (both local venvs are < 1.9).
"""

from __future__ import annotations

import json
import types

import pandas as pd
import pytest

from scripts._driver_sources import home_team
from scripts._item_outcome import ItemExcluded
from scripts._train_guard import sklearn_supports_training
from scripts.train_ghost_outfield import (
    _acceptance,
    _actions_for,
    _shipped_metrics,
    extract_match,
    extraction_inputs,
    feature_set_for_variant,
)

# --------------------------------------------------------------------------- #
# Tiny corpus fixture (2 games x jittered 2-team frames with team_in_possession)
# --------------------------------------------------------------------------- #


def _tiny_frames(game_id: str, provider: str = "toy", n_frames: int = 25) -> pd.DataFrame:
    """The ghost-outfield frame synthesis -- single-sourced in ``scripts/_toy_corpora.outfield_frames``."""
    from scripts._toy_corpora import outfield_frames

    return outfield_frames(game_id, provider=provider, n_frames=n_frames)


def _write_tiny_corpus(data_dir, n_games: int = 4):
    # Two providers x two games each, so StratifiedGroupKFold + per-provider MAE actually run.
    for g in range(n_games):
        provider = "provA" if g % 2 == 0 else "provB"
        d = data_dir / f"g{g}"
        d.mkdir(parents=True, exist_ok=True)
        _tiny_frames(f"G{g}", provider=provider).to_parquet(d / "frames.parquet")


# --------------------------------------------------------------------------- #
# Component-level (non-slow)
# --------------------------------------------------------------------------- #


def test_acceptance_bounds_hold_from_both_sides():
    ref = {"cv_mae": 6.0, "cv_mae_by_provider": {"skillcorner": 5.0}}  # a provider has its own reference
    ok = {"overall_mae_within_5pct": True, "per_provider_mae_within_5pct": True}
    assert _acceptance(6.29, {"skillcorner": 5.24}, ref) == ok
    assert _acceptance(6.31, {"skillcorner": 5.26}, ref) == dict.fromkeys(ok, False)
    assert _acceptance(6.29, {"skillcorner": 5.26}, ref) == dict(ok, per_provider_mae_within_5pct=False)
    assert not any(_acceptance(6.0, by, ref)["per_provider_mae_within_5pct"] for by in ({}, {"sportec": 1.0}))
    assert all(_shipped_metrics(v)["cv_mae"] > 0 for v in ("default", "position_only"))  # each variant ships one


def test_variant_arg_choices_and_feature_set_mapping():
    from scripts._stages import build_parser
    from scripts.train_ghost_outfield import PIPELINE

    a = build_parser(PIPELINE).parse_args(["--dataset", "x", "--variant", "position_only", "--plan", "--store", "s"])
    assert a.variant == "position_only"
    assert feature_set_for_variant("position_only") == "position_only"
    assert feature_set_for_variant("default") == "faithful"


def test_extraction_inputs_feature_set_keys_the_shard_generation():
    """Stale-shard rule (4.77.1): a position_only run drops 4 columns, so its shard token MUST differ."""
    assert extraction_inputs("default") != extraction_inputs("position_only")
    assert extraction_inputs("position_only")["feature_set"] == "position_only"
    assert extraction_inputs("default")["feature_set"] == "faithful"


def test_extraction_inputs_subsample_fps_keys_the_shard_generation():
    """Stale-shard rule: a different fps thins the frames to a different ROW SET, so 1 fps and 25 fps
    shards are NOT interchangeable and the token MUST differ."""
    assert extraction_inputs("default", 1.0) != extraction_inputs("default", 25.0)
    assert extraction_inputs("default", 1.0)["subsample_fps"] == 1.0


def test_subsample_frames_thins_by_fps():
    """1 fps keeps every ``round(frame_rate/fps)``-th unique frame per (game, period); ``None`` is a
    no-op. Mirrors the ghost-GK trainer -- 25 fps tracking is far more (near-duplicate) rows than a
    mean-positioning model needs."""
    rows = []
    for fid in range(30):  # 30 frames @ 10 fps, one period -> step 10 at 1 fps -> keep 3
        for team, pid in ((1, 11), (2, 21)):
            rows.append(
                {
                    "game_id": "g",
                    "period_id": 1,
                    "frame_id": 1000 + fid,
                    "team_id": team,
                    "player_id": pid,
                    "frame_rate": 10.0,
                }
            )
    from silly_kicks.tracking import subsample_frames

    frames = pd.DataFrame(rows)
    kept = subsample_frames(frames, 1.0)
    assert kept["frame_id"].nunique() == 3  # frames 1000, 1010, 1020
    assert subsample_frames(frames, None) is frames  # None -> keep all
    assert subsample_frames(frames, 10.0) is frames  # a rate that needs no thinning
    assert subsample_frames(frames.iloc[:0], 1.0).empty
    as_text = subsample_frames(frames.assign(frame_id=(frames["frame_id"] - 995).astype(str)), 1.0)
    assert set(as_text["frame_id"]) == {"5", "15", "25"}  # by the number, not by the text
    for missing in (float("nan"), None, pd.NA):  # no known rate: the period keeps all frames
        unknown = frames.assign(frame_rate=pd.Series([missing] * len(frames), dtype=object))
        assert subsample_frames(unknown, 1.0) is unknown


@pytest.mark.parametrize("first", [0, 1])
def test_each_match_is_thinned_by_its_own_rate(first):
    from silly_kicks.tracking import subsample_frames

    matches = [
        pd.DataFrame({"game_id": game, "period_id": 1, "frame_id": range(50), "frame_rate": rate})
        for game, rate in (("a", 25.0), ("b", 10.0))
    ]
    kept = subsample_frames(pd.concat([matches[first], matches[1 - first]], ignore_index=True), 1.0)
    assert kept.groupby("game_id")["frame_id"].agg(list).to_dict() == {"a": [0, 25], "b": [0, 10, 20, 30, 40]}


@pytest.mark.parametrize("key", ["game_id", "period_id"])
def test_frames_with_no_game_or_period_are_thinned_as_one_period(key):
    """They all stayed when no other period was thinned, and they all went when one was."""
    from silly_kicks.tracking import subsample_frames

    known = pd.DataFrame({"game_id": 1.0, "period_id": 1.0, "frame_id": range(50), "frame_rate": 25.0})
    unknown = known.assign(**{key: float("nan")})
    assert subsample_frames(unknown, 1.0)["frame_id"].tolist() == [0, 25]
    both = subsample_frames(pd.concat([known, unknown], ignore_index=True), 1.0)
    assert both.groupby(both[key].isna())["frame_id"].agg(list).tolist() == [[0, 25], [0, 25]]


def test_tiny_corpus_is_well_formed(tmp_path):
    """Runnable on any sklearn: proves the @slow smoke's fixture extracts rows (only the fit is CI-gated)."""
    _write_tiny_corpus(tmp_path)
    frames = pd.read_parquet(tmp_path / "g0" / "frames.parquet")
    feats = extract_match(frames, None, "faithful", home_team_id=1)
    assert feats is not None and len(feats) > 0
    assert set(feats["slot_index"]) == {1.0, 2.0, 3.0, 4.0}


def test_the_library_thins_and_infers_the_carrier_as_the_trainer_did():
    from silly_kicks.tracking import (
        DEFAULT_CARRIER_PARAMS,
        infer_ball_carrier,
        prepare_ghost_outfield_training_data,
        subsample_frames,
    )

    frames = _tiny_frames("G0").assign(ball_state="alive", frame_rate=4.0)
    frames = frames.drop(columns="team_in_possession", errors="ignore")
    thin = subsample_frames(frames, 1.0)
    by_hand = prepare_ghost_outfield_training_data(thin, None, home_team_id=1, carrier=infer_ball_carrier(thin))
    params = dict(DEFAULT_CARRIER_PARAMS)
    got = prepare_ghost_outfield_training_data(frames, None, home_team_id=1, subsample_fps=1.0, carrier_params=params)
    assert len(got) and len(thin) < len(frames)
    pd.testing.assert_frame_equal(got, by_hand)


def _tiny_actions(game_id: str, *, scorer_team: int = 1, goal_time: float = 105.0) -> pd.DataFrame:
    """One goal (shot+success) by ``scorer_team`` + a filler pass -> ``score_diff`` is non-zero after
    ``goal_time`` (frames span t=100..112), so a resolved-actions extract yields a LIVE ``score_diff``."""
    return pd.DataFrame(
        [
            {
                "game_id": game_id,
                "period_id": 1,
                "time_seconds": 101.0,
                "team_id": 1,
                "type_name": "pass",
                "result_name": "success",
            },
            {
                "game_id": game_id,
                "period_id": 1,
                "time_seconds": goal_time,
                "team_id": scorer_team,
                "type_name": "shot",
                "result_name": "success",
            },
        ]
    )


def test_actions_resolve_tc3_cache_layout(tmp_path):
    """Regression for the real ghost_cache layout: ``{provider}/{game}/frames.parquet`` + a SEPARATE flat
    ``_actions/{game}.parquet``.

    The toy flat ``{game}.parquet`` layout masked a trainer defect on the real corpus: ``_actions_for`` matched
    nothing under the nested layout, so every ``phase`` / ``score_diff`` trained constant-0.
    """
    data = tmp_path / "cache"
    game = "10502"
    gdir = data / "provX" / game
    gdir.mkdir(parents=True)
    _tiny_frames(game, provider="provX").to_parquet(gdir / "frames.parquet")
    adir = data / "_actions"
    adir.mkdir()
    _tiny_actions(game, scorer_team=1).to_parquet(adir / f"{game}.parquet")

    args = types.SimpleNamespace(data_dir=data, actions_dir=adir)  # the legacy resolver's two inputs
    fp = gdir / "frames.parquet"
    frames = pd.read_parquet(fp)

    # actions RESOLVE on the nested tc3 layout (was None -> phase/score_diff dead)
    acts = _actions_for(fp, args)
    assert acts is not None and len(acts) > 0

    # score_diff is LIVE once actions resolve (constant-0 was the dead-feature bug) ...
    feats_home1 = extract_match(frames, acts, "faithful", home_team_id=1)
    feats_home2 = extract_match(frames, acts, "faithful", home_team_id=2)
    assert feats_home1 is not None and feats_home2 is not None
    assert feats_home1["score_diff"].nunique() >= 2
    # ... and its sign is home-perspective: team 1 scored, so home=1 sees +, home=2 sees - .
    assert feats_home1["score_diff"].max() > 0
    assert feats_home2["score_diff"].min() < 0


# --------------------------------------------------------------------------- #
# @slow end-to-end main() smoke (skips on sklearn < 1.9; runs on CI's primary leg)
# --------------------------------------------------------------------------- #


@pytest.mark.slow
@pytest.mark.skipif(
    not sklearn_supports_training(),
    reason="bundled-weights fit needs scikit-learn in [1.9, 2)",
)
@pytest.mark.parametrize("variant", ["default", "position_only"])
def test_train_ghost_outfield_main_smoke(tmp_path, monkeypatch, variant):
    """The whole stage pipeline on a staged flat toy corpus (ADR-128): a loadable bundle whose metrics carry
    the per-provider and per-possession CV, and the dirty-tree fact of the run's provenance."""
    import scripts.train_ghost_outfield as trainer
    from scripts._toy_corpora import build_outfield_corpus
    from silly_kicks.tracking import GhostOutfieldModel
    from tests.scripts._stage_harness import export, run_in_process

    r = {"default": 0.0, "position_only": float("inf")}  # the overall bound passes on position_only only
    monkeypatch.setattr(trainer, "_shipped_metrics", lambda v: {"cv_mae": r[v], "cv_mae_by_provider": {}})
    build_outfield_corpus(tmp_path / "data" / "toyof", n_games=4, heavy_frames=25)
    args = ["--dataset", "toyof", "--variant", variant, "--n-estimators", "20", "--max-depth", "3", "--cv-folds", "2"]
    dirty = {"commit": "testcommit", "tree_state": "dirty", "dirty": True, "code_identity": "dirty-test"}
    ctx = run_in_process(trainer.PIPELINE, args, store=tmp_path / "store", data_root=tmp_path / "data", prov=dirty)
    out = export(ctx, tmp_path / "out")
    GhostOutfieldModel.load(out)  # guards pass
    m = json.loads((out / "metrics.json").read_text())
    assert "cv_mae" in m and "coherence" in m
    assert m["acceptance"]["overall_mae_within_5pct"] is (variant == "position_only")  # refit mode certifies by it
    # Per-provider MAE (spec §6): both toy providers appear as keys.
    assert set(m["cv_mae_by_provider"]) == {"gradientsports", "skillcorner"}
    # Possession-conditioned (Option 2): both regimes reported, so the rest-defense (in-possession)
    # MAE is separable from the out-of-possession line.
    assert set(m["cv_mae_by_possession"]) == {"in_possession", "out_of_possession"}
    # the run's provenance is dirty: stamping records the fact, never launders it
    assert m["run_commit"] == "testcommit" and m["run_tree_dirty"] is True


def test_ghost_outfield_artifact_files_are_all_hub_allowlisted(tmp_path):
    """The Hub publisher uploads ONLY ``MODEL_ONLY_ALLOWLIST``; a ghost-outfield ``save()`` writes
    ``model.npz``, which was MISSING from that allowlist -> the weights would be silently SKIPPED,
    publishing a repo with metadata + SHA256SUMS but NO weights. Every file ``save()`` emits must be
    allowlisted."""
    from scripts._hub_publish import MODEL_ONLY_ALLOWLIST
    from silly_kicks.tracking._ghost_outfield import GhostOutfieldModel

    art = tmp_path / "art"
    frames = _tiny_frames("G0", n_frames=40)
    GhostOutfieldModel(n_estimators=15, max_depth=3).fit(frames, None, home_team_id=1).save(art)
    emitted = {p.name for p in art.iterdir() if p.is_file()}
    assert "model.npz" in emitted  # the weights file this test guards
    missing = emitted - set(MODEL_ONLY_ALLOWLIST)
    assert not missing, f"ghost-outfield save() emits files not in the Hub allowlist: {sorted(missing)}"
    # (The shared publish_model_with_card seam -- create_repo + card-as-README staging -- is covered
    # in tests/scripts/test_hub_publish_guard.py.)


@pytest.mark.parametrize("home_map", [None, {"other": "X"}, {"g7": "HOME"}])
def test_the_home_team_comes_from_the_map_alone(tmp_path, home_map):
    """The first team of the frames is the away team. A match with no home team in the map is left out."""
    frames = pd.DataFrame({"game_id": ["g7", "g7"], "is_ball": [False, False], "team_id": ["AWAY", "HOME"]})
    (tmp_path / "toy").mkdir()
    if home_map is not None:
        (tmp_path / "toy" / "home_teams.json").write_text(json.dumps(home_map), encoding="utf-8")
    ctx = types.SimpleNamespace(data_root=tmp_path, params={"dataset": "toy"})
    if home_map == {"g7": "HOME"}:
        assert home_team(ctx, frames) == "HOME"
        return
    with pytest.raises(ItemExcluded, match="no home_team_id"):
        home_team(ctx, frames)


def test_the_extract_reduce_stores_a_mixed_provider_corpus(tmp_path):
    """Real HF (ADR-128): gradientsports ints + idsse `J03WMX` in one `game_id` column failed the parquet
    write of the reduced stage output. The reduce stores them as the strings the legacy grouped on."""
    from scripts._stages import LocalStore, read_result, write_result
    from scripts.train_ghost_outfield import _extract_reduce

    a = pd.DataFrame({"game_id": [10502, 10502], "x": [1.0, 2.0]})
    b = pd.DataFrame({"game_id": ["J03WMX"], "x": [3.0]})
    out = _extract_reduce({"a": a, "b": b}, None)
    store = LocalStore(tmp_path)
    write_result(store, "s/_output", out)
    back = read_result(store, "s/_output")
    assert back["game_id"].tolist() == ["10502", "10502", "J03WMX"] and back["x"].tolist() == [1.0, 2.0, 3.0]
    same = _extract_reduce({"a": a}, None)
    assert same["game_id"].tolist() == [10502, 10502]  # one provider type: unchanged
