"""SK-xT-3 Task 5: CLI seam smoke + manifest shape + reported cross-check + P1/N8 guards."""

import math

import pytest

import silly_kicks
from scripts.calibrate_xt_bandwidth import build_manifest, run_xt_bandwidth, xt_quality_cross_check
from tests._xthreat_helpers import _corpus_with_shots, _sparse_overfit_corpus


def _multi_game_shots(n_games=6):
    import pandas as pd

    parts = []
    for g in range(n_games):
        d = _corpus_with_shots(n_per_zone=20, seed=g)
        d["game_id"] = g
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def test_run_xt_bandwidth_smoke_returns_finite_best(tmp_path):
    result, _objective = run_xt_bandwidth(
        actions=_sparse_overfit_corpus(seed=7, n_games=20),
        n_trials=3,
        seed=42,
        store_path=str(tmp_path / "xt.db"),
        objective_id="test-objective",
    )
    assert result.best is not None
    assert math.isfinite(result.best.metrics["xt_holdout_nll"])


def test_build_manifest_scopes_recommendation_and_versions(tmp_path):
    result, _obj = run_xt_bandwidth(
        actions=_sparse_overfit_corpus(seed=8, n_games=20),
        n_trials=3,
        seed=42,
        store_path=str(tmp_path / "xt.db"),
        objective_id="test-objective",
    )
    manifest = build_manifest(
        source="pining",
        seed=42,
        n_trials=3,
        max_points_per_zone=None,
        match_ids={"pining": ["m1"]},
        result=result,
        cross_check=None,
    )
    assert manifest["stage"] == "xt_bandwidth"
    assert manifest["applies_to_library_default"] is False
    assert "unverified" in manifest["recommendation_scope"]
    assert manifest["silly_kicks_version"] == silly_kicks.__version__
    assert manifest["recommendation"]["method"] == "kde_smoothed"
    assert set(manifest["recommendation"]["grid"]) == {"n_zones_x", "n_zones_y"}


def test_cross_check_returns_finite_rho_for_both_grids():
    cc = xt_quality_cross_check(
        _multi_game_shots(),
        recommendation={"bandwidth": 1.5, "adaptive": True, "grid": {"n_zones_x": 16, "n_zones_y": 12}},
        k=10,
        seed=42,
    )
    assert math.isfinite(cc["rho_recommended"])
    assert math.isfinite(cc["rho_singh"])


def test_scores_per_game_does_not_leak_goal_across_game_boundary():
    # P1 regression: the LAST action of game A must NOT be labelled "scored" by game B's early goal.
    import pandas as pd

    import silly_kicks.spadl.config as cfg
    from scripts.calibrate_xt_bandwidth import _scores_per_game

    cols = [
        "game_id",
        "action_id",
        "period_id",
        "time_seconds",
        "team_id",
        "player_id",
        "bodypart_id",
        "type_id",
        "result_id",
        "start_x",
        "start_y",
        "end_x",
        "end_y",
    ]
    pas, shot = cfg.actiontype_id["pass"], cfg.actiontype_id["shot"]
    succ = cfg.result_id["success"]
    rows = [
        # game A: a single trailing pass (no goal in A) -> label MUST be 0
        [1, 0, 1, 0.0, 7, 7, 0, pas, succ, 50.0, 34.0, 60.0, 34.0],
        # game B: an immediate goal by the same team within k actions of A's last row
        [2, 1, 1, 0.0, 7, 7, 0, shot, succ, 100.0, 34.0, 105.0, 34.0],
    ]
    df = pd.DataFrame(rows, columns=cols)
    y = _scores_per_game(df, k=10)
    assert y[0] == 0  # game A's pass is NOT credited with game B's goal (would be 1 if leaked)


def test_canon_loaded_makes_a_mixed_provider_corpus_serializable(tmp_path):
    # DGX full-run regression: the full SPADL actions carry provider-specific/heterogeneous columns
    # (original_event_id mixed int/str; mixed-dtype team_id/player_id across providers) that break
    # pyarrow's to_parquet. Each unit's actions are projected to the canonical SPADL columns with str-cast ids and a
    # provider-qualified game_id, so the multi-provider corpus serializes.
    import types

    import pandas as pd

    import scripts.calibrate_xt_bandwidth as cli

    def loaded(provider, match_id, team_id, original_event_id):
        actions = pd.DataFrame(
            {
                "game_id": [match_id],
                "period_id": [1],
                "time_seconds": [1.0],
                "team_id": [team_id],
                "player_id": [7],
                "type_id": [0],
                "result_id": [1],
                "start_x": [10.0],
                "start_y": [30.0],
                "end_x": [40.0],
                "end_y": [30.0],
                "original_event_id": [original_event_id],
            }
        )
        return types.SimpleNamespace(provider=provider, match_id=match_id, actions=actions)

    df = pd.concat(
        [
            cli._canon_loaded(loaded("skillcorner", "m1", 10, 5)),
            cli._canon_loaded(loaded("gradientsports", "g1", "T", "e")),
        ],
        ignore_index=True,
    )
    assert "original_event_id" not in df.columns
    assert set(df["game_id"]) == {"skillcorner:m1", "gradientsports:g1"}
    df.to_parquet(tmp_path / "c.parquet")  # must NOT raise pyarrow ArrowTypeError


def test_subsample_games_reduces_corpus():
    import pandas as pd

    import scripts.calibrate_xt_bandwidth as cli

    df = pd.DataFrame({"game_id": [f"p:{g}" for g in range(5) for _ in range(4)], "start_x": 1.0, "type_id": 0})
    out = cli._subsample(df, 2, seed=42)
    assert out["game_id"].nunique() == 2 and len(out) == 8
    assert cli._subsample(df, None, seed=42) is df and cli._subsample(df, 9, seed=42) is df


# ---- the ADR-128 pipeline (refit 4.144.0, the HF move) ---------------------------------------------------------------

_MODULE = "scripts.calibrate_xt_bandwidth"


def _run(tmp_path, *args, store=None):
    from scripts import calibrate_xt_bandwidth as cli
    from scripts._toy_corpora import TOY_PARAMS, build_toy_for
    from tests.scripts._stage_harness import export, run_in_process

    data = build_toy_for(_MODULE, tmp_path / "data")
    argv = list(args) or list(TOY_PARAMS[_MODULE])
    ctx = run_in_process(cli.PIPELINE, argv, store=store or tmp_path / "store", data_root=data)
    return export(ctx, tmp_path / f"out{len(list((tmp_path).glob('out*')))}")


def test_the_pipeline_studies_the_events_corpus_and_writes_the_report(tmp_path):
    import json

    out = _run(tmp_path)
    assert sorted(f.name for f in out.iterdir()) == ["xt_bandwidth_report.json", "xt_bandwidth_report.md"]
    report = json.loads((out / "xt_bandwidth_report.json").read_text(encoding="utf-8"))
    manifest = report["calibration_manifest"]
    assert manifest["source"] == "events_corpus" and manifest["applies_to_library_default"] is False
    assert manifest["recommendation"] is not None and manifest["run_commit"]
    assert sorted(manifest["match_ids"]) == ["idsse", "skillcorner"]


def test_a_narrowed_run_studies_only_its_own_matches(tmp_path):
    """The corpus is THIS run's requested matches, never a wider earlier run's (one shared store)."""
    import json

    store = tmp_path / "store"
    _run(tmp_path, "--dataset", "toyxtb", "--providers", "skillcorner,idsse", "--n-trials", "2", store=store)
    narrow = _run(tmp_path, "--dataset", "toyxtb", "--providers", "skillcorner", "--n-trials", "2", store=store)
    manifest = json.loads((narrow / "xt_bandwidth_report.json").read_text(encoding="utf-8"))["calibration_manifest"]
    assert list(manifest["match_ids"]) == ["skillcorner"]


def test_a_failed_match_stops_the_study(tmp_path, monkeypatch):
    """A calibration corpus that silently omitted a match would move the recommendation: one failed unit stops the
    run before the study (the units that loaded are kept for the retry)."""
    from scripts import calibrate_xt_bandwidth as cli
    from tests.scripts._stage_harness import StageIncompleteError

    real = cli._canon_loaded

    def flaky(item):
        if item.provider == "idsse":
            raise ValueError("planted failure")
        return real(item)

    monkeypatch.setattr(cli, "_canon_loaded", flaky)
    with pytest.raises(StageIncompleteError, match="corpus"):
        _run(tmp_path)
    assert not list((tmp_path / "store").rglob("study"))  # the study never ran
