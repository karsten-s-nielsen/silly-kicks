"""TF-60 PR3 Task 7: trainer glue for the sweeper re-fit (>30 m stratum + coverage + grid wiring).

Component-level (non-slow): the metric helpers, the CLI arg, `grid_spec_from_args`, and the
BEHAVIORAL stale-shard-token proof (`grid_x_max` keys the shard generation). PLUS one `@slow`
end-to-end stage-CLI smoke (ADR-128) (`test_trainer_main_smoke_threads_grid_and_metrics`) that fits a real model
and is therefore SKIPPED where sklearn is outside the supported fit range [1.9, 2) -- i.e. it runs on
CI's primary leg and skips on a stale dev env (both local venvs are <1.9). The `@slow` publisher smoke
lives in `test_publish_ghost_gk_variant.py`.
"""

import numpy as np
import pytest

from scripts.train_ghost_gk import high_sweeper_stratum_mae, per_provider_high_sweeper_coverage


def test_high_sweeper_stratum_mae_only_over_gt30_labels():
    preds = np.array([[12.0, 34.0], [40.0, 34.0], [45.0, 34.0]])
    labels = {"gk_x": np.array([10.0, 38.0, 44.0]), "gk_y": np.array([34.0, 34.0, 34.0])}
    # Only the 38 and 44 rows count; euclid errors |40-38|=2 and |45-44|=1 -> mean 1.5.
    assert abs(high_sweeper_stratum_mae(preds, labels, threshold=30.0) - 1.5) < 1e-9


def test_high_sweeper_stratum_mae_is_nan_when_no_high_labels():
    preds = np.array([[12.0, 34.0]])
    labels = {"gk_x": np.array([10.0]), "gk_y": np.array([34.0])}
    assert np.isnan(high_sweeper_stratum_mae(preds, labels, threshold=30.0))


def test_per_provider_coverage_counts_gt30_fraction():
    labels = {"gk_x": np.array([10.0, 35.0, 40.0, 12.0])}
    provs = np.array(["sportec", "sportec", "gradientsports", "skillcorner"])
    cov = per_provider_high_sweeper_coverage(labels, provs, threshold=30.0)
    assert cov["sportec"] == 0.5
    assert cov["gradientsports"] == 1.0
    assert cov["skillcorner"] == 0.0


# --- CLI wiring (component-level, matching the trainer's existing test pattern) -------------------
def test_grid_spec_from_args_default_and_extended():
    from scripts.train_ghost_gk import grid_spec_from_args
    from silly_kicks.tracking._ghost_gk import DEFAULT_GHOST_GRID

    assert grid_spec_from_args(None) == DEFAULT_GHOST_GRID
    ext = grid_spec_from_args(52.5)
    assert ext.x_max == 52.5 and ext.nx == 105
    # only x_max is swept; y + resolution stay at the default
    assert (ext.y_min, ext.y_max, ext.resolution) == (
        DEFAULT_GHOST_GRID.y_min,
        DEFAULT_GHOST_GRID.y_max,
        DEFAULT_GHOST_GRID.resolution,
    )


def test_grid_x_max_keys_the_shard_generation():
    # BEHAVIORAL (not a source grep): the 4.77.1 stale-shard trap. A lifted ceiling changes the shard
    # label ROWS, so grid_x_max MUST resolve to a DIFFERENT shard generation, or a re-run silently
    # reuses the stale <=30 m shards. Also assert grid_x_max is actually IN the declared inputs.
    import pathlib
    import tempfile

    from scripts._driver import generation_dir
    from scripts.train_ghost_gk import build_extraction_inputs

    common = {"feature_set": "faithful", "subsample_fps": 1.0, "carrier_params": {"beta": 0.0}, "with_actions": False}
    default_inputs = build_extraction_inputs(grid_x_max=30.0, **common)
    sweeper_inputs = build_extraction_inputs(grid_x_max=52.5, **common)
    assert default_inputs["grid_x_max"] == 30.0 and sweeper_inputs["grid_x_max"] == 52.5
    root = pathlib.Path(tempfile.mkdtemp())
    gen_default = generation_dir(root, token_inputs=default_inputs)
    gen_sweeper = generation_dir(root, token_inputs=sweeper_inputs)
    assert gen_default.name != gen_sweeper.name, "a lifted ceiling must NOT reuse the default's shard generation"


def _parse(*argv: str):
    """The uniform stage CLI's parser (ADR-128) over the ghost pipeline's declared parameters."""
    from scripts._stages import build_parser
    from scripts.train_ghost_gk import PIPELINE

    return build_parser(PIPELINE).parse_args(["--dataset", "x", *argv, "--plan", "--store", "s"])


def test_grid_x_max_cli_arg_exists():
    assert _parse("--grid-x-max", "52.5").grid_x_max == 52.5


def test_variant_arg_accepts_sweeper_names():
    # TF-60 PR3: the trainer must be able to NAME the sweeper variant it produces (plan B1's
    # `--variant sweeper`). The bundled artifact self-describes via grid_spec+feature_set, but the
    # metrics.json diagnostics label reads this, so the name has to be an accepted choice.
    for variant in ("sweeper", "sweeper_position_only"):
        assert _parse("--variant", variant).variant == variant


# --- @slow end-to-end trainer stage-CLI smoke (skips on sklearn<1.9; runs on CI's primary leg) ----
def _write_tiny_trainer_corpus(data_dir):
    """Write a minimal 2-game STAGED flat dataset IN ``data_dir`` (real sportec_slim frames, split +
    velocity-derived; ``shards/<gen>/sportec__<game>.parquet``, ``_actions/``, ``home_teams.json``) the
    ghost trainer can extract + CV over. Returns the {game_id: home_team_id} mapping.

    Verified well-formed by ``test_tiny_trainer_corpus_is_well_formed`` (runnable on any sklearn), so
    only the fit-dependent assertions of the @slow smoke depend on the CI primary leg.
    """
    import json

    import pandas as pd

    from scripts._toy_corpora import TOY_GENERATION
    from silly_kicks.tracking import derive_velocities, resolve_defended_goals
    from silly_kicks.tracking.preprocess import smooth_frames

    df = pd.read_parquet("tests/datasets/tracking/action_context_slim/sportec_slim.parquet")
    df = df[df["__kind"] == "frame"].copy()
    for c in ("is_ball", "is_goalkeeper"):
        df[c] = df[c].astype("boolean").fillna(False)
    home = next(t for (g, p, t), e in resolve_defended_goals(df).resolved.items() if str(p) == "1" and float(e) == 0.0)

    home_teams = {}
    frame_ids = sorted(df["frame_id"].dropna().unique())
    mid = frame_ids[len(frame_ids) // 2]
    for name, mask in [("game_a", df["frame_id"] < mid), ("game_b", df["frame_id"] >= mid)]:
        part = df[mask].copy()
        part["game_id"] = name
        part["source_provider"] = "sportec"
        part = derive_velocities(smooth_frames(part))
        shards = data_dir / "shards" / TOY_GENERATION
        shards.mkdir(parents=True, exist_ok=True)
        part.to_parquet(shards / f"sportec__{name}.parquet")
        home_teams[name] = str(home)
    (data_dir / "_actions").mkdir(parents=True, exist_ok=True)
    (data_dir / "home_teams.json").write_text(json.dumps(home_teams), encoding="utf-8")
    return home_teams


def test_tiny_trainer_corpus_is_well_formed(tmp_path):
    # Verify the @slow smoke's fixture locally (runnable on any sklearn) so only the fit is CI-gated.
    import json

    import pandas as pd

    from scripts._toy_corpora import TOY_GENERATION

    data_dir = tmp_path / "corpus"
    home_teams = _write_tiny_trainer_corpus(data_dir)
    assert set(home_teams) == {"game_a", "game_b"}
    assert json.loads((data_dir / "home_teams.json").read_text(encoding="utf-8")) == home_teams
    for name in home_teams:
        f = pd.read_parquet(data_dir / "shards" / TOY_GENERATION / f"sportec__{name}.parquet")
        assert {"vx", "vy", "is_goalkeeper", "source_provider"} <= set(f.columns)
        assert bool(f["is_goalkeeper"].astype("boolean").fillna(False).any())


@pytest.mark.slow
@pytest.mark.skipif(
    not __import__("scripts._train_guard", fromlist=["sklearn_supports_training"]).sklearn_supports_training(),
    reason="the ghost trainer fits real models; needs sklearn in the supported fit range [1.9, 2)",
)
def test_trainer_main_smoke_threads_grid_and_metrics(tmp_path):
    """End-to-end: run the trainer's stage CLI with --grid-x-max 52.5 on the tiny corpus and assert the
    grid reaches the SAVED metadata + the metrics blocks are present. This is the behavioral end-to-end
    proof of the CLI->grid_spec->prepare/model->metadata/metrics glue (TF-60 PR3). Skipped on sklearn<1.9."""
    import json

    from tests.scripts._parity import cli

    _write_tiny_trainer_corpus(tmp_path / "corpus")
    out = tmp_path / "out"

    args = [
        "--dataset",
        "corpus",
        "--grid-x-max",
        "52.5",
        "--cv-folds",
        "2",
        "--n-estimators",
        "20",
        "--max-depth",
        "3",
        "--subsample-fps",
        "25",  # keep dense samples for CV/parity
        "--skip-permutation-importance",
    ]
    cli("scripts.train_ghost_gk", tmp_path / "store", tmp_path, args, "--run-all", "--out", str(out))

    meta = json.loads((out / "metadata.json").read_text())
    assert meta["grid_spec"]["x_max"] == 52.5  # the CLI ceiling reached the SAVED model
    metrics = json.loads((out / "metrics.json").read_text())
    # ADR-067 M4 caveat emitted by the trainer (combined-cycle-completion spec 0.11): a staged corpus
    # carries no public-visibility proof, so it is restricted, and the note names its own commit.
    assert metrics["reproducibility"] == "restricted"
    assert metrics["training_commit"] in metrics["reproducibility_note"]
    assert metrics["grid_x_max"] == 52.5
    assert "high_sweeper_stratum_mae_mean" in metrics
    assert "per_provider_high_sweeper_coverage" in metrics


def test_the_cache_combine_stores_a_mixed_provider_corpus_with_the_legacy_groups(tmp_path):
    """The legacy grouped on `np.array(combined["_game_id"].tolist())`: on a mixed corpus numpy makes every
    id a string. The combined cache stores exactly those strings, so the folds do not move."""
    import numpy as np
    import pandas as pd

    from scripts._stages import LocalStore, read_result, write_result
    from scripts.train_ghost_gk import _combine_packs

    a = pd.DataFrame({"_game_id": [10502, 10502], "f": [1.0, 2.0]})
    b = pd.DataFrame({"_game_id": ["J03WMX"], "f": [3.0]})
    legacy = np.array(pd.concat([a, b], ignore_index=True)["_game_id"].tolist())
    out = _combine_packs([a, b])
    store = LocalStore(tmp_path)
    write_result(store, "s/_output", out)
    back = read_result(store, "s/_output")
    assert np.array(back["_game_id"].tolist()).tolist() == legacy.tolist()
    assert _combine_packs([a])["_game_id"].tolist() == [10502, 10502]


# --- The sweeper rows (ADR-069): the seen flag of the extract, and the rows of each variant -----
def _toy_extract(*, unseen_games=("gs_1", "gs_2"), all_unseen_game=None):
    """A packed extract of six games over three providers: each game 12 rows of 2 keepers; the games of
    ``unseen_games`` hold 4 rows whose keeper is not seen; ``all_unseen_game`` holds no seen row."""
    import pandas as pd

    from scripts.train_ghost_gk import _pack

    rng = np.random.default_rng(7)
    games = [("gs_1", "gradientsports"), ("gs_2", "gradientsports"), ("sc_1", "skillcorner"),
             ("sc_2", "skillcorner"), ("dfl_1", "sportec"), ("dfl_2", "sportec")]  # fmt: skip
    if all_unseen_game is not None:
        games.append((all_unseen_game, "gradientsports"))
    packs = []
    for g, prov in games:
        n = 12
        feats = pd.DataFrame({"ball_x": rng.random(n) * 50, "ball_y": rng.random(n) * 68})
        labs = pd.DataFrame({"gk_x": rng.random(n) * 40, "gk_y": rng.random(n) * 68})
        keepers = pd.Series([f"{g}_k{i % 2}" for i in range(n)])
        seen = np.ones(n, dtype=bool)
        if g in unseen_games:
            seen[[1, 4, 7, 10]] = False
        if g == all_unseen_game:
            seen[:] = False
        packs.append(_pack(feats, labs, game_id=g, provider=prov, keepers=keepers, seen=seen))
    return pd.concat(packs, ignore_index=True)


def _ctx(table, *, variant, cap=None, folds=3, keeper_grouped=False, expansion_keepers=None, token="t"):
    from types import SimpleNamespace

    from scripts import train_ghost_gk as t

    t._CORPUS.clear()
    params = {"subsample_cap": cap, "variant": variant, "cv_folds": folds, "keeper_grouped": keeper_grouped,
              "expansion_keepers": expansion_keepers}  # fmt: skip
    return SimpleNamespace(params=params, tokens={"cache": token}, upstream=lambda name: table)


def _released_corpus_and_folds(table, *, cap, folds):
    """The rows and folds of the trainer of 4e655c1f on the same extract: the unseen rows dropped at the
    extract, then the seeded subsample cap, then the seeded StratifiedGroupKFold."""
    from sklearn.model_selection import StratifiedGroupKFold

    kept = table[table["_seen"].to_numpy(dtype=bool)].drop(columns="_seen").reset_index(drop=True)
    lab_cols = [c for c in kept.columns if str(c).startswith("_lab_")]
    features = kept.drop(columns=[*lab_cols, "_game_id", "_provider", "_keeper"])
    groups = np.array(kept["_game_id"].tolist())
    provs = np.array(kept["_provider"].astype(str).tolist())
    if cap is not None and len(features) > cap:
        keep = np.random.default_rng(42).choice(len(features), size=cap, replace=False)
        keep.sort()
        features, groups, provs = features.iloc[keep].reset_index(drop=True), groups[keep], provs[keep]
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=42)
    return features, list(cv.split(features, provs, groups))


def test_the_extract_keeps_each_row_with_its_seen_flag(monkeypatch):
    from types import SimpleNamespace

    import pandas as pd

    import silly_kicks.tracking as trk
    from scripts import train_ghost_gk as t

    vis = pd.Series([True, False, True, None], dtype="object")

    def fake_prepare(frames, **kw):
        feats = pd.DataFrame({"ball_x": [1.0, 2.0, 3.0, 4.0], "ball_y": [5.0, 6.0, 7.0, 8.0]})
        labs = pd.DataFrame({"gk_x": [1.0, 2.0, 3.0, 4.0], "gk_y": [30.0, 31.0, 32.0, 33.0]})
        meta = pd.DataFrame({"gk_visibility": vis, "gk_x_gr": [1.0, 2.0, 3.0, 4.0], "gk_y_gr": [0.0] * 4,
                             "gk_player_id": ["k"] * 4})  # fmt: skip
        return feats, labs, meta, {}

    monkeypatch.setattr(trk, "prepare_ghost_gk_training_data", fake_prepare)
    monkeypatch.setattr(t, "_home_map", lambda ctx: {"m1": "home"})
    frames = pd.DataFrame({"game_id": ["m1"], "source_provider": ["skillcorner"]})
    ctx = SimpleNamespace(params={"subsample_fps": 1.0, "feature_set": "faithful", "grid_x_max": 52.5,
                                  "carrier_beta": None, "carrier_gamma": None, "carrier_tolerance": None,
                                  "with_actions": False})  # fmt: skip
    out = t._extract_work((None, frames, None), ctx)
    assert out is not None
    assert len(out) == 4  # every row kept, the unseen ones among them
    expected = trk.keeper_detection_mask(vis, provider="skillcorner")
    assert out["_seen"].tolist() == list(expected) == [True, False, True, False]


def test_a_match_with_no_seen_keeper_gives_rows_to_the_sweepers_only():
    from scripts import train_ghost_gk as t

    table = _toy_extract(all_unseen_game="gs_dark")
    for variant, expected in (("default", False), ("full", False), ("sweeper", True), ("sweeper_position_only", True)):
        _f, _l, groups, _p, _k, _s = t._corpus(_ctx(table, variant=variant))
        assert ("gs_dark" in set(groups.tolist())) is expected, variant


def test_a_sweeper_trains_on_the_unseen_rows_of_each_provider():
    """The estimated keepers of SkillCorner are training targets as those of Gradient Sports are (ADR-069,
    amendment of 2026-12-22). The toy has four unseen rows in each game of the two providers."""
    from scripts import train_ghost_gk as t

    table = _toy_extract(unseen_games=("gs_1", "gs_2", "sc_1", "sc_2"))
    for variant in t._SWEEPER_VARIANTS:
        ctx = _ctx(table, variant=variant)
        _f, _l, groups, provs, _k, seen = t._corpus(ctx)
        unseen = np.flatnonzero(~seen)
        assert {p: int((provs[unseen] == p).sum()) for p in np.unique(provs)} == {
            "gradientsports": 8,
            "skillcorner": 8,
            "sportec": 0,
        }, variant
        folds, _ = t._folds(ctx)
        for train, test in folds:
            outside = [int(u) for u in unseen if groups[u] not in _held_out_groups(groups, test)]
            assert [int(i) for i in train if not seen[i]] == outside, variant


def test_a_variant_that_is_not_a_sweeper_has_the_matrix_and_folds_of_the_current_trainer():
    from scripts import train_ghost_gk as t

    table = _toy_extract()
    for cap in (None, 50):
        want_features, want_folds = _released_corpus_and_folds(table, cap=cap, folds=3)
        ctx = _ctx(table, variant="default", cap=cap)
        features, _l, _g, _p, _k, seen = t._corpus(ctx)
        folds, _report = t._folds(ctx)
        assert seen.all()
        assert features.equals(want_features)
        assert [(a.tolist(), b.tolist()) for a, b in folds] == [(a.tolist(), b.tolist()) for a, b in want_folds]


def _held_out_groups(groups_or_keepers, test_idx):
    return set(groups_or_keepers[test_idx].tolist())


def test_a_sweeper_trains_on_the_unseen_rows_outside_the_held_out_group(tmp_path):
    from scripts import train_ghost_gk as t

    table = _toy_extract()
    # game folds (the default regime)
    ctx = _ctx(table, variant="sweeper", cap=50)
    _f, _l, groups, _p, keepers, seen = t._corpus(ctx)
    unseen = np.flatnonzero(~seen)
    assert len(unseen) == 8  # no subsample cap on the unseen rows
    folds, _ = t._folds(ctx)
    for train, test in folds:
        held = _held_out_groups(groups, test)
        assert set(train.tolist()).isdisjoint(test.tolist())
        assert {int(u) for u in unseen if groups[u] not in held} <= set(train.tolist())
        assert not any(groups[u] in held for u in train if not seen[u])
    # keeper folds: a keeper outside the common domain keeps no row on either side
    expansion = tmp_path / "expansion.npy"
    np.save(expansion, np.array(["gs_1_k0"], dtype=object))
    ctx = _ctx(table, variant="sweeper", keeper_grouped=True, expansion_keepers=str(expansion), folds=2, token="k")
    _f, _l, groups, _p, keepers, seen = t._corpus(ctx)
    folds, _ = t._folds(ctx)
    unseen = np.flatnonzero(~seen)
    for train, test in folds:
        held = _held_out_groups(keepers, test)
        for u in unseen:
            k = keepers[u]
            inside = k == "gs_1_k0"
            assert (int(u) in set(train.tolist())) is (not inside and k not in held), (k, held)
        assert "gs_1_k0" not in held


def test_every_score_reads_seen_rows_alone(tmp_path):
    from scripts import train_ghost_gk as t

    table = _toy_extract()
    expansion = tmp_path / "expansion.npy"
    np.save(expansion, np.array(["sc_1_k1"], dtype=object))
    for variant in ("default", "sweeper"):
        for kg in (False, True):
            ctx = _ctx(table, variant=variant, keeper_grouped=kg, expansion_keepers=str(expansion),
                       folds=2 if kg else 3, token=f"{variant}{kg}")  # fmt: skip
            *_rest, seen = t._corpus(ctx)
            folds, _ = t._folds(ctx)
            for _train, test in folds:
                assert len(test) and seen[test].all(), (variant, kg)


def test_an_extract_without_the_seen_column_is_refused():
    from scripts import train_ghost_gk as t

    old = _toy_extract().drop(columns="_seen")  # a cached extract of 4.159.0 has no flag
    with pytest.raises(ValueError, match="_seen"):
        t._unpack(old)


def test_the_extract_and_model_tokens_key_the_seen_rows():
    from scripts import train_ghost_gk as t

    versions = {s.name: getattr(s, "cross_commit_version", None) for s in t.PIPELINE.stages}
    assert versions["extract"] == "ghost-gk-extract-2"  # a 4.159.0 extract held no unseen row
    base = {"feature_set": "faithful", "grid_x_max": 52.5, "carrier_beta": None, "carrier_gamma": None,
            "carrier_tolerance": None, "n_estimators": 5, "max_depth": 3, "cv_folds": 5, "subsample_cap": None,
            "keeper_grouped": False, "expansion_keepers": None}  # fmt: skip
    sweeper = t._model_declare({**base, "variant": "sweeper"})
    assert sweeper["trains_unseen_rows"] is True
    assert t._model_declare({**base, "variant": "default"}) == t._model_declare({**base, "variant": "full"})
    assert t._model_declare({**base, "variant": "default"})["trains_unseen_rows"] is False


def test_the_record_counts_the_unseen_training_rows(monkeypatch):
    import json
    from types import SimpleNamespace

    import scripts._stages as stages
    from scripts import train_ghost_gk as t

    monkeypatch.setattr(stages, "item_counters", lambda ctx, name: ({}, 0))
    table = _toy_extract()
    fold = {"mae_x": 1.0, "mae_y": 1.0, "mae_euclidean": 1.5, "per_provider": {"sportec": 1.5}, "high_sweeper_mae": 2.0}
    for variant, unseen, n_samples in (("default", 0, 64), ("full", 0, 64), ("sweeper", 8, 72)):
        ctx = _ctx(table, variant=variant)
        ctx.params.update({"grid_x_max": 52.5, "subsample_fps": 1.0, "n_estimators": 5, "max_depth": 3,
                           "carrier_beta": None, "carrier_gamma": None, "carrier_tolerance": None})  # fmt: skip
        ups = {"cache": table, "cv": {0: fold}, "fit": SimpleNamespace(files={})}
        ctx.upstream = ups.__getitem__
        ctx.prov = {"commit": "unknown", "dirty": False, "tree_state": "clean"}
        metrics = json.loads(t._assemble_work("only", ctx).files["metrics.json"])
        assert (metrics["n_unseen_training_rows"], metrics["n_samples"]) == (unseen, n_samples), variant
