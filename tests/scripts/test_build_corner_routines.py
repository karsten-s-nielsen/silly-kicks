"""CI-safe unit slice for scripts/build_corner_routines.py (the pure fit kernel; corpus pass is e2e)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.build_corner_routines import _EMITTED_SHARD_COLUMNS, _SHARD_SCHEMA_VERSION, fit_models


def _snapshots(n_corners=12, players=6, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_corners):
        for p in range(players):
            # init near the penalty spot / 6-yard box; target inside the penalty area (x>88.5)
            rows.append(
                {
                    "game_id": "g",
                    "corner_id": c,
                    "player_id": f"p{p}",
                    "init_x": float(rng.normal(90.0, 1.5)),
                    "init_y": float(rng.normal(34.0, 6.0)),
                    "target_x": float(rng.normal(100.0, 1.5)),
                    "target_y": float(rng.normal(34.0, 8.0)),
                }
            )
    return pd.DataFrame(rows)


def test_emitted_shard_columns_declared():
    assert _EMITTED_SHARD_COLUMNS[0] == "game_id"
    assert "init_x" in _EMITTED_SHARD_COLUMNS and "target_y" in _EMITTED_SHARD_COLUMNS
    assert isinstance(_SHARD_SCHEMA_VERSION, str)


def test_fit_models_writes_loadable_bundles(tmp_path):
    from silly_kicks.corners import CornerRoutineModel, RunZoneModel

    summary = fit_models(_snapshots(), tmp_path)
    assert summary["n_corners"] == 12
    assert summary["n_runs"] >= 1
    # both params-only bundles are written and load (chirality + integrity pass round-trip)
    zone = RunZoneModel.load(tmp_path / "run_zone")
    routine = CornerRoutineModel.load(tmp_path / "routine")
    assert zone.n_initial_zones >= 1 and zone.n_target_zones >= 1
    assert routine.rank is not None and routine.rank >= 1


def test_fit_models_stamps_training_commit(tmp_path):
    # ADR-011 provenance: a bundled artifact must trace back to a commit. The corpus run passes the
    # clean-HEAD commit; here a sentinel confirms both bundles carry it in metadata.
    import json

    fit_models(_snapshots(), tmp_path, training_commit="deadbeef")
    for sub in ("run_zone", "routine"):
        meta = json.loads((tmp_path / sub / "metadata.json").read_text(encoding="utf-8"))
        assert meta["training_commit"] == "deadbeef"


def _corner_item():
    """Three SkillCorner corners: a kick (measured), a placeholder (no kick time) and a kick with no start."""
    from types import SimpleNamespace

    from silly_kicks.spadl import config as spc

    t = spc.actiontype_id["corner_crossed"]
    actions = pd.DataFrame(
        {
            "game_id": ["g1"] * 3,
            "period_id": [1, 1, 1],
            "time_seconds": [100.0, 150.0, 200.0],
            "team_id": ["tA"] * 3,
            "start_x": [104.6, 105.0, 104.6],
            "start_y": [0.4, 0.0, np.nan],
            "type_id": [t, t, t],
            "original_event_id": ["P1", "P2", "P3"],
            "action_provenance": ["derived"] * 3,
            "time_source": ["kick", "placeholder", "kick"],
        }
    )
    times = [97.0, 98.0, 100.0, 102.0, 147.0, 148.0, 150.0, 152.0, 197.0, 198.0, 200.0, 202.0]
    frames = pd.DataFrame(
        {
            "frame_id": np.repeat(np.arange(len(times)), 2),
            "period_id": 1,
            "time_seconds": np.repeat(times, 2),
            "team_id": "tA",
            "player_id": ["pa", "pb"] * len(times),
            "x": 95.0,
            "y": [20.0, 45.0] * len(times),
            "is_ball": False,
        }
    )
    return SimpleNamespace(actions=actions, frames=frames, provider="skillcorner")


def test_snapshot_rows_skip_a_corner_without_a_kick_time_or_side():
    from scripts.build_corner_routines import _snapshot_rows

    rows = _snapshot_rows(_corner_item())
    assert sorted(set(rows["corner_id"].tolist())) == [0]
    assert len(rows) == 2


# --- refit 4.144.0: the job reads the corner dataset, never pining ------------------------


def test_build_reads_the_corner_dataset_not_pining(tmp_path):
    import json

    from scripts._toy_corpora import build_corner_corpus
    from tests.scripts._parity import run_serial
    from tests.scripts._refuse_pining import refusing_env

    data = tmp_path / "data"
    build_corner_corpus(data / "toycorners")
    out = tmp_path / "out"
    run_serial(
        "scripts.build_corner_routines", tmp_path / "store", data, ["--dataset", "toycorners"], out,
        env=refusing_env(tmp_path),
    )  # fmt: skip
    assert (out / "run_zone").is_dir() and (out / "routine").is_dir()
    report = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert report["verdicts"]["n_corners"] == 12  # every toy corner (6 matches x 2) reached the fit
