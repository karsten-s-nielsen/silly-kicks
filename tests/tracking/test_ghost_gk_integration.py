"""Integration tests for Ghost-GK positioning model (TF-18)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts._train_guard import sklearn_supports_training
from silly_kicks.tracking._ghost_gk import GRID_NX, GRID_NY, GhostGkModel
from tests.tracking.test_ghost_gk import _fitted_model, _make_ghost_gk_frames

# ---------------------------------------------------------------------------
# Pre-existing integration tests (atomic mirror, dtype mismatch, TF-19)
# ---------------------------------------------------------------------------


class TestAtomicMirror:
    def test_atomic_mirror(self):
        from silly_kicks.atomic.tracking.features import add_ghost_gk as atomic_add

        model, _, _ = _fitted_model()
        actions = pd.DataFrame(
            {
                "game_id": ["100", "100"],
                "action_id": [1, 2],
                "period_id": [1, 1],
                "time_seconds": [1.0, 2.0],
                "team_id": [2, 2],
                "player_id": ["a10", "a11"],
                "start_x": [50.0, 55.0],
                "start_y": [34.0, 34.0],
                "end_x": [55.0, 60.0],
                "end_y": [34.0, 34.0],
                "type_id": [0, 0],
                "result_id": [1, 1],
                "bodypart_id": [0, 0],
            }
        )
        frames = pd.concat(
            [
                _make_ghost_gk_frames(frame_id=1, timestamp=1.0),
                _make_ghost_gk_frames(frame_id=2, timestamp=2.0),
            ],
            ignore_index=True,
        )

        atomic = atomic_add(actions, frames, model=model, home_team_id=1)

        for col in ["ghost_gk_x", "ghost_gk_y"]:
            assert col in atomic.columns


class TestDtypeMismatch:
    def test_add_ghost_gk_dtype_mismatch(self):
        """int64 actions + str frames -> no crash."""
        from silly_kicks.tracking.features import add_ghost_gk

        model, _, _ = _fitted_model()

        actions = pd.DataFrame(
            {
                "game_id": [100, 100],
                "action_id": [1, 2],
                "period_id": [1, 1],
                "time_seconds": [1.0, 2.0],
                "team_id": [2, 2],
                "player_id": ["a10", "a11"],
                "start_x": [50.0, 55.0],
                "start_y": [34.0, 34.0],
                "end_x": [55.0, 60.0],
                "end_y": [34.0, 34.0],
                "type_id": [0, 0],
                "result_id": [1, 1],
                "bodypart_id": [0, 0],
            }
        )
        frames = pd.concat(
            [
                _make_ghost_gk_frames(game_id="100", frame_id=1, timestamp=1.0),
                _make_ghost_gk_frames(game_id="100", frame_id=2, timestamp=2.0),
            ],
            ignore_index=True,
        )
        result = add_ghost_gk(actions, frames, model=model, home_team_id=1)
        assert len(result) == 2


class TestTF19Interface:
    def test_ghost_gk_with_gk_deterrent_interface(self):
        """Density grid compatible with TF-19 consumption."""
        model, X, _ = _fitted_model()
        densities = model.predict_density(X[:3])
        for d in densities:
            assert d.grid_x.shape == (GRID_NX,)
            assert d.grid_y.shape == (GRID_NY,)
            assert d.probabilities.shape == (GRID_NX, GRID_NY)
            # Element-wise multiplication with shot region
            shot_region = np.random.default_rng(42).random((GRID_NX, GRID_NY))
            threat = float((d.probabilities * shot_region).sum())
            assert 0.0 <= threat <= 1.0


# ---------------------------------------------------------------------------
# New integration tests: training pipeline round-trip + script smoke
# ---------------------------------------------------------------------------


def _build_synthetic_parquets(
    tmpdir: Path,
    n_games: int = 3,
) -> tuple[Path, Path, Path]:
    """Build a synthetic STAGED flat dataset ``tmpdir/syn`` (ADR-128): ``shards/<gen>/<provider>__<game>.parquet``
    tracking frames, an (empty) ``_actions/`` and ``home_teams.json``.

    ORIENTED (ADR-028), matching ``_make_ghost_gk_frames``: team "1" keeps its GK at
    x=5 (defends x=0) so it attacks x=105 -> "ltr"; team "2" keeps its GK at x=100 so
    it attacks x=0 -> "rtl". ``home_teams.json`` names "1" as home, so this is the
    canonical home-attacks-right frame convention.
    """
    from scripts._toy_corpora import TOY_GENERATION

    tracking_dir = tmpdir / "syn" / "shards" / TOY_GENERATION
    actions_dir = tmpdir / "syn" / "_actions"
    tracking_dir.mkdir(parents=True)
    actions_dir.mkdir()

    for g in range(n_games):
        game_id = str(100 + g)
        rows = []
        for fid in range(1, 6):  # 5 frames per game
            ts = float(fid) * 0.04  # 25fps
            base = dict(
                game_id=game_id,
                period_id=1,
                frame_id=fid,
                time_seconds=ts,
                frame_rate=25.0,
                ball_state="alive",
                # a classified fully-observed provider (PR-S115 detected-only filter); Gradient Sports is
                # detection-aware since 4.144.0, so the fully-observed role moved to Sportec
                source_provider="sportec",
                confidence=None,
                visibility=None,
                is_goalkeeper_source="native",
                z=0.0,
            )
            rows.append(
                {
                    **base,
                    "player_id": "ball",
                    "team_id": None,
                    "x": 50.0 + fid,
                    "y": 34.0,
                    "vx": 2.0,
                    "vy": 0.0,
                    "speed": 2.0,
                    "is_ball": True,
                    "is_goalkeeper": False,
                    "team_attacking_direction": None,
                }
            )
            rows.append(
                {
                    **base,
                    "player_id": "p1",
                    "team_id": "1",
                    "x": 5.0,
                    "y": 34.0,
                    "vx": 0.0,
                    "vy": 0.0,
                    "speed": 0.0,
                    "is_ball": False,
                    "is_goalkeeper": True,
                    "team_attacking_direction": "ltr",
                }
            )
            for i, (px, py) in enumerate([(20, 25), (22, 30), (21, 38), (23, 45)]):
                rows.append(
                    {
                        **base,
                        "player_id": f"p{10 + i}",
                        "team_id": "1",
                        "x": float(px),
                        "y": float(py),
                        "vx": 0.5,
                        "vy": 0.0,
                        "speed": 0.5,
                        "is_ball": False,
                        "is_goalkeeper": False,
                        "team_attacking_direction": "ltr",
                    }
                )
            for i, (px, py) in enumerate([(40, 30), (45, 34), (38, 40), (50, 34)]):
                rows.append(
                    {
                        **base,
                        "player_id": f"a{10 + i}",
                        "team_id": "2",
                        "x": float(px),
                        "y": float(py),
                        "vx": -1.0,
                        "vy": 0.0,
                        "speed": 1.0,
                        "is_ball": False,
                        "is_goalkeeper": False,
                        "team_attacking_direction": "rtl",
                    }
                )
            rows.append(
                {
                    **base,
                    "player_id": "a1",
                    "team_id": "2",
                    "x": 100.0,
                    "y": 34.0,
                    "vx": 0.0,
                    "vy": 0.0,
                    "speed": 0.0,
                    "is_ball": False,
                    "is_goalkeeper": True,
                    "team_attacking_direction": "rtl",
                }
            )

        pd.DataFrame(rows).to_parquet(
            tracking_dir / f"gradientsports__{game_id}.parquet",
            index=False,
        )

    # Home teams JSON
    home_teams = {str(100 + g): "1" for g in range(n_games)}
    ht_path = tmpdir / "syn" / "home_teams.json"
    with open(ht_path, "w") as f:
        json.dump(home_teams, f)

    return tracking_dir, actions_dir, ht_path


class TestRoundTripTrainPredict:
    """prepare_training_data -> fit -> predict round-trip."""

    def test_round_trip(self):
        from silly_kicks.tracking import prepare_ghost_gk_training_data

        # Build multi-frame fixture. ORIENTED (ADR-028): team 1's GK at x=5 defends
        # x=0 so team 1 attacks x=105 ("ltr"); team 2's GK at x=100 defends x=105 so
        # team 2 attacks x=0 ("rtl"). home_team_id=1 below, so this is the canonical
        # home-attacks-right frame convention.
        rows = []
        for fid in range(1, 11):
            ts = float(fid) * 0.04
            base = dict(
                game_id="100",
                period_id=1,
                frame_id=fid,
                time_seconds=ts,
                frame_rate=25.0,
                ball_state="alive",
                # a classified fully-observed provider (PR-S115 detected-only filter); Gradient Sports is
                # detection-aware since 4.144.0, so the fully-observed role moved to Sportec
                source_provider="sportec",
                confidence=None,
                visibility=None,
                is_goalkeeper_source="native",
                z=0.0,
            )
            rows.append(
                {
                    **base,
                    "player_id": "ball",
                    "team_id": None,
                    "x": 50.0 + fid,
                    "y": 34.0,
                    "vx": 2.0,
                    "vy": 0.0,
                    "speed": 2.0,
                    "is_ball": True,
                    "is_goalkeeper": False,
                    "team_attacking_direction": None,
                }
            )
            rows.append(
                {
                    **base,
                    "player_id": "p1",
                    "team_id": 1,
                    "x": 5.0,
                    "y": 34.0,
                    "vx": 0.0,
                    "vy": 0.0,
                    "speed": 0.0,
                    "is_ball": False,
                    "is_goalkeeper": True,
                    "team_attacking_direction": "ltr",
                }
            )
            for i, (px, py) in enumerate([(20, 25), (22, 30), (21, 38), (23, 45)]):
                rows.append(
                    {
                        **base,
                        "player_id": f"p{10 + i}",
                        "team_id": 1,
                        "x": float(px),
                        "y": float(py),
                        "vx": 0.5,
                        "vy": 0.0,
                        "speed": 0.5,
                        "is_ball": False,
                        "is_goalkeeper": False,
                        "team_attacking_direction": "ltr",
                    }
                )
            for i, (px, py) in enumerate([(40, 30), (45, 34), (38, 40), (50, 34)]):
                rows.append(
                    {
                        **base,
                        "player_id": f"a{10 + i}",
                        "team_id": 2,
                        "x": float(px),
                        "y": float(py),
                        "vx": -1.0,
                        "vy": 0.0,
                        "speed": 1.0,
                        "is_ball": False,
                        "is_goalkeeper": False,
                        "team_attacking_direction": "rtl",
                    }
                )
            rows.append(
                {
                    **base,
                    "player_id": "a1",
                    "team_id": 2,
                    "x": 100.0,
                    "y": 34.0,
                    "vx": 0.0,
                    "vy": 0.0,
                    "speed": 0.0,
                    "is_ball": False,
                    "is_goalkeeper": True,
                    "team_attacking_direction": "rtl",
                }
            )

        frames = pd.DataFrame(rows)
        features, labels = prepare_ghost_gk_training_data(
            frames,
            home_team_id=1,
            subsample_fps=None,
        )
        assert len(features) > 0

        model = GhostGkModel(n_estimators=10)
        model.fit(features, labels)
        preds = model.predict(features)
        assert preds.shape == (len(features), 2)

        # Predictions should be in plausible range
        assert np.all(preds[:, 0] >= -5)
        assert np.all(preds[:, 0] <= 35)


# VSSOT-IMPL-03: the smoke invokes the ghost trainer end to end, which now REFUSES to fit under a
# scikit-learn outside the supported range [1.9, 2). Skip (don't fail) when the env is out of range --
# scoped to THIS class so the other integration tests in this module (which fit toy models directly)
# are unaffected. CI's 3.12 primary leg (where @slow runs) always resolves sklearn>=1.9.
@pytest.mark.skipif(
    not sklearn_supports_training(),
    reason="ghost trainer requires scikit-learn in [1.9, 2) (VSSOT-IMPL-03 fit-time guard)",
)
class TestTrainScriptSmoke:
    """Train script runs on synthetic data and produces artifacts."""

    @pytest.mark.slow
    def test_smoke(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_p = Path(tmpdir)
            _build_synthetic_parquets(tmpdir_p, n_games=3)

            output_dir = tmpdir_p / "output"
            result = subprocess.run(  # noqa: S603
                [
                    sys.executable,
                    "-m",
                    "scripts.train_ghost_gk",
                    "--dataset",
                    "syn",
                    "--data-root",
                    str(tmpdir_p),
                    "--store",
                    str(tmpdir_p / "store"),
                    "--run-all",
                    "--out",
                    str(output_dir),
                    "--n-estimators",
                    "10",
                    "--max-depth",
                    "3",
                    "--cv-folds",
                    "3",
                    "--subsample-fps",
                    "25.0",
                    # The trainer refuses a dirty tree (it stamps training_commit into a shipped
                    # artifact); a test run is by definition a dev run.
                    "--allow-dirty",
                ],
                capture_output=True,
                text=True,
                timeout=240,
                cwd=str(Path(__file__).resolve().parents[2]),
            )
            print(result.stdout)
            if result.returncode != 0:
                print(result.stderr)
            assert result.returncode == 0, f"Script failed:\n{result.stderr}"

            # Check artifacts exist (ADR-128: `--run-all --out` writes the bundle files directly)
            artifact_dir = output_dir
            assert artifact_dir.exists()
            assert (artifact_dir / "metrics.json").exists()

            # Verify metrics.json schema
            with open(artifact_dir / "metrics.json") as f:
                metrics = json.load(f)
            assert "n_games" in metrics
            assert "cv_mae_euclidean_mean" in metrics
            assert "acceptance" in metrics
            assert "artifact_size_bytes" in metrics
