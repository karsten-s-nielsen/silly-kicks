"""CI-safe unit slice for scripts/build_corner_routines.py (the pure fit kernel; corpus pass is e2e)."""

from __future__ import annotations

import ast
import hashlib
import importlib
import json
import pathlib

import numpy as np
import pandas as pd
import pytest

from scripts.build_corner_routines import _EMITTED_SHARD_COLUMNS, _SHARD_SCHEMA_VERSION, fit_models

_REPO = pathlib.Path(__file__).resolve().parents[2]


def _snapshots(n_corners=12, players=6, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_corners):
        for p in range(players):
            # init near the penalty spot / 6-yard box; target inside the penalty area (x>88.5)
            for moment, x, spread in (("init", 90.0, 6.0), ("target", 100.0, 8.0)):
                rows.append(
                    {
                        "game_id": "g",
                        "corner_id": c,
                        "player_id": f"p{p}",
                        "moment": moment,
                        "x": float(rng.normal(x, 1.5)),
                        "y": float(rng.normal(34.0, spread)),
                    }
                )
    return pd.DataFrame(rows)


def test_emitted_shard_columns_declared():
    assert _EMITTED_SHARD_COLUMNS[0] == "game_id"
    assert tuple(_snapshots().columns) == _EMITTED_SHARD_COLUMNS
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


def test_places_with_no_run_feed_the_zones_and_not_the_routines(tmp_path):
    """A StatsBomb record names no player, so a player of one picture is not in the other one (ADR-146)."""
    tracked, places = _snapshots(), _snapshots(seed=1)
    places["game_id"], places["player_id"] = "sb", range(len(places))
    alone, both = fit_models(tracked, tmp_path / "a"), fit_models(pd.concat([tracked, places]), tmp_path / "b")
    assert (alone["n_corners"], alone["n_corners_with_runs"]) == (12, 12)
    assert (both["n_corners"], both["n_corners_with_runs"], both["n_places"]) == (24, 12, 2 * len(tracked))
    assert both["run_zone"] != alone["run_zone"]


def test_fit_models_stamps_training_commit(tmp_path):
    # ADR-011 provenance: a bundled artifact must trace back to a commit. The corpus run passes the
    # clean-HEAD commit; here a sentinel confirms both bundles carry it in metadata.
    import json

    fit_models(_snapshots(), tmp_path, training_commit="deadbeef")
    for sub in ("run_zone", "routine"):
        meta = json.loads((tmp_path / sub / "metadata.json").read_text(encoding="utf-8"))
        assert meta["training_commit"] == "deadbeef"


def _method_calls(source: str, function: str) -> set[str]:
    """The names of the methods that ``function`` calls in ``source`` (``x.name(...)``)."""
    tree = ast.parse(source)
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == function)
    return {n.func.attr for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}


@pytest.mark.repo_guard
@pytest.mark.parametrize(
    ("path", "function"),
    [
        ("silly_kicks/corners/_encode.py", "_encode_one"),
        ("scripts/build_corner_routines.py", "_snapshot_rows"),
        ("scripts/validate_corners.py", "_divergence_rows"),
    ],
)
def test_the_encoder_and_the_corner_scripts_read_one_snapshot_path(path, function):
    """Fails when a reader builds a corner's snapshots its own way. The fit and the validity run must read a corner
    as the encoder does (the direction of the attack, then the corner side), or a fit does not match its encoder."""
    calls = _method_calls((_REPO / path).read_text(encoding="utf-8"), function)
    assert calls & {"canonical", "canonical_pair"}
    assert "nearest" not in calls  # no snapshot of its own beside the shared path


def test_the_snapshot_path_check_sees_a_reader_with_its_own_snapshots():
    planted = "def reader(snapshots):\n    return snapshots.nearest(1, 0.0, 7)\n"
    assert _method_calls(planted, "reader") == {"nearest"}


def test_a_shard_made_before_the_direction_repair_is_never_resumed():
    # Version 1 holds a right-to-left team's positions as the frames show them. The version is in the shard token.
    assert _SHARD_SCHEMA_VERSION != "corner-snapshots-1"


@pytest.mark.parametrize("driver", ["scripts.build_corner_routines", "scripts.validate_corners"])
def test_the_result_holds_the_hash_of_its_match_list(driver, tmp_path, monkeypatch):
    """A run with no match left writes its result too, and that shows which list it read."""
    import scripts._loader_pining as lp

    def load(ref):
        raise AssertionError("no match to load")

    monkeypatch.setattr(load, "frames_form", lp.FRAMES_FORM, raising=False)
    monkeypatch.setattr(lp, "pining_source", lambda **kw: ([], load))
    monkeypatch.setattr(lp, "_list_matches", lambda *args: [])
    names = tmp_path / "list.json"
    names.write_text('{"idsse": ["DFL-MAT-01"]}', encoding="utf-8")
    argv = ["x", "--out", str(tmp_path / "o"), "--token", "t", "--providers", "idsse", "--allow-dirty"]
    monkeypatch.setattr("sys.argv", [*argv, "--match-ids-json", str(names)])
    importlib.import_module(driver).main()
    report = json.loads((tmp_path / "o" / "metrics.json").read_text(encoding="utf-8"))
    assert report["match_list_sha256"] == hashlib.sha256(names.read_bytes()).hexdigest()
