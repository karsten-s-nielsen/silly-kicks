"""CI-safe unit slice for scripts/train_corner_routines.py (the pure fit kernel; corpus pass is e2e)."""

from __future__ import annotations

import ast
import hashlib
import importlib
import json
import pathlib

import numpy as np
import pandas as pd
import pytest

from scripts.train_corner_routines import (
    _EMITTED_SHARD_COLUMNS,
    _SHARD_SCHEMA_VERSION,
    _mean_loglik,
    acceptance,
    fit_models,
)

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


def _cv(**scores: float) -> dict:
    """Out-of-fold scores where both fits beat their baselines; a keyword sets one score."""
    return {"zone_loglik": -3.0, "zone_loglik_one": -4.0, "routine_recon": 0.2, "routine_recon_one": 0.5, **scores}


def test_the_zone_gate_passes_when_the_zones_beat_one_zone():
    assert acceptance(_cv()) == {"zones_beat_one_zone": True, "routines_beat_rank_one": True}


def test_the_zone_gate_fails_when_one_zone_is_as_good():
    """The baseline is not beaten: an equal held-out density fails the zone gate alone."""
    assert acceptance(_cv(zone_loglik=-4.0)) == {"zones_beat_one_zone": False, "routines_beat_rank_one": True}


def test_the_routine_gate_passes_when_the_routines_beat_rank_one():
    assert acceptance(_cv(routine_recon=0.49))["routines_beat_rank_one"] is True


def test_the_routine_gate_fails_when_rank_one_is_as_good():
    """The baseline is not beaten: an equal held-out error fails the routine gate alone."""
    assert acceptance(_cv(routine_recon=0.5)) == {"zones_beat_one_zone": True, "routines_beat_rank_one": False}


@pytest.mark.parametrize("score", ["zone_loglik", "zone_loglik_one", "routine_recon", "routine_recon_one"])
def test_a_gate_with_no_value_fails(score):
    gate = "zones_beat_one_zone" if score.startswith("zone") else "routines_beat_rank_one"
    gates = acceptance(_cv(**{score: float("nan")}))
    assert gates[gate] is False
    assert all(gates[g] for g in gates if g != gate)  # the other gate keeps its value


@pytest.mark.parametrize("n_places", [0, 3])
def test_the_score_refuses_zones_that_are_not_fitted(n_places):
    """An unfitted ``RunZoneModel`` holds ``None`` parameters: the score refuses it, with or without places."""
    from silly_kicks.corners import RunZoneModel

    zones = RunZoneModel()
    xy = np.full((n_places, 2), 100.0)
    with pytest.raises(RuntimeError, match="the zones are not fitted"):
        _mean_loglik(xy, zones.init_means, zones.init_covs, zones.init_weights)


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


def test_the_routine_baseline_is_rank_one_on_the_same_zones(tmp_path, monkeypatch):
    """Rank 1 of a one-zone term matrix (one column) is exact, so it is no baseline. The baseline is rank 1 on the
    zones of the fold: each rank-1 fit of a fold reads a term matrix with as many columns as the full fit."""
    from silly_kicks.corners import CornerRoutineModel

    fits: list[tuple[int | None, int]] = []
    real_fit = CornerRoutineModel.fit

    def watched(self, term_matrix, *args, **kwargs):
        fits.append((kwargs.get("rank"), term_matrix.shape[1]))
        return real_fit(self, term_matrix, *args, **kwargs)

    monkeypatch.setattr(CornerRoutineModel, "fit", watched)
    snapshots = pd.concat([_snapshots(seed=s).assign(game_id=f"g{s}") for s in range(5)], ignore_index=True)
    summary = fit_models(snapshots, tmp_path)
    baseline = [columns for rank, columns in fits if rank == 1]  # the full fit selects its rank: rank is None
    assert summary["n_runs"] >= 2  # more than one zone pair, so one column would be a different space
    assert len(baseline) >= summary["cv"]["n_folds"] == 5
    assert set(baseline) == {summary["n_runs"]}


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
        ("scripts/train_corner_routines.py", "_snapshot_rows"),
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


@pytest.mark.parametrize("driver", ["scripts.validate_corners"])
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
