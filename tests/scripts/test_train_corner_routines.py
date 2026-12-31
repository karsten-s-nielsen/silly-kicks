"""CI-safe unit slice for scripts/train_corner_routines.py (the pure fit kernel; corpus pass is e2e)."""

from __future__ import annotations

import ast
import hashlib
import importlib
import inspect
import json
import pathlib
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts._stages import compute_tokens
from scripts.train_corner_routines import (
    _EMITTED_SHARD_COLUMNS,
    _SHARD_SCHEMA_VERSION,
    PIPELINE,
    _mean_loglik,
    _numbers,
    _snapshot_rows,
    acceptance,
    cross_validate,
    fit_models,
    keep_numbers,
)
from silly_kicks.corners import corner_places_and_runs, corner_term_matrix, prepare_corner_routine_training_data
from silly_kicks.spadl.config import actiontype_id
from tests.corners.test_bundled_weights import _record_violations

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
                        "detected": bool(p % 3),
                    }
                )
    return pd.DataFrame(rows)


def _cv(**scores: float) -> dict:
    """Out-of-fold scores where both fits beat their baselines; a keyword sets one score."""
    beat = {"zone_loglik": -3.0, "zone_loglik_one": -4.0, "routine_recon": 0.2, "routine_recon_one": 0.5}
    return {**beat, "narrowest_zone_m": 0.8, **scores}


def _gates(**failed: bool) -> dict:
    return {"zones_beat_one_zone": True, "routines_beat_rank_one": True, "no_zone_is_a_point": True, **failed}


def test_the_zone_gate_passes_when_the_zones_beat_one_zone():
    assert acceptance(_cv()) == _gates()


def test_the_zone_gate_fails_when_one_zone_is_as_good():
    """The baseline is not beaten: an equal held-out density fails the zone gate alone."""
    assert acceptance(_cv(zone_loglik=-4.0)) == _gates(zones_beat_one_zone=False)


def test_the_routine_gate_passes_when_the_routines_beat_rank_one():
    assert acceptance(_cv(routine_recon=0.49))["routines_beat_rank_one"] is True


def test_the_routine_gate_fails_when_rank_one_is_as_good():
    """The baseline is not beaten: an equal held-out error fails the routine gate alone."""
    assert acceptance(_cv(routine_recon=0.5)) == _gates(routines_beat_rank_one=False)


@pytest.mark.parametrize("score", ["zone_loglik", "zone_loglik_one", "routine_recon", "routine_recon_one"])
def test_a_gate_with_no_value_fails(score):
    gate = "zones_beat_one_zone" if score.startswith("zone") else "routines_beat_rank_one"
    gates = acceptance(_cv(**{score: float("nan")}))
    assert gates[gate] is False
    assert all(gates[g] for g in gates if g != gate)  # the other gate keeps its value


@pytest.mark.parametrize(("spread", "passes"), [(0.099, False), (0.1, True), (float("nan"), False)])
def test_the_point_gate_reads_the_narrowest_zone(spread, passes):
    assert acceptance(_cv(narrowest_zone_m=spread)) == _gates(no_zone_is_a_point=passes)


@pytest.mark.parametrize("moment", ["init", "target"])
@pytest.mark.parametrize(("along", "across", "passes"), [(0.0, 0.0, False), (1.0, 0.0, False), (1.0, 0.2, True)])
def test_a_fit_with_a_point_zone_fails_its_gate(tmp_path, moment, along, across, passes):
    """One coded place that many corners share makes a zone with no spread, at the start or at the end of the runs. A
    zone that is a line fails too. ``across`` is the narrowest spread in metres, and the fit gives it back."""
    snapshots = _snapshots(n_corners=60)
    first = snapshots["player_id"].eq("p0") & snapshots["moment"].eq(moment)
    x, y = np.random.default_rng(1).normal([100.0, 56.0], [along, across], size=(len(snapshots), 2)).T
    coded = snapshots.assign(x=snapshots["x"].mask(first, x), y=snapshots["y"].mask(first, y))
    fit = fit_models(coded, tmp_path)
    assert fit["acceptance"]["no_zone_is_a_point"] is passes
    assert fit["cv"]["narrowest_zone_m"] == pytest.approx(across, abs=0.05)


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


def _fitted_pair():
    from silly_kicks.corners import CornerRoutineModel, RunZoneModel

    s = _snapshots(n_corners=30)
    init, target = (s[s["moment"] == m] for m in ("init", "target"))
    zones = RunZoneModel().fit(init[["x", "y"]].to_numpy(), target[["x", "y"]].to_numpy(), init_k=3, target_k=4)
    runs = init.merge(target, on=["game_id", "corner_id", "player_id"], suffixes=("_i", "_t"))
    return zones, CornerRoutineModel().fit(corner_term_matrix(runs, zones), rank=3), runs


def test_a_refit_keeps_the_released_numbers():
    """The same zones and routines in another order get the released numbers back, so the outputs are equal."""
    (zones, routines, runs), (other, shuffled, _) = _fitted_pair(), _fitted_pair()
    start, end, routine = [2, 0, 1], [3, 1, 0, 2], [1, 2, 0]
    for side, order in (("init", start), ("target", end)):
        for part in ("means", "covs", "weights"):
            setattr(other, f"{side}_{part}", getattr(other, f"{side}_{part}")[order])
    shuffled.basis = np.asarray(shuffled.basis).reshape(3, 3, 4)[:, start][:, :, end].reshape(3, 12)[routine]
    released = corner_term_matrix(runs, zones)
    assert not np.allclose(corner_term_matrix(runs, other), released)  # non-vacuity: the order changes the columns
    assert keep_numbers(other, shuffled, zones, routines) == {"start_zones": [], "end_zones": [], "routines": []}
    np.testing.assert_allclose(corner_term_matrix(runs, other), released, atol=1e-12)
    np.testing.assert_allclose(shuffled.transform(released), routines.transform(released), atol=1e-9)


def test_a_routine_corresponds_by_its_direction():
    """The length of a basis row does not count, and a partner takes the released length. A routine with no partner
    takes a free number, which the record names, and keeps its length."""
    (zones, routines, _), (other, fitted, _) = _fitted_pair(), _fitted_pair()
    e = np.eye(12)
    routines.basis, fitted.basis = e[:3], np.array([0.3 * e[1], 4.0 * e[0], e[0] + 0.1 * e[2]])
    assert keep_numbers(other, fitted, zones, routines)["routines"] == [2]
    np.testing.assert_allclose(fitted.basis, [e[0], e[1], e[0] + 0.1 * e[2]], atol=1e-15)


@pytest.mark.parametrize("change", [0.0, 1e-13])
def test_a_refit_on_equal_data_gives_the_released_rows_bit_for_bit(change):
    """The scale step rounds. On its own it gives other last digits, so a refit on equal data would change the file."""
    (zones, routines, _), (other, fitted, _) = _fitted_pair(), _fitted_pair()
    released = np.array(routines.basis)
    fitted.basis = released * np.array([[0.3], [1.7], [7.0]])  # the same routines with other lengths
    fitted.basis[:, 0] *= 1.0 + change
    lengths = np.linalg.norm(released, axis=1) / np.linalg.norm(fitted.basis, axis=1)
    assert (fitted.basis * lengths[:, None] != released).any()  # non-vacuity: the step alone changes a digit
    assert keep_numbers(other, fitted, zones, routines)["routines"] == []
    np.testing.assert_array_equal(fitted.basis, released)


@pytest.mark.parametrize("change", [1e-11, 1e-3])
def test_a_routine_that_changed_keeps_its_own_direction(change):
    """Above the limit of 1e-12 a row takes the released length and nothing else of the released row."""
    (zones, routines, _), (other, fitted, _) = _fitted_pair(), _fitted_pair()
    released = np.array(routines.basis)
    own = released.copy()
    own[0, np.argmax(own[0])] *= 1.0 + change
    fitted.basis = 3.0 * own
    assert keep_numbers(other, fitted, zones, routines)["routines"] == []
    row, length = np.asarray(fitted.basis)[0], np.linalg.norm(released[0])
    np.testing.assert_allclose(row, own[0] * (length / np.linalg.norm(own[0])), rtol=1e-14, atol=0.0)
    assert not np.allclose(row, released[0], rtol=1e-12, atol=0.0)


def test_the_fit_saves_the_pair_with_the_numbers_of_the_wheel(tmp_path, monkeypatch):
    """``fit_models`` compares the fit with the pair of the wheel, saves the pair in the new order and records the
    numbers that name a new part."""
    import silly_kicks.corners
    from scripts import train_corner_routines as trainer
    from silly_kicks.corners import CornerRoutineModel, RunZoneModel

    seen = {}

    def turned(zones, routines, released_zones, released_routines):
        seen.update(zones=released_zones.init_means, routines=released_routines.basis)
        zones.init_means, routines.basis = zones.init_means[::-1] + 1.0, routines.basis * 2.0
        seen.update(init=zones.init_means, basis=routines.basis)
        return {"start_zones": [5], "end_zones": [], "routines": [2]}

    monkeypatch.setattr(trainer, "keep_numbers", turned)
    summary = fit_models(_snapshots(), tmp_path)
    wheel = pathlib.Path(silly_kicks.corners.__file__).parent
    np.testing.assert_array_equal(seen["zones"], RunZoneModel.load(wheel / "_run_zone_weights/default").init_means)
    np.testing.assert_array_equal(seen["routines"], CornerRoutineModel.load(wheel / "_routine_weights/default").basis)
    np.testing.assert_array_equal(RunZoneModel.load(tmp_path / "run_zone").init_means, seen["init"])
    np.testing.assert_array_equal(CornerRoutineModel.load(tmp_path / "routine").basis, seen["basis"])
    assert summary["new_numbers"] == {"start_zones": [5], "end_zones": [], "routines": [2]}


@pytest.mark.parametrize("which", [0, 1], ids=["the fit", "the released pair"])
def test_an_inactive_end_zone_stops_the_trainer(which):
    """A run column stands for an active end zone alone, so the numbers of the columns would no longer be those of the
    zones. The trainer stops, and no zone changes its place."""
    pairs = [_fitted_pair()[:2], _fitted_pair()[:2]]
    pairs[which][0].active_target_idx = np.array([0, 1, 3])
    before = np.array(pairs[0][0].target_means)
    with pytest.raises(ValueError, match="3 of the 4 end zones are active"):
        keep_numbers(*pairs[0], *pairs[1])
    np.testing.assert_array_equal(pairs[0][0].target_means, before)


@pytest.mark.parametrize(
    ("cost", "order", "new"),
    [
        ([[5.0, 0.1], [0.2, 5.0]], [1, 0], []),  # each has a partner
        ([[0.1, 9.0, 9.0], [0.3, 7.0, 8.0], [9.0, 9.0, 0.1]], [0, 1, 2], [1]),  # the second has none: a new number
        ([[0.1, 0.2], [9.0, 0.3]], [0, 1], [1]),  # the second fitted part is nearer to the first released one
        ([[0.1, 9.0], [0.2, 0.3]], [0, 1], [1]),  # the second released part is nearer to the first fitted one
        ([[0.2, 0.1], [9.0, 0.2]], [1, 0], [1]),  # a partner keeps its number at any cost of the rest
        ([[0.1, 9.0, 9.0], [9.0, 0.1, 9.0]], [0, 1, 2], [0, 1, 2]),  # another count: no number is kept
    ],
)
def test_the_rule_of_the_numbers(cost, order, new):
    got, names_new = _numbers(np.array(cost))
    assert (got.tolist(), names_new) == (order, new)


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
    places["game_id"], places["player_id"] = "sb", [str(k) for k in range(len(places))]
    alone, both = fit_models(tracked, tmp_path / "a"), fit_models(pd.concat([tracked, places]), tmp_path / "b")
    assert (alone["n_corners"], alone["n_corners_with_runs"]) == (12, 12)
    assert (both["n_corners"], both["n_corners_with_runs"], both["n_places"]) == (24, 12, 2 * len(tracked))
    assert both["run_zone"] != alone["run_zone"]


@pytest.mark.parametrize(("first", "starts"), [(98.2, 2), (98.3, 0)])
def test_a_corner_with_no_start_frame_keeps_its_end_places(first, starts):
    """The kick is at 100 s, so the start is at 98 s and the end at 102 s. The fit reads each of the two by itself."""
    corner = {"game_id": "7", "action_id": 0, "period_id": 1, "time_seconds": 100.0, "team_id": "A", "player_id": "k"}
    corner |= {
        "start_x": 105.0,
        "start_y": 68.0,
        "end_x": 98.0,
        "end_y": 36.0,
        "type_id": actiontype_id["corner_crossed"],
    }
    actions = pd.DataFrame([corner | {"original_event_id": "e", "action_provenance": "native", "time_source": "kick"}])
    frame = pd.DataFrame({"player_id": ["a", "b", pd.NA], "team_id": ["A", "A", None], "x": [95.0, 97.0, 104.0]})
    frame = frame.assign(
        y=[30.0, 38.0, 66.0], z=0.0, is_ball=[False, False, True], visibility=True, game_id="7", period_id=1
    )
    frame = frame.assign(
        is_goalkeeper=False, team_attacking_direction="ltr", source_provider="skillcorner", frame_rate=10.0
    )
    times = np.round(np.arange(first, 103.0, 0.1), 1)
    frames = pd.concat([frame.assign(frame_id=k, time_seconds=t) for k, t in enumerate(times)], ignore_index=True)
    rows = _snapshot_rows(SimpleNamespace(provider="skillcorner", actions=actions, frames=frames))
    assert rows["moment"].value_counts().to_dict() == ({"init": starts} if starts else {}) | {"target": 2}
    for lost in ({"time_source": "kick_estimated"}, {"game_id": None}):  # the estimated ball shows the kick; no match
        none, left_out = prepare_corner_routine_training_data(
            actions.assign(**lost), frames, provider="skillcorner", return_left_out=True
        )
        assert none.empty and left_out == {"kick": 1}
    pd.testing.assert_frame_equal(prepare_corner_routine_training_data(actions, frames, provider="skillcorner"), rows)
    other = actions.assign(game_id="8")  # a corner of a match with no frames takes no player of another one
    assert prepare_corner_routine_training_data(other, frames, provider="skillcorner").empty


def test_a_fit_on_detected_places_leaves_the_estimated_ones_out_and_says_so(tmp_path):
    """The estimated places are moved far away, and each corner gets the coded place at the flag. Both change the fit
    on all places and not the fit on detected ones."""
    games = [_snapshots(seed=s).assign(game_id=f"g{s}") for s in range(5)]
    snapshots = pd.concat(games, ignore_index=True)
    taker = snapshots[snapshots["player_id"].eq("p1") & snapshots["moment"].eq("init")]
    taker = taker.assign(player_id="taker", x=104.956, y=67.958, detected=True)
    moved = pd.concat([snapshots.assign(x=snapshots["x"].where(snapshots["detected"], 60.0)), taker], ignore_index=True)
    fits = {
        (name, places): fit_models(s, tmp_path / name / places, places=places)
        for name, s in (("as_is", snapshots), ("moved", moved))
        for places in ("all", "detected")
    }
    assert fits["as_is", "detected"]["run_zone"] == fits["moved", "detected"]["run_zone"]
    assert fits["as_is", "all"]["run_zone"] != fits["moved", "all"]["run_zone"]
    seen = [fits["as_is", places]["cv"]["zone_loglik_detected"] for places in ("all", "detected")]
    # the held-out places of ``zone_loglik`` are all places in this form too, so the moved ones lower it
    assert fits["moved", "detected"]["cv"]["zone_loglik"] < fits["as_is", "detected"]["cv"]["zone_loglik"]
    assert np.isfinite(seen).all() and seen[0] != seen[1]
    left_out = [fits["moved", places]["n_places_left_out"] for places in ("all", "detected")]
    assert left_out == [0, int((~snapshots["detected"]).sum()) + len(taker)]
    assert fits["moved", "detected"]["cv"]["zone_loglik_detected"] == seen[1]  # neither of the two is in this score
    assert fits["as_is", "detected"]["n_places_estimated"] == int((~snapshots["detected"]).sum()) > 0
    assert [fits["as_is", places]["fit_on_detected_places_alone"] for places in ("all", "detected")] == [False, True]
    assert not _record_violations({"verdicts": fits["as_is", "detected"]})  # counts and truth values alone


def test_the_coded_place_of_a_corner_taker_is_not_a_detected_place(tmp_path):
    """StatsBomb gives the corner taker one coded place at the flag. With it a zone of the fit would be a point."""
    snapshots = _snapshots(n_corners=60).assign(detected=True)
    first = snapshots["player_id"].eq("p0") & snapshots["moment"].eq("init")
    coded = snapshots.assign(x=snapshots["x"].mask(first, 104.956), y=snapshots["y"].mask(first, 67.958))
    near = snapshots.assign(x=snapshots["x"].mask(first, 104.89), y=snapshots["y"].mask(first, 68.0))  # 0.11 m away
    n = [len(corner_places_and_runs(s, places)[0]) for s in (coded, near) for places in ("all", "detected")]
    assert n == [360, 300, 360, 360]
    with pytest.raises(ValueError, match="places must be"):  # another word gave the estimated places too
        corner_places_and_runs(coded, "Detected")
    fit_models(coded, tmp_path, places="detected")
    covs = np.load(tmp_path / "run_zone/model.npz")["init_covs"]
    assert np.sqrt(np.linalg.eigvalsh(covs).min()) > 0.1


def test_the_default_of_the_places_is_one_choice():
    """The choice of the form changes one word here. The default of ``corner_places_and_runs`` stays ``all``."""
    given = [{param.name: param.default for param in PIPELINE.params}["places"]]
    given += [inspect.signature(fit).parameters["places"].default for fit in (fit_models, cross_validate)]
    assert given == ["all"] * 3


def test_the_two_forms_of_a_fit_share_the_places_and_not_the_result():
    """The key of the fit names the form: with one key, the second fit would read the result of the first."""
    keys = [compute_tokens(PIPELINE, {"dataset": "d", "places": p}, "code", None)[1] for p in ("all", "detected")]
    assert keys[0]["snapshots"] == keys[1]["snapshots"]
    assert keys[0]["fit"] != keys[1]["fit"]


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
        ("silly_kicks/corners/_training.py", "_places"),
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
    # Version 4 holds the places of a late start, and it does not say which place is an estimate.
    assert _SHARD_SCHEMA_VERSION not in ("corner-snapshots-1", "corner-snapshots-4")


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
