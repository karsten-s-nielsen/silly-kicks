"""TF-46 RunZoneModel mechanics: goal-radius target region, occupancy encoding, non-vacuity."""

from __future__ import annotations

import numpy as np
import pytest

from silly_kicks.corners._zones import RunZoneModel, _within_goal_radius


def _synthetic():
    rng = np.random.default_rng(0)
    # initial: two clusters (unrestricted -- late-runner origins may be deep)
    init = np.vstack([rng.normal([90.0, 25.0], 1.0, size=(60, 2)), rng.normal([90.0, 43.0], 1.0, size=(60, 2))])
    # target: three clusters inside the <=25 m danger+approach region (near post, far post, and the
    # top-of-box / second-ball EDGE at ~19 m), plus one at midfield that the region filter drops.
    target = np.vstack(
        [
            rng.normal([100.0, 28.0], 1.0, size=(40, 2)),  # in-region
            rng.normal([100.0, 40.0], 1.0, size=(40, 2)),  # in-region
            rng.normal([86.0, 34.0], 1.0, size=(40, 2)),  # top-of-box / second-ball edge, in-region
            rng.normal([60.0, 10.0], 1.0, size=(40, 2)),  # midfield -> OUTSIDE 25 m, dropped
        ]
    )
    return init, target


def _toy_model() -> RunZoneModel:
    init, target = _synthetic()
    return RunZoneModel().fit(init, target, init_k=2, target_k=3)


def test_fit_target_zones_are_in_region():
    m = _toy_model()
    assert m.n_initial_zones == 2
    assert m.n_target_zones == 3  # midfield cluster dropped; 3 in-region zones fit, all active
    assert m.active_target_idx is not None and m.active_target_idx.tolist() == [0, 1, 2]


def test_active_zone_means_within_goal_radius():
    m = _toy_model()
    assert m.target_means is not None
    assert _within_goal_radius(m.target_means, m.goal_radius_m).all()  # every target zone in the danger region


def test_fit_raises_when_no_target_in_region():
    rng = np.random.default_rng(1)
    init = rng.normal([50.0, 34.0], 1.0, size=(40, 2))
    target = rng.normal([30.0, 10.0], 1.0, size=(40, 2))  # all far outside the goal-radius region
    try:
        RunZoneModel().fit(init, target, init_k=2, target_k=2)
    except ValueError as e:
        assert "within" in str(e) and "goal" in str(e)
    else:
        raise AssertionError("expected ValueError for no in-region target zone")


def test_encode_length_matches_dims():
    m = _toy_model()
    init_xy = np.array([[90.0, 25.0], [90.0, 43.0]])
    target_xy = np.array([[100.0, 28.0], [100.0, 40.0]])
    vec = m.encode_runs(init_xy, target_xy, active_mask=np.array([True, True]))
    assert vec.shape == (m.n_initial_zones * m.n_target_zones,)  # 2*3 = 6


def test_occupancy_default_excludes_deep_stayback():
    m = _toy_model()
    # p0 runs into a box zone (in-region); p1 is a deep stay-back whose target is at midfield (out-of-region)
    init_xy = np.array([[90.0, 25.0], [70.0, 34.0]])
    target_xy = np.array([[100.0, 28.0], [60.0, 34.0]])
    occ = m.encode_runs(init_xy, target_xy)  # default occupancy
    forced = m.encode_runs(init_xy, target_xy, active_mask=np.array([True, True]))
    assert occ.sum() > 0  # the box runner is counted
    assert forced.sum() > occ.sum()  # forcing the deep player active adds mass -> occupancy excluded it


def test_occupancy_counts_stationary_second_ball_holder():
    # Owner's case: a second-ball holder sits at the top-of-box edge (in-region) and barely moves.
    m = _toy_model()
    edge = np.array([[86.0, 34.0]])  # ~19 m from goal, in-region, zero displacement
    vec = m.encode_runs(edge, edge)  # default occupancy -- no displacement threshold
    assert vec.sum() > 0  # counted despite zero movement


def test_the_target_region_is_the_region_of_the_fit():
    """A place at the goal centre is in the region and a place at the halfway line is not (both sides)."""
    model = RunZoneModel()
    xy = np.array([[105.0, 34.0], [105.0 - model.goal_radius_m, 34.0], [52.5, 34.0]])
    assert model.in_target_region(xy).tolist() == [True, True, False]
    assert model.in_target_region(xy).tolist() == _within_goal_radius(xy, model.goal_radius_m).tolist()


def test_the_run_columns_are_named_by_the_zone_counts():
    """One name per (initial, target) pair of the fit, in the order of encode_runs: run_1a, run_1b, ..."""
    model = _toy_model()
    names = [f"run_{i}{t}" for i in (1, 2) for t in "abc"]
    assert (model.n_initial_zones, model.n_target_zones) == (2, 3)
    assert model.run_column_names() == names
    init, target = _synthetic()
    assert len(model.encode_runs(init[:3], target[:3])) == len(names)


def test_encode_is_non_vacuous():
    m = _toy_model()
    init_xy = np.array([[90.0, 25.0], [90.0, 43.0]])
    target_xy = np.array([[100.0, 28.0], [100.0, 40.0]])
    vec = m.encode_runs(init_xy, target_xy)
    assert vec.sum() > 0
    assert (vec > 1e-6).sum() > 1  # populates more than one run-pair (not degenerate)


def _two_runners() -> tuple[np.ndarray, np.ndarray]:
    """Two players who run into the box: each counts by the occupancy rule."""
    return np.array([[90.0, 25.0], [90.0, 43.0]]), np.array([[100.0, 28.0], [100.0, 40.0]])


def _assert_no_run_vector(snapshot: str, missing: int | slice, mask: np.ndarray | None) -> None:
    """One aligned player has no position in ``snapshot`` beside a player with one: each run column is NaN. 4.159.0
    dropped a player with no target position (occupancy) and gave a player with no initial position (or one that a
    given mask counts) the uniform share of the zones: the runs of the other player read as the runs of the team."""
    m = _toy_model()
    init_xy, target_xy = _two_runners()
    whole = m.encode_runs(init_xy, target_xy, active_mask=mask)
    alone = m.encode_runs(init_xy[:1], target_xy[:1], active_mask=None if mask is None else mask[:1])
    assert whole.sum() > alone.sum() > 0  # non-vacuous: the second player's run is in the vector
    (target_xy if snapshot == "target" else init_xy)[1, missing] = np.nan
    vec = m.encode_runs(init_xy, target_xy, active_mask=mask)
    assert vec.shape == whole.shape and np.isnan(vec).all()


_MISSING = pytest.mark.parametrize("missing", [slice(None), 0, 1], ids=["x_and_y", "x", "y"])
_MASK = pytest.mark.parametrize("mask", [None, np.array([True, True])], ids=["occupancy", "given_mask"])


@_MISSING
@_MASK
def test_a_player_with_no_target_position_gives_no_run_vector(missing, mask):
    _assert_no_run_vector("target", missing, mask)


@_MISSING
@_MASK
def test_a_player_with_no_initial_position_gives_no_run_vector(missing, mask):
    _assert_no_run_vector("initial", missing, mask)


def test_a_snapshot_with_no_positions_gives_no_run_vector():
    """A frame with no positions at all: 4.159.0 gave a vector that is 0 in each column, which reads "no run"."""
    m = _toy_model()
    nowhere = np.full((2, 2), np.nan)
    assert np.isnan(m.encode_runs(nowhere, nowhere)).all()
    assert m.encode_runs(*_two_runners()).sum() > 0  # the other side: the same players with their positions


def test_a_far_finite_point_keeps_the_uniform_share():
    """The other reason of the uniform share: a finite point so far from each zone that its density sum is 0. It is a
    place, not a missing one, so the vector stays finite."""
    m = _toy_model()
    vec = m.encode_runs(np.array([[1.0e4, 1.0e4]]), np.array([[100.0, 28.0]]))
    by_initial_zone = vec.reshape(m.n_initial_zones, m.n_target_zones).sum(axis=1)
    assert np.isfinite(vec).all() and vec.sum() > 0
    np.testing.assert_allclose(by_initial_zone, np.full(m.n_initial_zones, vec.sum() / m.n_initial_zones))
