"""Task 11: the sigma/lambda discrimination re-tuning objective."""

from __future__ import annotations

import numpy as np

from silly_kicks.calibration._cover_shadow_objective import (
    CoverShadowDiscriminationObjective,
    PreparedPass,
    lane_pressure_shift_share,
)
from tests.tracking.test_cover_shadows import HOME_GOAL_MAP, _make_lane_control_frame


def _pass(defender_pos, is_fail: bool) -> PreparedPass:
    fr = _make_lane_control_frame(passer_pos=(50.0, 34.0), receiver_pos=(75.0, 34.0), defender_pos=defender_pos)
    return PreparedPass(fr, (50.0, 34.0), (75.0, 34.0), 2, HOME_GOAL_MAP, is_fail, not is_fail)


def _passes() -> list[PreparedPass]:
    # failed = defender on the pass line (blocked, high margin); completed = defender far off (open)
    on = [(62.5, 34.0), (60.0, 34.0), (65.0, 34.0)]
    off = [(62.5, 5.0), (60.0, 60.0), (65.0, 8.0)]
    return [_pass(p, True) for p in on] + [_pass(p, False) for p in off]


def test_margins_respond_to_sigma():
    obj = CoverShadowDiscriminationObjective(_passes())
    m1, *_ = obj._measure(0.20, 4.3)
    m2, *_ = obj._measure(0.60, 4.3)
    assert not np.allclose(m1, m2)  # sigma changes the blocking margins (non-vacuity)


def test_objective_discriminates_failed_from_completed():
    assert CoverShadowDiscriminationObjective(_passes()).score(0.20, 4.3) >= 0.8


def test_score_masks_non_finite_margins():
    """Real GS produces non-finite lane values (~0.8% of the corpus); roc_auc_score RAISES on any NaN in
    the score. A pass with a NaN target -> NaN margin must be DROPPED, not crash the sweep."""
    fr = _make_lane_control_frame(passer_pos=(50.0, 34.0), receiver_pos=(75.0, 34.0), defender_pos=(62.5, 34.0))
    nan_pass = PreparedPass(fr, (50.0, 34.0), (float("nan"), 34.0), 2, HOME_GOAL_MAP, True, False)  # NaN target
    obj = CoverShadowDiscriminationObjective([*_passes(), nan_pass])
    margin, *_ = obj._measure(0.20, 4.3)
    assert np.isnan(margin[-1]) and np.isfinite(margin[:-1]).all()  # a zero margin would stay in the score
    v = obj.score(0.20, 4.3)  # must NOT raise ValueError: Input contains NaN
    assert np.isfinite(v) and v >= 0.8  # the finite passes still discriminate


def test_fp_constraint_rejects_overblocking():
    passes = [*_passes(), _pass((62.5, 34.0), is_fail=False)]  # blocked BUT completed = a false positive
    assert np.isnan(CoverShadowDiscriminationObjective(passes, incumbent_fp=0.0).score(0.20, 4.3))
    assert np.isfinite(CoverShadowDiscriminationObjective(passes, incumbent_fp=1.0).score(0.20, 4.3))


def test_lane_pressure_shift_share_bounds():
    assert lane_pressure_shift_share((0.2, 4.3), (0.2, 4.3), sigma_range=1.0, lambda_range=5.0) == 0.0
    v = lane_pressure_shift_share((0.2, 4.3), (0.7, 4.3), sigma_range=1.0, lambda_range=5.0)
    assert 0.0 < v <= 1.0


def test_lane_pressure_shift_share_clamps_over_wide_delta():
    """A caller passing too-small a range (understating span -> overstating the shift beyond 1.0) must not
    understate the bias below MAX_BIAS_SHARE by wrapping past 1.0 -- the result is CLAMPED to [0, 1]."""
    v = lane_pressure_shift_share((0.2, 4.3), (2.2, 14.3), sigma_range=1.0, lambda_range=5.0)
    assert v == 1.0  # ds=2, dl=2 -> hypot(2,2)/sqrt(2)=2.0, clamped to 1.0


def test_an_incomplete_frame_gives_a_nan_margin_and_is_dropped():
    """ADR-143 point 7: `lane_control` raises IncompleteFrameError on a frame with an incomplete lane row; the sweep
    catches that error only, appends a NaN margin, and `score` drops the pair as it drops a non-finite one."""
    fr = _make_lane_control_frame(passer_pos=(50.0, 34.0), receiver_pos=(75.0, 34.0), defender_pos=(62.5, 34.0))
    fr.loc[fr["player_id"] == 11, "x"] = np.nan  # an outfield defender with no position
    incomplete = PreparedPass(fr, (50.0, 34.0), (75.0, 34.0), 2, HOME_GOAL_MAP, True, False)
    obj = CoverShadowDiscriminationObjective([*_passes(), incomplete])
    margin, *_ = obj._measure(0.20, 4.3)
    assert np.isnan(margin[-1]) and np.isfinite(margin[:-1]).all()
    v = obj.score(0.20, 4.3)
    assert np.isfinite(v) and v >= 0.8  # the complete passes still discriminate


def test_an_incomplete_completed_pass_stays_out_of_the_false_positive_share():
    """ADR-143 point 7: a completed pass with no lane result never enters the incumbent guard's
    false-positive share. Its `is_blocked` placeholder is False, so a share that read it would fall from 1/4 to 1/5 and
    pass the guard at 0.22. Both sides: the share without the incomplete pass is 1/4 (rejected at 0.22, admitted at
    0.25), and the incomplete pass leaves both verdicts unchanged."""
    fr = _make_lane_control_frame(passer_pos=(50.0, 34.0), receiver_pos=(75.0, 34.0), defender_pos=(62.5, 34.0))
    fr.loc[fr["player_id"] == 11, "x"] = np.nan  # an outfield defender with no position
    incomplete = PreparedPass(fr, (50.0, 34.0), (75.0, 34.0), 2, HOME_GOAL_MAP, False, True)  # a completed pass
    base = [*_passes(), _pass((62.5, 34.0), is_fail=False)]  # 4 completed passes, 1 of them blocked
    _m, _f, is_completed, is_blocked = CoverShadowDiscriminationObjective(base)._measure(0.20, 4.3)
    assert float(is_blocked[is_completed].mean()) == 0.25  # precondition: the share is 1/4
    for passes in (base, [*base, incomplete]):
        assert np.isnan(CoverShadowDiscriminationObjective(passes, incumbent_fp=0.22).score(0.20, 4.3))
        assert np.isfinite(CoverShadowDiscriminationObjective(passes, incumbent_fp=0.25).score(0.20, 4.3))


def test_a_goal_end_unresolved_error_still_stops_the_sweep(monkeypatch):
    """The sweep catches IncompleteFrameError only: a GoalEndUnresolvedError (also a ValueError) stops it."""
    import pytest

    import silly_kicks.calibration._cover_shadow_objective as objective
    from silly_kicks.tracking import GoalEndUnresolvedError

    def unresolved(*_args, **_kwargs):
        raise GoalEndUnresolvedError("lane_control: the attacked goal is unresolved")

    monkeypatch.setattr(objective, "lane_control", unresolved)
    with pytest.raises(GoalEndUnresolvedError):
        CoverShadowDiscriminationObjective(_passes()).score(0.20, 4.3)
