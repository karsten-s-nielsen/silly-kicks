"""Bekkers 2025 Pressing Intensity kernel (probabilistic time-to-intercept).

References (see NOTICE):
- Bekkers, J. (2025), arXiv:2501.04712.
- BSD-3-Clause: UnravelSports/unravelsports unravel/soccer/models/utils.py
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from silly_kicks.tracking._kernels import (
    _bekkers_p_intercept,
    _bekkers_tti,
    _pressure_bekkers,
)
from silly_kicks.tracking.pressure import BekkersParams


def test_bekkers_tti_stationary_defender_zero_distance() -> None:
    """Defender at d=0, all velocities zero -> tti = 0 + tau_r + 0/v_max = tau_r = 0.7s."""
    p1 = np.array([[50.0, 34.0]])
    p2 = np.array([[50.0, 34.0]])
    v1 = np.array([[0.0, 0.0]])
    v2 = np.array([[0.0, 0.0]])
    tti = _bekkers_tti(p1=p1, p2=p2, v1=v1, v2=v2, reaction_time=0.7, max_object_speed=12.0)
    assert tti.shape == (1, 1)
    assert tti[0, 0] == pytest.approx(0.7, rel=1e-9)


def test_bekkers_tti_stationary_d10() -> None:
    """Defender at d=10, all v=0 -> tti = 0 + 0.7 + 10/12 = 0.7 + 0.8333... = 1.5333..."""
    p1 = np.array([[50.0, 34.0]])
    p2 = np.array([[60.0, 34.0]])
    v1 = np.array([[0.0, 0.0]])
    v2 = np.array([[0.0, 0.0]])
    tti = _bekkers_tti(p1=p1, p2=p2, v1=v1, v2=v2, reaction_time=0.7, max_object_speed=12.0)
    assert tti[0, 0] == pytest.approx(0.7 + 10.0 / 12.0, rel=1e-9)


@pytest.mark.parametrize("target", [(60.0, 34.0), (40.0, 34.0), (50.0, 44.0)])
def test_bekkers_tti_of_a_player_at_rest_reads_no_angle(target) -> None:
    """A player at the speed 0 has no angle to the target: the reaction time plus d / v_max on every side."""
    tti = _bekkers_tti(
        p1=np.array([[50.0, 34.0]]),
        p2=np.array([target]),
        v1=np.array([[-0.0, 0.0]]),
        v2=np.array([[0.0, 0.0]]),
        reaction_time=0.7,
        max_object_speed=12.0,
    )
    assert tti[0, 0] == pytest.approx(0.7 + 10.0 / 12.0, rel=1e-12)


def test_bekkers_p_intercept_at_threshold() -> None:
    """At tti = T_threshold, p = 0.5."""
    tti = np.array([[1.5]])
    p = _bekkers_p_intercept(tti=tti, sigma=0.45, time_threshold=1.5)
    assert p[0, 0] == pytest.approx(0.5, rel=1e-9)


def test_bekkers_p_intercept_below_threshold() -> None:
    """tti=0.7 < T=1.5, sigma=0.45 -> p > 0.5 (close defender, high pressure)."""
    tti = np.array([[0.7]])
    p = _bekkers_p_intercept(tti=tti, sigma=0.45, time_threshold=1.5)
    expected = 1.0 / (1.0 + math.exp(-math.pi / math.sqrt(3.0) / 0.45 * (1.5 - 0.7)))
    assert p[0, 0] == pytest.approx(expected, rel=1e-9)
    assert p[0, 0] > 0.5


def test_bekkers_p_intercept_above_threshold() -> None:
    """tti=3.0 > T=1.5 -> p < 0.5 (distant defender, low pressure)."""
    tti = np.array([[3.0]])
    p = _bekkers_p_intercept(tti=tti, sigma=0.45, time_threshold=1.5)
    assert p[0, 0] < 0.5


def test_bekkers_p_intercept_clipping_avoids_overflow() -> None:
    """Extreme tti values shouldn't crash on np.exp overflow (per canonical clip)."""
    tti = np.array([[1e6]])
    p = _bekkers_p_intercept(tti=tti, sigma=0.45, time_threshold=1.5)
    assert 0.0 <= p[0, 0] < 1.0  # very low but valid


def _build_ctx_with_velocities_and_ball(
    *,
    actor_xy: tuple[float, float],
    actor_vxvy: tuple[float, float] = (0.0, 0.0),
    defenders: list[tuple[float, float, float, float]],  # (x, y, vx, vy)
    ball_xyvxvy: tuple[float, float, float, float] | None = (50.0, 34.0, 0.0, 0.0),
):
    """Build ActionFrameContext + ball-rows-per-action mapping for Bekkers tests."""
    from silly_kicks.tracking.feature_framework import ActionFrameContext

    actions = pd.DataFrame(
        {
            "action_id": [1],
            "period_id": [1],
            "team_id": ["home"],
            "player_id": [10],
            "start_x": [actor_xy[0]],
            "start_y": [actor_xy[1]],
        }
    )
    actor_rows = pd.DataFrame(
        {
            "action_row": [0],
            "x": [actor_xy[0]],
            "y": [actor_xy[1]],
            "vx": [actor_vxvy[0]],
            "vy": [actor_vxvy[1]],
            "speed": [math.hypot(*actor_vxvy)],
        }
    )
    defender_rows = pd.DataFrame(
        [
            {
                "action_row": 0,
                "team_id_action": "home",
                "team_id_frame": "away",
                "player_id_action": 10,
                "player_id_frame": 100 + i,
                "is_ball": False,
                "x": dx,
                "y": dy,
                "vx": dvx,
                "vy": dvy,
                "speed": math.hypot(dvx, dvy),
            }
            for i, (dx, dy, dvx, dvy) in enumerate(defenders)
        ]
    )
    pointers = pd.DataFrame(
        {
            "action_id": [1],
            "frame_id": pd.array([1000], dtype="Int64"),
            "time_offset_seconds": [0.0],
            "n_candidate_frames": [1],
            "link_quality_score": [1.0],
        }
    )
    ctx = ActionFrameContext(
        actions=actions,
        pointers=pointers,
        actor_rows=actor_rows,
        opposite_rows_per_action=defender_rows,
        flip_by_action=pd.Series(dtype=bool),
        defending_gk_rows=pd.DataFrame(),
    )
    if ball_xyvxvy is not None:
        ball_per_action = pd.DataFrame(
            [
                {
                    "action_row": 0,
                    "x": ball_xyvxvy[0],
                    "y": ball_xyvxvy[1],
                    "vx": ball_xyvxvy[2],
                    "vy": ball_xyvxvy[3],
                }
            ]
        )
    else:
        ball_per_action = pd.DataFrame(columns=["action_row", "x", "y", "vx", "vy"])
    return actions["start_x"], actions["start_y"], ctx, ball_per_action


def test_bekkers_kernel_stationary_defender_at_d_zero() -> None:
    """Defender at d=0 with v=0; actor v=0; ball=actor; speed_threshold=2.0 (filtered)."""
    ax, ay, ctx, ball = _build_ctx_with_velocities_and_ball(
        actor_xy=(50.0, 34.0),
        defenders=[(50.0, 34.0, 0.0, 0.0)],
    )
    out = _pressure_bekkers(ax, ay, ctx, params=BekkersParams(), ball_xy_v_per_action=ball)
    # Defender speed=0 < threshold=2.0, so p_to_player=0; ball at d=0 also stationary, p=0
    # 1 - (1 - 0) = 0
    assert out.iloc[0] == pytest.approx(0.0, abs=1e-9)


def test_bekkers_kernel_active_defender_at_d_zero() -> None:
    """Defender at d=0 with speed=3 m/s above threshold -> active-pressing path engaged.

    Loose-bound pin (range, not exact value). Per lakehouse v3 review item 6:
    exact-value pinning for Bekkers belongs in the golden-master parity test
    (bit-equivalent rtol=1e-9 vs UnravelSports canonical) and snapshot
    determinism gate (SHA-256 regression). This test's job is to verify that
    the active-pressing speed filter does NOT zero out a defender above
    threshold (regression guard against active-pressing logic bug); exact
    value drift is caught by the dedicated gates.
    """
    ax, ay, ctx, ball = _build_ctx_with_velocities_and_ball(
        actor_xy=(50.0, 34.0),
        defenders=[(50.0, 34.0, 3.0, 0.0)],
    )
    out = _pressure_bekkers(ax, ay, ctx, params=BekkersParams(), ball_xy_v_per_action=ball)
    # Active-pressing filter does NOT fire (speed=3 > threshold=2.0), so p > 0.
    # Bounded in [0, 1] by aggregation construction.
    assert out.iloc[0] > 0.0
    assert 0.0 <= out.iloc[0] <= 1.0


def test_bekkers_kernel_two_defenders_aggregate() -> None:
    """Two defenders each above speed threshold -> aggregate in [0,1]."""
    ax, ay, ctx, ball = _build_ctx_with_velocities_and_ball(
        actor_xy=(50.0, 34.0),
        defenders=[(48.0, 34.0, 3.0, 0.0), (52.0, 34.0, -3.0, 0.0)],  # both moving toward actor
    )
    out = _pressure_bekkers(ax, ay, ctx, params=BekkersParams(), ball_xy_v_per_action=ball)
    assert 0.0 <= out.iloc[0] <= 1.0


def test_bekkers_kernel_speed_threshold_filters() -> None:
    """Defender below speed threshold -> p=0 -> aggregate 0 (only this defender)."""
    ax, ay, ctx, ball = _build_ctx_with_velocities_and_ball(
        actor_xy=(50.0, 34.0),
        defenders=[(51.0, 34.0, 1.0, 0.0)],  # speed=1 < 2.0
    )
    out = _pressure_bekkers(ax, ay, ctx, params=BekkersParams(), ball_xy_v_per_action=ball)
    assert out.iloc[0] == pytest.approx(0.0, abs=1e-9)


def test_bekkers_kernel_use_ball_carrier_max_strictly_higher_when_ball_closer() -> None:
    """When ball is closer to defender than actor, max(p_to_ball, p_to_player)
    must produce STRICTLY higher pressure than p_to_player alone.

    Lakehouse v3 review item 5: original test asserted >=, which is tautological
    (max(a,b) >= a always). Strict-greater assertion verifies the ball-comparison
    path actually fires and increases pressure when ball is closer.

    Construct: defender at (60, 34) v=(-3, 0) moving toward both actor AND ball
    along the -x axis. Actor at (50, 34) is 10 m from defender; ball at (52, 34)
    is only 8 m from defender. Defender's velocity is aligned with both targets
    (no angle penalty), so smaller spatial distance translates directly to lower
    tti and higher p_to_ball than p_to_actor.
    """
    ax, ay, ctx, ball = _build_ctx_with_velocities_and_ball(
        actor_xy=(50.0, 34.0),
        defenders=[(60.0, 34.0, -3.0, 0.0)],
        ball_xyvxvy=(52.0, 34.0, 0.0, 0.0),
    )
    out_with_max = _pressure_bekkers(
        ax,
        ay,
        ctx,
        params=BekkersParams(use_ball_carrier_max=True),
        ball_xy_v_per_action=ball,
    )
    out_no_max = _pressure_bekkers(
        ax,
        ay,
        ctx,
        params=BekkersParams(use_ball_carrier_max=False),
        ball_xy_v_per_action=ball,
    )
    assert out_with_max.iloc[0] > out_no_max.iloc[0] + 1e-6, (
        f"ball-carrier-max must produce STRICTLY higher pressure when ball is closer "
        f"than actor; got with_max={out_with_max.iloc[0]:.6f} vs no_max={out_no_max.iloc[0]:.6f}"
    )


@pytest.mark.parametrize("use_ball_carrier_max", [True, False])
def test_bekkers_kernel_zero_defenders(use_ball_carrier_max: bool) -> None:
    """Linked, no defenders -> 0.0 (NOT NaN). Lakehouse v3 review item 4:
    parametrized over both use_ball_carrier_max settings to catch regressions
    in the optional ball-comparison path.
    """
    ax, ay, ctx, ball = _build_ctx_with_velocities_and_ball(
        actor_xy=(50.0, 34.0),
        defenders=[],
    )
    out = _pressure_bekkers(
        ax,
        ay,
        ctx,
        params=BekkersParams(use_ball_carrier_max=use_ball_carrier_max),
        ball_xy_v_per_action=ball,
    )
    assert out.iloc[0] == pytest.approx(0.0, abs=1e-9)


def test_bekkers_no_ball_rows_anywhere_falls_back_to_player_only() -> None:
    """3.30.0 (supersedes the pre-3.30.0 hard-fail): use_ball_carrier_max=True with
    ZERO ball rows in the entire batch no longer raises. Every action falls back
    per-action to the Bekkers base model (pressure-on-player only). ball-carrier-max
    is a documented improvement (Bekkers 2025 section 2.4), NOT a requirement; provider
    gaps (e.g. Metrica windows with no ball coordinates) degrade gracefully — never
    crash, never NaN. Guards the graceful-fallback decision against silent reversal.
    """
    from silly_kicks.tracking.features import pressure_on_actor

    actions = pd.DataFrame(
        {
            "action_id": [1],
            "period_id": [1],
            "time_seconds": [0.0],
            "team_id": ["home"],
            "player_id": [10],
            "start_x": [50.0],
            "start_y": [34.0],
            "type_id": [0],
        }
    )
    # Frames with NO is_ball=True rows.
    # team_attacking_direction is declared (ADR-028): these are home-attacks-right frames,
    # so "home" -> "ltr" and "away" -> "rtl". The acting team is "home", so the per-action
    # flip resolves to False and no re-projection applies -- but it now resolves from the
    # data instead of falling out of an unresolvable-direction default.
    frames = pd.DataFrame(
        [
            {
                "frame_id": 1,
                "period_id": 1,
                "time_seconds": 0.0,
                "team_id": "home",
                "team_attacking_direction": "ltr",
                "player_id": 10,
                "is_ball": False,
                "x": 50.0,
                "y": 34.0,
                "vx": 0.0,
                "vy": 0.0,
                "speed": 0.0,
                "source_provider": "synthetic",
            },
            {
                "frame_id": 1,
                "period_id": 1,
                "time_seconds": 0.0,
                "team_id": "away",
                "team_attacking_direction": "rtl",
                "player_id": 100,
                "is_ball": False,
                "x": 52.0,
                "y": 34.0,
                "vx": 3.0,
                "vy": 0.0,
                "speed": 3.0,
                "source_provider": "synthetic",
            },
        ]
    )
    # use_ball_carrier_max=True (default) must NOT raise; computes via p_to_actor.
    result = pressure_on_actor(actions, frames, method="bekkers_pi")
    assert result.notna().all(), "every action degrades to pressure-on-player, never NaN"
    assert 0.0 <= float(result.iloc[0]) <= 1.0


def test_bekkers_no_ball_rows_with_opt_out_succeeds() -> None:
    """Opt-out path: use_ball_carrier_max=False bypasses the hard-fail.

    Caller chose to compute pressure-on-player only; should succeed even
    without ball rows.
    """
    from silly_kicks.tracking.features import pressure_on_actor

    actions = pd.DataFrame(
        {
            "action_id": [1],
            "period_id": [1],
            "time_seconds": [0.0],
            "team_id": ["home"],
            "player_id": [10],
            "start_x": [50.0],
            "start_y": [34.0],
            "type_id": [0],
        }
    )
    # home-attacks-right frames (ADR-028): "home" -> "ltr", "away" -> "rtl".
    frames = pd.DataFrame(
        [
            {
                "frame_id": 1,
                "period_id": 1,
                "time_seconds": 0.0,
                "team_id": "home",
                "team_attacking_direction": "ltr",
                "player_id": 10,
                "is_ball": False,
                "x": 50.0,
                "y": 34.0,
                "vx": 0.0,
                "vy": 0.0,
                "speed": 0.0,
                "source_provider": "synthetic",
            },
            {
                "frame_id": 1,
                "period_id": 1,
                "time_seconds": 0.0,
                "team_id": "away",
                "team_attacking_direction": "rtl",
                "player_id": 100,
                "is_ball": False,
                "x": 52.0,
                "y": 34.0,
                "vx": -3.0,
                "vy": 0.0,
                "speed": 3.0,
                "source_provider": "synthetic",
            },
        ]
    )
    # Opt out -- should NOT raise
    result = pressure_on_actor(
        actions,
        frames,
        method="bekkers_pi",
        params=BekkersParams(use_ball_carrier_max=False),
    )
    assert result.notna().any()


def test_bekkers_per_action_ball_absence_falls_back_to_player_only() -> None:
    """3.30.0 (supersedes pre-3.30.0 per-action NaN): per-action graceful fallback.

    Some actions link to ball-present frames (compute WITH ball-carrier-max), others
    to ball-absent frames (compute WITHOUT it — Bekkers base model). Both produce a
    finite value; ball-absent actions are no longer NaN. Two actions, two distinct
    frames; only frame 1 has a ball row.
    """
    from silly_kicks.tracking.features import pressure_on_actor

    actions = pd.DataFrame(
        {
            "action_id": [1, 2],
            "period_id": [1, 1],
            "time_seconds": [0.0, 1.0],
            "team_id": ["home", "home"],
            "player_id": [10, 11],
            "start_x": [50.0, 50.0],
            "start_y": [34.0, 34.0],
            "type_id": [0, 0],
        }
    )
    # home-attacks-right frames (ADR-028): "home" -> "ltr", "away" -> "rtl",
    # ball rows None (the convention convert_to_frames emits; acting_team_attacks_rtl
    # filters is_ball rows out before building its direction lookup).
    frames = pd.DataFrame(
        [
            # Action 1 frame: ball PRESENT
            {
                "frame_id": 1,
                "period_id": 1,
                "time_seconds": 0.0,
                "team_id": "home",
                "team_attacking_direction": "ltr",
                "player_id": 10,
                "is_ball": False,
                "x": 50.0,
                "y": 34.0,
                "vx": 0.0,
                "vy": 0.0,
                "speed": 0.0,
                "source_provider": "synthetic",
            },
            {
                "frame_id": 1,
                "period_id": 1,
                "time_seconds": 0.0,
                "team_id": None,
                "team_attacking_direction": None,
                "player_id": None,
                "is_ball": True,
                "x": 50.0,
                "y": 34.0,
                "vx": 0.0,
                "vy": 0.0,
                "speed": 0.0,
                "source_provider": "synthetic",
            },
            {
                "frame_id": 1,
                "period_id": 1,
                "time_seconds": 0.0,
                "team_id": "away",
                "team_attacking_direction": "rtl",
                "player_id": 100,
                "is_ball": False,
                "x": 52.0,
                "y": 34.0,
                "vx": -3.0,
                "vy": 0.0,
                "speed": 3.0,
                "source_provider": "synthetic",
            },
            # Action 2 frame: ball ABSENT
            {
                "frame_id": 2,
                "period_id": 1,
                "time_seconds": 1.0,
                "team_id": "home",
                "team_attacking_direction": "ltr",
                "player_id": 11,
                "is_ball": False,
                "x": 50.0,
                "y": 34.0,
                "vx": 0.0,
                "vy": 0.0,
                "speed": 0.0,
                "source_provider": "synthetic",
            },
            {
                "frame_id": 2,
                "period_id": 1,
                "time_seconds": 1.0,
                "team_id": "away",
                "team_attacking_direction": "rtl",
                "player_id": 101,
                "is_ball": False,
                "x": 52.0,
                "y": 34.0,
                "vx": -3.0,
                "vy": 0.0,
                "speed": 3.0,
                "source_provider": "synthetic",
            },
        ]
    )
    result = pressure_on_actor(actions, frames, method="bekkers_pi")
    assert pd.notna(result.iloc[0]), "action 1 computes (ball row present at its frame)"
    assert pd.notna(result.iloc[1]), "action 2 falls back per-action to pressure-on-player only (ball absent), not NaN"


def test_bekkers_kernel_tolerates_duplicate_ball_rows_per_action() -> None:
    """Regression: duplicate frame records make ball_xy_v_per_action carry >1 row for one action.

    Some provider tracking exports ship the SAME (period, frame) record multiple times (Gradient
    Sports: up to 16 content-divergent copies of a frame). When an action links to such a frame,
    ``ball_xy_v_per_action`` ends up with >1 row for that ``action_id``; ``.loc[aid]`` then returns
    a DataFrame and ``np.array([[ball_row["x"], ball_row["y"]]])`` becomes a 3-D array, crashing
    ``_bekkers_tti`` with a cryptic broadcast error ``(1,1,2,k) vs (1,n,2)``.

    The ball path must collapse to a single row keep-first — exactly as the actor path already does
    (see the drop_duplicates on actor_rows) — degrading gracefully instead of crashing. The loader
    dedups the upstream frame records (root cause); this guards the kernel against any future
    multi-row ball context (defense-in-depth).
    """
    ax, ay, ctx, ball = _build_ctx_with_velocities_and_ball(
        actor_xy=(50.0, 34.0),
        defenders=[(60.0, 34.0, -3.0, 0.0)],
        ball_xyvxvy=(52.0, 34.0, 0.0, 0.0),
    )
    ball_dup = pd.concat([ball, ball, ball], ignore_index=True)  # same action_row appears 3x
    assert int((ball_dup["action_row"] == 0).sum()) == 3
    out = _pressure_bekkers(ax, ay, ctx, params=BekkersParams(use_ball_carrier_max=True), ball_xy_v_per_action=ball_dup)
    single = _pressure_bekkers(ax, ay, ctx, params=BekkersParams(use_ball_carrier_max=True), ball_xy_v_per_action=ball)
    assert 0.0 <= float(out.iloc[0]) <= 1.0  # finite, bounded — never a broadcast crash
    assert float(out.iloc[0]) == pytest.approx(float(single.iloc[0]), rel=1e-9)  # keep-first == single row


def test_bekkers_raises_on_missing_velocity_cols() -> None:
    """Genuine data-shape error (vx/vy missing) stays loud — the per-action ball
    fallback does NOT mask a missing-velocity frame schema."""
    from silly_kicks.tracking.features import pressure_on_actor

    actions = pd.DataFrame(
        {
            "action_id": [1],
            "period_id": [1],
            "time_seconds": [0.0],
            "team_id": ["home"],
            "player_id": [10],
            "start_x": [50.0],
            "start_y": [34.0],
            "type_id": [0],
        }
    )
    # Oriented like the other fixtures ("home" -> "ltr", "away" -> "rtl") so the ONLY
    # defect in this frame is the missing velocity schema, not an unresolvable direction.
    frames = pd.DataFrame(
        [
            {
                "frame_id": 1,
                "period_id": 1,
                "time_seconds": 0.0,
                "team_id": "home",
                "team_attacking_direction": "ltr",
                "player_id": 10,
                "is_ball": False,
                "x": 50.0,
                "y": 34.0,
                "speed": 0.0,
                "source_provider": "synthetic",
            },
            {
                "frame_id": 1,
                "period_id": 1,
                "time_seconds": 0.0,
                "team_id": "away",
                "team_attacking_direction": "rtl",
                "player_id": 100,
                "is_ball": False,
                "x": 52.0,
                "y": 34.0,
                "speed": 3.0,
                "source_provider": "synthetic",
            },
        ]
    )  # no vx/vy columns
    with pytest.raises(ValueError, match="velocity columns"):
        pressure_on_actor(actions, frames, method="bekkers_pi")


@pytest.mark.parametrize(("ball_change", "nan"), [({}, False), ({"x": np.nan}, True), ({"vx": np.nan}, True)])
def test_bekkers_a_present_ball_row_with_no_position_or_velocity_is_nan(ball_change, nan) -> None:
    """ADR-143 point 7: a ball row that is PRESENT with no position or no velocity is a
    missing value, so the action is NaN, never the base model; an absent ball row keeps the base model (the test
    above), and a complete ball row keeps its value."""
    from silly_kicks.tracking.features import pressure_on_actor

    actions = pd.DataFrame(
        {
            "action_id": [1],
            "period_id": [1],
            "time_seconds": [0.0],
            "team_id": ["home"],
            "player_id": [10],
            "start_x": [50.0],
            "start_y": [34.0],
            "type_id": [0],
        }
    )
    base = {"frame_id": 1, "period_id": 1, "time_seconds": 0.0, "source_provider": "synthetic"}
    ball = {"team_id": None, "team_attacking_direction": None, "player_id": None, "is_ball": True}
    ball.update({"x": 51.0, "y": 34.0, "vx": 1.0, "vy": 0.0, "speed": 1.0}, **ball_change)
    frames = pd.DataFrame(
        [
            {
                **base,
                "team_id": "home",
                "team_attacking_direction": "ltr",
                "player_id": 10,
                "is_ball": False,
                "x": 50.0,
                "y": 34.0,
                "vx": 0.0,
                "vy": 0.0,
                "speed": 0.0,
            },
            {**base, **ball},
            {
                **base,
                "team_id": "away",
                "team_attacking_direction": "rtl",
                "player_id": 100,
                "is_ball": False,
                "x": 52.0,
                "y": 34.0,
                "vx": -3.0,
                "vy": 0.0,
                "speed": 3.0,
            },
        ]
    )
    result = pressure_on_actor(actions, frames, method="bekkers_pi")
    assert bool(pd.isna(result.iloc[0])) == nan


def test_bekkers_a_frame_with_no_ball_row_keeps_the_base_model_beside_a_frame_with_one() -> None:
    """ADR-143 point 7: the ball rows join the actions INNER. An action whose linked frame has NO ball row takes
    the base model (3.30.0), while another frame of the same call has a ball row. Fails on a left join: that join gives
    the action a ball row of NaN, which reads as "present with no position" and gives NaN. The action at the frame
    with the ball row keeps its ball-carrier value (both sides)."""
    from silly_kicks.tracking.features import pressure_on_actor

    actions = pd.DataFrame(
        {
            "action_id": [1, 2],
            "period_id": [1, 1],
            "time_seconds": [0.0, 1.0],
            "team_id": ["home", "home"],
            "player_id": [10, 10],
            "start_x": [50.0, 50.0],
            "start_y": [34.0, 34.0],
            "type_id": [0, 0],
        }
    )
    rows = []
    for frame_id, t in ((1, 0.0), (2, 1.0)):
        base = {"frame_id": frame_id, "period_id": 1, "time_seconds": t, "source_provider": "synthetic"}
        rows.append(
            {
                **base,
                "team_id": "home",
                "team_attacking_direction": "ltr",
                "player_id": 10,
                "is_ball": False,
                "x": 50.0,
                "y": 34.0,
                "vx": 0.0,
                "vy": 0.0,
                "speed": 0.0,
            }
        )
        rows.append(
            {
                **base,
                "team_id": "away",
                "team_attacking_direction": "rtl",
                "player_id": 100,
                "is_ball": False,
                "x": 52.0,
                "y": 34.0,
                "vx": -3.0,
                "vy": 0.0,
                "speed": 3.0,
            }
        )
    rows.append(
        {
            "frame_id": 1,
            "period_id": 1,
            "time_seconds": 0.0,
            "source_provider": "synthetic",
            "team_id": None,
            "team_attacking_direction": None,
            "player_id": None,
            "is_ball": True,
            "x": 51.0,
            "y": 34.0,
            "vx": 1.0,
            "vy": 0.0,
            "speed": 1.0,
        }
    )  # frame 1 only: frame 2 has no ball row
    frames = pd.DataFrame(rows)

    result = pressure_on_actor(actions, frames, method="bekkers_pi")
    base_model = pressure_on_actor(
        actions, frames, method="bekkers_pi", params=BekkersParams(use_ball_carrier_max=False)
    )
    assert np.isfinite(result.iloc[0])
    assert np.isfinite(result.iloc[1])
    assert result.iloc[1] == pytest.approx(base_model.iloc[1])


@pytest.mark.parametrize(("defender_change", "nan"), [({}, False), ({"x": np.nan}, True), ({"speed": np.nan}, True)])
def test_bekkers_a_defender_with_no_position_or_no_speed_is_nan(defender_change, nan) -> None:
    """ADR-143 point 7: a defender row with no position or no speed makes the action NaN. A NaN position reaches NaN
    by the arithmetic; a NaN speed does not: ``NaN < threshold`` is False, so the defender would keep his pressing
    probability as if he were pressing. The kernel's guard catches it. A complete defender keeps a finite value."""
    from silly_kicks.tracking.features import pressure_on_actor

    actions = pd.DataFrame(
        {
            "action_id": [1],
            "period_id": [1],
            "time_seconds": [0.0],
            "team_id": ["home"],
            "player_id": [10],
            "start_x": [50.0],
            "start_y": [34.0],
            "type_id": [0],
        }
    )
    base = {"frame_id": 1, "period_id": 1, "time_seconds": 0.0, "source_provider": "synthetic"}
    actor = {
        **base,
        "team_id": "home",
        "team_attacking_direction": "ltr",
        "player_id": 10,
        "is_ball": False,
        "x": 50.0,
        "y": 34.0,
        "vx": 0.0,
        "vy": 0.0,
        "speed": 0.0,
    }
    defender = {
        **base,
        "team_id": "away",
        "team_attacking_direction": "rtl",
        "player_id": 100,
        "is_ball": False,
        "x": 52.0,
        "y": 34.0,
        "vx": -3.0,
        "vy": 0.0,
        "speed": 3.0,
    }
    other = {**defender, "player_id": 101, "x": 60.0, "y": 40.0}
    frames = pd.DataFrame([actor, {**defender, **defender_change}, other])
    result = pressure_on_actor(actions, frames, method="bekkers_pi")
    assert bool(pd.isna(result.iloc[0])) == nan
    if not nan:
        assert np.isfinite(float(result.iloc[0]))
