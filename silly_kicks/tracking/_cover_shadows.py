"""Cover shadow features — lane control + blocking score (TF-30).

Implements Cascioli, Wang, Stradiotti, Van Roy, Robberechts, Wouters,
Jaspers & Davis 2025 (Hudl/DTAI, KU Leuven).

See docs/superpowers/specs/2026-05-10-tf30-cover-shadows-design.md.
See NOTICE for full bibliographic citations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, TypedDict

import numpy as np
import pandas as pd

from silly_kicks._flags import _flag
from silly_kicks._missing import frame_key, missing_rows
from silly_kicks.id_compat import canonical_id, ids_match
from silly_kicks.tracking._gk_resolve import GoalMap, unresolved_goal_end

from ._incomplete import IncompleteFrameError
from ._velocity_availability import zero_velocity_if_unavailable
from .pitch_control import PitchControlCache, PitchControlParams, compute_pitch_control
from .pitch_control._surface import PitchControlSurface

if TYPE_CHECKING:
    from collections.abc import Callable

    from silly_kicks.xthreat import ExpectedThreat


# ---------------------------------------------------------------------------
# Numerical tolerances
#
# Three DISTINCT quantities at three different scales. They must not share a constant: a tolerance
# calibrated for one is either blind or over-strict for the others.
# ---------------------------------------------------------------------------

#: "How negative may numerical integration make the raw THREAT difference?"
#: This is the floor below which the ``max(..., 0.0)`` clamp in :func:`compute_blocking_score` is
#: doing nothing but numerical hygiene -- a statement about this module's numerics, which is why it
#: lives here rather than in a test file. Calibrated against measured threat differences of
#: order +3.8 on provider fixtures.
TOL_INVARIANT = 1e-9

#: "How negative may float error make a summed RECEPTION-PROBABILITY difference?"
#: Distinct from :data:`TOL_INVARIANT`: ``new_recv``/``old_recv`` are probabilities summed over the
#: three lanes, so they are O(1), not O(3.8).
TOL_RECEPTION = 1e-12

#: "How small is NOT an attribution?" A different question from :data:`TOL_INVARIANT`, and they must
#: not silently share a constant: a strict ``<= 0`` test would still name a defender when ``max_def``
#: is 1e-14.
#:
#: CONFIRMED by measurement, not reasoned into place. The concern was that "no attribution" and
#: "small attribution" might not be separable -- ``score_per_blocker`` sums ``recv_xt * delta``
#: across receivers and three lanes against threat differences of order +3.8, so the accumulation
#: noise floor could plausibly have reached 1e-13 or higher. It does not. Measured on 1039 actions
#: (``scripts/measure_cover_shadow_argmax_agreement.py``): **69 values are exactly 0.0** and the
#: smallest non-zero is **3.64e-3** (median 0.83). The clusters are nine orders apart, so 1e-12 sits
#: safely inside the gap and no legitimate small attribution is NA'd out.
#:
#: Consumed on the ``detailed=True`` path ONLY -- the cheap path never names a defender (see the
#: gating note at its ``max_def_pid`` assignment), so this constant does not gate it.
TOL_ATTRIB = 1e-12


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CoverShadowParams:
    """Tunable parameters for cover shadow computation.

    All defaults from Cascioli et al. 2025 except where noted.
    Calibration deferred to TF-24 (Optuna).

    Examples
    --------
    >>> from silly_kicks.tracking._cover_shadows import CoverShadowParams
    >>> p = CoverShadowParams()
    >>> round(p.k_drag, 5)
    0.0138
    """

    # Corridor parameterization
    n_sample_points: int = 30
    cone_width_factor: float = 0.2

    # Ball drag model (Spearman 2017)
    air_density: float = 1.22
    drag_coefficient: float = 0.25
    ball_cross_section: float = 0.038
    ball_mass: float = 0.42
    ball_initial_speed: float = 12.0

    # Player TTI
    reaction_time: float = 0.7
    max_acceleration: float = 7.0
    max_speed: float = 12.0
    block_radius: float = 0.7

    # Probability conversion
    sigma: float = 0.20
    lambda_ctrl: float = 4.3

    # Man-marking filter
    man_mark_radius: float = 3.0
    man_mark_behind_offset: float = 1.0

    @property
    def k_drag(self) -> float:
        """Drag coefficient k = (rho * C_D * A) / (2 * m)."""
        return (self.air_density * self.drag_coefficient * self.ball_cross_section) / (2 * self.ball_mass)

    @classmethod
    def for_provider(cls, provider: str) -> CoverShadowParams:
        """Per-provider sigma/lambda (empty override map -> the incumbent default), mirroring
        ``PreprocessConfig.for_provider``. ADDITIVE: the map is empty until a per-provider re-tune
        clears the ADR-060 apply gate -- a sigma/lambda fit on one provider's velocity profile is a
        global default for NONE (H3), so this is how an applied re-tune stays provider-scoped.

        Examples
        --------
        >>> CoverShadowParams.for_provider("gradientsports").sigma
        0.2
        """
        import dataclasses

        return dataclasses.replace(cls(), **_PROVIDER_COVER_SHADOW_PARAMS.get(provider, {}))


#: Per-provider ``CoverShadowParams`` field overrides. EMPTY by default (H3 / ADR-060): a per-provider
#: sigma/lambda re-tune populates it only when it clears the apply gate; other providers keep the incumbent.
_PROVIDER_COVER_SHADOW_PARAMS: dict[str, dict] = {}


# ---------------------------------------------------------------------------
# Return types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LaneControlResult:
    """Per-(passer, receiver) lane blocking result.

    Examples
    --------
    >>> from silly_kicks.tracking._cover_shadows import LaneControlResult
    >>> r = LaneControlResult(0.8, 0.7, 0.9, 0.1, 0.2, 0.05,
    ...                       True, True, False)
    """

    p_blocked_center: float
    p_blocked_left: float
    p_blocked_right: float
    p_received_center: float
    p_received_left: float
    p_received_right: float
    is_blocked_any: bool
    is_blocked_majority: bool
    is_blocked_all: bool


@dataclass(frozen=True)
class BlockingScoreResult:
    """Result from compute_blocking_score — includes threat breakdown.

    Returning all three values avoids a redundant third PC call in callers
    that need both blocking_score and blocked_threat_fraction.

    Examples
    --------
    >>> from silly_kicks.tracking._cover_shadows import BlockingScoreResult
    >>> r = BlockingScoreResult(0.5, 1.2, 1.7)
    >>> r.blocked_threat_fraction
    0.294...
    """

    blocking_score: float
    threat_original: float
    threat_unblocked: float

    @property
    def blocked_threat_fraction(self) -> float:
        """blocking_score / threat_unblocked, 0.0 if threat_unblocked <= 0."""
        if self.threat_unblocked <= 0:
            return 0.0
        return self.blocking_score / self.threat_unblocked


# ---------------------------------------------------------------------------
# Ball drag model (Spearman 2017)
# ---------------------------------------------------------------------------


def ball_drag_time(
    distance: np.ndarray,
    params: CoverShadowParams | None = None,
) -> np.ndarray:
    """Ball travel time with quadratic air drag.

    T_ball(d) = expm1(k_drag * d) / (v0 * k_drag)

    Parameters
    ----------
    distance : np.ndarray
        Pass distances in meters (any shape).
    params : CoverShadowParams | None
        Parameters. None uses defaults.

    Returns
    -------
    np.ndarray
        Travel time in seconds, same shape as ``distance``.

    Examples
    --------
    >>> from silly_kicks.tracking._cover_shadows import ball_drag_time
    >>> import numpy as np
    >>> t = ball_drag_time(np.array([10.0]))
    >>> bool(t[0] > 10.0 / 12.0)  # drag slows ball
    True
    """
    p = params or CoverShadowParams()
    d = np.asarray(distance, dtype=np.float64)
    return np.expm1(p.k_drag * d) / (p.ball_initial_speed * p.k_drag)


# ---------------------------------------------------------------------------
# 3-phase player TTI (Cascioli et al. 2025)
# ---------------------------------------------------------------------------


def player_tti(
    player_pos: np.ndarray,
    player_vel: np.ndarray,
    targets: np.ndarray,
    *,
    is_defender: bool,
    params: CoverShadowParams | None = None,
) -> np.ndarray:
    """3-phase player time-to-intercept: react + accelerate + cruise.

    Parameters
    ----------
    player_pos : np.ndarray, shape (n_players, 2)
        Player positions in meters.
    player_vel : np.ndarray, shape (n_players, 2)
        Player velocities in m/s.
    targets : np.ndarray, shape (n_points, 2)
        Target positions in meters.
    is_defender : bool
        If True, apply block_radius advantage.
    params : CoverShadowParams | None
        Parameters. None uses defaults.

    Returns
    -------
    np.ndarray, shape (n_players, n_points)
        Time-to-intercept in seconds.

    Examples
    --------
    >>> from silly_kicks.tracking._cover_shadows import player_tti
    >>> import numpy as np
    >>> pos = np.array([[0.0, 0.0]])
    >>> vel = np.array([[0.0, 0.0]])
    >>> tgt = np.array([[5.0, 0.0]])
    >>> tti = player_tti(pos, vel, tgt, is_defender=False)
    >>> tti.shape
    (1, 1)
    """
    p = params or CoverShadowParams()

    # Position after reaction phase
    r_react = (
        player_pos[:, np.newaxis, :] + player_vel[:, np.newaxis, :] * p.reaction_time
    )  # (n_players, 1, 2) broadcast to (n_players, n_points, 2)

    delta = targets[np.newaxis, :, :] - r_react  # (n_players, n_points, 2)
    d = np.linalg.norm(delta, axis=2)  # (n_players, n_points)

    # Block radius advantage for defenders
    if is_defender:
        d_eff = np.maximum(d - p.block_radius, 0.0)
    else:
        d_eff = d.copy()

    # Unit direction toward target (safe against zero-distance)
    safe_d = np.where(d > 1e-12, d, 1.0)
    e_hat = delta / safe_d[:, :, np.newaxis]

    # Velocity component toward target, clamped >= 0
    v0 = np.sum(player_vel[:, np.newaxis, :] * e_hat, axis=2)
    v0 = np.maximum(v0, 0.0)

    # Time to accelerate from v0 to max_speed
    t_accel_full = np.maximum((p.max_speed - v0) / p.max_acceleration, 0.0)
    d_accel_full = v0 * t_accel_full + 0.5 * p.max_acceleration * t_accel_full**2

    # Case 1: already cruising (v0 >= max_speed)
    tti_cruise = p.reaction_time + d_eff / p.max_speed

    # Case 2: acceleration only (d_eff <= d_accel_full)
    discriminant = v0**2 + 2 * p.max_acceleration * d_eff
    tti_accel_only = p.reaction_time + (-v0 + np.sqrt(np.maximum(discriminant, 0.0))) / p.max_acceleration

    # Case 3: accelerate then cruise
    tti_accel_cruise = p.reaction_time + t_accel_full + (d_eff - d_accel_full) / p.max_speed

    result = np.where(
        v0 >= p.max_speed,
        tti_cruise,
        np.where(d_eff <= d_accel_full, tti_accel_only, tti_accel_cruise),
    )

    # Zero effective distance -> just reaction time
    result = np.where(d_eff <= 1e-12, p.reaction_time, result)

    return result


# ---------------------------------------------------------------------------
# LTR validation (same pattern as _off_ball_runs._validate_ltr and
# _defensive_line inline guard — caller-specific error message)
# ---------------------------------------------------------------------------


def _validate_ltr(frames: pd.DataFrame, caller: str = "_cover_shadows") -> None:
    """Raise ValueError if frames are not period-normalized (home attacks LTR).

    After ``play_left_to_right``, home-team rows have ``"ltr"`` and away-team
    rows have ``"rtl"`` — both valid in the period-normalized frame. Rejects
    frames with unexpected direction values or frames with only ``"rtl"``
    (period normalization not applied).
    """
    if "team_attacking_direction" in frames.columns:
        directions = set(frames["team_attacking_direction"].dropna().unique())
        valid = {"ltr", "rtl"}
        unexpected = directions - valid
        if unexpected:
            raise ValueError(
                f"{caller}: frames have unexpected team_attacking_direction "
                f"values: {sorted(unexpected)}. Expected 'ltr'/'rtl' only."
            )
        if directions and "ltr" not in directions:
            raise ValueError(
                f"{caller}: frames must be period-normalized "
                "(play_left_to_right). Found only 'rtl' direction values — "
                "no home-team rows with 'ltr'."
            )


# ---------------------------------------------------------------------------
# Man-marking filter
# ---------------------------------------------------------------------------


def _classify_man_markers(
    defenders: pd.DataFrame,
    attackers: pd.DataFrame,
    *,
    goal_x_own: float,
    params: CoverShadowParams,
) -> set:
    """Return set of player_ids that are man-marking (excluded from lane analysis).

    A defender is man-marking if within man_mark_radius of the point
    man_mark_behind_offset meters behind any attacker toward the defender's
    own goal. Each defender can mark at most one attacker (mutual exclusion
    via greedy nearest-first assignment).
    """
    if defenders.empty or attackers.empty:
        return set()

    # Unit toward own goal
    if goal_x_own < 52.5:
        toward_own_goal = np.array([-1.0, 0.0])
    else:
        toward_own_goal = np.array([1.0, 0.0])

    # F1b (ADR-106): upcast float32-stored coords to float64 at the compute boundary (single
    # deterministic drift source = storage-rounding; matches the spearman frame index, pitch_control/_index.py).
    att_pos = attackers[["x", "y"]].to_numpy(dtype="float64")
    def_pos = defenders[["x", "y"]].to_numpy(dtype="float64")
    def_ids = defenders["player_id"].to_numpy()

    # Compute behind-points for all attackers
    behind_points = att_pos + params.man_mark_behind_offset * toward_own_goal

    # Build all (defender_idx, attacker_idx, distance) candidates within radius
    candidates = []
    for ai, bp in enumerate(behind_points):
        dists = np.linalg.norm(def_pos - bp, axis=1)
        for di in np.where(dists < params.man_mark_radius)[0]:
            candidates.append((di, ai, dists[di]))

    # Greedy nearest-first 1:1 assignment
    candidates.sort(key=lambda c: c[2])
    assigned_defenders: set[int] = set()
    assigned_attackers: set[int] = set()
    man_markers: set = set()

    for di, ai, _dist in candidates:
        if di in assigned_defenders or ai in assigned_attackers:
            continue
        assigned_defenders.add(di)
        assigned_attackers.add(ai)
        man_markers.add(def_ids[di])

    return man_markers


# ---------------------------------------------------------------------------
# Lane control primitive
# ---------------------------------------------------------------------------


def _lane_int_probs(
    targets: np.ndarray,
    defender_pos: np.ndarray,
    defender_vel: np.ndarray,
    attacker_pos: np.ndarray,
    attacker_vel: np.ndarray,
    *,
    params: CoverShadowParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-lane clamp-independent precompute (PR-S65).

    Returns ``(p_int_def, p_int_att, t_ball, p_ctrl)`` where ``p_int_*`` are the
    per-(player, point) sigmoid interception probabilities and
    ``p_ctrl[k] = 1 - exp(-lambda * dt_k)`` for ``dt_k > 0`` else ``0.0``
    (``p_ctrl[0] = 0.0``). A ``0.0`` entry reproduces the original ``dt_k <= 0``
    skip exactly (zero contribution, prior unchanged), so survival callers may
    treat it as a no-op step. None of these quantities depend on the clamped
    accumulation — see INV-1 in the design doc.

    See docs/superpowers/specs/2026-05-28-cover-shadows-leave-one-out-decouple-design.md.
    """
    n_points = targets.shape[0]

    # Ball travel time to each sample point
    d_from_passer = np.linalg.norm(targets - targets[0:1], axis=1)
    t_ball = ball_drag_time(d_from_passer, params)

    # Defender / attacker TTI (per-player, independent of which other players are present)
    tti_def = player_tti(defender_pos, defender_vel, targets, is_defender=True, params=params)
    tti_att = player_tti(attacker_pos, attacker_vel, targets, is_defender=False, params=params)

    # Sigmoid width + per-player interception probability
    s = np.sqrt(3.0) * params.sigma / np.pi

    def _p_int(tti_matrix: np.ndarray) -> np.ndarray:
        dt = t_ball[np.newaxis, :] - tti_matrix  # positive = arrives before ball
        return 1.0 / (1.0 + np.exp(-dt / s))

    p_int_def = _p_int(tti_def)  # (n_defenders, n_points)
    p_int_att = _p_int(tti_att)  # (n_attackers, n_points)

    # Per-step control probability; 0.0 where dt_k <= 0 (reproduces the original skip).
    dt = np.empty(n_points)
    dt[0] = 0.0
    dt[1:] = t_ball[1:] - t_ball[:-1]
    p_ctrl = np.where(dt > 0, 1.0 - np.exp(-params.lambda_ctrl * dt), 0.0)

    return p_int_def, p_int_att, t_ball, p_ctrl


def _lane_received_survival(
    p_int_def: np.ndarray,
    p_int_att: np.ndarray,
    p_ctrl: np.ndarray,
) -> tuple[float, float]:
    """Sequential clamped survival scan for one lane (PR-S65).

    Verbatim arithmetic of the pre-refactor ``_compute_lane_probabilities`` inner
    loop (sequential ``+=`` over players, ``min(prior + total, 1.0)`` clamp), so it
    is bit-identical to the original. Returns ``(p_blocked, p_received)``.
    """
    n_points = p_ctrl.shape[0]
    n_def = p_int_def.shape[0]
    n_att = p_int_att.shape[0]
    p_blocked = 0.0
    p_received = 0.0
    p_anyone_prior = 0.0
    for k in range(1, n_points):
        pc = p_ctrl[k]
        if pc <= 0.0:
            continue
        total_contrib_k = 0.0
        for j in range(n_def):
            contrib = float(p_int_def[j, k]) * pc * (1.0 - p_anyone_prior)
            p_blocked += contrib
            total_contrib_k += contrib
        for j in range(n_att):
            contrib = float(p_int_att[j, k]) * pc * (1.0 - p_anyone_prior)
            p_received += contrib
            total_contrib_k += contrib
        p_anyone_prior = min(p_anyone_prior + total_contrib_k, 1.0)
    return p_blocked, p_received


def _compute_lane_probabilities(
    targets: np.ndarray,
    defender_pos: np.ndarray,
    defender_vel: np.ndarray,
    attacker_pos: np.ndarray,
    attacker_vel: np.ndarray,
    *,
    params: CoverShadowParams,
) -> tuple[float, float]:
    """Compute P(blocked) and P(received) for one lane (one set of targets).

    Composition of ``_lane_int_probs`` (clamp-independent precompute) and
    ``_lane_received_survival`` (sequential clamped scan). Bit-identical to the
    pre-refactor implementation. Returns (p_blocked, p_received).
    """
    p_int_def, p_int_att, _t_ball, p_ctrl = _lane_int_probs(
        targets, defender_pos, defender_vel, attacker_pos, attacker_vel, params=params
    )
    return _lane_received_survival(p_int_def, p_int_att, p_ctrl)


def _lane_received_batched(
    p_int_def: np.ndarray,
    p_int_att: np.ndarray,
    p_ctrl: np.ndarray,
) -> tuple[float, float, np.ndarray]:
    """Baseline + per-blocker leave-one-out p_received for one lane, vectorized (PR-S65).

    Returns ``(p_blocked_full, p_received_full, p_received_loo)`` where
    ``p_received_loo[m]`` is p_received with lane-blocker row ``m`` excluded.

    INV-1: the clamped recurrence is RE-RUN per variant (variant 0 = full racer set,
    variant ``m+1`` = exclude blocker ``m``), each tracked by an independent ``prior``.
    Excluding a blocker adjusts only the per-step PLAYER sum (``full_def - def_col``),
    never a post-clamp subtraction. Differs from the sequential scan only by float
    reduction order (well under rtol 1e-10 for ~10-element sums).

    See docs/superpowers/specs/2026-05-28-cover-shadows-leave-one-out-decouple-design.md.
    """
    n_points = p_ctrl.shape[0]
    nb = p_int_def.shape[0]
    nv = nb + 1  # variant 0 = full; variant m+1 = exclude blocker m
    prior = np.zeros(nv)
    p_blocked = np.zeros(nv)
    p_received = np.zeros(nv)
    att_sum_all = p_int_att.sum(axis=0)  # (n_points,)
    for k in range(1, n_points):
        pc = p_ctrl[k]
        if pc <= 0.0:
            continue
        def_col = p_int_def[:, k]  # (nb,)
        full_def = def_col.sum()
        def_sum = np.empty(nv)
        def_sum[0] = full_def
        def_sum[1:] = full_def - def_col  # exclude each blocker (per-step masked sum)
        att_sum = att_sum_all[k]
        one_minus_prior = 1.0 - prior
        blk = def_sum * pc * one_minus_prior
        rec = att_sum * pc * one_minus_prior
        p_blocked += blk
        p_received += rec
        prior = np.minimum(prior + blk + rec, 1.0)
    return float(p_blocked[0]), float(p_received[0]), p_received[1:]


def _lane_control_setup(
    frame: pd.DataFrame,
    attacking_team_id: int | str,
    *,
    goal_map: GoalMap,
    params: CoverShadowParams,
    fn: str = "lane_control",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Frame-level setup for :func:`lane_control` -- the lane-blocker defender arrays + all-attacker
    arrays, INVARIANT across receivers (ADR-068). Hoisted so the cover-shadow baseline classifies
    man-markers ONCE, not once per dangerous receiver. Returns ``None`` when there are no lane-blockers
    (the core then yields the zero result); raises :class:`GoalEndUnresolvedError` when the attacked
    goal is unresolved -- identical to the inline ``lane_control`` setup it factors."""
    players = frame[~_flag(frame["is_ball"])].copy()
    defenders_all = players[~ids_match(players["team_id"], attacking_team_id)].copy()
    attackers_all = players[ids_match(players["team_id"], attacking_team_id)].copy()

    # Exclude GK from lane-blocking defenders
    defenders_outfield = defenders_all[~_flag(defenders_all["is_goalkeeper"])]

    # Man-marking filter. The DEFENDERS' own goal = the end the attacking team ATTACKS. `attacked_goal`
    # is a real lookup of the opponent's entry; `105.0 - get(...)` would be a second implementation of
    # the rule, wrong on a degenerate map.
    game_key, period_key = frame_key(frame, fn)
    goal_x_own = goal_map.attacked_goal(game_key, period_key, attacking_team_id, allow_guess=True)
    if goal_x_own is None:
        # the add_* edge catches this and emits a NaN row
        raise unresolved_goal_end(fn, f"the goal attacked by {attacking_team_id!r}", game_key, period_key)
    man_markers = _classify_man_markers(defenders_outfield, attackers_all, goal_x_own=goal_x_own, params=params)
    lane_blockers = defenders_outfield[~defenders_outfield["player_id"].isin(man_markers)]

    if lane_blockers.empty:
        return None

    return (
        lane_blockers[["x", "y"]].to_numpy(dtype=np.float64),
        lane_blockers[["vx", "vy"]].to_numpy(dtype=np.float64),
        # Attackers: exclude passer (already at start), include receiver + others
        attackers_all[["x", "y"]].to_numpy(dtype=np.float64),
        attackers_all[["vx", "vy"]].to_numpy(dtype=np.float64),
    )


def _lane_control_core(
    setup: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
    passer_xy: tuple[float, float],
    receiver_xy: tuple[float, float],
    *,
    params: CoverShadowParams,
) -> LaneControlResult:
    """Per-receiver lane blocking from the hoisted :func:`_lane_control_setup` arrays (ADR-068).

    Byte-identical to ``lane_control``'s inline geometry + 3-lane ``_compute_lane_probabilities`` +
    decision. ``setup is None`` (no lane-blockers) or a degenerate pass (< 1e-6) -> the zero result."""
    passer = np.array(passer_xy, dtype=np.float64)
    receiver = np.array(receiver_xy, dtype=np.float64)
    pass_vec = receiver - passer
    pass_dist = np.linalg.norm(pass_vec)
    if pass_dist < 1e-6 or setup is None:
        return LaneControlResult(0, 0, 0, 0, 0, 0, False, False, False)

    def_pos, def_vel, att_pos, att_vel = setup
    u = pass_vec / pass_dist
    u_perp = np.array([-u[1], u[0]])
    half_width = params.cone_width_factor * pass_dist / 2.0

    # Generate sample points along 3 lines
    t = np.linspace(0.0, 1.0, params.n_sample_points)
    center = passer[np.newaxis, :] + t[:, np.newaxis] * pass_vec[np.newaxis, :]
    left = center + t[:, np.newaxis] * half_width * u_perp[np.newaxis, :]
    right = center - t[:, np.newaxis] * half_width * u_perp[np.newaxis, :]

    # Compute probabilities for each lane
    results = []
    for lane_targets in (center, left, right):
        pb, pr = _compute_lane_probabilities(lane_targets, def_pos, def_vel, att_pos, att_vel, params=params)
        results.append((pb, pr))

    p_bc, p_rc = results[0]
    p_bl, p_rl = results[1]
    p_br, p_rr = results[2]

    blocked_flags = [p_bc > p_rc, p_bl > p_rl, p_br > p_rr]
    n_blocked = sum(blocked_flags)

    return LaneControlResult(
        p_blocked_center=p_bc,
        p_blocked_left=p_bl,
        p_blocked_right=p_br,
        p_received_center=p_rc,
        p_received_left=p_rl,
        p_received_right=p_rr,
        is_blocked_any=n_blocked >= 1,
        is_blocked_majority=n_blocked >= 2,
        is_blocked_all=n_blocked == 3,
    )


def lane_control(
    frame: pd.DataFrame,
    passer_xy: tuple[float, float],
    receiver_xy: tuple[float, float],
    *,
    goal_map: GoalMap,
    attacking_team_id: int | str,
    params: CoverShadowParams | None = None,
) -> LaneControlResult:
    """Per-(passer, receiver) lane blocking probability.

    Parameters
    ----------
    frame : pd.DataFrame
        Single tracking frame (LTR-normalized).
    passer_xy : tuple[float, float]
        Passer position (x, y) in meters.
    receiver_xy : tuple[float, float]
        Receiver position (x, y) in meters.
    goal_map : GoalMap
        Per-(game, period, team) defended-goal map (ADR-055).
    attacking_team_id : int | str
        Attacking team identifier.
    params : CoverShadowParams | None
        Parameters. None uses defaults.

    Returns
    -------
    LaneControlResult

    Raises
    ------
    IncompleteFrameError
        When the passer or the receiver has no position, or when an attacker or an outfield defender (the rows a
        lane race reads) has no position or no velocity; the message names each such row and its cause. The three
        ``is_blocked_*`` fields are bools and cannot be missing, so such a call has no result (ADR-143 point 7);
        4.155.0 read it as "not blocked". A subclass of ``ValueError``.

    Examples
    --------
    >>> from silly_kicks.tracking._cover_shadows import lane_control
    >>> # See tests/tracking/test_cover_shadows.py for runnable examples.

    References
    ----------
    Cascioli et al. (2025). "Quantifying Off-Ball Defensive Impact through Cover Shadows."
    """
    _validate_ltr(frame, caller="lane_control")
    p = params or CoverShadowParams()

    # Degenerate-pass check BEFORE setup (original order): a receiver at the passer position returns
    # the zero result WITHOUT triggering man-marker classification or the goal_map resolve/raise.
    passer = np.array(passer_xy, dtype=np.float64)
    receiver = np.array(receiver_xy, dtype=np.float64)
    # ADR-143 point 7: a NaN point gives zero probabilities, which read "not blocked"
    if not np.isfinite([passer, receiver]).all():
        raise IncompleteFrameError("lane_control: the passer or the receiver has no position; a lane needs both")
    if np.linalg.norm(receiver - passer) < 1e-6:
        return LaneControlResult(0, 0, 0, 0, 0, 0, False, False, False)

    # ADR-143 point 7: the lane race and the man-marker filter read each attacker's and each outfield defender's
    # position and velocity; a NaN time reads "not blocked" in a bool. Refuse instead. A frame with no outfield
    # defender has no lane-blocker whatever the attackers' rows hold, so it keeps the zero result. The test of a
    # complete frame comes first and reads only arrays: it runs once per pass, and the row selection below (an id
    # compare and two sub-frames) is needed only to name the rows of a frame that is not complete.
    player = ~_flag(frame["is_ball"]).to_numpy()
    if (player & (missing_rows(frame, "x", "y") | missing_rows(frame, "vx", "vy"))).any():
        players = frame[player]
        attacking = ids_match(players["team_id"], attacking_team_id)
        lane_rows = players[attacking | ~_flag(players["is_goalkeeper"])]
        no_position = missing_rows(lane_rows, "x", "y")
        no_velocity = ~no_position & missing_rows(lane_rows, "vx", "vy")
        has_outfield_defender = bool((~attacking & ~_flag(players["is_goalkeeper"])).any())
        if has_outfield_defender and (no_position.any() or no_velocity.any()):
            ids = lane_rows["player_id"].to_numpy()
            causes = [f"player_id {canonical_id(pid)}: no position" for pid in ids[no_position]]
            causes += [f"player_id {canonical_id(pid)}: no velocity" for pid in ids[no_velocity]]
            raise IncompleteFrameError(
                f"lane_control: a needed row (an attacker or an outfield defender) is incomplete "
                f"({'; '.join(causes)}); a lane race cannot be read on this frame"
            )

    # ADR-068: the frame-level setup (defender/attacker arrays + man-marker classification) is
    # factored out so the cover-shadow baseline can build it ONCE across receivers. Byte-identical.
    setup = _lane_control_setup(frame, attacking_team_id, goal_map=goal_map, params=p)
    return _lane_control_core(setup, passer_xy, receiver_xy, params=p)


# ---------------------------------------------------------------------------
# Grid-based Voronoi threat model
# ---------------------------------------------------------------------------


def _voronoi_threat(
    surface: PitchControlSurface,
    xt: ExpectedThreat,
    frame: pd.DataFrame,
    *,
    attacking_team_id: int | str,
    goal_map: GoalMap,
    field_weight: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    fn: str = "compute_threat_pc",
) -> tuple[float, dict]:
    """Compute threat via Voronoi-partitioned grid sum.

    Returns (total_threat, per_receiver_threat_dict).
    per_receiver_threat_dict maps player_id -> threat for dangerous receivers.

    ``field_weight``, when supplied, is a callable ``w(grid_x, grid_y) -> (ny, nx)`` of per-cell
    weights in ABSOLUTE pitch coords (TF-60 PR2); it is multiplied into the oriented threat grid
    before the Voronoi partition-sum. Default None = unweighted (byte-identical).
    """
    from scipy.spatial.distance import cdist

    # ADR-143 point 7: an incomplete frame has a NaN surface, and a ball row with no position voids
    # the threat, which reads the ball. Both are missing, checked before the structural zeros below, which state a
    # fact of a complete frame (no receiver, no ball row) and must not hide a missing value.
    ball_rows = frame[_flag(frame["is_ball"])]
    if not np.isfinite(np.asarray(surface.surface)).all() or (
        not ball_rows.empty and missing_rows(ball_rows.iloc[:1], "x", "y").any()
    ):
        return float("nan"), {}

    players = frame[~_flag(frame["is_ball"])].copy()
    attackers = players[ids_match(players["team_id"], attacking_team_id)].copy()

    # Exclude GK from receiver set
    attackers_outfield = attackers[~_flag(attackers["is_goalkeeper"])]

    if attackers_outfield.empty:
        return 0.0, {}

    # Ball position
    if ball_rows.empty:
        return 0.0, {}
    ball_x = float(ball_rows.iloc[0]["x"])

    # Dangerous receivers: ahead of ball toward defending goal
    # After play_left_to_right, home team attacks toward high x.
    game_key, period_key = frame_key(frame, fn)
    _attacked = goal_map.attacked_goal(game_key, period_key, attacking_team_id, allow_guess=True)
    if _attacked is None:
        # Explicit: `== 105.0` alone would fail OPEN, silently choosing 'rightward'.
        raise unresolved_goal_end(fn, f"the goal attacked by {attacking_team_id!r}", game_key, period_key)
    attacking_toward_high_x = _attacked == 105.0
    if attacking_toward_high_x:
        dangerous = attackers_outfield[attackers_outfield["x"] > ball_x]
    else:
        dangerous = attackers_outfield[attackers_outfield["x"] < ball_x]

    if dangerous.empty:
        return 0.0, {}

    # Build grid coordinates from surface
    x_coords = surface.grid_x
    y_coords = surface.grid_y
    xx, yy = np.meshgrid(x_coords, y_coords)
    grid_points = np.column_stack([xx.ravel(), yy.ravel()])  # (n_cells, 2)

    # Physically-oriented (ascending-y) threat grid -- ADR-041: the raw xt.interpolator()
    # output preserves xT's INVERTED row storage (row 0 = TOP of the pitch), which silently
    # y-mirrored this product against the ascending-y pitch-control surface. Lazy import:
    # a module-level xthreat import closes a real cycle (see _player_influence.py).
    from silly_kicks.xthreat import physical_grid

    xt_vals = physical_grid(xt, x_coords, y_coords, require_fitted=False)  # (ny, nx)
    if attacking_toward_high_x:
        threat_grid = xt_vals * surface.surface
    else:
        # BOTH axes: ADR-028's relation is a 180-degree point reflection (x->105-x AND
        # y->68-y), and an x-only mirror is exact only for a y-symmetric grid.
        threat_grid = xt_vals[::-1, ::-1] * surface.surface

    # TF-60 PR2: optional per-cell re-weighting of the ORIENTED threat grid (e.g. OBPV w_field).
    # Applied after orientation so the caller's absolute-coord weight aligns with the surface grid.
    if field_weight is not None:
        threat_grid = threat_grid * field_weight(x_coords, y_coords)

    # Voronoi partition over ALL outfield attackers (not just dangerous)
    all_att_pos = attackers_outfield[["x", "y"]].to_numpy(dtype=np.float64)
    all_att_ids = attackers_outfield["player_id"].to_numpy()
    dists = cdist(grid_points, all_att_pos)  # (n_cells, n_all_attackers)
    nearest = np.argmin(dists, axis=1)  # (n_cells,)

    # Sum threat only for dangerous receivers
    dangerous_ids = set(dangerous["player_id"].tolist())
    per_receiver: dict = {}
    for i, pid in enumerate(all_att_ids):
        if pid not in dangerous_ids:
            continue
        mask = nearest == i
        threat_sum = float(threat_grid.ravel()[mask].sum())
        per_receiver[pid] = threat_sum

    total = sum(per_receiver.values())
    return total, per_receiver


def compute_threat_pc(
    frame: pd.DataFrame,
    *,
    attacking_team_id: int | str,
    xt: ExpectedThreat,
    goal_map: GoalMap,
    method: Literal["spearman", "fernandez_bornn", "voronoi"] = "spearman",
    params: PitchControlParams | None = None,
    field_weight: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> float:
    """xT-weighted Voronoi pitch-control threat integral for ``frame``.

    The GK-sensitive term inside :func:`compute_blocking_score`, exposed on its own so a
    counterfactual consumer can difference it across two frames. ``compute_blocking_score``
    is NOT a substitute: its two legs both re-derive the defender set, so a keeper
    substitution largely cancels between them.

    Keeper sensitivity is inherited entirely from the pitch-control surface, where
    ``lambda_gk`` scales the goalkeeper's influence. ``lambda_gk`` exists ONLY on
    ``SpearmanParams`` -- ``fernandez_bornn`` and ``voronoi`` carry no GK term at all -- so
    ``method`` must stay ``"spearman"`` for a keeper-aware value.

    Computes the surface DIRECTLY, never via ``PitchControlCache``: the cache key is
    ``(game_id, period_id, frame_id, team, method, params, ball_position, decompose)`` and
    excludes player positions, so a caller passing a MODIFIED frame at an unchanged
    ``frame_id`` would silently be served the canonical frame's surface.

    Parameters
    ----------
    frame : pd.DataFrame
        Single tracking frame, period-normalized (home attacks left-to-right).
    attacking_team_id : int | str
        Team whose threat is measured.
    xt : ExpectedThreat
        Fitted xT model supplying the per-cell threat weights.
    home_team_id : int | str
        Home team identifier (defends x=0), used to orient the xT grid.
    method : str, default "spearman"
        Pitch-control method. Keep ``"spearman"`` for a keeper-aware value.
    params : PitchControlParams | None
        Pitch-control parameters.
    field_weight : Callable | None
        Optional per-cell weight ``w(grid_x, grid_y) -> (ny, nx)`` in absolute pitch coords,
        multiplied into the oriented threat grid before the Voronoi partition (default None =
        unweighted; TF-60 PR2 -- e.g. an OBPV ``w_field`` re-weighting of the deep zone).

    Returns
    -------
    float
        Total xT-weighted threat summed over the dangerous receivers' Voronoi cells. NaN when the frame is incomplete
        (a needed row has no position or no velocity, so its pitch control is NaN) or its ball row has no position
        (ADR-143 point 7).

    Examples
    --------
    >>> compute_threat_pc(frame, attacking_team_id=2, xt=xt, goal_map=goal_map)  # doctest: +SKIP
    0.0123

    References
    ----------
    Cascioli et al. (2025).
    """
    # `xt` is typed as a REQUIRED fitted model, but nothing enforced it: passing None did not
    # raise, it returned 0.0 -- so a caller persisting a threat column would have silently
    # persisted structural zeros, and an ICC or a power curve computed on them would be degenerate
    # while looking like a measurement. Routed through the SINGLE shipped guard rather than a fresh
    # local check (ADR-041 created `require_fitted_xt` precisely to collapse duplicated copies).
    from silly_kicks.xthreat import require_fitted_xt

    require_fitted_xt(xt, caller="compute_threat_pc")
    _validate_ltr(frame, caller="compute_threat_pc")
    # ADR-063: a direct caller (e.g. a gkdv counterfactual differencing two frames) on a
    # declared-velocity-less frame gets the zero-velocity model; a forgotten derive_velocities()
    # still raises. Without this the bare compute_pitch_control below refuses a declared frame too.
    frame = zero_velocity_if_unavailable(frame, method=method)
    surface = compute_pitch_control(frame, attacking_team_id, method=method, params=params)
    threat, _per_receiver = _voronoi_threat(
        surface, xt, frame, attacking_team_id=attacking_team_id, goal_map=goal_map, field_weight=field_weight
    )
    return float(threat)


def compute_threat_pc_batch(
    items: list[tuple[pd.DataFrame, int | str, GoalMap, Callable | None]],
    *,
    xt: ExpectedThreat,
    method: Literal["spearman", "fernandez_bornn", "voronoi"] = "spearman",
    params: PitchControlParams | None = None,
) -> list[float]:
    """Batched :func:`compute_threat_pc` -- byte-identical to calling it per item (ADR-105 Task 2).

    ``items`` is a list of ``(frame, attacking_team_id, goal_map, field_weight)``; the frames may be
    MODIFIED (e.g. a keeper removed) -- this batches over EXPLICIT frame slices via
    :func:`compute_spearman_batch`, never a frame-id re-fetch, so a counterfactual frame is scored on its
    own content (the ADR-043 landmine that forbids the frame-keyed cache/`compute_pitch_control_batch`).
    The per-item ``_voronoi_threat`` reduction is unchanged. ``method != "spearman"`` falls back to the
    per-item path (only spearman has a batched kernel).

    Examples
    --------
    Score the GK-included and GK-blind danger legs of several samples in one call::

        vals = compute_threat_pc_batch([(frame, opp, gmap, None), (frame_no_gk, opp, gmap, None)], xt=xt)
    """
    from silly_kicks.xthreat import require_fitted_xt

    require_fitted_xt(xt, caller="compute_threat_pc_batch")
    if not items:
        return []
    if method != "spearman":
        return [
            compute_threat_pc(f, attacking_team_id=t, xt=xt, goal_map=gm, method=method, params=params, field_weight=w)
            for (f, t, gm, w) in items
        ]

    from .pitch_control._dispatch import _resolve_ball_position
    from .pitch_control._params import SpearmanParams
    from .pitch_control._spearman_batch import compute_spearman_batch

    prepared: list[tuple[pd.DataFrame, int | str, GoalMap, Callable | None]] = []
    for frame, team, goal_map, w in items:
        _validate_ltr(frame, caller="compute_threat_pc_batch")
        prepared.append((zero_velocity_if_unavailable(frame, method=method), team, goal_map, w))

    sp = params if isinstance(params, SpearmanParams) else SpearmanParams()
    frame_slices = [p[0] for p in prepared]
    teams = [p[1] for p in prepared]
    balls = [_resolve_ball_position(f, None) for f in frame_slices]
    surfaces = compute_spearman_batch(frame_slices, teams, [False] * len(prepared), balls, params=sp)

    out: list[float] = []
    for (f, team, goal_map, w), surface in zip(prepared, surfaces, strict=True):
        threat, _ = _voronoi_threat(
            surface, xt, f, attacking_team_id=team, goal_map=goal_map, field_weight=w, fn="compute_threat_pc_batch"
        )
        out.append(float(threat))
    return out


# ---------------------------------------------------------------------------
# Blocking score primitive
# ---------------------------------------------------------------------------


def compute_blocking_score(
    frame: pd.DataFrame,
    attacking_team_id: int | str,
    xt: ExpectedThreat,
    *,
    goal_map: GoalMap,
    defenders_to_remove: list[int | str] | None = None,
    method: Literal["spearman", "fernandez_bornn", "voronoi"] = "spearman",
    params: PitchControlParams | None = None,
    pitch_control_cache: PitchControlCache | None = None,
) -> BlockingScoreResult:
    """Blocking score: counterfactual threat reduction from defender removal.

    blocking_score = threat(frame_without_defenders) - threat(frame)

    Parameters
    ----------
    frame : pd.DataFrame
        Single tracking frame (LTR-normalized).
    attacking_team_id : int | str
        Attacking team identifier.
    xt : ExpectedThreat
        Fitted xT model for threat weighting.
    home_team_id : int | str
        Home team identifier (defends x=0).
    defenders_to_remove : list | None
        Explicit list of defender player_ids to remove. None auto-identifies
        lane-blockers (non-man-marking defenders).
    method : str
        Pitch control method.
    params : PitchControlParams | None
        Pitch control parameters.

    Returns
    -------
    BlockingScoreResult
        Contains blocking_score, threat_original, threat_unblocked.
        Avoids redundant PC call for callers needing blocked_threat_fraction.

    Examples
    --------
    >>> from silly_kicks.tracking._cover_shadows import compute_blocking_score
    >>> # See tests/tracking/test_cover_shadows.py for runnable examples.

    References
    ----------
    Cascioli et al. (2025).
    """
    _validate_ltr(frame, caller="compute_blocking_score")
    # ADR-063: same as compute_threat_pc -- declared-velocity-less frames get the zero-velocity
    # model for direct callers; a forgotten derive_velocities() raises. (The counterfactual
    # frame_reduced below is sliced from this prepared frame, so it inherits vx/vy=0.)
    frame = zero_velocity_if_unavailable(frame, method=method)

    # Original (canonical-frame) threat — routed through the shared cache.
    # The counterfactual surface below is computed on a *modified* frame and
    # must NOT use the cache (different content at the same frame_id).
    cache = pitch_control_cache if pitch_control_cache is not None else PitchControlCache()
    surface_orig = cache.surface(
        frame,
        attacking_team_id,
        method=method,
        params=params,
    )
    threat_orig, _ = _voronoi_threat(
        surface_orig,
        xt,
        frame,
        attacking_team_id=attacking_team_id,
        goal_map=goal_map,
        fn="compute_blocking_score",
    )
    if np.isnan(threat_orig):
        # ADR-143 point 7: an incomplete frame (or a ball row with no position) has no threat, so no score. Never
        # compare it with a counterfactual that removed the blank row and so became complete.
        return BlockingScoreResult(float("nan"), float("nan"), float("nan"))

    # No short-circuit on threat_orig == 0.0: removing defenders could
    # increase threat from 0 to >0 (defenders fully suppressing PC).
    # The counterfactual handles this naturally.

    # Identify defenders to remove
    if defenders_to_remove is None:
        # Auto-identify lane-blockers (non-man-marking, non-GK defenders)
        cs_params = CoverShadowParams()
        players = frame[~_flag(frame["is_ball"])]
        defenders_outfield = players[
            (~ids_match(players["team_id"], attacking_team_id)) & (~_flag(players["is_goalkeeper"]))
        ]
        attackers = players[ids_match(players["team_id"], attacking_team_id)]
        # The DEFENDERS' own goal = the end the attacking team ATTACKS. `attacked_goal` is a
        # real lookup of the opponent's entry; `105.0 - get(...)` would be a second
        # implementation of the rule, and it is wrong on a degenerate map.
        game_key, period_key = frame_key(frame, "compute_blocking_score")
        goal_x_own = goal_map.attacked_goal(game_key, period_key, attacking_team_id, allow_guess=True)
        if goal_x_own is None:
            # the add_* edge catches this and emits a NaN row
            raise unresolved_goal_end(
                "compute_blocking_score", f"the goal attacked by {attacking_team_id!r}", game_key, period_key
            )
        man_markers = _classify_man_markers(
            defenders_outfield,
            attackers,
            goal_x_own=goal_x_own,
            params=cs_params,
        )
        lane_blocker_ids = [pid for pid in defenders_outfield["player_id"] if pid not in man_markers]
    else:
        lane_blocker_ids = list(defenders_to_remove)

    if not lane_blocker_ids:
        return BlockingScoreResult(0.0, threat_orig, threat_orig)

    # Counterfactual: remove lane-blockers
    frame_reduced = frame[~frame["player_id"].isin(lane_blocker_ids)].copy()
    surface_reduced = compute_pitch_control(
        frame_reduced,
        attacking_team_id,
        method=method,
        params=params,
    )
    threat_unblocked, _ = _voronoi_threat(
        surface_reduced,
        xt,
        frame_reduced,
        attacking_team_id=attacking_team_id,
        goal_map=goal_map,
        fn="compute_blocking_score",
    )

    score = max(threat_unblocked - threat_orig, 0.0)
    return BlockingScoreResult(score, threat_orig, threat_unblocked)


# ---------------------------------------------------------------------------
# Per-frame cover-shadow computation (shared by aggregator + VAEP factory)
# ---------------------------------------------------------------------------


class _CoverShadowDict(TypedDict):
    """Per-action cover-shadow results.

    A TypedDict rather than ``dict[str, float | int]``: adding the identity key made that
    annotation false, and widening it to include ``str | None`` would have made every NUMERIC
    consumer unsafe too -- pyright then rejects `assert_allclose`, `>=`, and `<=` on
    ``blocking_score`` and the counts, which are all still plain numbers. Per-key types keep the
    numeric keys numeric and confine the identity's nullability to the one key that has it.
    """

    n_blocked_receivers: int | float  # NaN: the action has no start position
    n_potential_receivers: int
    blocking_score: float
    blocked_threat_fraction: float
    max_single_defender_blocking_score: float
    #: ``None`` on the cheap path ALWAYS (gated by measurement), and wherever no defender earned
    #: an attribution. Provider ids are ``int`` or ``str`` (ADR-019).
    max_single_defender_player_id: int | str | None


# Numeric columns the VAEP factory consumes -- features.py reads THIS list.
_CS_COL_NAMES = [
    "n_blocked_receivers",
    "n_potential_receivers",
    "blocking_score",
    "blocked_threat_fraction",
    "max_single_defender_blocking_score",
]

# Aggregator-only additions. NEVER append these to ``_CS_COL_NAMES``: ``features.py`` feeds that list
# straight into ``cover_shadow_xfns``, so a player-id column would put a non-numeric value into VAEP
# feature matrices. Same split as ``das_source`` (ADR-043).
_CS_AGGREGATOR_ONLY_COLS = ["max_single_defender_player_id"]


def _compute_cover_shadow_dict(
    frame_data: pd.DataFrame,
    passer_xy: tuple[float, float],
    attacking_team_id: int | str,
    xt: ExpectedThreat,
    *,
    goal_map: GoalMap,
    decision_rule: str = "majority",
    detailed: bool = False,
    method: Literal["spearman", "fernandez_bornn", "voronoi"] = "spearman",
    pitch_control_cache: PitchControlCache | None = None,
    _ungated_cheap_identity: bool = False,
) -> _CoverShadowDict | None:
    """Compute 5 cover-shadow values for a single frame + passer position.

    Returns a dict keyed by _CS_COL_NAMES, or None on degenerate input
    (no ball, a player row with no position or no velocity, etc.). A frame that
    DECLARES velocity structurally unavailable gets the zero-velocity model
    (ADR-063); a frame merely MISSING velocity RAISES (a caller bug).
    Used by both ``add_cover_shadows`` and ``cover_shadow_xfns`` to avoid
    duplicating the per-frame computation.

    The ``detailed=False`` ``max_single_defender_blocking_score`` uses a fixed-cast
    leave-one-out: man-markers are classified once on the full frame (provably a
    no-op to re-classify per lane-blocker removal — no ripple), per-player
    interception probabilities are precomputed once per receiver, and each blocker's
    removal re-runs only the clamped survival recurrence with that blocker's row
    masked (vectorized; INV-1: never a post-clamp subtraction). Bit-identical within
    rtol 1e-10 to the prior per-(d, receiver) ``lane_control`` loop.
    See docs/superpowers/specs/2026-05-28-cover-shadows-leave-one-out-decouple-design.md.
    """
    # Velocity columns are required for the lane_control TTI race. ADR-063: a declared-velocity-
    # less provider (SB360 freeze frames) gets the zero-velocity positional model; a frame merely
    # missing vx/vy (a forgotten derive_velocities()) RAISES -- and the ValueError propagates
    # through add_cover_shadows' GoalEndUnresolvedError-only handler, failing loud on the caller
    # bug (the ADR-043 discipline). This REPLACES the old silent ``return None`` on missing
    # velocity, which conflated a declared-velocity-less provider with a caller mistake. All five
    # cover-shadow columns are model-relative (Tier 1), so none is suppressed.
    frame_data = zero_velocity_if_unavailable(frame_data, method=method)

    players = frame_data[~_flag(frame_data["is_ball"])]
    attackers = players[ids_match(players["team_id"], attacking_team_id)]
    attackers_outfield = attackers[~_flag(attackers["is_goalkeeper"])]

    # ADR-143 point 7: a lane race reads each lane blocker's and
    # each attacker's position and velocity, and the pitch control reads every player row. A NaN time gives NaN
    # probabilities, and `p_blocked > p_received` is then False: the lane would read "not blocked". An incomplete frame
    # is a NaN row instead (the callers' None). The defending keeper is no lane blocker, so its velocity is needed only
    # where the pitch-control method reads velocity (not Voronoi).
    lane_rows = players[ids_match(players["team_id"], attacking_team_id) | ~_flag(players["is_goalkeeper"])]
    if (
        missing_rows(players, "x", "y").any()
        or missing_rows(lane_rows if method == "voronoi" else players, "vx", "vy").any()
    ):
        return None

    ball_rows = frame_data[_flag(frame_data["is_ball"])]
    if ball_rows.empty or pd.isna(ball_rows.iloc[0]["x"]):
        return None
    ball_x = float(ball_rows.iloc[0]["x"])

    # After play_left_to_right, home team attacks toward high x.
    game_key, period_key = frame_key(frame_data, "add_cover_shadows")
    _attacked = goal_map.attacked_goal(game_key, period_key, attacking_team_id, allow_guess=True)
    if _attacked is None:
        # Explicit: `== 105.0` alone would fail OPEN, silently choosing 'rightward'.
        raise unresolved_goal_end(
            "add_cover_shadows", f"the goal attacked by {attacking_team_id!r}", game_key, period_key
        )
    attacking_toward_high_x = _attacked == 105.0
    if attacking_toward_high_x:
        dangerous = attackers_outfield[attackers_outfield["x"] > ball_x]
    else:
        dangerous = attackers_outfield[attackers_outfield["x"] < ball_x]

    n_potential = len(dangerous)

    if n_potential == 0:
        return {
            "n_blocked_receivers": 0,
            "n_potential_receivers": 0,
            "blocking_score": 0.0,
            "blocked_threat_fraction": 0.0,
            "max_single_defender_blocking_score": 0.0,
            # No receiver to screen => no defender earned the attribution.
            "max_single_defender_player_id": None,
        }

    # Baseline pass for the n_blocked decision. ADR-068: the frame-level lane_control SETUP
    # (defender/attacker arrays + man-marker classification) is INVARIANT across receivers, so build
    # it ONCE via `_lane_control_setup` instead of re-running the full `lane_control` per receiver --
    # the old loop re-classified man-markers n_dangerous times. `_lane_control_core` per receiver is
    # BYTE-IDENTICAL to `lane_control` (it IS `lane_control`'s post-setup body), so n_blocked_receivers
    # stays provably bit-identical. The max_single leave-one-out below keeps its own vectorized
    # precompute. See spec §5.
    cs_params = CoverShadowParams()
    decision_attr = f"is_blocked_{decision_rule}"
    n_blocked = 0
    _validate_ltr(frame_data, caller="cover_shadows")
    lane_setup = _lane_control_setup(
        frame_data, attacking_team_id, goal_map=goal_map, params=cs_params, fn="add_cover_shadows"
    )
    for _, recv_row in dangerous.iterrows():
        recv_xy = (float(recv_row["x"]), float(recv_row["y"]))
        lc = _lane_control_core(lane_setup, passer_xy, recv_xy, params=cs_params)
        if getattr(lc, decision_attr):
            n_blocked += 1

    # Identify lane-blockers from man-marking filter
    defenders_outfield = players[
        (~ids_match(players["team_id"], attacking_team_id)) & (~_flag(players["is_goalkeeper"]))
    ]
    # The DEFENDERS' own goal = the end the attacking team ATTACKS. `attacked_goal` is a
    # real lookup of the opponent's entry; `105.0 - get(...)` would be a second
    # implementation of the rule, and it is wrong on a degenerate map.
    game_key, period_key = frame_key(frame_data, "add_cover_shadows")
    goal_x_own = goal_map.attacked_goal(game_key, period_key, attacking_team_id, allow_guess=True)
    if goal_x_own is None:
        # the add_* edge catches this and emits a NaN row
        raise unresolved_goal_end(
            "add_cover_shadows", f"the goal attacked by {attacking_team_id!r}", game_key, period_key
        )
    man_markers = _classify_man_markers(
        defenders_outfield,
        attackers,
        goal_x_own=goal_x_own,
        params=cs_params,
    )
    lane_blocker_ids = [pid for pid in defenders_outfield["player_id"] if pid not in man_markers]

    # Short-circuit: no lane-blockers -> score is 0 without wasting a PC call
    if not lane_blocker_ids:
        return {
            "n_blocked_receivers": n_blocked,
            "n_potential_receivers": n_potential,
            "blocking_score": 0.0,
            "blocked_threat_fraction": 0.0,
            "max_single_defender_blocking_score": 0.0,
            # Every defender was classified a man-marker => no lane blocker to name.
            "max_single_defender_player_id": None,
        }

    bs_result = compute_blocking_score(
        frame_data,
        attacking_team_id,
        xt,
        goal_map=goal_map,
        defenders_to_remove=lane_blocker_ids,
        method=method,
        pitch_control_cache=pitch_control_cache,
    )

    # Max single-defender blocking score
    if detailed:
        max_def = 0.0
        # Sentinel is None, NEVER index 0: `max_def` starts at 0.0 and every candidate score is
        # clamped non-negative, so a frame where no defender affects anything would otherwise name
        # `lane_blocker_ids[0]` -- a defender who did nothing.
        max_def_pid = None
        for d_pid in lane_blocker_ids:
            d_result = compute_blocking_score(
                frame_data,
                attacking_team_id,
                xt,
                goal_map=goal_map,
                defenders_to_remove=[d_pid],
                method=method,
                pitch_control_cache=pitch_control_cache,
            )
            # Strict improvement only, so ties keep the FIRST (lowest-index) defender -- matching
            # `argmax` on the cheap path, whose tie-break is also first-wins.
            if d_result.blocking_score > max_def:
                max_def = d_result.blocking_score
                max_def_pid = d_pid
        # DELIBERATE deviation from the plan's literal snippet, which applied `TOL_ATTRIB` to the
        # cheap path only. Both paths must answer "is this an attribution?" the same way, or they
        # disagree by construction for every `max_def` in (0, TOL_ATTRIB] -- and the agreement
        # measurement would then be reading a discrepancy this module created, not a real one.
        if max_def <= TOL_ATTRIB:
            max_def_pid = None
    else:
        # Lightweight: classify man-markers once (lane_blocker_ids, the fixed racer set),
        # precompute per-player interception probs once per receiver, then a single
        # vectorized leave-one-out (re-run the clamped survival per excluded lane-blocker).
        # Bit-identical to the prior per-(d, receiver) lane_control loop within rtol 1e-10:
        # man-marking is invariant under lane-blocker removal (no ripple), so removing d
        # only drops d's row from the fixed racer set. See spec §2.1 / INV-1.
        # ADR-041: the RAW interpolator preserves xT's inverted row storage (row 0 = TOP of
        # pitch), so reading it here y-mirrored every receiver's threat -- and, for an
        # RTL-attacking team, omitted the 180-degree point reflection entirely, matching
        # NEITHER orientation. This is the production default branch (`detailed=False`), so
        # the defect reached `max_single_defender_blocking_score` on every action. Its
        # sibling `_voronoi_threat` was repaired in the same PR; this read was missed and
        # found by final-review. `values_at_points` is the per-point authority (exact
        # `rate()` semantics) -- no grid needed for a handful of receivers.
        from silly_kicks.xthreat import values_at_points

        kept = defenders_outfield[defenders_outfield["player_id"].isin(lane_blocker_ids)]
        lb_pos = kept[["x", "y"]].to_numpy(dtype=np.float64)
        lb_vel = kept[["vx", "vy"]].to_numpy(dtype=np.float64)
        att_pos = attackers[["x", "y"]].to_numpy(dtype=np.float64)
        att_vel = attackers[["vx", "vy"]].to_numpy(dtype=np.float64)
        n_lb = lb_pos.shape[0]
        passer = np.array(passer_xy, dtype=np.float64)

        score_per_blocker = np.zeros(n_lb)
        for _, recv_row in dangerous.iterrows():
            recv_x = float(recv_row["x"])
            recv_y = float(recv_row["y"])
            # Frame coords -> action-LTR before the lookup (ADR-028 point reflection).
            q_x, q_y = (recv_x, recv_y) if attacking_toward_high_x else (105.0 - recv_x, 68.0 - recv_y)
            recv_xt = float(values_at_points(xt, np.array([q_x]), np.array([q_y]), require_fitted=False)[0])

            receiver = np.array([recv_x, recv_y], dtype=np.float64)
            pass_vec = receiver - passer
            pass_dist = np.linalg.norm(pass_vec)
            if pass_dist < 1e-6:
                continue
            u = pass_vec / pass_dist
            u_perp = np.array([-u[1], u[0]])
            half_width = cs_params.cone_width_factor * pass_dist / 2.0
            t = np.linspace(0.0, 1.0, cs_params.n_sample_points)
            center = passer[np.newaxis, :] + t[:, np.newaxis] * pass_vec[np.newaxis, :]
            left = center + t[:, np.newaxis] * half_width * u_perp[np.newaxis, :]
            right = center - t[:, np.newaxis] * half_width * u_perp[np.newaxis, :]

            old_recv = 0.0
            new_recv = np.zeros(n_lb)
            for lane in (center, left, right):
                p_int_def, p_int_att, _t_ball, p_ctrl = _lane_int_probs(
                    lane, lb_pos, lb_vel, att_pos, att_vel, params=cs_params
                )
                _pb, base_rec, loo_rec = _lane_received_batched(p_int_def, p_int_att, p_ctrl)
                old_recv += base_rec
                new_recv += loo_rec

            delta = np.maximum(new_recv - old_recv, 0.0)
            score_per_blocker += recv_xt * delta

        max_def = float(score_per_blocker.max()) if n_lb > 0 else 0.0
        # GATED TO detailed=True, BY MEASUREMENT. This path CAN name a defender --
        # `lane_blocker_ids[score_per_blocker.argmax()]` -- and deliberately does not.
        #
        # Measured against the exact path on 970 qualifying actions (3 GS WC2022 matches):
        # agreement 0.157, Wilson 95% [0.135, 0.181], against a pre-registered 0.90 floor. With ~10
        # lane blockers, chance is ~0.10 -- barely better than random. And the disagreements are not
        # near-ties: the median names a defender worth 1.6% of the true winner, and at p90 the
        # nominee's exact-path contribution is EXACTLY ZERO.
        #
        # This is not a defect to fix. The cheap path is faithful to a LANE-based definition of
        # "blocks most" (bit-identical to the prior lane_control loop within rtol 1e-10); the exact
        # path is a pitch-control Voronoi counterfactual. Two legitimate constructs that rank the
        # top of the list differently -- which is exactly the part this column would use.
        # `TestDetailedVsLightweightCorrelation` (rho >= 0.7 on the VALUE) is untouched by this and
        # remains true; a rank guarantee is near-silent about the argmax.
        #
        # A column that confidently names the wrong defender is worse than no column.
        # Evidence: docs/research/cover_shadow_identity/.
        #
        # `_ungated_cheap_identity` is the RE-MEASUREMENT escape hatch, and exists for one reason:
        # a gate nobody can re-measure is a gate nobody can ever revisit on evidence. Without it,
        # `scripts/measure_cover_shadow_argmax_agreement.py` would compare `None` against a real id
        # on every row and report agreement 0.0 -- a number that looks like a measurement of the
        # cheap path but is actually a measurement of this gate. Private, single caller, and the
        # public default is pinned by `test_cheap_path_never_names_a_defender`. If the cheap
        # argmax is ever improved, re-run the script with it and see whether 0.157 has moved.
        max_def_pid = (
            lane_blocker_ids[int(score_per_blocker.argmax())]
            if _ungated_cheap_identity and n_lb > 0 and max_def > TOL_ATTRIB
            else None
        )

    if not np.isfinite(passer_xy).all():  # the lanes start there: the two lane values are missing (ADR-143 point 7)
        n_blocked = float("nan")
        max_def = max_def if detailed else float("nan")

    return {
        "n_blocked_receivers": n_blocked,
        "n_potential_receivers": n_potential,
        "blocking_score": bs_result.blocking_score,
        "blocked_threat_fraction": bs_result.blocked_threat_fraction,
        "max_single_defender_blocking_score": max_def,
        "max_single_defender_player_id": max_def_pid,
    }
