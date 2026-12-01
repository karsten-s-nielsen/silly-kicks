"""One catalogue of the tracking ``add_*`` calls that three test gates run.

A :class:`Case` describes one call: how to get its inputs from a base pair ``(actions, frames)`` and how to make
the call. ``gates`` names the gates that make exactly this call, each on its OWN base pair:

* the liveness gate (``tests/tracking/test_aggregator_column_liveness.py``): this module's fixture;
* the purity gate (``tests/test_add_star_purity.py``): fresh copies of the same fixture at each call;
* the id-dtype gate (``tests/tracking/conftest_id_dtype.py``): its own fixture, with permuted id dtypes;
* the NaN-safety gate (``tests/test_enrichment_nan_safety.py``): this module's fixture with NaN ids and coordinates,
  ONE case per ``@nan_safe_enrichment`` function.

A ``scene`` replaces the base pair for the gates in ``scene_gates``. The gates compute ``ENTRIES``, ``PURITY_ENTRIES``,
``AGGREGATORS`` and the NaN calls from :data:`CASES`: register a new tracking ``add_*`` here once, one case per
distinct call.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

import silly_kicks.tracking as tracking
from silly_kicks import keeper_identity
from silly_kicks.atomic import spadl as asp
from silly_kicks.atomic import tracking as atr
from silly_kicks.atomic.tracking import features as atf
from silly_kicks.tracking import features as F
from silly_kicks.tracking.pitch_control import PitchControlCache

LIVENESS, PURITY, ID_DTYPE, NAN = "liveness", "purity", "id_dtype", "nan_safe"
_HOME = 5  # the fixture's home team: liveness and purity pass it; the id-dtype gate passes its own permutation

# ---------------------------------------------------------------------------
# Fixture: 5 action windows, each exercising a distinct feature domain.
#   t=10 pass (midfield)           -> context/pressure/structural/elastic/...
#   t=20 shot (edge of box)        -> pre-shot-GK family, ghost-GK
#   t=30 goalkick by the team-5 GK -> gk_completion + xt_gk domain
#   t=40 shot, ball x=80 (att 3rd) -> xshot_occurrence domain
#   t=50 cross from the wide right -> xcross_attempt domain
# Geometry mirrors the ADR-019 dtype-gate fixture (5 outfield + GK per team +
# ball, sampled across a 1.4 s pre-window) so off-ball/defensive-line/run
# features produce real values; ball/player x tracks each window's domain.
# ---------------------------------------------------------------------------

_WINDOWS = (
    # (t_action, ball_x, ball_y, actor_pid) — the actor carries the ball into the
    # action (carrier inference + ELASTIC player-ball proximity need them together).
    (10.0, 58.0, 32.0, 10),
    (20.0, 62.0, 30.0, 11),
    (30.0, 5.0, 34.0, 1),
    (40.0, 80.0, 34.0, 10),
    (50.0, 78.0, 60.0, 11),
)


def make_actions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "game_id": [1] * 6,
            "action_id": [0, 1, 2, 3, 4, 5],
            "period_id": [1] * 6,
            # Event clocks jittered off the 25 fps frame grid (real providers never
            # align perfectly): sync/elastic quality varies instead of saturating.
            # Action 5 (TF-35, ADR-042) is the RECEPTION of the window-4 cross: without
            # a following same-team touch the cross is the last action in its period, so
            # resolve_next_touch_receiver returns <NA> and every run-value column would
            # be off-domain there -- leaving action 0 as the only on-domain row and the
            # non-constant liveness check with nothing to compare. It sits at t=51.5,
            # OUTSIDE every frame window on purpose: it exists to make the cross's
            # receiver resolvable, not to add another linked action.
            "time_seconds": [10.0, 20.06, 30.0, 40.11, 50.02, 51.5],
            "team_id": pd.Series([5, 5, 5, 5, 5, 5], dtype="int64"),
            # action 2 is the goalkick by the team-5 GK (player 1)
            "player_id": pd.Series([10, 11, 1, 10, 11, 12], dtype="int64"),
            "defending_gk_player_id": pd.Series([2] * 6, dtype="int64"),
            "start_x": [50.0, 60.0, 8.0, 80.0, 78.0, 95.0],
            "start_y": [34.0, 30.0, 34.0, 34.0, 60.0, 34.0],
            "end_x": [60.0, 90.0, 45.0, 95.0, 95.0, 99.0],
            "end_y": [30.0, 34.0, 30.0, 34.0, 34.0, 30.0],
            "type_id": [0, 11, 22, 11, 1, 0],  # pass, shot, goalkick, shot, cross, pass
            "type_name": ["pass", "shot", "goalkick", "shot", "cross", "pass"],
            "result_id": [1, 1, 1, 1, 1, 1],
            "result_name": ["success"] * 6,
            "bodypart_id": [0] * 6,
            "bodypart_name": ["foot"] * 6,
        }
    )


def _frow(pid, team, gk, x, y, t, *, is_ball=False, vx=4.3, vy=0.0):
    speed = float(np.hypot(vx, vy))
    # NA-safe: the ball row passes team=None/NA, and `NA == 5` raises
    # "boolean value of NA is ambiguous" rather than returning False.
    _is_home_team = team is not None and not pd.isna(team) and team == 5
    return dict(
        game_id=1,
        period_id=1,
        frame_id=round(t * 25),
        time_seconds=t,
        frame_rate=25.0,
        player_id=pid,
        team_id=team,
        is_ball=is_ball,
        is_goalkeeper=gk,
        x=float(min(max(x, 0.5), 104.5)),
        y=float(min(max(y, 0.5), 67.5)),
        z=0.0,
        speed=speed if not is_ball else 6.0,
        vx=float(vx),
        vy=float(vy),
        speed_source="native",
        ball_state="alive",
        # ADR-041: per-TEAM direction. Team 5 is home (all actions are team 5, so the
        # acting team never flips and every aggregator's values are unchanged); team 6
        # attacks the other way. A blanket "ltr" would silently make acting_team_attacks_rtl
        # return no-flip for team 6 and mis-orient its geometry. (validate_period_directions
        # does NOT reject uniform "ltr" -- it raises only on a SINGLE team self-contradicting.)
        team_attacking_direction="ltr" if _is_home_team else "rtl",
        confidence=None,
        visibility=True,  # Gradient Sports is detection-aware since 4.144.0: every object here detected
        source_provider="gradientsports",
        is_goalkeeper_source="native",
    )


def make_frames() -> pd.DataFrame:
    """Per-window geometry VARIES (velocities, y-layout, GK positions, kick power):
    a fixture that repeats one geometric pattern makes genuinely-live metrics
    constant across actions (actor_speed, defensive-line widths, GK reachable
    area, ...) and false-fails the non-constant check."""
    # Receivers 12/13 run AHEAD of the ball with the defensive block between them
    # and the passer (cover-shadow lanes can actually be blocked); 10/11/14 offer
    # behind. Offsets scale down near the pitch edges (no clamp pile-ups).
    team5 = {10: -8.0, 11: -13.0, 12: 9.0, 13: 16.0, 14: -24.0}  # offset from ball_x
    team6 = {20: 12.0, 21: 14.0, 22: 22.0, 23: 27.0, 24: 30.0}
    offsets = (-1.4, -1.05, -0.7, -0.35, 0.0)
    actor_gaps = (0.05, 0.65, 0.45, 0.9, 1.25)  # one ~at-ball window: PC-at-ball varies

    rows = []
    for w_idx, (t_a, ball_x, ball_y, actor_pid) in enumerate(_WINDOWS):
        gk_jitter = 0.9 * w_idx
        gks = {1: (5, 4.0 + gk_jitter, 31.0 + 1.5 * w_idx), 2: (6, 101.0 - gk_jitter, 36.5 - 1.2 * w_idx)}
        kick_power = 12.0 + 3.0 * w_idx
        # Kick fires on the FINAL inter-frame step only: the ball stays at the action's
        # start point until the event (PC/lane sampling at start_x is live), while the
        # last-step velocity jump still gives ELASTIC its acceleration signature.
        kick_threshold = 0.93 + 0.01 * w_idx
        # Teammates advance in the pre-window — except the cross window, where the
        # runs retreat (OBSO declines toward the event: PAUSA's temporal term varies).
        advance = 4.0 + 0.9 * w_idx if w_idx != 4 else -3.0
        actor_gap = actor_gaps[w_idx]
        # TF-35 (ADR-042): the default off-ball speeds top out at ~4.95 m/s, BELOW the
        # 5.56 m/s (20 km/h) sprint gate, so every run-value column would be born dead.
        # Windows 0 and 4 are the two TF-35-on-domain actions (a completed pass and a
        # completed cross, each with a resolvable receiver); each gets two genuine
        # sprinters -- the RECEIVER (so run_value_target is live) plus one other
        # teammate (so the disruptive columns are live). Window 4 gets a SECOND
        # disruptive sprinter on purpose: with one apiece, both windows' saturated
        # run values summed to exactly 1.0 and run_value_disruptive_sum was constant
        # across the fixture -- live but informationally dead, the exact failure mode
        # the non-constant check exists to catch. Restricted to these two windows so no
        # other aggregator's geometry moves more than it has to.
        sprinters = {0: (11, 13), 4: (12, 13, 10)}.get(w_idx, ())
        sprint_speed = 7.0 + 0.5 * w_idx
        # Nearest defender presses the carrier — except the cross window, where the
        # carrier is ISOLATED (nobody within reach: uniquely-reachable area > 0).
        presser_gap = 2.2 + 0.9 * w_idx if w_idx != 4 else 14.0
        scale_back = min(1.0, max(0.15, (ball_x - 2.0) / 42.0))  # room behind the ball
        scale_fwd = min(1.0, max(0.15, (103.0 - ball_x) / 32.0))  # room ahead of the ball
        for off in offsets:
            t = round(t_a + off, 3)
            frac = (off + 1.4) / 1.4  # 0 at window start -> 1 at the action
            # Ball: near-still while carried, kicked at the action (acceleration
            # signature for ELASTIC; finite-difference accel spikes past the threshold).
            kick = max(0.0, frac - kick_threshold) * kick_power
            bx, by = ball_x + kick, ball_y
            for pid, dx in team5.items():
                if pid == 14 and w_idx == 3:
                    continue  # attacking side a man down once: squad-count metrics vary
                v = 2.2 + 0.45 * (pid % 4) + 0.35 * w_idx
                scale = scale_fwd if dx > 0 else scale_back
                if pid == actor_pid:
                    # Reach must EXCEED the ~2.1 m grid spacing for uniquely-reachable
                    # cells to exist at all (TTI = reaction time + kinematics leaves
                    # ~0.3 s of motion within tau=1 s); the cross window's carrier
                    # sprints (8.5 m/s) into open space -> unique cells > 0 there.
                    actor_vx = 8.5 if w_idx == 4 else 3.2 + 0.45 * w_idx
                    rows.append(_frow(pid, 5, False, bx - actor_gap, ball_y, t, vx=actor_vx))
                elif pid in sprinters:
                    # A real sprint: >= 3 m of displacement AND a stored speed clearing
                    # the gate. Advance is forward in the acting team's sense (team 5 is
                    # home, so +x) regardless of which side of the ball they start.
                    y = 33.0 + (pid % 3) * (2.0 + 0.6 * w_idx)
                    x = ball_x + dx * scale + sprint_speed * 1.05 * frac
                    rows.append(_frow(pid, 5, False, x, y, t, vx=sprint_speed, vy=0.3 * (pid % 2)))
                else:
                    y = 33.0 + (pid % 3) * (2.0 + 0.6 * w_idx)
                    x = ball_x + dx * scale + advance * frac
                    rows.append(_frow(pid, 5, False, x, y, t, vx=v, vy=0.3 * (pid % 2)))
            for pid, dx in team6.items():
                if pid == 24 and w_idx == 4:
                    continue  # one window plays a man down: squad-count metrics vary
                v = 1.8 + 0.4 * (pid % 3) + 0.3 * w_idx
                y = 29.0 + (pid % 3) * (2.2 + 0.5 * w_idx)
                # pid 20 presses the carrier (goal-side of the ball: cover-shadow lanes,
                # pressure, PC-at-ball variation); the rest hold a varying block.
                x = bx + presser_gap if pid == 20 else ball_x + dx * scale_fwd - 2.0 * frac
                rows.append(_frow(pid, 6, False, x, y if pid != 20 else ball_y + 0.8, t, vx=-v, vy=-0.25 * (pid % 2)))
            for pid, (team, gx, gy) in gks.items():
                if pid == actor_pid:
                    rows.append(_frow(pid, team, True, bx - actor_gap, ball_y, t, vx=1.0))
                else:
                    rows.append(_frow(pid, team, True, gx, gy, t, vx=0.6 + 0.15 * w_idx))
            rows.append(_frow(pd.NA, pd.NA, False, bx, by, t, is_ball=True))
    f = pd.DataFrame(rows)
    f["player_id"] = f["player_id"].astype("Int64")
    f["team_id"] = f["team_id"].astype("Int64")
    return f


@functools.cache
def _actions() -> pd.DataFrame:
    return make_actions()


@functools.cache
def _frames() -> pd.DataFrame:
    return make_frames()


def _masked_scene_frames() -> pd.DataFrame:
    """The shared frames with some undetected objects that vary by frame (refit 4.144.0): two outfield
    players hidden on different frame cadences, so the masked-position counts of xShot / xCross vary across actions."""
    frames = _frames().copy()
    fid = frames["frame_id"].astype(int)
    players = ~frames["is_ball"].astype(bool) & ~frames["is_goalkeeper"].astype(bool)
    ids = sorted(frames.loc[players, "player_id"].dropna().unique().tolist())
    first = (frames["player_id"] == ids[0]) & (fid % 2 == 0)
    last = (frames["player_id"] == ids[-1]) & (fid % 3 == 0)
    frames["visibility"] = (~(players & (first | last))).astype(object)
    return frames


def _masked_scene() -> tuple[pd.DataFrame, pd.DataFrame]:
    return _actions(), _masked_scene_frames()


def _refit_recipe(cls, root):
    """The bundled default with the refit recipe (``detection_off`` = [], the mask on) -- the bundles of commit 3."""
    import warnings

    from silly_kicks.tracking._provider_visibility import PredatesDetectionMaskWarning

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PredatesDetectionMaskWarning)
        m = cls.load(root / "default")
    m.detection_off = frozenset()
    return m


def _xshot_refit_call(i, h):
    from silly_kicks.tracking import _xshot_occurrence as xs

    m = _refit_recipe(xs.XShotOccurrenceModel, xs._XSHOT_WEIGHTS_ROOT)
    return tracking.add_xshot_occurrence(i[0], i[1], model=m, home_team_id=h)


def _xcross_refit_call(i, h):
    from silly_kicks.tracking import _xcross_attempt as xc

    m = _refit_recipe(xc.XCrossAttemptModel, xc._XCROSS_WEIGHTS_ROOT)
    return tracking.add_xcross_attempt(i[0], i[1], model=m, home_team_id=h)


def _xg_scene_inputs():
    """A shot-context xG call on detection-aware frames: an open-play shot whose scene masks one defender, and two
    penalties (the penalty constant), so xg, xg_source and xg_n_masked_positions are each live."""
    from tests.xg.test_compute import _match, _model
    from tests.xg.test_scene import _frame, _frames

    frames = _frames(_frame(100, 10.0), provider="gradientsports")
    frames["visibility"] = pd.Series([True] * len(frames), dtype=object)
    frames.loc[frames["player_id"] == 201, "visibility"] = False
    return _match(), frames, _model("shot_context")


def _xg_call(i, h):
    import silly_kicks.xg as xg

    return xg.add_xg(i[0], i[1], model=i[2])


def _gs_jersey_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Minimal GS jersey_frames + roster for add_gradientsports_player_ids."""
    jersey_frames = pd.DataFrame(
        {
            "game_id": [1, 1, 1],
            "period_id": [1, 1, 1],
            "frame_id": [250, 250, 250],
            "time_seconds": [10.0, 10.0, 10.0],
            "jersey_number": [7, 9, pd.NA],
            "team_side": ["home", "away", None],
            "is_ball": [False, False, True],
            "x": [50.0, 60.0, 58.0],
            "y": [34.0, 30.0, 32.0],
        }
    )
    roster = pd.DataFrame(
        {
            "team_id": [5, 6],
            "player_id": [10, 20],
            "shirt_number": [7, 9],
            "position_group_type": ["DF", "FW"],
        }
    )
    return jersey_frames, roster


def _fresh_xt():
    from silly_kicks.xthreat import ExpectedThreat

    xt = ExpectedThreat(l=16, w=12)
    xt.xT = np.tile(np.linspace(0.0, 1.0, 16), (12, 1))
    return xt


def _fresh_links():
    links, _report = tracking.link_actions_to_frames(make_actions(), make_frames())
    return links


def _fresh_frames_with_possession():
    from silly_kicks.tracking import derive_team_in_possession, infer_ball_carrier

    frames = make_frames()
    return derive_team_in_possession(frames, infer_ball_carrier(frames))


def _atomic_actions(*, with_gk_role):
    """Minimal atomic-SPADL actions (x, y, dx, dy)."""
    df = pd.DataFrame(
        {
            "game_id": [1, 1],
            "period_id": [1, 1],
            "action_id": [0, 1],
            "team_id": [10, 10],
            "player_id": [1, 2],
            "type_id": [0, 0],
            "result_id": [1, 1],
            "bodypart_id": [0, 0],
            "time_seconds": [10.0, 20.0],
            "x": [5.0, 50.0],
            "y": [34.0, 34.0],
            "dx": [55.0, 20.0],
            "dy": [0.0, 6.0],
        }
    )
    if with_gk_role:
        df["gk_role"] = pd.Categorical(
            ["distribution", "shot_stopping"], categories=list(asp.utils._GK_ROLE_CATEGORIES)
        )
    return df


def _atomic_actions_full():
    """Atomic-SPADL actions aligned to the liveness 5-window geometry (x=start, dx=end-start), so the
    atomic tracking mirrors see the same pass/shot/goalkick/cross domains the standard surface does.
    For PURITY (unlike liveness) the values needn't be exercised -- the mirror just runs + copies."""
    a = make_actions()
    return pd.DataFrame(
        {
            "game_id": a["game_id"],
            "period_id": a["period_id"],
            "action_id": a["action_id"],
            "team_id": a["team_id"],
            "player_id": a["player_id"],
            "defending_gk_player_id": a["defending_gk_player_id"],
            "type_id": a["type_id"],
            "type_name": a["type_name"],
            "result_id": a["result_id"],
            "result_name": a["result_name"],
            "bodypart_id": a["bodypart_id"],
            "bodypart_name": a["bodypart_name"],
            "time_seconds": a["time_seconds"],
            "x": a["start_x"],
            "y": a["start_y"],
            "dx": a["end_x"] - a["start_x"],
            "dy": a["end_y"] - a["start_y"],
        }
    )


def _fresh_atomic_links():
    links, _report = tracking.link_actions_to_frames(_atomic_actions(with_gk_role=False), make_frames())
    return links


def _fresh_atomic_full_links():
    links, _report = tracking.link_actions_to_frames(_atomic_actions_full(), make_frames())
    return links


def _frames_velocity_unavailable():
    """make_frames + every row declaring kinematics structurally unavailable -> exercises
    add_ghost_gk's REFUSAL branch, which returns early and builds its output from `actions`."""
    f = make_frames()
    f["speed_source"] = "unavailable"
    return f


def _frames_with_ghost():
    """make_frames + precomputed ghost columns on GK rows -> exercises add_ghost_gk's precompute
    short-circuit (`if "ghost_gk_x" in frames.columns`), which ALIASES ``ghost_frames = frames`` (a real
    mutation-of-the-caller risk this variant guards)."""
    f = make_frames()
    gk = f["is_goalkeeper"].astype(bool) & ~f["is_ball"].astype(bool)
    f["ghost_gk_x"] = np.where(gk, 52.5, np.nan)
    f["ghost_gk_y"] = np.where(gk, 34.0, np.nan)
    return f


def _astd_inputs():
    return [_atomic_actions_full(), make_frames()]


def _axtf_inputs():
    return [_atomic_actions_full(), make_frames(), _fresh_xt()]


def _full_pitch_visible(actions) -> pd.DataFrame:
    """A full-pitch ``visible_area`` polygon table keyed on ``actions``' action_ids.

    The construction shared BYTE-IDENTICALLY by every ADR-077 companion purity variant: one
    full-pitch polygon per action. The companion path is the branch that reads the caller-supplied
    polygon ndarray, so ADR-033 registers a `with_visible_area` variant beside each no-visible_area
    default -- the array-reading branch is exactly where an in-place clip would leak into the
    caller's object.
    """
    poly = np.array([[0.0, 0.0], [105.0, 0.0], [105.0, 68.0], [0.0, 68.0]])
    return pd.DataFrame({"action_id": list(actions["action_id"]), "polygon": [poly] * len(actions)})


def _visible_area_inputs(with_polygon: bool):
    """Inputs for `add_visible_area_coverage`. TWO variants, per the ADR-033 contributor rule.

    The aggregator branches on whether an action has a polygon: the `observed` path reads the
    caller's `(N, 2)` array and clips it, the `no_polygon` path never touches it. A single-variant
    registration would leave the array-reading branch -- the only one that can mutate a caller's
    ndarray in place -- unexercised, which is exactly the shape ADR-033 was written for.
    """

    def build():
        actions = make_actions()
        polys = [np.array([[0.0, 0.0], [52.5, 0.0], [52.5, 68.0], [0.0, 68.0]])] * len(actions) if with_polygon else []
        visible = pd.DataFrame({"action_id": list(actions["action_id"]) if with_polygon else [], "polygon": polys})
        return [actions, visible]

    return build


# ---------------------------------------------------------------------------
# Scenes: a self-contained pair for one family's domain (the shared fixture does not exercise it)
# ---------------------------------------------------------------------------
def _elastic_sync_scene():
    """Domain-appropriate scene for ELASTIC-NW (the generic 5-window fixture lacks a clean
    pass-to-teammate chain, so its reception columns are 100%-null and its confidences barely
    vary). Same pattern as the other scenes. The ball rests at each of four team-1
    players in turn and hops between them at DIFFERENT speeds; players carry small y-offsets and
    the action times are misaligned by different amounts -- so both the start AND reception columns
    are live and non-constant (confidence/error vary across touches)."""
    xs = {"e0": 20.0, "e1": 45.0, "e2": 70.0, "e3": 90.0}
    # distinct |y - 34| per receiver so reception confidences (via s_PBD) differ, not just frames
    ys = {"e0": 34.0, "e1": 33.2, "e2": 35.1, "e3": 33.5}

    def ball_x(f: int) -> float:
        if f <= 10:
            return 20.0
        if f <= 18:  # e0 -> e1, fast
            return 20.0 + (45.0 - 20.0) * (f - 10) / 8.0
        if f <= 28:
            return 45.0
        if f <= 40:  # e1 -> e2, medium
            return 45.0 + (70.0 - 45.0) * (f - 28) / 12.0
        if f <= 48:
            return 70.0
        if f <= 62:  # e2 -> e3, slow
            return 70.0 + (90.0 - 70.0) * (f - 48) / 14.0
        return 90.0

    rows = []
    for f in range(71):
        t = f / 25.0
        rows.append(
            {
                "game_id": 1,
                "period_id": 1,
                "frame_id": f,
                "time_seconds": t,
                "player_id": None,
                "team_id": None,
                "x": ball_x(f),
                "y": 34.0,
                "z": float("nan"),
                "is_ball": True,
            }
        )
        for p, x in xs.items():
            rows.append(
                {
                    "game_id": 1,
                    "period_id": 1,
                    "frame_id": f,
                    "time_seconds": t,
                    "player_id": p,
                    "team_id": 1,
                    "x": x,
                    "y": ys[p],
                    "z": float("nan"),
                    "is_ball": False,
                }
            )
    frames = pd.DataFrame(rows)
    actions = pd.DataFrame(
        {
            "action_id": [0, 1, 2],
            "game_id": [1, 1, 1],
            "period_id": [1, 1, 1],
            # OFF the 25 fps frame grid by DIFFERENT amounts (not k/25) so the two reception
            # midpoints land at distinct offsets from their matched frames -> elastic_receive_error_
            # seconds varies. On-grid times (e.g. 0.36/1.20/1.88 == 9/30/47 frames) collapse both
            # receptions to one error value and the non-constant liveness check fails.
            "time_seconds": [0.34, 1.26, 1.82],
            "player_id": ["e0", "e1", "e2"],
            "team_id": [1, 1, 1],
            "type_id": [0, 0, 0],
            "type_name": ["pass"] * 3,
            "result_name": ["success"] * 3,
        }
    )
    return actions, frames


def _defensive_credit_scene():
    """Self-contained domain scene (P-6): the shared 5-window fixture never puts a defender within
    threshold of a shot, so no POSITIVE credit fires and defensive_credit_plus is constant-0. This
    scene has 3 shots + a failed pass, each with a nearby opponent + a distinct xG, so _plus/_minus/
    _net are all non-constant (kept local rather than mangling make_actions used by 30 aggregators)."""
    from silly_kicks.spadl import config as spadlconfig

    # (type, result, start_x, start_y, xg, on_target)  -- home team 10 attacks x=105
    specs = [
        ("shot", "fail", 95.0, 34.0, 0.2, False),  # pressure_on_missed_shot +0.2
        ("shot", "fail", 80.0, 40.0, 0.4, False),  # pressure_on_missed_shot +0.4 (differs -> _plus live)
        ("shot", "fail", 90.0, 30.0, 0.3, True),  # failed_pressure_shot_on_target -0.3 (_minus live)
        ("pass", "fail", 50.0, 34.0, np.nan, None),  # pressure_pass_fail +xt (another + value)
    ]
    arows, frows = [], []
    for i, (tn, rn, sx, sy, xg, ot) in enumerate(specs):
        arows.append(
            dict(
                game_id="gL",
                period_id=1,
                action_id=i,
                time_seconds=float(i * 10),
                team_id=10,
                player_id=100 + i,
                type_id=spadlconfig.actiontype_id[tn],
                result_id=spadlconfig.result_id[rn],
                bodypart_id=spadlconfig.bodypart_id["foot"],
                start_x=sx,
                start_y=sy,
                end_x=sx + 3.0,
                end_y=sy,
                xg=xg,
                shot_blocked=pd.NA,
                cross_blocked=pd.NA,
                shot_on_target_derived=ot,
            )
        )
        fc = dict(
            game_id="gL",
            period_id=1,
            frame_id=1000 + i,
            time_seconds=float(i * 10),
            vx=0.0,
            vy=0.0,
            is_goalkeeper=False,
            home_team_id=10,
            source_provider="test",
        )
        frows += [
            {
                **fc,
                "team_id": 20,
                "player_id": 900 + i,
                "x": sx + 1.0,
                "y": sy,
                "is_ball": False,
                "team_attacking_direction": "rtl",
            },
            {
                **fc,
                "team_id": 10,
                "player_id": 800 + i,
                "x": 52.0,
                "y": 34.0,
                "is_ball": False,
                "team_attacking_direction": "ltr",
            },
            {
                **fc,
                "team_id": np.nan,
                "player_id": np.nan,
                "x": sx,
                "y": sy,
                "is_ball": True,
                "team_attacking_direction": "ltr",
            },
        ]
    a = pd.DataFrame(arows)
    for c in ("shot_blocked", "cross_blocked", "shot_on_target_derived"):
        a[c] = pd.array(a[c].tolist(), dtype="boolean")
    frames = pd.DataFrame(frows)
    return a, frames


def _press_commitment_scene():
    """Self-contained domain scene (P-6, like _defensive_credit_scene): the shared 5-window fixture's
    presser holds a CONSTANT vx within each window, so its closing-speed slope is 0 everywhere and
    press_commitment would be live-but-constant (the informationally-dead failure mode). This scene
    has 2 actions whose pressing defender's slope DIFFERS (window A committing, window B containing),
    so press_commitment + closing_speed are live AND non-constant."""

    def _r(t, team, pid, x, y, vx, *, is_ball=False):
        return dict(
            game_id="gP", period_id=1, frame_id=round(t * 25), time_seconds=float(t),
            team_id=team, player_id=pid, x=float(x), y=float(y), vx=float(vx), vy=0.0,
            is_ball=is_ball, is_goalkeeper=False, speed_source="native", source_provider="test",
        )  # fmt: skip

    rows = []
    for t_a, vxs in ((10.0, (1.0, 2.0, 3.0)), (20.0, (3.0, 2.0, 1.0))):
        for k, off in enumerate((-0.4, -0.2, 0.0)):
            t = t_a + off
            rows += [
                _r(t, 10, 5, 95.0, 34.0, 0.0),  # actor (team 10)
                _r(t, 20, 20, 94.0, 34.0, vxs[k]),  # presser (team 20; axis = +x, v_close = vx)
                _r(t, np.nan, np.nan, 90.0, 34.0, 0.0, is_ball=True),
            ]
    frames = pd.DataFrame(rows)
    frames["player_id"] = frames["player_id"].astype("Int64")
    frames["team_id"] = frames["team_id"].astype("Int64")
    actions = pd.DataFrame(
        {
            "game_id": ["gP", "gP"],
            "action_id": [0, 1],
            "period_id": [1, 1],
            "time_seconds": [10.0, 20.0],
            "team_id": pd.Series([10, 10], dtype="int64"),
            "player_id": pd.Series([5, 5], dtype="int64"),
            "start_x": [95.0, 95.0],
            "start_y": [34.0, 34.0],
            "end_x": [100.0, 100.0],
            "end_y": [34.0, 34.0],
            "type_id": [0, 0],
            "type_name": ["pass", "pass"],
            "result_id": [1, 1],
            "result_name": ["success", "success"],
            "bodypart_id": [0, 0],
            "bodypart_name": ["foot", "foot"],
        }
    )
    return actions, frames


def _shot_goalmouth_scene():
    """TF-48 domain: the goalmouth-crossing family needs a POST-contact ball flight
    that straddles the goal plane (the shared 5-sample pre-window fixture ends at the
    action) plus GKs at both ends for the goal map and a ballistic z for the z-profile
    columns -- an OBSERVED on-target crossing makes every contract column live."""
    t_a = 60.0
    rows = []
    for i in range(-10, 34):  # 25 fps, t in [-0.4, +1.32] around the shot
        t = round(t_a + i / 25.0, 3)
        bt = max(t - t_a, 0.0)  # ball waits at the spot, then flies at 25 m/s
        bx, by = 85.0 + 25.0 * bt, 30.0 + 2.0 * bt
        rows.append(_frow(1, 5, True, 4.0, 34.0, t))
        rows.append(_frow(2, 6, True, 101.0, 34.0, t))
        ball = _frow(pd.NA, pd.NA, False, bx, by, t, is_ball=True)
        ball["x"] = bx  # un-clamped: the crossing needs samples BEYOND x=105
        ball["z"] = max(4.0 * bt - 4.905 * bt * bt, 0.0)
        rows.append(ball)
    frames = pd.DataFrame(rows)
    frames["player_id"] = frames["player_id"].astype("Int64")
    frames["team_id"] = frames["team_id"].astype("Int64")
    actions = pd.DataFrame(
        {
            "game_id": [1],
            "action_id": [0],
            "period_id": [1],
            "time_seconds": [t_a],
            "team_id": pd.Series([5], dtype="int64"),
            "player_id": pd.Series([10], dtype="int64"),
            "start_x": [85.0],
            "start_y": [30.0],
            "end_x": [105.0],
            "end_y": [34.0],
            "type_id": [11],
            "type_name": ["shot"],
            "result_id": [1],
            "result_name": ["success"],
            "bodypart_id": [0],
            "bodypart_name": ["foot"],
        }
    )
    return actions, frames


def _ball_contact_scene():
    """A trajectory with TWO resolvable contacts: a sharp turn at player 7 (dist 0 -> high
    confidence) and a dead-stop at player 9 held 1 m off the ball (dist ~1 -> lower confidence),
    so every float first_contact_* column is non-constant across the two actions.

    ADR-125: the frames declare measured ``z_source`` and the ball is lifted to an aerial height
    (2.0 m, within the 2.6 m playable ceiling) around contact A, so ``first_contact_is_aerial`` is
    exercised BOTH-sided -- True at the aerial turn, False at the ground dead-stop. z is neutral to
    detection (RDP / velocity breaks read x/y) and to attribution (``_attribute`` distance is 2-D)."""
    fps = 25.0
    dt = 1.0 / fps
    p_a, p_b = 7, 9
    ax, ay = 60.0, 34.0
    cbx, cby = 62.0, 48.0  # contact-B ball point; player 9 sits 1 m away at (63, 48)
    rows = []
    for fid in range(30):
        t = round(fid * dt, 3)
        if fid <= 10:
            bx, by = 50.0 + (ax - 50.0) * (fid / 10.0), 34.0
        elif fid <= 20:
            f = (fid - 10) / 10.0
            bx, by = ax + (cbx - ax) * f, ay + (cby - ay) * f
        else:
            # Interior stop, NOT a terminal dead-stop: the ball arrives fast at (cbx, cby) then drifts
            # slowly away (0.08 m/frame = 2 m/s). ADR-125's dedup collapses a trailing STATIC tail and
            # would drop a terminal dead-stop, so contact B must carry subsequent motion to survive as a
            # fast-in / slow-out velocity break (the documented "interior stops survive" behaviour).
            bx, by = cbx + 0.08 * (fid - 20), cby
        rows.append(_frow(pd.NA, pd.NA, False, bx, by, t, is_ball=True))
        rows.append(_frow(p_a, 5, False, ax, ay, t))
        rows.append(_frow(p_b, 6, False, 63.0, 48.0, t))
    frames = pd.DataFrame(rows)
    # ADR-125: declare measured z, and lift the ball to an aerial height around contact A (the fid~10
    # turn) so first_contact_is_aerial resolves both-sided (True at A, False at the ground dead-stop B).
    frames["z_source"] = "measured"
    frames.loc[frames["is_ball"] & frames["frame_id"].between(8, 12), "z"] = 2.0
    actions = pd.DataFrame(
        {
            "game_id": [1, 1],
            "action_id": [0, 1],
            "period_id": [1, 1],
            "time_seconds": [0.0, 0.44],
            "team_id": pd.Series([5, 6], dtype="int64"),
            "player_id": pd.Series([p_a, p_b], dtype="int64"),
            "start_x": [50.0, 62.0],
            "start_y": [34.0, 48.0],
            "end_x": [60.0, 62.0],
            "end_y": [34.0, 48.0],
            "type_id": [0, 0],
            "result_id": [1, 1],
            "bodypart_id": [0, 0],
        }
    )
    return actions, frames


def _varying_visible_area_inputs():
    """ADR-055. The polygons VARY per action, which the gate requires and the seam deserves.

    A single fixed polygon would make `visible_area_fraction` constant, and the non-constant half
    of this gate exists precisely to reject a column that is alive only in the "not all NaN"
    sense. Three widths -> three distinct fractions; the fourth action carries no polygon, so the
    NaN + `no_polygon` branch is exercised in the same run.
    """
    actions = _actions()
    widths = [26.25, 52.5, 78.75]
    polys, aids = [], []
    for i, aid in enumerate(actions["action_id"]):
        if i >= len(widths):
            break
        w = widths[i]
        polys.append(np.array([[0.0, 0.0], [w, 0.0], [w, 68.0], [0.0, 68.0]]))
        aids.append(aid)
    visible = pd.DataFrame({"action_id": aids, "polygon": polys})
    return [actions, visible]


# ---------------------------------------------------------------------------
# The id-dtype gate's inputs for add_das and add_defensive_credit
# ---------------------------------------------------------------------------
def _das_possession_from_frames(a, f):
    """add_das with its contract column supplied, IN THE SWEPT team-id dtype.

    ``team_in_possession`` is not a TRACKING_FRAMES_COLUMNS field (production derives it via
    ``derive_team_in_possession``), and this fixture's synthetic ball never resolves a carrier,
    so the shared frames carry none. Broadcasting the frames' OWN first team id keeps the
    possession value on whatever dtype the sweep is currently applying -- which is the whole
    point: the acting team's id must reconcile against a frame-derived team id across dtypes.

    Before ADR-043 narrowed the catch, add_das swallowed ``_validate_das_inputs``' missing-column
    ValueError and returned all-NaN columns, so this gate compared all-NaN to all-NaN and was
    VACUOUS for add_das. Supplying the column is what gives it teeth.
    """
    f = f.copy()
    f["team_in_possession"] = f["team_id"].dropna().iloc[0]
    return [a, f]


def _with_credit_columns(a, f):
    """add_defensive_credit with its xg/block/on-target contract columns supplied (P-2: no home_team_id).

    The defending/attacking split resolves acting-team-vs-frame-team ids across the swept dtypes,
    so the id-dtype gate has teeth for the ADR-019 id-compat path (ids_differ in the aggregate)."""
    a = a.copy()
    a["xg"] = 0.2
    a["shot_blocked"] = pd.array([pd.NA] * len(a), dtype="boolean")
    a["cross_blocked"] = pd.array([pd.NA] * len(a), dtype="boolean")
    a["shot_on_target_derived"] = pd.array([pd.NA] * len(a), dtype="boolean")  # present -> no TF-48 fallback
    return [a, f, _fresh_xt()]


_BALL_CONTACTS_ID_EXEMPT = (
    "Links each action to the ball-contact table by TIME WINDOW (period_id + time_seconds), never "
    "by an action-vs-frame player/team id, so this gate's permutation (which varies actions/frames/"
    "home_team_id dtypes) reaches no such comparison. Its only id-scalar is `first_contact_in_window`'s "
    "`period_id` -- a PERIOD NUMBER, not an entity id (classified NOT_INVARIANT in "
    "tests/invariants/test_public_id_scalar_registry.py). The emitted `first_contact_player_id` is an "
    "OUTPUT id column (excluded by `_is_id_col` from the value comparison), and detect_ball_contacts "
    "attributes contacts to frame player ids positionally within a frame (no caller-supplied id axis). "
    "Dtype-robustness of the contacts table itself is covered by tests/tracking/test_ball_contact.py."
)
_VISIBLE_AREA_ID_EXEMPT = (
    "Takes NO frames -- inspect.signature is (actions, *, visible_area, links) -- so there is no "
    "action-vs-frame id comparison for THIS gate's permutation (which varies actions/frames/"
    "home_team_id dtypes) to reach, and no home_team_id either. It does have an id join, and "
    "an earlier version of this note wrongly called it same-source: `action_id` arrives from "
    "THREE places -- the caller's `actions`, the provider port's `visible_area`, and `links` -- "
    "and a dtype skew between them silently reported `no_polygon` for every row (measured). "
    "That is fixed (the join canonicalizes) and covered by its OWN gate, "
    "tests/tracking/test_visibility.py::test_the_action_id_JOIN_is_dtype_invariant, which "
    "permutes the join dtypes directly -- the axis this gate does not have."
)


# ---------------------------------------------------------------------------
# The catalogue
# ---------------------------------------------------------------------------
def _pair(a, f):
    return [a, f]


def _with_xt(a, f):
    return [a, f, _fresh_xt()]


def _with_links(a, f):
    return [a, f, _fresh_links()]


def _with_pointers(a, f):
    return [a, tracking.link_actions_to_frames(a, f)[0]]


def _legacy(inputs):
    """Legacy pointers lack action_row/action_fingerprint, so add_sync_score takes its action_id branch."""
    return [inputs[0], inputs[1].drop(columns=["action_row", "action_fingerprint"])]


def _atomic_pointers(a, f):
    return [_atomic_actions(with_gk_role=False), _fresh_atomic_links()]


def _possession(a, f):
    return [a, _fresh_frames_with_possession()]


def _start_time(a, f):
    return [a.rename(columns={"time_seconds": "start_time"}), f]


def _atomic_credit(a, f):
    return _with_credit_columns(_atomic_actions_full(), f)


def _keeper_map(a, f):
    """Each team's own keeper (the fixture's team 5 keeps with player 1, team 6 with player 2)."""
    from silly_kicks.id_compat import canonical_id

    keepers = {5: 1, 6: 2}
    key = (canonical_id(1), 1)
    return [
        a,
        {
            (*key, canonical_id(t)): keeper_identity.KeeperIdentity(gk_id=gk, source="roster", conflict=False)
            for t, gk in keepers.items()
        },
    ]


def _own(build):
    """Inputs that a case builds from scratch (a purity variant with its own fixture)."""
    return lambda _a, _f: build()


def _plus_visible(inputs):
    """Append a full-pitch ``visible_area`` polygon table keyed on the actions (the ADR-077 companion input)."""
    return [*inputs, _full_pitch_visible(inputs[0])]


@dataclass(frozen=True)
class Case:
    """One call. ``inputs(actions, frames)`` returns NEW objects at each call (purity snapshots them);
    ``call(inputs, home_team_id)`` makes the call. ``ref`` is the input that liveness compares the output
    columns with. ``variant`` is the purity variant name; an id-dtype method variant sets ``id_variant``
    and is named ``name[id_variant]``."""

    name: str
    call: Callable[[list, object], pd.DataFrame]
    inputs: Callable[[pd.DataFrame, pd.DataFrame], list] = _pair
    gates: frozenset[str] = frozenset({LIVENESS, PURITY, ID_DTYPE, NAN})
    variant: str = "default"
    pkg: str = "tracking"
    scene: Callable[[], tuple[pd.DataFrame, pd.DataFrame]] | None = None
    scene_gates: frozenset[str] = frozenset({LIVENESS})
    ref: int = 0
    id_variant: str | None = None


# Calls. `fn(actions, frames, ...)`; the inputs after the pair go to the keywords `names`, in order, so one call
# serves every variant of a function. The id-dtype gate passes home_team_id to every call, and a call that takes
# none ignores it: some never had it (teams resolve from the id COLUMNS), and ADR-051 D3 removed it from others,
# which now resolve direction from the same permuted `frames` -- so it stays on the gate's axis.
def _k(fn, *names, **kw):
    return lambda i, h: fn(i[0], i[1], **dict(zip(names, i[2:], strict=False)), **kw)


def _kh(fn, *names, **kw):
    return lambda i, h: fn(i[0], i[1], home_team_id=h, **dict(zip(names, i[2:], strict=False)), **kw)


# Positional xt, no home_team_id. `goal_map` is left None on purpose: the function builds it from the same
# `frames` that the id-dtype gate permutes, which is the production default path (ADR-055), so the map is on
# the gate's axis and a mis-resolution is caught. add_player_influence takes no map and resolves direction
# through `acting_team_attacks_rtl`, whose merge on `frames` is itself an id-dtype join.
def _kx(fn, *names, **kw):
    return lambda i, h: fn(i[0], i[1], i[2], **dict(zip(names, i[3:], strict=False)), **kw)


def _coverage(i, h):
    return F.add_visible_area_coverage(i[0], visible_area=i[1])


def _gs_player_ids(i, h):
    return tracking.add_gradientsports_player_ids(i[0], i[1], home_team_id=h, away_team_id=6)[0]


_L, _P, _I, _N = frozenset({LIVENESS}), frozenset({PURITY}), frozenset({ID_DTYPE}), frozenset({NAN})
_LP, _PI, _LPI = _L | _P, _P | _I, _L | _P | _I
_AT = "atomic.tracking"


def _p(name, variant, call, inputs=_pair, pkg="tracking"):
    """A purity-only variant."""
    return Case(name, call, inputs, gates=_P, variant=variant, pkg=pkg)


def _va(name, call, base=_pair, pkg="tracking"):
    """ADR-077/ADR-033: the `with_visible_area` purity variant runs the companion path, the only one that reads a
    caller-supplied polygon ndarray -- exactly where an in-place clip would leak into the caller's object."""
    return _p(name, "with_visible_area", call, lambda a, f: _plus_visible(base(a, f)), pkg)


def _a(name, variant, call, inputs):
    """An atomic tracking purity variant."""
    return _p(name, variant, call, inputs, _AT)


def _method(name, call, id_variant):
    """An id-dtype method variant, named ``name[id_variant]``."""
    return Case(name, call, gates=_I, id_variant=id_variant)


_CREDIT = _k(F.add_defensive_credit, "xt", "visible_area", xg_column="xg")
_ATOMIC_CREDIT = _k(atf.add_defensive_credit, "xt", "visible_area", xg_column="xg")
_PACKING_PARAMS = tracking.PackingParams(include_gk=True, back_line_n=3)  # frozen: one shared object is safe
_ASTD, _AXTF = _own(_astd_inputs), _own(_axtf_inputs)

CASES: tuple[Case, ...] = (
    Case("add_action_context", _k(F.add_action_context, "visible_area"), variant="no_visible_area"),
    _va("add_action_context", _k(F.add_action_context, "visible_area")),
    Case("add_actor_pre_window", _k(F.add_actor_pre_window)),
    # Branches on the action time base (time_seconds vs start_time), so a purity variant per branch.
    Case(
        "add_ball_contacts", _k(F.add_ball_contacts), gates=_LP | _N, variant="time_seconds", scene=_ball_contact_scene
    ),
    _p("add_ball_contacts", "start_time", _k(F.add_ball_contacts), _start_time),
    # detailed=True is REQUIRED for liveness, not incidental: `max_single_defender_player_id` is gated to the
    # exact path (the cheap path's argmax measured 0.157 agreement, so it never names anyone), and under the
    # default `detailed=False` that column is 100% NA -- which liveness correctly rejects.
    Case("add_cover_shadows", _kx(F.add_cover_shadows, detailed=True), _with_xt, gates=_L),
    Case("add_cover_shadows", _kx(F.add_cover_shadows), _with_xt, gates=_PI | _N),
    # add_das branches on `links is not None and "frame_id" in links.columns`: a purity variant per branch.
    # Liveness and purity derive the possession input from the inferred carrier; the id-dtype gate broadcasts
    # the frames' first team id (`_das_possession_from_frames`).
    Case("add_das", _k(F.add_das, "links"), _possession, gates=_LP, variant="internal_link"),
    _p("add_das", "supplied_links", _k(F.add_das, "links"), lambda a, f: [*_possession(a, f), _fresh_links()]),
    Case("add_das", _k(F.add_das), _das_possession_from_frames, gates=_I | _N),
    Case("add_defensive_credit", _CREDIT, _with_xt, gates=_L, scene=_defensive_credit_scene),
    Case("add_defensive_credit", _CREDIT, _with_credit_columns, gates=_PI | _N, variant="no_visible_area"),
    _va("add_defensive_credit", _CREDIT, _with_credit_columns),
    Case("add_defensive_line", _k(F.add_defensive_line, "visible_area", n=4), variant="no_visible_area"),
    _va("add_defensive_line", _k(F.add_defensive_line, "visible_area", n=4)),
    Case("add_elastic_sync", _k(F.add_elastic_sync), scene=_elastic_sync_scene),
    # add_ghost_gk branches on `"ghost_gk_x" in frames.columns` (a precompute short-circuit that ALIASES
    # `frames`), and `refused` is a third branch: frames that declare velocity unavailable return early,
    # building the output from `actions` directly -- where purity matters most.
    Case("add_ghost_gk", _kh(F.add_ghost_gk), variant="compute"),
    _p("add_ghost_gk", "precomputed", _kh(F.add_ghost_gk), lambda a, f: [a, _frames_with_ghost()]),
    _p("add_ghost_gk", "refused", _kh(F.add_ghost_gk), lambda a, f: [a, _frames_velocity_unavailable()]),
    Case("add_gk_influence", _kx(F.add_gk_influence), _with_xt),
    Case("add_gradientsports_player_ids", _gs_player_ids, _own(lambda: list(_gs_jersey_inputs())), gates=_LP),
    Case("add_line_break", _k(F.add_line_break)),
    # ADR-033 requires both branches of the xt=/epv_grid= input mode (ADR-041): the synthetic default and the
    # injected xT build the EPV grid differently and write a different provenance label.
    Case("add_obso", _k(F.add_obso, "xt"), gates=_LPI),
    Case("add_obso", _k(F.add_obso, "xt"), _with_xt, gates=_P | _N, variant="xt_supplied"),
    Case("add_off_ball_context", _k(F.add_off_ball_context)),
    # TF-35 (ADR-042): liveness's on-domain rows are actions 0 (pass -> receiver 11) and 4 (cross -> receiver 12);
    # both windows carry two sprinters, so run_value_target and the disruptive columns are live and differ. The
    # internal-link and caller-supplied-links branches take different paths through the provenance merge, and
    # the cache is a mutable object the helper must not corrupt.
    Case("add_off_ball_run_values", _kx(F.add_off_ball_run_values), _with_xt, variant="internal_link"),
    _p(
        "add_off_ball_run_values",
        "supplied_links_and_cache",
        _kx(F.add_off_ball_run_values, "links", "pitch_control_cache"),
        lambda a, f: [a, f, _fresh_xt(), _fresh_links(), PitchControlCache()],
    ),
    Case("add_off_ball_runs", _kh(F.add_off_ball_runs)),
    # TF-49: on the liveness fixture the goalkick window makes 5 (receiver 10, secured), the cross window 3 (side
    # band), the pass window an honest 0. add_packing branches on params.require_secured (its own kernel
    # columns), so a non-default-params purity variant pins the params path.
    Case("add_packing", _k(F.add_packing, "visible_area"), variant="defaults"),
    _p("add_packing", "nondefault_params", _k(F.add_packing, params=_PACKING_PARAMS)),
    _va("add_packing", _k(F.add_packing, "visible_area")),
    Case("add_pausa", _k(F.add_pausa, "xt"), gates=_LPI),
    Case("add_pausa", _k(F.add_pausa, "xt"), _with_xt, gates=_P | _N, variant="xt_supplied"),
    Case("add_pitch_control", _k(F.add_pitch_control)),
    Case("add_player_influence", _kx(F.add_player_influence, "visible_area"), _with_xt, variant="no_visible_area"),
    _va("add_player_influence", _kx(F.add_player_influence, "visible_area"), _with_xt),
    Case("add_pre_shot_gk_angle", lambda i, h: F.add_pre_shot_gk_angle(i[0], frames=i[1])),
    Case("add_pre_shot_gk_position", _k(F.add_pre_shot_gk_position)),
    Case("add_press_commitment", _k(F.add_press_commitment), scene=_press_commitment_scene),
    Case("add_pressure_on_actor", _k(F.add_pressure_on_actor, "visible_area"), variant="no_visible_area"),
    _va("add_pressure_on_actor", _k(F.add_pressure_on_actor, "visible_area")),
    # add_shape_graph / add_xcross_attempt / add_xshot_occurrence share the links-optimization branch
    # `links is not None and "frame_id" in links.columns`: a supplied-links variant confirms that they do not
    # mutate caller-supplied links.
    Case("add_shape_graph", _k(F.add_shape_graph, "links"), variant="internal_link"),
    _p("add_shape_graph", "supplied_links", _k(F.add_shape_graph, "links"), _with_links),
    Case("add_shot_goalmouth", _k(F.add_shot_goalmouth), scene=_shot_goalmouth_scene, scene_gates=_LP),
    Case("add_space_creation", _kh(F.add_space_creation, "xt", "visible_area"), gates=_LP | _N),
    Case("add_space_creation", _k(F.add_space_creation), gates=_I),
    _p("add_space_creation", "xt_supplied", _kh(F.add_space_creation, "xt", "visible_area"), _with_xt),
    _va("add_space_creation", _kh(F.add_space_creation, "xt", "visible_area"), _with_xt),
    Case("add_structural_pass", _k(F.add_structural_pass)),
    # Current pointers join by action_row; legacy pointers (no action_row) take the action_id branch. Liveness
    # compares the output with the links (ref=1).
    Case("add_sync_score", _k(tracking.add_sync_score), _with_pointers, gates=_LP | _N, variant="current_links", ref=1),
    _p("add_sync_score", "legacy_links", _k(tracking.add_sync_score), lambda a, f: _legacy(_with_pointers(a, f))),
    Case("add_team_shape", _k(F.add_team_shape, "visible_area"), variant="no_visible_area"),
    _va("add_team_shape", _k(F.add_team_shape, "visible_area")),
    Case("add_visible_area_coverage", _coverage, _own(_varying_visible_area_inputs), gates=_L),
    _p("add_visible_area_coverage", "polygon_present", _coverage, _own(_visible_area_inputs(True))),
    _p("add_visible_area_coverage", "polygon_absent", _coverage, _own(_visible_area_inputs(False))),
    Case("add_visible_area_coverage", _coverage, lambda a, f: [a, _full_pitch_visible(a)], gates=_N),
    Case(
        "add_defending_gk_player_id", lambda i, h: keeper_identity.add_defending_gk_player_id(*i), _keeper_map, gates=_N
    ),
    Case("add_xcross_attempt", _kh(tracking.add_xcross_attempt, "links"), gates=_P | _N, variant="internal_link"),
    # liveness: the refit recipe (the mask on) on detection-aware frames with undetected players, so the masked-position
    # count is live (refit 4.144.0)
    Case("add_xcross_attempt", _xcross_refit_call, gates=_L, scene=_masked_scene),
    _p("add_xcross_attempt", "supplied_links", _kh(tracking.add_xcross_attempt, "links"), _with_links),
    Case("add_xshot_occurrence", _kh(tracking.add_xshot_occurrence, "links"), gates=_P | _N, variant="internal_link"),
    Case("add_xshot_occurrence", _xshot_refit_call, gates=_L, scene=_masked_scene),
    _p("add_xshot_occurrence", "supplied_links", _kh(tracking.add_xshot_occurrence, "links"), _with_links),
    # Id-dtype method variants. Default arguments alone never sweep a method-dispatched branch, and the ADR-027
    # defect lived in the Ward branch of `add_line_break` (a raw `t != action_team`) -- the behavioural NaN-safety
    # gate caught it, this gate did not. The meta-assertion strips `[variant]`, so a variant never substitutes
    # for its base.
    _method("add_line_break", _k(F.add_line_break, method="ward"), "ward"),
    _method("add_pitch_control", _k(F.add_pitch_control, method="voronoi"), "voronoi"),
    _method("add_pitch_control", _k(F.add_pitch_control, method="fernandez_bornn"), "fernandez_bornn"),
    _method("add_pressure_on_actor", _k(F.add_pressure_on_actor, methods=("bekkers_pi",)), "bekkers_pi"),
    _method("add_pressure_on_actor", _k(F.add_pressure_on_actor, methods=("link_zones",)), "link_zones"),
    # ---- atomic.tracking: purity only (add_sync_score at the package level; the feature mirrors) ----
    _a("add_sync_score", "current_links", _k(atr.add_sync_score), _atomic_pointers),
    _a("add_sync_score", "legacy_links", _k(atr.add_sync_score), lambda a, f: _legacy(_atomic_pointers(a, f))),
    *(
        _a(fn.__name__, "default", _k(fn), _ASTD)
        for fn in (
            atf.add_action_context,
            atf.add_actor_pre_window,
            atf.add_packing,
            atf.add_pitch_control,
            atf.add_pre_shot_gk_position,
            atf.add_press_commitment,
            atf.add_pressure_on_actor,
            atf.add_shot_goalmouth,
            atf.add_structural_pass,
        )
    ),
    *(
        _a(fn.__name__, "default", _kx(fn), _AXTF)
        for fn in (atf.add_cover_shadows, atf.add_gk_influence, atf.add_off_ball_run_values, atf.add_player_influence)
    ),
    _a("add_defensive_credit", "no_visible_area", _ATOMIC_CREDIT, _atomic_credit),
    _va("add_defensive_credit", _ATOMIC_CREDIT, _atomic_credit, _AT),
    _a("add_ghost_gk", "compute", _kh(atf.add_ghost_gk), _ASTD),
    _a(
        "add_ghost_gk",
        "precomputed",
        _kh(atf.add_ghost_gk),
        lambda a, f: [_atomic_actions_full(), _frames_with_ghost()],
    ),
    _a("add_pre_shot_gk_angle", "default", lambda i, h: atf.add_pre_shot_gk_angle(i[0], frames=i[1]), _ASTD),
    *(
        c
        for fn in (atf.add_xcross_attempt, atf.add_xshot_occurrence)
        for c in (
            _a(fn.__name__, "internal_link", _kh(fn, "links"), _ASTD),
            _a(
                fn.__name__,
                "supplied_links",
                _kh(fn, "links"),
                _own(lambda: [_atomic_actions_full(), make_frames(), _fresh_atomic_full_links()]),
            ),
        )
    ),
    # the library xG (silly_kicks.xg): liveness on the shot-context call shape (purity holds its three call shapes in
    # tests/test_add_star_purity.py, under the `xg:` prefix)
    Case("add_xg", _xg_call, lambda a, f: list(_xg_scene_inputs()), gates=_L, pkg="xg"),
)


# Why the id-dtype gate does not sweep these catalogued functions (its NON_LINKED_AGGREGATORS reasons).
ID_DTYPE_EXEMPT: dict[str, str] = {
    "add_ball_contacts": _BALL_CONTACTS_ID_EXEMPT,
    "add_visible_area_coverage": _VISIBLE_AREA_ID_EXEMPT,
}


# ---------------------------------------------------------------------------
# The views that the gates read
# ---------------------------------------------------------------------------
def _pair_for(case: Case, gate: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    return case.scene() if case.scene is not None and gate in case.scene_gates else (make_actions(), make_frames())


def _liveness_run(case: Case) -> tuple[pd.DataFrame, pd.DataFrame]:
    inputs = case.inputs(*_pair_for(case, LIVENESS))
    return inputs[case.ref], case.call(inputs, _HOME)


def liveness_entries() -> dict[str, Callable[[], tuple[pd.DataFrame, pd.DataFrame]]]:
    """``name -> runner()``; the runner returns ``(reference input, output)``."""
    cases = [c for c in CASES if LIVENESS in c.gates]
    entries = {c.name: functools.partial(_liveness_run, c) for c in cases}
    assert len(entries) == len(cases), "liveness runs ONE case per function"
    return entries


def purity_entries() -> dict[str, list[tuple]]:
    """``"<pkg>:<name>" -> [(variant, build_inputs, invoke)]``; ``build_inputs()`` builds NEW objects."""
    entries: dict[str, list[tuple]] = {}
    for c in (c for c in CASES if PURITY in c.gates):
        build, invoke = (lambda c=c: c.inputs(*_pair_for(c, PURITY))), (lambda inputs, c=c: c.call(inputs, _HOME))
        entries.setdefault(f"{c.pkg}:{c.name}", []).append((c.variant, build, invoke))
    return entries


def nan_entries() -> dict[str, Callable[[pd.DataFrame, pd.DataFrame], pd.DataFrame]]:
    """``name -> run(actions, frames)``: the NaN-safety gate's ONE call per function, on its own laced pair."""
    cases = [c for c in CASES if NAN in c.gates]
    entries = {c.name: functools.partial(_nan_run, c) for c in cases}
    assert len(entries) == len(cases), "the NaN gate runs ONE case per function"
    return entries


def _nan_run(case: Case, actions: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
    return case.call(case.inputs(actions, frames), _HOME)


def id_dtype_aggregators() -> list[Callable[..., pd.DataFrame]]:
    """Callables ``(actions, frames, home_team_id)``, each named ``name`` or ``name[id_variant]``."""

    def aggregator(case: Case):
        def agg(a, f, home_team_id):
            return case.call(case.inputs(a, f), home_team_id)

        agg.__name__ = f"{case.name}[{case.id_variant}]" if case.id_variant else case.name
        return agg

    return [aggregator(c) for c in CASES if ID_DTYPE in c.gates]
