"""Restart-coordinate geometry resolution (ADR-025 general restart enrichment).

Derives a restart's origin/destination (goal-kick, penalty, corner, throw-in) when the SPADL event
omits them (real GS data: ~67% NaN goal-kick origin), WITHOUT mutating the shared ``actions`` frame.
Conditional origin in confidence order (native -> tracking -> rule-point prior); destination native
-> next-event -> tracking-ball -> unresolved. Emits per-row source + continuous confidence. Consumed
by ``spadl.add_restart_coordinates``. See NOTICE.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from silly_kicks.id_compat import ids_match
from silly_kicks.spadl import config as spadlconfig

from ._link_identity import LinkedFrameRows, game_keys, has_game_key, require_links_bound

_GOALKICK = spadlconfig.actiontype_id["goalkick"]
_GOAL_AREA_DEPTH = 16.5  # m from own goal line; tracking-GK beyond this is "off position" (measured 48%)
_RULE_POINT = (5.5, 34.0)  # 6-yard-box centre, LTR
# Effective tiers are 3 (native / in-area-tracking-GK / rule-point): the "empirical median" and
# "rule point" are not data-distinguishable, so they collapse to one positional prior.
_CONF = {"native": 1.0, "tracking_gk": 0.7, "goalkick_prior": 0.2, "unresolved": 0.0}

# --- General restart-coordinate enrichment (spec 2026-06-10-general-restart-coordinate-enrichment) ---
_PENALTY = spadlconfig.actiontype_id["shot_penalty"]
_THROW_IN = spadlconfig.actiontype_id["throw_in"]
_CORNER_TYPES = (spadlconfig.actiontype_id["corner_crossed"], spadlconfig.actiontype_id["corner_short"])
_RESTART_PRIOR_TYPES = (_GOALKICK, _PENALTY, _THROW_IN, *_CORNER_TYPES)  # types that get a rule-point

_PENALTY_SPOT = (spadlconfig.field_length - 11.0, spadlconfig.field_width / 2.0)  # (94.0, 34.0) LTR
_CORNER_X = spadlconfig.field_length  # 105.0 (opponent goal line)
_TOUCHLINE_LO, _TOUCHLINE_HI = 0.0, spadlconfig.field_width  # 0.0 / 68.0
_MID_Y = spadlconfig.field_width / 2.0  # 34.0 (side split)

# Per-type restart-prior confidence (generic source label is always "restart_prior"; confidence varies
# by type). goalkick 0.2 is FROZEN (parity). Others provisional (spec section 4.4).
_PRIOR_CONF = {_GOALKICK: 0.2, _PENALTY: 0.5, _THROW_IN: 0.3, _CORNER_TYPES[0]: 0.4, _CORNER_TYPES[1]: 0.4}
_CONF_TRACKING_BALL = 0.8  # origin
_CONF_TRACKING_BALL_DEST = 0.5  # dest (provisional; spec section 9 may drop)
_CONF_NEXT_EVENT = 0.6
_CONF_TRACKING_GK = 0.7  # FROZEN (goalkick parity)

# Tripwire regions (LTR; imputed origin coords only). Tolerances provisional (spec section 6).
_TRIPWIRE = {
    "goalkick": lambda x, y: x <= _GOAL_AREA_DEPTH,
    "penalty": lambda x, y: abs(x - _PENALTY_SPOT[0]) <= 3.0 and abs(y - _PENALTY_SPOT[1]) <= 3.0,
    "corner": lambda x, y: x >= 100.0 and (y <= 5.0 or y >= 63.0),
    "throw_in": lambda x, y: y <= 3.0 or y >= 65.0,
}


def _next_event_start(actions: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Next row's start coords (the receiver location), positionally, re-projected into the ANCHOR
    action's frame. NaN'd across a (game_id, period_id) boundary (a period-/match-final goalkick must
    NOT take the next period's first action as its destination -> falls to dest_source
    'unresolved').

    ADR-028 / ADR-051, fixed 4.71.0: SPADL is per-ACTING-team LTR, so when the next action belongs to
    the OTHER team its ``start_x``/``start_y`` describe the same physical point in the opposite
    convention -- a 180 degree point reflection away. Borrowing it verbatim put the anchor's
    destination at the wrong end of the pitch (measured: a shared point the opponent records as
    ``(45.0, 20.0)`` is ``(60.0, 48.0)`` in the anchor's own frame). This is an ACTION-vs-ACTION
    mismatch, not the frame-vs-action class the mirror registry covers, so no gate here can see it --
    it is guarded by dedicated tests instead.

    An UNATTESTED team id never decides (ADR-027 / the ADR-036 ``retains()`` rule): if either side's
    ``team_id`` is NA the reflection is not applied, because "cannot tell" must not silently become
    "reflect". Those rows keep the pre-4.71.0 value.
    """
    nx = actions["start_x"].shift(-1).to_numpy(float)
    ny = actions["start_y"].shift(-1).to_numpy(float)
    same = np.ones(len(actions), dtype=bool)
    for col in ("game_id", "period_id"):
        if col in actions.columns:
            same &= actions[col].to_numpy() == actions[col].shift(-1).to_numpy()

    if "team_id" in actions.columns:
        from silly_kicks.id_compat import ids_differ

        from ._action_orientation import FIELD_LENGTH, FIELD_WIDTH

        # ids_differ is NA-safe-both-present: it is False whenever either side is NA, which is
        # exactly the "unattested never decides" behaviour we want here.
        cross_team = ids_differ(actions["team_id"], actions["team_id"].shift(-1)).to_numpy(dtype=bool)
        nx = np.where(cross_team, FIELD_LENGTH - nx, nx)
        ny = np.where(cross_team, FIELD_WIDTH - ny, ny)

    nx = np.where(same, nx, np.nan)
    ny = np.where(same, ny, np.nan)
    return nx, ny


def _resolve_flip(actions: pd.DataFrame, frames: pd.DataFrame, flip: np.ndarray | None) -> np.ndarray:
    """ADR-028 per-action re-projection flags, computed once and reused.

    ``acting_team_attacks_rtl`` runs a full-frames mask + groupby + dtype-aligned merge, and it also
    emits :class:`OrientationUnresolvedWarning` when nothing resolves. Recomputing it per helper
    therefore costs both time AND duplicate warnings, so ``resolve_restart_geometry`` computes it
    once and threads it -- the same shape as this package's ``links=`` pre-linking optimisation.
    ``flip=None`` keeps every direct caller (and every existing test) working unchanged.

    Returns an OBJECT array of ``True`` / ``False`` / ``pd.NA``, not a bool array: since 4.80.0
    an action whose direction the frames do not resolve is ``<NA>``, and every consumer below
    skips such a row so the tracking tier simply does not fire for it -- falling through to the
    rule-based prior with the fallback recorded in the ``*_coord_source`` provenance column.
    A bool array cannot carry the third state, and filling it with False would re-project
    nothing while claiming a tracking-derived coordinate.
    """
    if flip is not None:
        return flip
    from ._action_orientation import acting_team_attacks_rtl

    return acting_team_attacks_rtl(actions, frames).to_numpy(dtype=object)


def _tracking_gk_xy(
    actions: pd.DataFrame,
    frames: pd.DataFrame,
    links: pd.DataFrame | None,
    *,
    flip: np.ndarray | None = None,
) -> np.ndarray:
    """Acting-team GK position at each goal-kick's linked frame, CLAMPED to the goal area
    (x <= _GOAL_AREA_DEPTH in LTR own-half coords); NaN where unavailable or off-position."""
    from ._action_orientation import FIELD_LENGTH, FIELD_WIDTH
    from ._kernels import resolve_frame_ids_by_position
    from ._provider_visibility import detection_aware_provider

    n = len(actions)
    res = np.full((n, 2), np.nan, dtype=float)
    fid = resolve_frame_ids_by_position(actions, frames, links=links)
    # the frame of the action's OWN game and period (W9.4): frame_id alone repeats across periods and games
    frame_rows = LinkedFrameRows(actions, frames)
    team_ids = actions["team_id"].to_numpy()
    # ADR-028 per-action re-projection flag (True => acting team attacks RTL in the frames => the
    # frame-sampled GK position must be point-reflected to land in action-LTR). Mirrors the sibling
    # `_tracking_gk_xy_detected`, which has always done this.
    flip = _resolve_flip(actions, frames, flip)
    # TF-64 detection-gate: this is the DEFAULT (non-distrust) goal-kick-origin path that
    # add_restart_coordinates (ADR-025) uses -- it reads the acting keeper's FRAME position, so on a
    # detection-aware provider (SkillCorner) an undetected keeper must honest-NaN (fall through to the
    # rule-based prior) rather than impute the origin from an ~80%-extrapolated position (E7, ADR-109).
    # Non-detection-aware providers: prov is None -> byte-identical.
    prov = detection_aware_provider(frames)
    for i in range(n):
        if not np.isfinite(fid[i]):
            continue
        fr = frame_rows.get(i, fid[i])
        if fr.empty:
            continue
        gk = fr[
            fr["is_goalkeeper"].astype(bool) & (~fr["is_ball"].astype(bool)) & ids_match(fr["team_id"], team_ids[i])
        ]
        if gk.empty:
            continue
        if prov is not None and not bool(_truthy_bool(gk["visibility"]).any()):
            continue  # detection-aware + undetected keeper -> honest-NaN (falls to the rule prior)
        gx, gy = float(gk.iloc[0]["x"]), float(gk.iloc[0]["y"])
        if pd.isna(flip[i]):
            # Direction unresolved -> skip, exactly as a missing frame or absent keeper
            # does. The row falls through to the rule-based prior and records that in
            # its *_coord_source, rather than claiming a tracking coordinate that was
            # never re-projected.
            continue
        if flip[i]:  # ADR-028: frame home-LTR -> action-LTR for away-team actions
            gx, gy = FIELD_LENGTH - gx, FIELD_WIDTH - gy
        # The clamp MUST follow the re-projection: it is an own-half predicate in action-LTR coords.
        # Applied to a raw away-team frame x it rejects a correctly-placed keeper (action-LTR x=5 is
        # frame x=100), so RC2 lost the whole tracking tier for away goal kicks rather than emitting
        # a visibly wrong coordinate.
        if gx <= _GOAL_AREA_DEPTH:  # clamp: off-position GK falls through to the rule point
            res[i] = (gx, gy)
    return res


def _tracking_gk_xy_detected(
    actions: pd.DataFrame,
    frames: pd.DataFrame,
    links: pd.DataFrame | None,
    *,
    window_s: float = 1.0,
    clamp_goal_area: bool,
    flip: np.ndarray | None = None,
) -> np.ndarray:
    """Acting-team GK position resolved from a real broadcast detection within +/- ``window_s`` of
    each action's linked frame (CR 2026-06-30 S3). 'Detected' = the GK's OWN frame row has
    ``visibility`` truthy (coerced via :func:`_truthy_bool`; never interpolation). Picks
    nearest-in-time, ties -> at-or-before (origin wants the pre-release keeper position).
    The detected position is sampled in the FRAME convention (``convert_to_frames`` is
    home-attacks-right) and **re-projected to action-LTR** (ADR-028) before the clamp/return, since
    a GK-distribution origin is consumed in the acting-team-LTR frame -- the two agree for home
    actions and are a 180-degree point reflection apart for away actions. Without this, away-team
    origins land at the wrong end of the pitch. ``clamp_goal_area`` then requires the (re-projected,
    action-LTR) x <= ``_GOAL_AREA_DEPTH`` (goal-kick semantics) else NaN.

    The window is centred on the action's OWN ``time_seconds`` (ADR-017: actions and frames share the
    period-relative clock), so resolution does NOT depend on the linker finding an anchor frame -- a GK
    distribution whose exact frame falls just outside the link tolerance still resolves from a visible
    detection within +/- ``window_s``."""
    from silly_kicks.id_compat import ids_match

    from ._action_orientation import FIELD_LENGTH, FIELD_WIDTH

    n = len(actions)
    res = np.full((n, 2), np.nan, dtype=float)
    if "time_seconds" not in actions.columns:
        return res  # no action clock -> cannot window (honest NaN; caller falls through)

    # Restrict to DETECTED (visible) acting-team GK rows for the per-(game,period) window search.
    gk = frames[
        frames["is_goalkeeper"].astype(bool) & (~frames["is_ball"].astype(bool)) & _truthy_bool(frames["visibility"])
    ].copy()
    if gk.empty:
        return res

    # ADR-028 per-action re-projection flag (True => acting team attacks RTL in the frames => the
    # frame-sampled GK position must be point-reflected to land in action-LTR).
    flip = _resolve_flip(actions, frames, flip)
    team_ids = actions["team_id"].to_numpy()
    act_t = actions["time_seconds"].to_numpy(float)
    act_period = actions["period_id"].to_numpy() if "period_id" in actions.columns else np.zeros(n)
    gk_t = gk["time_seconds"].to_numpy(float)
    gk_period = gk["period_id"].to_numpy() if "period_id" in gk.columns else np.zeros(len(gk))
    # the window searches the action's OWN game (W9.4); without a game key the call is one game
    same_game = has_game_key(actions, gk)
    act_game = game_keys(actions["game_id"]) if same_game else None
    gk_game = game_keys(gk["game_id"]) if same_game else None

    for i in range(n):
        t0 = act_t[i]
        if not np.isfinite(t0):
            continue
        sel = (
            ids_match(gk["team_id"], team_ids[i]).to_numpy()
            & (gk_period == act_period[i])
            & (np.abs(gk_t - t0) <= window_s)
        )
        if gk_game is not None and act_game is not None:
            sel &= gk_game == act_game[i]
        if not sel.any():
            continue
        cand = gk[sel]
        dt = cand["time_seconds"].to_numpy(float) - t0
        # nearest-in-time; ties -> at-or-before (dt <= 0 preferred). Sort key (|dt|, dt > 0).
        order = np.lexsort((dt > 0, np.abs(dt)))
        row = cand.iloc[order[0]]
        gx, gy = float(row["x"]), float(row["y"])
        if pd.isna(flip[i]):
            # Direction unresolved -> skip, exactly as a missing frame or absent keeper
            # does. The row falls through to the rule-based prior and records that in
            # its *_coord_source, rather than claiming a tracking coordinate that was
            # never re-projected.
            continue
        if flip[i]:  # ADR-028: frame home-LTR -> action-LTR for away-team actions
            gx, gy = FIELD_LENGTH - gx, FIELD_WIDTH - gy
        if clamp_goal_area and gx > _GOAL_AREA_DEPTH:
            continue  # off-position -> NaN -> falls to rule point
        res[i] = (gx, gy)
    return res


def _truthy_bool(s: pd.Series) -> np.ndarray:
    """Coerce a possibly object/string ``is_*`` column to a bool mask. NEVER ``.astype(bool)`` a
    provider string qualifier -- ``pd.Series(["False"]).astype(bool)`` is ``True`` (non-empty string),
    the exact trap behind the ADR-019 object-``is_ball`` ``~``-no-op bug. Real bool/numeric columns
    pass through sensibly; string ``"true"``/``"1"``/``"yes"`` (case-insensitive) -> ``True``."""
    if pd.api.types.is_bool_dtype(s):
        return s.to_numpy(dtype=bool)
    if pd.api.types.is_numeric_dtype(s):
        return s.fillna(0).to_numpy() != 0
    return s.fillna("").astype(str).str.strip().str.lower().isin(("true", "1", "yes")).to_numpy()


def _tracking_ball_xy(
    actions: pd.DataFrame,
    frames: pd.DataFrame,
    links: pd.DataFrame | None,
    *,
    flip: np.ndarray | None = None,
) -> np.ndarray:
    """Ball position at each action's linked frame; NaN where unavailable. The ball IS the dead-ball
    restart spot. ADR-019: ``is_ball`` is coerced via :func:`_truthy_bool` (a bare ``.astype(bool)``
    on an object/string column mis-selects -- ``"False"`` is truthy)."""
    from ._action_orientation import FIELD_LENGTH, FIELD_WIDTH
    from ._kernels import resolve_frame_ids_by_position

    n = len(actions)
    res = np.full((n, 2), np.nan, dtype=float)
    fid = resolve_frame_ids_by_position(actions, frames, links=links)
    is_ball = _truthy_bool(frames["is_ball"])  # coerce (ADR-019; never .astype(bool) a string)
    ball_frames = frames[is_ball]
    # the frame of the action's OWN game and period (W9.4): frame_id alone repeats across periods and games
    frame_rows = LinkedFrameRows(actions, ball_frames)
    # ADR-028: the ball row is frame-LTR like every other frame quantity; the restart spot this
    # feeds is an action-LTR quantity. NOTE there is deliberately NO clamp here (unlike
    # `_tracking_gk_xy`), so an unreprojected away ball moved by up to a full pitch length rather
    # than falling through to a prior -- spec section 2.2 measured 101.24 m (GS) / 99.58 m (IDSSE).
    flip = _resolve_flip(actions, frames, flip)
    for i in range(n):
        if not np.isfinite(fid[i]):
            continue
        fr = frame_rows.get(i, fid[i])
        if fr.empty:
            continue
        bx, by = float(fr.iloc[0]["x"]), float(fr.iloc[0]["y"])
        if pd.isna(flip[i]):
            # Direction unresolved -> skip, exactly as a missing frame or absent keeper
            # does. The row falls through to the rule-based prior and records that in
            # its *_coord_source, rather than claiming a tracking coordinate that was
            # never re-projected.
            continue
        if flip[i]:  # ADR-028: frame home-LTR -> action-LTR for away-team actions
            bx, by = FIELD_LENGTH - bx, FIELD_WIDTH - by
        res[i] = (bx, by)
    return res


def _side_y(actions: pd.DataFrame, frames, links, *, flip: np.ndarray | None = None) -> np.ndarray:
    """Y used to pick a corner/throw-in side: native end_y -> next-event start_y -> tracking-ball y.
    NaN where none resolves (caller leaves the row unresolved -- never guess a side)."""
    side = actions["end_y"].to_numpy(float).copy()
    _, ny = _next_event_start(actions)
    side = np.where(np.isfinite(side), side, ny)
    if frames is not None:
        ball = _tracking_ball_xy(actions, frames, links, flip=flip)
        side = np.where(np.isfinite(side), side, ball[:, 1])
    return side


def _throwin_x(actions: pd.DataFrame, frames, links, *, flip: np.ndarray | None = None) -> np.ndarray:
    """X along the touchline for a throw-in: next-event start_x -> tracking-ball x. NaN if none."""
    nx, _ = _next_event_start(actions)
    x = nx.copy()
    if frames is not None:
        ball = _tracking_ball_xy(actions, frames, links, flip=flip)
        x = np.where(np.isfinite(x), x, ball[:, 0])
    return x


def resolve_restart_geometry(
    actions: pd.DataFrame,
    *,
    frames: pd.DataFrame | None = None,
    links: pd.DataFrame | None = None,
    impute_types: tuple[int, ...] | None = None,
    distrust_native_origin: bool = False,
) -> pd.DataFrame:
    """General restart-coordinate enrichment. Returns an index-aligned frame with
    enriched_start_x/_y/enriched_end_x/_y + start_coord_source/start_coord_confidence +
    end_coord_source/end_coord_confidence. NEVER mutates ``actions``, and applies no tripwire (the
    tripwire is a feature-policy step applied at the ``add_restart_coordinates`` edge; spec
    section 6).

    WARNINGS (amended 4.71.0, ADR-051 RC2): this engine emits no *policy* warning of its own, but it
    is no longer warning-FREE. Resolving ADR-028 orientation requires ``acting_team_attacks_rtl``,
    which emits :class:`~silly_kicks.tracking.OrientationUnresolvedWarning` when no action's
    direction resolves -- so this engine CAN surface that warning when it is handed unoriented
    frames. That is intended: unoriented frames
    mean the re-projection silently could not happen, which is precisely the condition RC2 exists to
    make audible, and it is exactly the state the geometry is unreliable in. The flag is computed
    ONCE per call and threaded, so a call emits at most one such warning rather than one per helper.
    Callers who cannot tolerate it should orient their frames (``orient_frames_to_ltr``) rather than
    filter the warning.

    PRECONDITION: ``actions`` is in chronological ``(game_id, period_id, action_id)`` order (the
    ``next_event`` ``shift(-1)`` is positional). The public ``add_restart_coordinates`` sorts first;
    callers passing pre-sorted SPADL streams satisfy this.

    ``impute_types``: action-type ids eligible for imputation past ``native``. ``None`` = all types
    (the general default); ``(goalkick,)`` restricts imputation to goal-kicks so non-goalkick
    rows are NEVER imputed (the frozen goalkick-only contract; zero ``_tracking_ball_xy`` work on
    that hot path).

    Origin tiers (confidence order): native -> [goalkick: in-area tracking_gk; non-goalkick:
    tracking_ball] -> restart_prior (goalkick/penalty/corner/throw_in only) -> unresolved.
    Destination tiers: native -> next_event (full-frame positional) -> tracking_ball (non-goalkick
    only) -> unresolved. tracking_ball is gated OFF for goal-kicks (origin AND dest) -- the
    goalkick-only imputation contract (spec section 4.1 invariant).

    See NOTICE; spec 2026-06-10-general-restart-coordinate-enrichment-design.md.
    """
    require_links_bound(actions, links)  # W9.5: caller links bind to `actions`
    n = len(actions)
    out = pd.DataFrame(index=actions.index)
    sx = actions["start_x"].to_numpy(float)
    sy = actions["start_y"].to_numpy(float)
    ex = actions["end_x"].to_numpy(float)
    ey = actions["end_y"].to_numpy(float)
    tid = actions["type_id"].to_numpy()
    is_gk = tid == _GOALKICK
    is_corner = np.isin(tid, _CORNER_TYPES)
    is_throw = tid == _THROW_IN
    eligible = np.ones(n, dtype=bool) if impute_types is None else np.isin(tid, tuple(impute_types))
    # ADR-135 (action-time repair spec section 4.7): a derived restart row with an unmeasured time
    # ("placeholder" / "order_only") or a measured kick ("kick") has a start that the time step or the converter
    # already set; the origin tiers do not touch it (its linked frame is a reception frame, not the spot), and it
    # takes its own source below.
    src_col = actions["time_source"].astype(object).to_numpy() if "time_source" in actions.columns else None
    unmeasured = np.isin(src_col, ("placeholder", "order_only")) if src_col is not None else np.zeros(n, dtype=bool)
    kicked = (src_col == "kick") if src_col is not None else np.zeros(n, dtype=bool)
    own_start = unmeasured | kicked

    # ---------- origin ----------
    ox, oy = sx.copy(), sy.copy()
    osrc = np.where(np.isfinite(sx) & np.isfinite(sy), "native", "unresolved").astype(object)
    oconf = np.where(osrc == "native", 1.0, 0.0).astype(float)

    # --- Broadcast distrust (CR 2026-06-30; scope narrowed to GOAL-KICKS ONLY in 4.37.0 after real-data
    # validation). A goal-kick's native origin is the broadcast ball-detection ~14-20 m DOWNFIELD, not
    # the keeper -> distrust + resolve via the detection ladder: detected keeper (re-projected to
    # action-LTR, in-box clamp) -> ``tracking_gk``; else rule-point ``goalkick_prior``. Open-play GK
    # passes/throws are NOT distrusted -- the ball is AT the keeper when they release it, so the native
    # origin IS the keeper (validated 0.4 m vs the detected keeper); they keep native via the normal
    # seed. DESTINATION is unchanged (origin-only), so we never mutate ``eligible`` (the destination
    # cascade reads it); the origin cascade uses ``origin_eligible``. ---
    # ADR-028 (RC2): resolve the per-action re-projection flags ONCE for the whole call and thread
    # them into every frame-sampling helper below. Computing them per helper would repeat a
    # full-frames groupby+merge up to five times AND emit up to five duplicate
    # OrientationUnresolvedWarnings for a single call.
    _flip = _resolve_flip(actions, frames, None) if frames is not None else None

    origin_eligible = eligible & ~own_start
    if distrust_native_origin and (is_gk & ~own_start).any():
        gk_det = (
            _tracking_gk_xy_detected(actions, frames, links, clamp_goal_area=True, flip=_flip)
            if frames is not None
            else np.full((n, 2), np.nan)
        )
        for i in np.where(is_gk & ~own_start)[0]:
            if np.isfinite(gk_det[i, 0]):
                ox[i], oy[i] = gk_det[i]
                osrc[i], oconf[i] = "tracking_gk", _CONF_TRACKING_GK
            else:
                ox[i], oy[i] = _RULE_POINT
                osrc[i], oconf[i] = "restart_prior", _PRIOR_CONF[_GOALKICK]
        # lock goal-kicks out of the native-first ORIGIN cascade (destination still uses ``eligible``).
        origin_eligible = eligible & ~is_gk & ~own_start

    need = (osrc == "unresolved") & origin_eligible
    # tier 2a: goalkick in-area tracking-GK (goalkick ONLY; no tracking_ball for goalkick)
    if frames is not None and (need & is_gk).any():
        gk = _tracking_gk_xy(actions, frames, links, flip=_flip)
        use = need & is_gk & np.isfinite(gk[:, 0])
        ox[use], oy[use] = gk[use, 0], gk[use, 1]
        osrc[use], oconf[use] = "tracking_gk", _CONF_TRACKING_GK
        need = (osrc == "unresolved") & origin_eligible
    # tier 2b: tracking-ball (NON-goalkick eligible rows). Skipped entirely on the goalkick-only
    # (frozen) path -- (need & ~is_gk) is empty there, so _tracking_ball_xy is never called.
    if frames is not None and (need & ~is_gk).any():
        ball = _tracking_ball_xy(actions, frames, links, flip=_flip)
        use = need & ~is_gk & np.isfinite(ball[:, 0])
        ox[use], oy[use] = ball[use, 0], ball[use, 1]
        osrc[use], oconf[use] = "tracking_ball", _CONF_TRACKING_BALL
        need = (osrc == "unresolved") & origin_eligible
    # tier 3: restart rule-points (restart-prior types only). _side_y / _throwin_x computed ONLY
    # when a corner/throw-in actually needs them (avoids wasted _tracking_ball_xy on the frozen path).
    side = _side_y(actions, frames, links, flip=_flip) if (need & (is_corner | is_throw)).any() else None
    twx = _throwin_x(actions, frames, links, flip=_flip) if (need & is_throw).any() else None
    for i in np.where(need)[0]:
        t = int(tid[i])
        if t == _GOALKICK:
            ox[i], oy[i] = _RULE_POINT
        elif t == _PENALTY:
            ox[i], oy[i] = _PENALTY_SPOT
        elif t in _CORNER_TYPES:
            if side is None or not np.isfinite(side[i]):
                continue  # cannot determine side -> leave unresolved
            ox[i], oy[i] = _CORNER_X, (_TOUCHLINE_LO if side[i] < _MID_Y else _TOUCHLINE_HI)
        elif t == _THROW_IN:
            if side is None or twx is None or not (np.isfinite(side[i]) and np.isfinite(twx[i])):
                continue
            ox[i], oy[i] = twx[i], (_TOUCHLINE_LO if side[i] < _MID_Y else _TOUCHLINE_HI)
        else:
            continue  # open-play / freekick_short -> no rule-point
        osrc[i], oconf[i] = "restart_prior", _PRIOR_CONF[t]

    # A derived restart row (ADR-135, section 4.7): a rule point never reads as native, a measured rest point never
    # as a prior. A free kick (its start is the previous possession's end, not a spot) and a NaN start (it follows
    # an "after"-only restart) are unresolved; a corner, goal kick, throw-in or penalty keeps its own start as a prior.
    for i in np.where(own_start)[0]:
        t = int(tid[i])
        finite = bool(np.isfinite(sx[i]) and np.isfinite(sy[i]))
        if kicked[i] and finite:
            ox[i], oy[i], osrc[i], oconf[i] = sx[i], sy[i], "tracking_ball", _CONF_TRACKING_BALL
        elif unmeasured[i] and finite and t in _PRIOR_CONF:
            ox[i], oy[i], osrc[i], oconf[i] = sx[i], sy[i], "restart_prior", _PRIOR_CONF[t]
        else:
            ox[i], oy[i], osrc[i], oconf[i] = np.nan, np.nan, "unresolved", 0.0

    out["enriched_start_x"], out["enriched_start_y"] = ox, oy
    out["start_coord_source"], out["start_coord_confidence"] = osrc, oconf

    # ---------- destination ----------
    dx, dy = ex.copy(), ey.copy()
    dsrc = np.where(np.isfinite(ex) & np.isfinite(ey), "native", "unresolved").astype(object)
    dconf = np.where(dsrc == "native", 1.0, 0.0).astype(float)
    dneed = (dsrc == "unresolved") & eligible
    # tier 2: next_event (eligible rows; full-frame positional). On the goalkick-only path this fires
    # for goalkicks only -> matches the frozen contract's goalkick-gated next_event.
    if dneed.any():
        nx, ny = _next_event_start(actions)
        use = dneed & np.isfinite(nx) & np.isfinite(ny)
        dx[use], dy[use] = nx[use], ny[use]
        dsrc[use], dconf[use] = "next_event", _CONF_NEXT_EVENT
        dneed = (dsrc == "unresolved") & eligible
    # tier 3: tracking-ball dest (NON-goalkick eligible rows). Empty on the goalkick-only path.
    if frames is not None and (dneed & ~is_gk).any():
        ball = _tracking_ball_xy(actions, frames, links, flip=_flip)
        use = dneed & ~is_gk & np.isfinite(ball[:, 0])
        dx[use], dy[use] = ball[use, 0], ball[use, 1]
        dsrc[use], dconf[use] = "tracking_ball", _CONF_TRACKING_BALL_DEST

    out["enriched_end_x"], out["enriched_end_y"] = dx, dy
    out["end_coord_source"], out["end_coord_confidence"] = dsrc, dconf
    return out  # NO tripwire here -- applied at the add_restart_coordinates edge


def _tripwire_key(t: int) -> str | None:
    if t == _GOALKICK:
        return "goalkick"
    if t == _PENALTY:
        return "penalty"
    if t in _CORNER_TYPES:
        return "corner"
    if t == _THROW_IN:
        return "throw_in"
    return None


def apply_restart_tripwire(out: pd.DataFrame) -> int:
    """Validate imputed restart ORIGIN coords against their Law region, IN PLACE on an enriched
    frame (as emitted by :func:`resolve_restart_geometry`, carrying a ``type_id`` column). Imputed
    (non-``native``) coords that violate -> reverted to NaN, source ``tripwire_reverted``, confidence
    0.0. Native violations warn only (provider truth, never reverted). Destinations are NOT guarded in
    Phase 1 (spec section 6). Returns the reversion count. PURE policy step -- called by
    ``add_restart_coordinates``, never by the engine (so the engine's imputation path stays
    silent + revert-free)."""
    tid = out["type_id"].to_numpy()
    sx = out["enriched_start_x"].to_numpy().copy()
    sy = out["enriched_start_y"].to_numpy().copy()
    ssrc = out["start_coord_source"].to_numpy().astype(object).copy()
    sconf = out["start_coord_confidence"].to_numpy().astype(float).copy()
    reverts = 0
    for i in range(len(out)):
        key = _tripwire_key(int(tid[i]))
        if key is None or not np.isfinite(sx[i]):
            continue
        if _TRIPWIRE[key](sx[i], sy[i]):
            continue  # in-region
        if ssrc[i] == "native":
            warnings.warn(
                f"add_restart_coordinates: native {key} origin ({sx[i]:.1f},{sy[i]:.1f}) outside "
                f"its Law region (data-quality signal; not reverted).",
                stacklevel=2,
            )
            continue
        warnings.warn(
            f"add_restart_coordinates: imputed {key} origin ({sx[i]:.1f},{sy[i]:.1f}) outside its "
            f"Law region; reverted to unresolved.",
            stacklevel=2,
        )
        sx[i] = sy[i] = np.nan
        ssrc[i], sconf[i] = "tripwire_reverted", 0.0
        reverts += 1
    out["enriched_start_x"], out["enriched_start_y"] = sx, sy
    out["start_coord_source"], out["start_coord_confidence"] = ssrc, sconf
    return reverts
