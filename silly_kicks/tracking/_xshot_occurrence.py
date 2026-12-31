"""TF-16 xShotOccurrence (xS): P(a shot is attempted within ~1 s of a frame).

Implements the xS sub-model of Pipping, Feng & Sabin (2026), arXiv:2512.00203
("Beyond Expected Goals: A Probabilistic Framework for Shot Occurrences in
Soccer"). Only xS is implemented; the paper's xG and xG+ are out of scope
(silly-kicks values goals/threat via VAEP and xthreat). See NOTICE.

Ships UNTRAINED in PR-S75 (code + synthetic CI fixture + real-provider
extraction tests); maintainer training run + bundled/Hub weights follow.
"""

from __future__ import annotations

import math
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, overload

import numpy as np
import pandas as pd

from silly_kicks._flags import _flag
from silly_kicks._missing import (
    float_columns,
    frame_time,
    without_open,
)
from silly_kicks._nan_safety import nan_safe_enrichment
from silly_kicks.id_compat import ids_match
from silly_kicks.spadl import config as _spc
from silly_kicks.tracking import _geometry as _geo
from silly_kicks.tracking._artifact_integrity import skill_gates
from silly_kicks.tracking._ball_carrier import (
    DEFAULT_CARRIER_PARAMS,
    derive_team_in_possession,
    infer_ball_carrier,
)
from silly_kicks.tracking._occurrence_labels import _build_occurrence_labels
from silly_kicks.tracking._stoppages import require_stoppage_state, training_frame_mask
from silly_kicks.tracking._two_arm_model import (
    FeatureSet,
    IntegrityError,  # noqa: F401  (re-exported: xg, _chirality and the tests import it here)
    TwoArmModel,
    _add_scores,
    _score_xfns,
    load_xgb_booster_base_score_safe,  # noqa: F401  (re-exported: the tests import it here)
    score_frames,
)
from silly_kicks.tracking._two_arm_training import (
    TwoArmTraining,
    _gate_fold,
    _gate_fold_plan,
    _pinned_params,
    subsample_negatives,  # noqa: F401  (re-exported: silly_kicks.tracking and the tests import it here)
)

# Goal geometry (goal-relative coords: defended goal at x=0, centre y=34).
GOAL_WIDTH = 7.32
GOAL_Y_CENTRE = 34.0
GOAL_Y_MIN = GOAL_Y_CENTRE - GOAL_WIDTH / 2.0  # 30.34
GOAL_Y_MAX = GOAL_Y_CENTRE + GOAL_WIDTH / 2.0  # 37.66
DEFENDER_RADIUS = 0.375  # 75 cm diameter (paper Appendix A)


def _open_goal_fraction(ball: tuple[float, float], defenders: np.ndarray) -> float:
    """Unobstructed share of the goal mouth from the ball (paper Appendix A).

    Each defender between the ball and the goal line is a circle of radius
    ``DEFENDER_RADIUS``; the ball->defender tangent pair projects an obstructed
    interval onto the goal line. Intervals are UNIONed (overlaps not double
    counted). The GK is not passed in (excluded as an occluder).

    Parameters
    ----------
    ball : (x, y)
        Ball position in goal-relative coords (goal line at x=0).
    defenders : np.ndarray
        Shape (n, 2) of non-GK defender (x, y) in goal-relative coords.

    Returns
    -------
    float
        Open fraction in [0, 1]; NaN if the ball position is NaN/behind goal.

    Examples
    --------
    >>> import numpy as np
    >>> _open_goal_fraction((20.0, 34.0), np.empty((0, 2)))
    1.0
    """
    bx, by = ball
    if math.isnan(bx) or math.isnan(by):
        return float("nan")
    if bx <= 0:
        return float("nan")  # ball on/behind goal line --- undefined

    intervals: list[tuple[float, float]] = []
    for dx, dy in defenders:
        if math.isnan(dx) or math.isnan(dy):
            continue
        # Only defenders strictly between ball and goal line cast a shadow.
        if dx >= bx or dx <= 0:
            continue
        d_bd = math.hypot(dx - bx, dy - by)
        if d_bd <= DEFENDER_RADIUS:
            # Ball essentially on the defender --- full obstruction of the mouth.
            intervals.append((GOAL_Y_MIN, GOAL_Y_MAX))
            continue
        half = math.asin(DEFENDER_RADIUS / d_bd)
        base = math.atan2(dy - by, dx - bx)  # ball -> defender bearing
        ys: list[float] = []
        for ang in (base - half, base + half):
            cos_a = math.cos(ang)
            if abs(cos_a) < 1e-12:
                continue
            t = (0.0 - bx) / cos_a  # param to reach x=0 along the tangent ray
            if t <= 0:
                continue
            ys.append(by + t * math.sin(ang))
        if len(ys) < 2:
            continue
        lo, hi = sorted(ys)
        lo = max(lo, GOAL_Y_MIN)
        hi = min(hi, GOAL_Y_MAX)
        if hi > lo:
            intervals.append((lo, hi))

    if not intervals:
        return 1.0
    intervals.sort()
    merged_len = 0.0
    cur_lo, cur_hi = intervals[0]
    for lo, hi in intervals[1:]:
        if lo <= cur_hi:
            cur_hi = max(cur_hi, hi)
        else:
            merged_len += cur_hi - cur_lo
            cur_lo, cur_hi = lo, hi
    merged_len += cur_hi - cur_lo
    return max(0.0, 1.0 - merged_len / GOAL_WIDTH)


XShotFeatureSet = FeatureSet

_BALL_FEATURES = ["r", "theta", "z", "speed", "openGoal"]
_GK_FEATURES = ["GK_r", "GK_theta"]
# Interleave Dist/Angle per the data-dictionary order: Dist_0, Angle_0, Dist_1, ...
_DEF_INTERLEAVED = [c for k in range(5) for c in (f"DefDist_{k}", f"DefAngle_{k}")]
_OFF_INTERLEAVED = [c for k in range(5) for c in (f"OffDist_{k}", f"OffAngle_{k}")]
XSHOT_FEATURE_NAMES_FAITHFUL = _BALL_FEATURES + _GK_FEATURES + _DEF_INTERLEAVED + _OFF_INTERLEAVED
# 5 + 2 + 10 + 10 = 27
# Position-only variant (ADR: velocity-keyed auto-select): drop the single velocity feature `speed`
# so a fitted model can score on a velocity-less SB360 freeze-frame. Dropped (shorter vector), never
# NaN-filled -- the feature contract raises on non-finite (ADR-050).
XSHOT_FEATURE_NAMES_POSITION_ONLY = [f for f in XSHOT_FEATURE_NAMES_FAITHFUL if f != "speed"]
# 26 (faithful minus `speed`)


def _nearest_k(ball_xy: tuple[float, float], pts: np.ndarray, k: int = 5):
    """Return (dist[k], bearing[k]) of the k nearest pts to ball, NaN-padded.

    Bearing is the angle of (point - ball) in goal-relative coords.
    """
    dist = np.full(k, np.nan)
    ang = np.full(k, np.nan)
    if len(pts) == 0:
        return dist, ang
    bx, by = ball_xy
    d = np.hypot(pts[:, 0] - bx, pts[:, 1] - by)
    order = np.argsort(d)[:k]
    for i, j in enumerate(order):
        dist[i] = d[j]
        ang[i] = math.atan2(pts[j, 1] - by, pts[j, 0] - bx)
    return dist, ang


def extract_xshot_features(
    frame_data: pd.DataFrame,
    *,
    gk_team_id: int | str,
    goal_x: float,
    feature_set: XShotFeatureSet = "faithful",
) -> pd.DataFrame:
    """Extract xS features from one frame (goal-relative). Returns a 1-row frame.

    The defending team is ``gk_team_id`` (the team whose goal is being attacked);
    ``goal_x`` is the absolute x of that defended goal (0.0 or 105.0).

    ``feature_set="extended"`` is not implemented in PR-S75 (raises
    NotImplementedError) --- only ``"faithful"`` (the paper's 27 features) ships
    here; see the TF-16 spec.

    Examples
    --------
    >>> # row = extract_xshot_features(frame, gk_team_id=1, goal_x=0.0)
    >>> # row.shape == (1, 27)

    See NOTICE for full bibliographic citations.
    """
    if feature_set == "extended":
        raise NotImplementedError(
            "xShotOccurrence feature_set='extended' is not implemented in this "
            "release; only 'faithful' (paper Appendix A) and 'position_only' are "
            "available. See the TF-16 weights/TF-19 follow-up."
        )

    # Goal-relative ONCE, for every consumer below: the 180-degree point reflection
    # (x, y) -> (105 - x, 68 - y) when the defended goal is at high x. Do NOT reintroduce a
    # per-site helper. `gx` was x-only while y was read at FOUR independent sites (ball, defenders,
    # attackers, keeper), so before PR 5 every bearing negated between the two goal ends while every
    # radial stayed byte-identical -- and a per-site fix leaves "no call site can be missed" an
    # assertion rather than a property. `assign` returns a NEW frame (ADR-033: never mutate the
    # caller's).
    fd = frame_data.assign(
        x=frame_data["x"].map(lambda v: _geo.to_goal_relative_x(float(v), goal_x=goal_x)),
        y=frame_data["y"].map(lambda v: _geo.to_goal_relative_y(float(v), goal_x=goal_x)),
    )

    is_ball = _flag(fd["is_ball"])
    is_gk = _flag(fd["is_goalkeeper"])
    ball = fd[is_ball]
    players = fd[~is_ball]
    players_is_gk = is_gk[~is_ball]

    if len(ball) > 0:
        bx = float(ball["x"].iloc[0])
        by = float(ball["y"].iloc[0])
        bvx = float(ball["vx"].iloc[0]) if "vx" in ball.columns else np.nan
        bvy = float(ball["vy"].iloc[0]) if "vy" in ball.columns else np.nan
        bz = float(ball["z"].iloc[0]) if "z" in ball.columns else np.nan
    else:
        bx = by = bvx = bvy = bz = np.nan

    r = math.hypot(bx, by - _geo.GOAL_Y) if not math.isnan(bx) else np.nan
    theta = math.atan2(by - _geo.GOAL_Y, bx) if not math.isnan(bx) else np.nan
    speed = math.hypot(bvx, bvy) if not math.isnan(bvx) else np.nan

    # ADR-019: dtype-safe team-id identity (Int64(2) vs "2" must match). One computed
    # mask, three consumers; ids_match resolves NA to False, so NaN-team rows land in
    # ``attacking`` via the plain complement -- byte-matching the legacy ``!=``.
    is_gk_team = ids_match(players["team_id"], gk_team_id)
    defending = players[is_gk_team & (~players_is_gk)]
    attacking = players[~is_gk_team]
    gk_rows = players[is_gk_team & players_is_gk]

    def_xy = (
        np.column_stack(
            [
                defending["x"].to_numpy(dtype=float),
                defending["y"].to_numpy(dtype=float),
            ]
        )
        if len(defending)
        else np.empty((0, 2))
    )
    atk_xy = (
        np.column_stack(
            [
                attacking["x"].to_numpy(dtype=float),
                attacking["y"].to_numpy(dtype=float),
            ]
        )
        if len(attacking)
        else np.empty((0, 2))
    )

    open_goal = _open_goal_fraction((bx, by), def_xy)

    if len(gk_rows) > 0:
        gkx = float(gk_rows["x"].iloc[0])
        gky = float(gk_rows["y"].iloc[0])
        gk_r = math.hypot(gkx, gky - _geo.GOAL_Y)
        gk_theta = math.atan2(gky - _geo.GOAL_Y, gkx)
    else:
        gk_r = gk_theta = np.nan

    ddist, dang = _nearest_k((bx, by), def_xy)
    odist, oang = _nearest_k((bx, by), atk_xy)

    values: dict[str, float] = {
        "r": r,
        "theta": theta,
        "z": bz,
        "speed": speed,
        "openGoal": open_goal,
        "GK_r": gk_r,
        "GK_theta": gk_theta,
    }
    for k in range(5):
        values[f"DefDist_{k}"] = ddist[k]
        values[f"DefAngle_{k}"] = dang[k]
        values[f"OffDist_{k}"] = odist[k]
        values[f"OffAngle_{k}"] = oang[k]

    # Feature-set-driven final assembly of ONE computation (DRY): position_only selects the same
    # `values` minus `speed`; a velocity-less frame leaves `speed` NaN but it is simply not selected.
    names = XSHOT_FEATURE_NAMES_POSITION_ONLY if feature_set == "position_only" else XSHOT_FEATURE_NAMES_FAITHFUL
    return pd.DataFrame([[values[c] for c in names]], columns=names)


#: SPADL action types that count as a shot occurrence (ADR-126). Defined above
#: ``build_xshot_labels`` so it can be the default ``shot_types`` argument.
_DEFAULT_SHOT_TYPES = ("shot", "shot_penalty", "shot_freekick")


def build_xshot_labels(
    frames_index: pd.DataFrame,
    shots: pd.DataFrame,
    *,
    horizon_seconds: float = 1.0,
    shot_types: tuple[str, ...] = _DEFAULT_SHOT_TYPES,
) -> pd.Series:
    """Per-row xS label: 1 iff a same-team shot occurs in [t, t+horizon] same period.

    Compares the shot action's own ``time_seconds`` directly against each frame
    row's window --- NO linkage step (avoids the +/-tolerance link smear at the 1 s
    horizon). Robust to non-contiguous ``frame_id`` (uses time, not frame index).

    The shot-type filter is applied HERE, by ``type_id`` (ADR-126), mirroring
    :func:`~silly_kicks.tracking._xcross_attempt.build_xcross_labels`. A caller may pass a
    full SPADL actions table; only rows whose ``type_id`` is a shot type are counted. This
    is deliberately NOT guarded on a ``type_name`` column (SPADL actions carry ``type_id``
    but not always ``type_name``; the old ``type_name``-presence guard silently counted
    EVERY action when fed a ``type_name``-less table).

    Parameters
    ----------
    frames_index : pd.DataFrame
        One row per scored frame slot; columns ``game_id``, ``period_id``,
        ``time_seconds``, ``team_in_possession``.
    shots : pd.DataFrame
        Shot (or full) actions; columns ``game_id``, ``period_id``, ``team_id``,
        ``time_seconds``, and ``type_id`` (required for the shot-type filter). A shot with no time
        lies between the actions beside it, so a table with such a shot is the full one.
    shot_types : tuple[str, ...]
        SPADL action-type names counted as shots (default ``_DEFAULT_SHOT_TYPES``).

    Returns
    -------
    pd.Series
        int (0/1), aligned to ``frames_index.index``; float with NaN where the label hangs on a shot
        with no time.

    Examples
    --------
    >>> # y = build_xshot_labels(fidx, shots, horizon_seconds=1.0)
    """
    # The shot type_ids (ADR-126) mark the events of the shared occurrence helper (M-3). frames
    # carry the possessing team as `team_in_possession`; shots carry the acting team as `team_id`.
    type_ids = {_spc.actiontype_id[t] for t in shot_types}
    y = _build_occurrence_labels(
        frames_index,
        shots,
        horizon=horizon_seconds,
        frame_team_col="team_in_possession",
        is_event=shots["type_id"].isin(type_ids),
    )
    return pd.Series(y, index=frames_index.index)


_DEFAULT_CARRIER_PARAMS = DEFAULT_CARRIER_PARAMS  # shared constant (anti-drift; PR-S80 L1)
# _DEFAULT_SHOT_TYPES moved above build_xshot_labels (ADR-126) so it can be its default argument.
_XSHOT_WEIGHTS_ROOT = Path(__file__).parent / "_xshot_weights"
_VARIANT_CACHE: dict = {}  # P3: memoize bundled loads (default-list serve perf)
#: The two fits on all 115 matches live on the Hub, each under its own name and repo (ADR-070), so a caller who asks for
#: ``sc_extended`` never gets the model without speed. The velocity-keyed auto-select serves neither.
_HUB_REPOS = {
    "sc_extended": "silly-kicks/xshot-occurrence-v1",
    "sc_extended_position_only": "silly-kicks/xshot-occurrence-position-only-v1",
}


def _chirality_block(model: XShotOccurrenceModel) -> dict:
    """Behavioral chirality fingerprint (ADR-037): the model's own extractor + predict on
    the canonical y-asymmetric probe frame. Emitted into save() metadata; a y-mirrored
    artifact cannot reproduce it (the 4.18.0-weights class of bug)."""
    from silly_kicks.tracking._chirality import chirality_fingerprint

    def _predict(frame):
        feats = extract_xshot_features(frame, gk_team_id="B", goal_x=105.0, feature_set=model.feature_set)
        return model.predict_proba(feats)

    return chirality_fingerprint(_predict)


def _feature_contract_block(feature_set: XShotFeatureSet = "faithful") -> dict:
    """Feature contract (ADR-050): this model's FEATURE VECTOR on the fixed probe frame, plus the
    geometry constants its extractor consumes.

    ``feature_set`` selects the extractor's output vector (r2: this block is model-INDEPENDENT, so the
    caller passes the variant's feature set -- ``save`` passes ``self.feature_set``, ``load`` passes
    the loaded model's; a position_only artifact fingerprints its 26-feature vector, not the 27).

    Model-independent by design -- unlike ``_chirality_block`` it takes no model, because it
    fingerprints the EXTRACTOR, not the fitted weights. Chirality catches a y-mirror in the output;
    this catches a geometry change that shifts an input feature, which the output fingerprint can
    absorb for any feature carrying little weight.

    xS declares ``goal_width`` and nothing else: it consumes NO penalty-area constant (its only
    geometry constants are the goal mouth, which drives ``openGoal``). Declaring a constant this
    extractor does not read would make ``load()`` raise on a change that provably moves none of its
    features -- a guard firing when nothing happened, which is how ``legacy_override`` becomes
    reflex.
    """
    from silly_kicks.tracking._feature_contract import contract_probe_frame, feature_contract

    def _vec():
        return (
            extract_xshot_features(contract_probe_frame(), gk_team_id="B", goal_x=105.0, feature_set=feature_set)
            .iloc[0]
            .to_numpy(dtype=float)
        )

    return feature_contract(_vec, constants={"goal_width": GOAL_WIDTH})


class XShotOccurrenceModel(TwoArmModel):
    """xS classifier: P(shot) per frame (see ``TwoArmModel``).

    Examples
    --------
    >>> # m = XShotOccurrenceModel().fit(X, y)
    >>> # p = m.predict_proba(X)
    """

    _NAME, _EXTRA, _TYPES, _DEFAULT_TYPES = "xShotOccurrence", "xshot", "shot_types", _DEFAULT_SHOT_TYPES
    _FEATURE_NAMES = MappingProxyType(
        {"faithful": XSHOT_FEATURE_NAMES_FAITHFUL, "position_only": XSHOT_FEATURE_NAMES_POSITION_ONLY}
    )
    # The bundled "default" IS the public arm (its metadata records shipped_variant="public"). The alias resolves
    # BEFORE the cache, so "public" never serves the RESTRICTED sc_extended artifact (spec 2026-07-20 §8).
    _ALIASES = MappingProxyType({"public": "default"})
    shot_types: list[str]

    def _chirality(self) -> dict:
        return _chirality_block(self)

    def _contract(self) -> dict:
        return _feature_contract_block(self.feature_set)

    @classmethod
    def _variants(cls) -> tuple[dict, Path, dict[str, str]]:
        return _VARIANT_CACHE, _XSHOT_WEIGHTS_ROOT, _HUB_REPOS


# The pinned goal map. Built ONCE per match from the FULL frames -- the quantity is the mean
# GK x per (game, period, team), and a per-frame map is a different estimator.
from silly_kicks.tracking._gk_resolve import resolve_defended_goals  # noqa: E402

_ATTACKING_THIRD_M = 35.0  # final third = within 35 m of the attacked goal line


def _ball_in_attacking_third(ball_x: float, goal_x: float) -> bool:
    """True if the ball is in the third nearest ``goal_x`` (the attacked goal)."""
    if math.isnan(ball_x):
        return False
    return abs(ball_x - goal_x) <= _ATTACKING_THIRD_M


@overload
def prepare_xshot_training_data(
    frames: pd.DataFrame,
    shots: pd.DataFrame,
    *,
    home_team_id: int | str | None = ...,
    feature_set: XShotFeatureSet = ...,
    horizon_seconds: float = ...,
    attacking_third_only: bool = ...,
    shot_types: tuple[str, ...] | None = ...,
    carrier_params: dict | None = ...,
    return_keys: Literal[False] = ...,
    return_left_out: Literal[False] = ...,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]: ...


@overload
def prepare_xshot_training_data(
    frames: pd.DataFrame,
    shots: pd.DataFrame,
    *,
    home_team_id: int | str | None = ...,
    feature_set: XShotFeatureSet = ...,
    horizon_seconds: float = ...,
    attacking_third_only: bool = ...,
    shot_types: tuple[str, ...] | None = ...,
    carrier_params: dict | None = ...,
    return_keys: Literal[True],
    return_left_out: Literal[False] = ...,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.DataFrame]: ...


@overload
def prepare_xshot_training_data(
    frames: pd.DataFrame,
    shots: pd.DataFrame,
    *,
    home_team_id: int | str | None = ...,
    feature_set: XShotFeatureSet = ...,
    horizon_seconds: float = ...,
    attacking_third_only: bool = ...,
    shot_types: tuple[str, ...] | None = ...,
    carrier_params: dict | None = ...,
    return_keys: bool = ...,
    return_left_out: Literal[True],
) -> tuple[Any, ...]: ...


def prepare_xshot_training_data(
    frames: pd.DataFrame,
    shots: pd.DataFrame,
    *,
    home_team_id: int | str | None = None,  # unused (goal resolved GK-based); kept for call symmetry
    feature_set: XShotFeatureSet = "faithful",
    horizon_seconds: float = 1.0,
    attacking_third_only: bool = True,
    shot_types: tuple[str, ...] | None = None,
    carrier_params: dict | None = None,
    return_keys: bool = False,
    return_left_out: bool = False,
) -> tuple[Any, ...]:
    """Build (features, labels, groups) for one match's frames -- the shared,
    public train/serve-parity entry point (spec §3.5).

    Applies the paper's data-curation domain filter (spec §4): keep only frames
    where (a) ``ball_state`` is "alive" or missing (a state that the source does not
    give is not known, so the frame stays, ADR-145), (b) a possession team is resolvable via
    ``infer_ball_carrier`` -> ``derive_team_in_possession`` (carrier params from
    ``carrier_params``, default the library default), and (c) when
    ``attacking_third_only`` (default True) the ball is in the in-possession
    team's attacking third. Labels come from :func:`build_xshot_labels` over
    ``shots`` filtered to ``shot_types`` (default {shot, shot_penalty,
    shot_freekick}). ``groups`` is ``game_id`` for match-stratified GroupKFold.

    Always returns the **faithful** class distribution (no subsampling): this is the
    train/serve-parity entry point, so contaminating it with a class-balance change
    would silently distort any downstream CV's eval folds + base-rate baselines. For
    wall-clock/memory control on large corpora, apply :func:`subsample_negatives` to a
    **training split only** (never the held-out/eval fold). [PR-S80: moved out of here.]

    Parameters
    ----------
    frames : pd.DataFrame
        Canonical tracking frames for one match.
    shots : pd.DataFrame
        Shot actions; columns ``game_id``/``period_id``/``team_id``/
        ``time_seconds`` (+ optionally ``type_name`` for shot-type filtering).
    home_team_id : int | str
        Accepted for call-site symmetry with the ``add_*``/``compute_*`` surfaces.

    Returns
    -------
    (features, labels, groups)
        ``features`` is a (n, 27) DataFrame; ``labels`` int 0/1; ``groups`` the
        per-row ``game_id``. With ``return_keys=True`` a 4th element is appended: a
        ``(game_id, period_id, frame_id)`` DataFrame row-aligned to ``features`` (the
        selected-frame identity, for keyed comparison across two feature computations;
        purely additive -- the default 3-tuple path is byte-identical). A frame whose label hangs
        on a shot with no time is left out, and one warning gives the count. With
        ``return_left_out=True`` the last element is that count, as ``{"label": n}``.

    Examples
    --------
    >>> # X, y, groups = prepare_xshot_training_data(frames, shots, home_team_id=1)

    See NOTICE for full bibliographic citations.
    """
    if feature_set == "extended":
        raise NotImplementedError("feature_set='extended' is not implemented; use 'faithful' or 'position_only'.")
    cp: dict = dict(carrier_params) if carrier_params else dict(_DEFAULT_CARRIER_PARAMS)
    types = _DEFAULT_SHOT_TYPES if shot_types is None else tuple(shot_types)

    work = frames
    if "stoppage_state" in frames.columns:  # ADR-130: dead frames and unknown label horizons are not training rows
        work = frames[training_frame_mask(frames, horizon_seconds=horizon_seconds)]
    elif "ball_state" in frames.columns:
        work = frames[frames["ball_state"].isna() | (frames["ball_state"].astype(str) == "alive")]
    if len(work) == 0:
        empty = pd.DataFrame(
            columns=(
                XSHOT_FEATURE_NAMES_POSITION_ONLY if feature_set == "position_only" else XSHOT_FEATURE_NAMES_FAITHFUL
            )
        )
        keys = [pd.DataFrame(columns=["game_id", "period_id", "frame_id"])] if return_keys else []
        left_out = [{"label": 0}] if return_left_out else []
        return (empty, np.zeros(0, dtype=int), np.zeros(0), *keys, *left_out)

    carrier = infer_ball_carrier(work, **cp)
    poss = derive_team_in_possession(work, carrier)
    poss = float_columns(poss, "time_seconds")  # one read of the column (ADR-141); a frame's time is its slice
    goal_map = resolve_defended_goals(work)

    feat_rows: list[pd.DataFrame] = []
    labels_idx: list[dict] = []
    key_rows: list[dict] = []  # ADDITIVE (return_keys): (game_id, period_id, frame_id) per selected row
    for (gid, pid, fid), grp in poss.groupby(["game_id", "period_id", "frame_id"], dropna=False):
        tip = grp["team_in_possession"].iloc[0]
        if pd.isna(tip):
            continue
        outfield = grp[~_flag(grp["is_ball"])]
        others = [t for t in outfield["team_id"].dropna().unique() if t != tip]
        if not others:
            continue
        def_team = others[0]
        goal_x = goal_map.get(gid, pid, def_team, allow_guess=True)
        if goal_x is None:
            continue
        if attacking_third_only:
            ball = grp[_flag(grp["is_ball"])]
            ball_x = float(ball["x"].iloc[0]) if len(ball) else float("nan")
            if not _ball_in_attacking_third(ball_x, goal_x):
                continue
        feat_rows.append(extract_xshot_features(grp, gk_team_id=def_team, goal_x=goal_x, feature_set=feature_set))
        labels_idx.append(
            {
                "game_id": gid,
                "period_id": pid,
                "time_seconds": frame_time(grp["time_seconds"].to_numpy(dtype=np.float64)),
                "team_in_possession": tip,
            }
        )
        if return_keys:
            key_rows.append({"game_id": gid, "period_id": pid, "frame_id": fid})

    # feature_set-appropriate column set -- "extended" is guarded out above, so this is
    # faithful/position_only. Single-sourced so the empty-path and the concat-select cannot drift
    # (a FAITHFUL select on a position_only frame raises KeyError: ['speed'] -- caught by the smoke).
    _names = XSHOT_FEATURE_NAMES_POSITION_ONLY if feature_set == "position_only" else XSHOT_FEATURE_NAMES_FAITHFUL

    if not feat_rows:
        empty = pd.DataFrame(columns=_names)
        keys = [pd.DataFrame(columns=["game_id", "period_id", "frame_id"])] if return_keys else []
        left_out = [{"label": 0}] if return_left_out else []
        return (empty, np.zeros(0, dtype=int), np.zeros(0), *keys, *left_out)

    features = pd.concat(feat_rows, ignore_index=True)[_names]
    fidx = pd.DataFrame(labels_idx)

    # ADR-126: the shot-type filter lives in build_xshot_labels (by type_id); pass the raw table.
    labels = build_xshot_labels(fidx, shots, horizon_seconds=horizon_seconds, shot_types=types).to_numpy()
    kept, left_out = without_open("prepare_xshot_training_data", label=np.isnan(labels))
    keys = [pd.DataFrame(key_rows, columns=["game_id", "period_id", "frame_id"])] if return_keys else []
    features, *keys = (t[kept].reset_index(drop=True) for t in (features, *keys))
    out = (features, labels[kept].astype(int), fidx["game_id"].to_numpy()[kept], *keys)
    return (*out, left_out) if return_left_out else out


def compute_xshot_occurrence(
    frames: pd.DataFrame,
    *,
    model: XShotOccurrenceModel | str | None = None,
    home_team_id: int | str | None = None,  # unused (goal resolved GK-based); kept for call symmetry
    pitch_control_cache=None,  # reserved for 'extended' (not used by 'faithful')
    link_frame_ids: set[int] | None = None,
) -> pd.DataFrame:
    """Add an ``xshot_occurrence`` column (P(shot within ~1 s)) per in-possession frame.

    Possession + defended goal are resolved with the carrier params stored in the
    model's metadata (R3), so serve-time selection matches training. Rows whose
    state is undefined get NaN. A frame whose features need a row that is missing (a row
    with no position, no ball row, no defending keeper row, or, for the velocity model, a
    ball with no velocity) gets NaN, counted in one warning (ADR-143). ``pitch_control_cache`` is accepted for forward
    compat with the (deferred) 'extended' variant but is valid only for canonical
    frames --- counterfactual callers must omit it. See NOTICE / spec §7.

    Examples
    --------
    >>> # out = compute_xshot_occurrence(frames, model=m, home_team_id=1)

    See NOTICE for full bibliographic citations.
    """

    def features_of(rows, feature_set, _game_id, _period_id, _team, *, defending_team, goal_x):
        return extract_xshot_features(rows, gk_team_id=defending_team, goal_x=goal_x, feature_set=feature_set)

    return score_frames(
        frames, "xshot_occurrence", XShotOccurrenceModel, model, link_frame_ids, features_of, warn_goal_gap=True
    )


@nan_safe_enrichment
def add_xshot_occurrence(
    actions: pd.DataFrame,
    frames: pd.DataFrame,
    *,
    model: XShotOccurrenceModel | str | None = None,
    links: pd.DataFrame | None = None,
    home_team_id: int | str | None = None,  # unused (goal resolved GK-based); kept for call symmetry
    pitch_control_cache=None,
) -> pd.DataFrame:
    """Enrich SPADL actions with an ``xshot_occurrence`` column (xS at the linked frame).

    xS is the **possessing team's** shot probability: an action by the team in
    possession at its linked frame receives a value; a defensive action by the
    non-possessing team at the same frame receives NaN by design (S1). NaN
    identifiers route to NaN output (ADR-003). ``links`` skips internal linking.

    Examples
    --------
    >>> # out = add_xshot_occurrence(actions, frames, model=m, home_team_id=1)

    See NOTICE for full bibliographic citations.
    """

    def compute(link_frame_ids):
        return compute_xshot_occurrence(frames, model=model, home_team_id=home_team_id, link_frame_ids=link_frame_ids)

    return _add_scores(actions, frames, "xshot_occurrence", compute, model=model, links=links)


def xshot_occurrence_xfns(
    *,
    model: XShotOccurrenceModel | str | None = None,
    home_team_id: int | str | None = None,  # unused (goal resolved GK-based); kept for call symmetry
    pitch_control_cache=None,
) -> list:
    """Factory returning a FrameAwareTransformer emitting xshot_occurrence_a0/_a1/_a2.

    NOT added to any default/union xfn list until weights ship (spec §9 / D1).

    Examples
    --------
    >>> # xfns = xshot_occurrence_xfns(home_team_id=1)

    See NOTICE for full bibliographic citations.
    """
    return _score_xfns(
        "xshot_occurrence", compute_xshot_occurrence, add_xshot_occurrence, model=model, home_team_id=home_team_id
    )


# ---- the training interface (``silly_kicks.tracking.XSHOT_TRAINING``) ---------------------------------------


def _model_class() -> type:
    """``XShotOccurrenceModel`` as this module holds it at call time (a patch of the attribute reaches it)."""
    return XShotOccurrenceModel


def _prepare_training_data(*args, **kwargs):
    """``prepare_xshot_training_data`` as this module holds it at call time (a patch of the attribute reaches it)."""
    return prepare_xshot_training_data(*args, **kwargs)


def _objective_class() -> type:
    from silly_kicks.tracking._two_arm_objective import TwoArmObjective

    return TwoArmObjective


def _cv_fold_plan(y, groups):
    from silly_kicks.tracking._two_arm_training import _cv_fold_plan as cv_fold_plan

    return cv_fold_plan(y, groups)


def _eval_fold(*args, **kwargs):
    from silly_kicks.tracking._two_arm_training import _eval_fold as eval_fold

    return eval_fold(*args, **kwargs)


def _gate_fold_xshot(x, y, fold_i, tr, te, params, *, seed=42, negative_subsample=None, return_oof=False):
    """xShot's gate fold: the shared fold at xShot's own pinned parameters."""
    return _gate_fold(
        x,
        y,
        fold_i,
        tr,
        te,
        params,
        pinned_params=_pinned_params,
        seed=seed,
        negative_subsample=negative_subsample,
        return_oof=return_oof,
    )


def _gate_combine(fold_results, positive_rate: float) -> dict:
    """The gate metrics from the folds in FOLD order, on the TRUE balance (``positive_rate`` = y.mean())."""
    kept = [r for r in fold_results if r is not None]
    lls = [r[0] for r in kept]
    brs = [r[1] for r in kept]
    prs = [r[2] for r in kept if r[2] is not None]
    base = float(positive_rate)
    return {
        "pr_auc": float(np.mean(prs)) if prs else float("nan"),
        "brier": float(np.mean(brs)) if brs else float("nan"),
        "log_loss": float(np.mean(lls)) if lls else float("inf"),
        "pr_auc_std": float(np.std(prs)) if prs else float("nan"),
        "positive_rate": base,
        "base_rate_brier": base * (1 - base),
        "n_usable_folds": len(lls),  # P5
    }


XSHOT_TRAINING = TwoArmTraining(
    name="xshot_occurrence",
    model_class=_model_class,
    feature_names={
        "faithful": tuple(XSHOT_FEATURE_NAMES_FAITHFUL),
        "position_only": tuple(XSHOT_FEATURE_NAMES_POSITION_ONLY),
    },
    prepare_training_data=_prepare_training_data,
    default_action_types=_DEFAULT_SHOT_TYPES,
    pinned_params=_pinned_params,
    skill_gates=skill_gates,
    objective_class=_objective_class,
    cv_fold_plan=_cv_fold_plan,
    eval_fold=_eval_fold,
    gate_fold_plan=_gate_fold_plan,
    gate_fold=_gate_fold_xshot,
    gate_combine=_gate_combine,
    carrier_params=DEFAULT_CARRIER_PARAMS,
    require_stoppage_state=require_stoppage_state,
)
