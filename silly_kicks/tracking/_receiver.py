"""Expected-receiver model — candidate feature extraction + geometric-proxy baseline.

Infers the INTENDED receiver of a pass from PRE-PASS state only (positions, and — owner variant —
the ball's release-velocity direction + candidate closing speed). It NEVER reads the pass end/loss
location: the pass-event angle is origin->end and is banned, so the only leakage-free release
direction is the ball's velocity vector at the release frame, which velocity-less SB360 freeze frames
do not carry. Hence:

- ``feature_set="public"`` (bundled default) = POSITIONS ONLY (``ball_dist``, ``lane_pressure``,
  ``space``) -- leakage-free on any provider.
- ``feature_set="owner"`` ADDS the velocity-derived ``release_dir_align`` + ``closing_speed`` and
  RAISES if the frame carries no velocity.

See NOTICE for full bibliographic citations (Power et al. 2017).
"""

from __future__ import annotations

import hashlib
import json
import warnings
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd

from silly_kicks._flags import _flag
from silly_kicks._missing import missing_rows
from silly_kicks.id_compat import canonical_id, ids_match, same_id
from silly_kicks.tracking._link_identity import (
    LinkedFrameRows,
    linked_frame_rows,
    pointers_by_action_row,
    require_links_bound,
)

_WEIGHTS_ROOT = Path(__file__).parent / "_receiver_weights"
_VARIANT_CACHE: dict[str, ReceiverModel] = {}


class IntegrityError(Exception):
    """Raised when a bundled receiver artifact fails an integrity guard (SHA / chirality / contract).

    Examples
    --------
    Raised by ``ReceiverModel.load`` on a tampered or mis-served bundle::

        try:
            ReceiverModel.load(path)
        except IntegrityError:
            ...  # re-fit; do not serve
    """


class NoReleaseDirectionError(Exception):
    """A single frame cannot yield the ball's release direction -- a PER-FRAME gap in a velocity provider
    (no ball row, or ~0 ball velocity), NOT a misconfiguration.

    Deliberately distinct from the ``KeyError`` ``_ball_release_dir`` raises when the frame set carries no
    ``vx``/``vy`` columns AT ALL: that means the owner variant was routed to a velocity-less provider (e.g.
    SB360) and MUST fail loud, never be swallowed into an empty-but-"successful" result. Callers skip/NaN a
    ``NoReleaseDirectionError`` (count it); they never catch the missing-columns ``KeyError``.

    Examples
    --------
    A caller skips a per-frame ball gap but lets a whole-frame-set misconfiguration surface::

        try:
            feats = receiver_candidate_features(action_row, frame, feature_set="owner")
        except NoReleaseDirectionError:
            ...  # ball-less frame -> skip this pass (count it); a missing vx/vy column still raises
    """


_PUBLIC_COLS = ["ball_dist", "lane_pressure", "space"]
_OWNER_EXTRA_COLS = ["release_dir_align", "closing_speed"]

#: The receiver model's feature columns per feature set: ``"public"`` (position-only, every provider) and
#: ``"owner"`` (adds the release-direction features, which need the ball's velocity). A trainer reads it for
#: its row schema; :func:`prepare_receiver_training_data` emits these columns.
RECEIVER_FEATURE_COLUMNS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {"public": tuple(_PUBLIC_COLS), "owner": tuple(_PUBLIC_COLS + _OWNER_EXTRA_COLS)}
)


@dataclass(frozen=True)
class ReceiverParams:
    """Parameters for candidate feature extraction + the geometric proxy.

    Examples
    --------
    >>> ReceiverParams().proxy_cone_deg
    45.0
    """

    lane_half_width_m: float = 3.0  # corridor half-width for lane_pressure
    proxy_cone_deg: float = 45.0  # forward cone for the geometric proxy
    pressure_scale_m: float = 4.0  # exp decay of a defender's lane-pressure contribution


def _acting_attacks_rtl(frame: pd.DataFrame, team_id) -> bool:
    """Does the acting team attack RIGHT-TO-LEFT in this frame's convention? (ADR-028)

    Real tracking frames (e.g. Gradient Sports) are home-attacks-right, and each player row carries
    ``team_attacking_direction``. SB360 snapshot frames and the synthetic probe frames carry no such
    column (or stamp ``"ltr"`` on both teams because a freeze-frame IS already action-LTR), so an absent
    column -> ``False`` -> no reflection. ``is_ball`` via ``to_numpy(dtype=bool)`` NOT ``.astype(bool)``
    on a possibly-object column (ADR-019).
    """
    if "team_attacking_direction" not in frame.columns:
        return False
    prow = frame[ids_match(frame["team_id"], team_id) & ~_flag(frame["is_ball"]).to_numpy()]
    return (not prow.empty) and str(prow["team_attacking_direction"].iloc[0]) == "rtl"


def _passer_xy(action_row: pd.Series, frame: pd.DataFrame) -> np.ndarray:
    """The passer position in the FRAME'S coordinate convention.

    ``start_x``/``start_y`` are SPADL action-LTR (the acting team attacks x=105); the frame players are
    in the frame convention. For an away-team action on a home-attacks-right frame these differ by a
    180-degree point reflection (ADR-028), so the action passer is reprojected into the frame -- keeping
    passer and frame-derived positions in ONE coordinate system. Byte-identical on aligned frames
    (SB360 ``ltr``, home GS, the probe frames): the model trains and serves on one convention.
    """
    x, y = float(action_row["start_x"]), float(action_row["start_y"])
    if _acting_attacks_rtl(frame, action_row["team_id"]):
        x, y = 105.0 - x, 68.0 - y
    return np.array([x, y], dtype=np.float64)


#: On identity-less frames (SB360, whose rows are numbered synthetic ids) the passer's real event id can
#: never match a frame row, so id-exclusion leaves the ACTOR as an acting-team candidate at ~the release
#: point -- where it sits ~on the pass ray (perpendicular ~0) and would WIN a trajectory label, mislabeling
#: the pass onto the passer (label 1 at ball_dist ~0, the inverse of truth). When id-exclusion matched no
#: passer, drop the acting-team candidate within this of the release. No-op where id-exclusion worked
#: (identity providers) -- gated on ``found.any()`` -- so a real teammate near the passer is never lost. A passer
#: row with no position is not found: the file can show this player at the release under another id (ADR-145).
_PASSER_EXCLUSION_M = 1.0


def _split_players(frame: pd.DataFrame, action_team, passer_id, *, passer_xy: np.ndarray | None = None):
    non_ball = frame[~_flag(frame["is_ball"]).to_numpy()]
    is_team = ids_match(non_ball["team_id"], action_team)
    is_passer = ids_match(non_ball["player_id"], passer_id)
    teammates = non_ball[is_team & ~is_passer]
    found = is_passer & ~missing_rows(non_ball, "x", "y")
    if passer_xy is not None and not found.any() and not teammates.empty:
        pxy = np.asarray(passer_xy, dtype=np.float64)
        d = np.linalg.norm(teammates[["x", "y"]].to_numpy(dtype=np.float64) - pxy, axis=1)
        # identity-less: drop the actor-as-candidate at the release (a missing distance drops nobody)
        teammates = teammates[~(d <= _PASSER_EXCLUSION_M)]
    opp_outfield = non_ball[~is_team & ~_flag(non_ball["is_goalkeeper"])]
    return teammates, opp_outfield


def _ball_release_dir(frame: pd.DataFrame) -> np.ndarray:
    """Unit vector of the ball's release velocity -- the only leakage-free release direction.

    Two DIFFERENT-severity failures (Q5): a missing ``vx``/``vy`` column is a whole-frame-set property --
    the owner variant was routed to a velocity-less provider -- and stays a LOUD ``KeyError`` (never
    swallowed). A missing ball row or ~0 velocity is a PER-FRAME gap in a velocity provider and raises
    :class:`NoReleaseDirectionError`, which the caller skips/NaNs and counts. The caller must not silently
    substitute the outcome-selected pass-event angle in either case.
    """
    if "vx" not in frame.columns or "vy" not in frame.columns:
        raise KeyError("release direction needs ball velocity (vx/vy) -- absent on this frame set")
    ball = frame[_flag(frame["is_ball"]).to_numpy()]
    if ball.empty:
        raise NoReleaseDirectionError("frame has no ball row -- cannot derive the release direction")
    v = np.array([float(ball["vx"].iloc[0]), float(ball["vy"].iloc[0])], dtype=np.float64)
    n = np.linalg.norm(v)
    if n < 1e-9:
        raise NoReleaseDirectionError("ball release velocity is ~0 -- no release direction")
    return v / n


def _lane_pressure(passer: np.ndarray, target: np.ndarray, def_pos: np.ndarray, p: ReceiverParams) -> float:
    """Sum of exp-decayed perpendicular distances for defenders inside the passer->target corridor.

    NaN when the passer, the target or a defender has no position: the sum is not known (ADR-145)."""
    if np.isnan(passer).any() or np.isnan(target).any() or np.isnan(def_pos).any():
        return float("nan")
    if def_pos.shape[0] == 0:
        return 0.0
    seg = target - passer
    seg_len = float(np.linalg.norm(seg))
    if seg_len < 1e-9:
        return 0.0
    u = seg / seg_len
    rel = def_pos - passer
    t = rel @ u  # projection along the segment
    perp = np.linalg.norm(rel - np.outer(t, u), axis=1)
    in_corridor = (t >= 0.0) & (t <= seg_len) & (perp <= p.lane_half_width_m)
    if not in_corridor.any():
        return 0.0
    return float(np.exp(-perp[in_corridor] / p.pressure_scale_m).sum())


def receiver_candidate_features(
    action_row: pd.Series,
    frame: pd.DataFrame,
    *,
    params: ReceiverParams | None = None,
    feature_set: str = "public",
) -> pd.DataFrame:
    """One row per passing-team teammate: pre-pass candidate features for intended-receiver scoring.

    Pure (does not mutate ``frame``). ``feature_set="public"`` is positions-only; ``"owner"`` adds the
    velocity-derived features and raises on a velocity-less frame. The action passer (SPADL action-LTR)
    is reprojected into the frame convention via the frame's ``team_attacking_direction`` (ADR-028), so
    passer and frame-derived positions share ONE coordinate system regardless of provider -- an away-team
    action on a home-attacks-right frame is not silently scored across two frames. ``lane_pressure`` is NaN
    when the action's start, the candidate or an opponent on the field has no position (ADR-145).

    Examples
    --------
    One row per passing-team teammate; the public set is positions-only::

        feats = receiver_candidate_features(action_row, frame, feature_set="public")
        # columns: candidate_id, ball_dist, lane_pressure, space
    """
    if feature_set not in ("public", "owner"):
        raise ValueError(f"feature_set must be 'public' or 'owner', got {feature_set!r}")
    p = params or ReceiverParams()
    passer = _passer_xy(action_row, frame)
    teammates, opp_outfield = _split_players(frame, action_row["team_id"], action_row["player_id"], passer_xy=passer)
    def_pos = opp_outfield[["x", "y"]].to_numpy(dtype=np.float64)

    if feature_set == "owner":
        ball_dir = _ball_release_dir(frame)
        if "vx" not in teammates.columns or "vy" not in teammates.columns:
            raise KeyError("owner feature_set needs candidate velocity (vx/vy)")

    rows = []
    for _, tm in teammates.iterrows():
        cand = np.array([float(tm["x"]), float(tm["y"])], dtype=np.float64)
        ray = cand - passer
        ray_len = float(np.linalg.norm(ray))
        space = float(np.linalg.norm(def_pos - cand, axis=1).min()) if def_pos.shape[0] else np.inf
        rec = {
            "candidate_id": canonical_id(tm["player_id"]),
            "ball_dist": ray_len,
            "lane_pressure": _lane_pressure(passer, cand, def_pos, p),
            "space": space,
        }
        if feature_set == "owner":
            u_ray = ray / ray_len if ray_len > 1e-9 else np.zeros(2)
            vel = np.array([float(tm["vx"]), float(tm["vy"])], dtype=np.float64)
            rec["release_dir_align"] = float(u_ray @ ball_dir)
            rec["closing_speed"] = float(vel @ u_ray)
        rows.append(rec)

    cols = ["candidate_id"] + _PUBLIC_COLS + (_OWNER_EXTRA_COLS if feature_set == "owner" else [])
    return pd.DataFrame(rows, columns=cols)


def geometric_proxy_receiver(
    action_row: pd.Series,
    frame: pd.DataFrame,
    *,
    params: ReceiverParams | None = None,
):
    """Baseline / fallback: the teammate best aligned with the ball's release-velocity ray.

    Requires ball velocity (GS-only). Returns the canonical candidate id, or ``None`` if no teammate
    falls within the forward cone, or if a teammate has no position and so can be the receiver (ADR-145).

    Examples
    --------
    The teammate best aligned with the ball's release-velocity ray::

        rid = geometric_proxy_receiver(action_row, frame)
    """
    p = params or ReceiverParams()
    ball_dir = _ball_release_dir(frame)  # raises on a velocity-less frame
    passer = _passer_xy(action_row, frame)
    teammates, _ = _split_players(frame, action_row["team_id"], action_row["player_id"], passer_xy=passer)
    if missing_rows(teammates, "x", "y").any():
        return None
    cos_min = float(np.cos(np.deg2rad(p.proxy_cone_deg)))
    best_id, best_align = None, cos_min
    for _, tm in teammates.iterrows():
        ray = np.array([float(tm["x"]) - passer[0], float(tm["y"]) - passer[1]], dtype=np.float64)
        n = float(np.linalg.norm(ray))
        if n < 1e-9:
            continue
        align = float((ray / n) @ ball_dir)
        if align >= best_align:
            best_id, best_align = canonical_id(tm["player_id"]), align
    return best_id


def variant_key_for_provider(provider: str) -> str:
    """Provider -> bundled receiver variant key. SkillCorner/GS get an owner variant if one is
    bundled; everything else the public default (resolved against what actually ships).

    Examples
    --------
    >>> variant_key_for_provider("gradientsports")
    'gs_owner'
    >>> variant_key_for_provider("statsbomb")
    'default'
    """
    return {"gradientsports": "gs_owner", "skillcorner": "skillcorner"}.get(provider, "default")


# Provider-preference keys (the non-"default" values variant_key_for_provider can emit) that gracefully
# degrade to the shipped 'default' when their own variant isn't bundled -- see ReceiverModel.from_variant.
_DEGRADABLE_VARIANT_KEYS = frozenset({"gs_owner", "skillcorner"})


# ---------------------------------------------------------------------------
# Training rows (the public port of the receiver trainer's extraction, cycle 3a)
# ---------------------------------------------------------------------------

#: Q2 label-admission lane width -- DELIBERATELY tighter than trajectory_weak_labels' 5.0 m TRAVEL gate
#: (which it overloads as its perpendicular bound). A candidate farther than this from the
#: release->reception ray is not "clearly the target": the pass is DROPPED (counted), never guessed onto
#: the nearest visible teammate -- which, on visibility-truncated SB360, would be a confident mislabel.
_LABEL_LANE_WIDTH_M = 2.0
_LABELING_STRATEGIES = ("id", "trajectory")
_ROW_KEY_COLUMNS = ("candidate_id", "label", "game_id", "action_id", "n_candidates")


def _trajectory_winner(teammates: pd.DataFrame, release: np.ndarray, reception: np.ndarray, lane_width: float):
    """``candidate_id`` of the teammate nearest the release->reception ray (forward of the passer), within
    ``lane_width`` (Q1 reception anchor + Q2 tight bound). ``None`` when none is clearly on the ray -- the
    pass is then dropped, never guessed onto the nearest visible teammate."""
    ray = reception - release
    length = float(np.linalg.norm(ray))
    if length < 1e-9:
        return None
    u = ray / length
    best_perp, best_id = np.inf, None
    for _, tm in teammates.iterrows():
        rel = np.array([float(tm["x"]), float(tm["y"])], dtype=np.float64) - release
        proj = float(rel @ u)
        if proj <= 0.0:  # forward of the passer only
            continue
        perp = float(np.linalg.norm(rel - proj * u))
        if perp < best_perp:
            best_perp, best_id = perp, canonical_id(tm["player_id"])
    return best_id if best_perp <= lane_width else None


def prepare_receiver_training_data(
    actions: pd.DataFrame, frames: pd.DataFrame, *, feature_set: str = "public", labeling_strategy: str = "id"
) -> pd.DataFrame:
    """The receiver model's training rows: per completed pass, one row per teammate candidate.

    The public port of the extraction that :class:`ReceiverModel` trains on (ADR-066: the features read
    the PRE-PASS state only; the label reads the outcome). Each completed pass (or cross) is linked to its
    frame; :func:`receiver_candidate_features` gives each teammate candidate's features, and one candidate
    is labelled the receiver:

    * ``labeling_strategy="id"`` (identity providers): the candidate whose real id is the observed
      next-touch receiver. A pass with no unique match on the frame is DROPPED.
    * ``labeling_strategy="trajectory"`` (identity-less SB360): the candidate nearest the
      release->reception ray, within 2.0 m. An ambiguous pass is DROPPED.

    Both anchor the reception on the SAME next-touch action that the label identity comes from (Q1). A
    ball-less owner frame (:class:`NoReleaseDirectionError`) skips its pass, never the match. So does a pass in
    which a candidate has no ``lane_pressure`` (ADR-145).

    Parameters
    ----------
    actions : pd.DataFrame
        SPADL actions of one match.
    frames : pd.DataFrame
        Tracking frames of the same match.
    feature_set : {"public", "owner"}
        The feature columns, as :data:`RECEIVER_FEATURE_COLUMNS` names them. ``"owner"`` adds the
        release-direction features, which need the ball's velocity (``vx``, ``vy``).
    labeling_strategy : {"id", "trajectory"}
        How the receiver is labelled (above).

    Returns
    -------
    pd.DataFrame
        The feature columns of ``feature_set``, then ``candidate_id``, ``label`` (1 for the receiver,
        else 0), ``game_id``, ``action_id`` and ``n_candidates``. Empty, with these columns, when no pass
        qualifies.

    Raises
    ------
    ValueError
        If ``labeling_strategy`` is not ``"id"`` or ``"trajectory"``, or ``feature_set`` is not ``"public"``
        or ``"owner"``.

    Examples
    --------
    Training rows of one SkillCorner match (identity provider)::

        from silly_kicks.tracking import prepare_receiver_training_data

        rows = prepare_receiver_training_data(actions, frames, feature_set="public", labeling_strategy="id")
        positives = rows[rows["label"] == 1]
    """
    from silly_kicks.spadl.config import actiontypes, results
    from silly_kicks.spadl.utils import _resolve_next_touch_positions, resolve_next_touch_receiver
    from silly_kicks.tracking import link_actions_to_frames

    if labeling_strategy not in _LABELING_STRATEGIES:
        raise ValueError(f"labeling_strategy must be one of {_LABELING_STRATEGIES}, got {labeling_strategy!r}")
    if feature_set not in RECEIVER_FEATURE_COLUMNS:  # up front: a match with no qualifying pass refuses too
        raise ValueError(f"feature_set must be 'public' or 'owner', got {feature_set!r}")
    type_ids = {n: i for i, n in enumerate(actiontypes)}
    pass_types = {type_ids["pass"], type_ids["cross"]}
    success = {n: i for i, n in enumerate(results)}["success"]
    feature_names = list(RECEIVER_FEATURE_COLUMNS["owner" if feature_set == "owner" else "public"])
    out_cols = [*feature_names, *_ROW_KEY_COLUMNS]

    links, _ = link_actions_to_frames(actions, frames)
    a = actions.reset_index(drop=True)  # positional alignment for _resolve_next_touch_positions/receiver
    positions = _resolve_next_touch_positions(a)  # Int64 positional index of the next same-team touch
    receiver = resolve_next_touch_receiver(a, positions=positions)  # id, from that SAME action (Q1)
    # each pass reads its OWN game's frame BY POSITION (spec 2026-11-08 tracking-batch section 4.9 W9.4, R8)
    frames_of = linked_frame_rows(actions, frames, links)
    rows = []
    for p, (_idx, act) in enumerate(a.iterrows()):  # p is the positional index (a is reset_index)
        if act["type_id"] not in pass_types or int(act["result_id"]) != success:
            continue  # train on COMPLETED passes only
        fr = frames_of[p]
        if fr.empty:
            continue
        try:
            feats = receiver_candidate_features(act, fr, feature_set=feature_set)
        except NoReleaseDirectionError:
            continue  # Q5: ball-less owner frame -> skip this pass (never crash the match)
        if feats.empty or feats["lane_pressure"].isna().any():
            continue
        if labeling_strategy == "id":
            obs = receiver.iloc[p]
            if obs is None or (isinstance(obs, float) and np.isnan(obs)) or obs is pd.NA:
                continue  # no resolvable receiver -> drop
            matches = [cid for cid in feats["candidate_id"] if same_id(cid, obs)]
            if len(matches) != 1:  # Q4: identity provider, receiver off-frame / not unique -> DROP
                continue
            winner = matches[0]
        else:  # trajectory
            npos = positions.iloc[p]
            if pd.isna(npos):
                continue  # no next touch -> no reception anchor -> drop
            nxt = a.iloc[int(npos)]
            attacks_rtl = _acting_attacks_rtl(fr, act["team_id"])  # reproject action coords -> frame coords

            def _to_frame(x, y, _rtl=attacks_rtl):
                return (105.0 - float(x), 68.0 - float(y)) if _rtl else (float(x), float(y))

            release = np.array(_to_frame(act["start_x"], act["start_y"]), dtype=np.float64)
            reception = np.array(_to_frame(nxt["start_x"], nxt["start_y"]), dtype=np.float64)
            # same passer-exclusion as the feature candidates, so the winner is always among them (Q4/A-F1)
            teammates, _opp = _split_players(fr, act["team_id"], act["player_id"], passer_xy=_passer_xy(act, fr))
            winner = _trajectory_winner(teammates, release, reception, _LABEL_LANE_WIDTH_M)
            if winner is None:  # Q2: ambiguous -> DROP (never all-zero, never label-nearest-regardless)
                continue
        for _, cf in feats.iterrows():
            rows.append(
                {
                    **{c: cf[c] for c in feature_names},
                    "candidate_id": cf["candidate_id"],
                    "label": 1 if same_id(cf["candidate_id"], winner) else 0,
                    "game_id": act["game_id"],
                    "action_id": act["action_id"],
                    "n_candidates": len(feats),
                }
            )
    if not rows:
        return pd.DataFrame(columns=out_cols)
    df = pd.DataFrame(rows)
    got, want = set(df.columns), set(out_cols)
    if got != want:  # the keys the rows ACTUALLY carry vs the declaration (4.77.1), never a selection
        raise AssertionError(f"receiver row schema drift: missing {sorted(want - got)}, extra {sorted(got - want)}")
    return df[out_cols]  # deterministic column order, AFTER the schema check


class ReceiverModel:
    """Per-candidate binary logistic P(intended receiver). sklearn at fit; pure-numpy at serve.

    ``feature_set`` fixes the feature columns (``"public"`` positions-only, ``"owner"`` + velocity),
    and is recorded in the artifact so a bundle can never be served with the wrong feature vector.

    Examples
    --------
    Fit on completed passes (observed receiver = label), then rank a pass's candidates::

        model = ReceiverModel("public").fit(candidate_features, labels)
        ranked = model.rank(action_row, frame)  # candidate_id -> P(intended), highest first
    """

    VERSION = "1.0.0"

    def __init__(self, feature_set: str = "public") -> None:
        if feature_set not in ("public", "owner"):
            raise ValueError(f"feature_set must be 'public' or 'owner', got {feature_set!r}")
        self.feature_set = feature_set
        self.feature_names = list(_PUBLIC_COLS + (_OWNER_EXTRA_COLS if feature_set == "owner" else []))
        self._coef: np.ndarray | None = None
        self._intercept: float = 0.0
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None
        self.shipped_variant: str | None = None
        self.params = ReceiverParams()

    # ---- fit ----
    def fit(self, features: pd.DataFrame, labels) -> ReceiverModel:
        """Fit the per-candidate logistic on candidate features + binary intended-receiver labels.

        Examples
        --------
        Train on completed-pass candidate rows (label 1 = the observed receiver)::

            model = ReceiverModel("public").fit(candidate_features, labels)
        """
        from sklearn.linear_model import LogisticRegression

        X = features[self.feature_names].to_numpy(float)
        y = np.asarray(labels, dtype=int)
        # Sanitize non-finite to NaN so nanmean/nanstd IGNORE them (symmetric with predict_candidates,
        # which fills non-finite with the stored mean). `space` is +inf for a candidate with no opponent
        # outfield players (L7); an inf poisons np.nanmean to inf and sklearn then raises on the NaN.
        X = np.where(np.isfinite(X), X, np.nan)
        mean = np.nanmean(X, axis=0)
        std_raw = np.nanstd(X, axis=0)
        std = np.where(std_raw > 1e-9, std_raw, 1.0)
        Xf = np.where(np.isfinite(X), X, mean[None, :])
        Xs = (Xf - mean) / std
        clf = LogisticRegression(max_iter=1000, solver="lbfgs").fit(Xs, y)  # the default strength (C=1, alpha=1)
        self._coef = clf.coef_[0].astype(float)
        self._intercept = float(clf.intercept_[0])
        self._mean, self._std = mean, std
        return self

    # ---- serve (pure numpy) ----
    def predict_candidates(self, features: pd.DataFrame) -> np.ndarray:
        """Per-row P(intended) for a candidate-feature frame (pure-numpy sigmoid, no sklearn).

        Examples
        --------
        Score each teammate row of a candidate-feature frame::

            probs = model.predict_candidates(candidate_features)
        """
        if self._coef is None or self._mean is None or self._std is None:
            raise RuntimeError("ReceiverModel not fitted/loaded.")
        X = features[self.feature_names].to_numpy(float)
        Xf = np.where(np.isfinite(X), X, self._mean[None, :])
        Xs = (Xf - self._mean) / self._std
        return 1.0 / (1.0 + np.exp(-(Xs @ self._coef + self._intercept)))

    def rank(self, action_row: pd.Series, frame: pd.DataFrame) -> pd.Series:
        """Candidate id -> P(intended), highest first. ``argmax`` = the intended receiver.

        Empty when a candidate has no ``lane_pressure`` (a missing position, ADR-145): the model would fill it
        with the mean of its training.

        Examples
        --------
        The intended receiver is the top-ranked candidate::

            ranked = model.rank(action_row, frame)
            intended = ranked.index[0]
        """
        try:
            feats = receiver_candidate_features(action_row, frame, params=self.params, feature_set=self.feature_set)
        except NoReleaseDirectionError:
            return pd.Series(dtype=float)  # owner serve on a ball-less frame -> no inference (Q5), NOT a crash
        if feats.empty or feats["lane_pressure"].isna().any():
            return pd.Series(dtype=float)
        p = self.predict_candidates(feats)
        return pd.Series(p, index=feats["candidate_id"].to_numpy()).sort_values(ascending=False)

    # ---- chirality / contract probes ----
    def _probe_action(self, frame: pd.DataFrame) -> pd.Series:
        # Derive the probe passer's team from a real OUTFIELD row, NEVER the ball. A ball belongs to no
        # team, so on the feature-contract probe frame its team_id is None; a None team makes every
        # `ids_match(team_id, None)` False -> zero teammates -> zero candidate rows -> an EMPTY contract
        # fingerprint, i.e. the ADR-011 feature-value prong is silently inert. The first non-ball row is
        # the attacking team on both probe frames, so this is byte-identical for chirality and non-empty
        # for the contract.
        non_ball = frame[~_flag(frame["is_ball"]).to_numpy()]
        ball = frame[_flag(frame["is_ball"]).to_numpy()].iloc[0]
        return pd.Series(
            {
                "player_id": "__probe_passer__",
                "team_id": non_ball["team_id"].iloc[0],
                "start_x": ball["x"],
                "start_y": ball["y"],
            }
        )

    def _chirality_predict(self, frame: pd.DataFrame) -> np.ndarray:
        # NOTE: every receiver feature is reflection-INVARIANT under a CONSISTENT whole-scene reflection
        # (ball_dist/space/lane_pressure are distances; the owner release_dir_align/closing_speed are dot
        # products of vectors that both flip). So a y-mirror in the extractor cannot move this fingerprint,
        # and the probe here keeps passer + frame in ONE convention (the passer is the frame's ball), so it
        # does NOT exercise the ADR-028 action-vs-frame MIX that a real away-team serve produces. That mix
        # is handled at extraction time by `_passer_xy` reprojecting the action passer into the frame; it
        # is NOT what this guard protects. Chirality here is a coarse predict-drift check (atol=1e-3); the
        # fine-grained feature-value guard is the feature contract.
        feats = receiver_candidate_features(
            self._probe_action(frame), frame, params=self.params, feature_set=self.feature_set
        )
        return self.predict_candidates(feats)

    def _contract_extract(self) -> np.ndarray:
        from silly_kicks.tracking._feature_contract import contract_probe_frame

        frame = contract_probe_frame()
        feats = receiver_candidate_features(
            self._probe_action(frame), frame, params=self.params, feature_set=self.feature_set
        )
        return feats[self.feature_names].to_numpy(float).ravel()

    def _contract_constants(self) -> dict[str, float]:
        # Only constants LOAD-BEARING on the served extractor (ADR-050): lane_half_width_m + pressure_scale_m
        # both shape `lane_pressure`. proxy_cone_deg is DELIBERATELY absent -- it drives only the geometric
        # proxy baseline, never a served feature, so declaring it would spuriously invalidate a bundle on a
        # proxy-only change. It still round-trips losslessly via the serialized `params` block.
        return {
            "lane_half_width_m": self.params.lane_half_width_m,
            "pressure_scale_m": self.params.pressure_scale_m,
        }

    # ---- serialization (pickle-free JSON envelope) ----
    def to_dict(self) -> dict:
        """Pickle-free JSON envelope (coef/mean/std + feature_set + chirality + feature-contract blocks).

        Examples
        --------
        The serialisable payload embedded in a bundle::

            payload = model.to_dict()
        """
        from silly_kicks.tracking._chirality import chirality_fingerprint
        from silly_kicks.tracking._feature_contract import feature_contract

        if self._coef is None or self._mean is None or self._std is None:
            raise RuntimeError("ReceiverModel not fitted/loaded; nothing to serialize.")
        return {
            "version": self.VERSION,
            "feature_set": self.feature_set,
            "feature_names": self.feature_names,
            "coef": self._coef.tolist(),
            "intercept": self._intercept,
            "mean": self._mean.tolist(),
            "std": self._std.tolist(),
            "shipped_variant": self.shipped_variant,
            "params": asdict(self.params),
            "chirality": chirality_fingerprint(self._chirality_predict),
            "feature_contract": feature_contract(self._contract_extract, constants=self._contract_constants()),
        }

    @classmethod
    def from_dict(cls, d: dict) -> ReceiverModel:
        """Rebuild a model from its :meth:`to_dict` payload (no integrity checks -- see :meth:`load`).

        Examples
        --------
        Round-trip through the JSON payload::

            model = ReceiverModel.from_dict(payload)
        """
        m = cls(feature_set=d.get("feature_set", "public"))
        m.feature_names = list(d["feature_names"])
        m._coef = np.asarray(d["coef"], dtype=float)
        m._intercept = float(d["intercept"])
        m._mean = np.asarray(d["mean"], dtype=float)
        m._std = np.asarray(d["std"], dtype=float)
        m.shipped_variant = d.get("shipped_variant")
        # Restore params (M2): without this a non-default-params bundle reloads with default params, so
        # verify_feature_contract compares default constants against the stored ones and RAISES (a bundle
        # that cannot load), and rank()/proxy would extract with the wrong params (train/serve skew).
        if d.get("params"):
            m.params = ReceiverParams(**d["params"])
        return m

    @staticmethod
    def _sha(path: Path) -> str:
        text = (path / "model.json").read_text(encoding="utf-8").replace("\r\n", "\n")
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def save(self, path: Path | str) -> None:
        """Write ``model.json`` + ``SHA256SUMS`` to a bundle directory.

        Examples
        --------
        Persist a fitted model::

            model.save("silly_kicks/tracking/_receiver_weights/default")
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        (path / "model.json").write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        (path / "SHA256SUMS").write_text(f"{self._sha(path)}  model.json\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str, *, legacy_override: bool = False) -> ReceiverModel:
        """Load a bundle, verifying SHA + chirality + feature contract (raises :class:`IntegrityError`).

        Examples
        --------
        Load a bundled variant directory::

            model = ReceiverModel.load("silly_kicks/tracking/_receiver_weights/default")
        """
        from silly_kicks.tracking._chirality import verify_chirality
        from silly_kicks.tracking._feature_contract import verify_feature_contract

        path = Path(path)
        want = (path / "SHA256SUMS").read_text(encoding="utf-8").split()[0]
        if want != cls._sha(path):
            raise IntegrityError(f"ReceiverModel integrity check failed at {path}")
        d = json.loads((path / "model.json").read_text(encoding="utf-8"))
        m = cls.from_dict(d)
        verify_chirality(
            chirality_fingerprint_of(m),
            d.get("chirality"),
            legacy_override=legacy_override,
            model_name="ReceiverModel",
            error_cls=IntegrityError,
        )
        verify_feature_contract(
            m._feature_contract_block(),
            d.get("feature_contract"),
            legacy_override=legacy_override,
            model_name="ReceiverModel",
            error_cls=IntegrityError,
        )
        return m

    def _feature_contract_block(self) -> dict:
        from silly_kicks.tracking._feature_contract import feature_contract

        return feature_contract(self._contract_extract, constants=self._contract_constants())

    @classmethod
    def from_variant(cls, variant: str = "default") -> ReceiverModel:
        """Load a bundled variant by key (cached); ``variant_key_for_provider`` maps a provider to one.

        Examples
        --------
        Serve the variant a provider should use::

            model = ReceiverModel.from_variant(variant_key_for_provider("statsbomb"))
        """
        if variant in _VARIANT_CACHE:
            return _VARIANT_CACHE[variant]
        wdir = _WEIGHTS_ROOT / variant
        if not (wdir / "SHA256SUMS").exists():
            # "Resolved against what actually ships": a provider-preference key whose own variant is not
            # bundled degrades to the public 'default' (DYNAMIC -- a future cycle that earns gs_owner
            # simply ships the dir and it is used automatically). An UNKNOWN key still raises, so a typo
            # is never silently served the default.
            if variant in _DEGRADABLE_VARIANT_KEYS:
                warnings.warn(
                    f"No bundled receiver weights for {variant!r}; serving the public 'default' "
                    "(resolved against what actually ships).",
                    stacklevel=2,
                )
                m = cls.from_variant("default")
                _VARIANT_CACHE[variant] = m
                return m
            raise FileNotFoundError(
                f"No bundled receiver weights for {variant!r} at {wdir}. Train via scripts/train_receiver_model.py."
            )
        m = cls.load(wdir)
        _VARIANT_CACHE[variant] = m
        return m


def chirality_fingerprint_of(model: ReceiverModel) -> dict:
    """The behavioural chirality fingerprint used at load to detect a y-mirror-mis-served artifact.

    Examples
    --------
    The fingerprint block embedded in a saved bundle::

        fp = chirality_fingerprint_of(model)  # {version, frame_sha256, outputs}
    """
    from silly_kicks.tracking._chirality import chirality_fingerprint

    return chirality_fingerprint(model._chirality_predict)


def _link_and_index(actions, frames, links):
    from silly_kicks.tracking import link_actions_to_frames

    if links is None:
        links, _ = link_actions_to_frames(actions, frames)
    # Each action reads its pointer BY POSITION, and the frame of its OWN game and period (spec 2026-11-08
    # tracking-batch section 4.9 W9.4). An action_id-keyed dict pairs an action with another game's pointer,
    # and a frame_id-keyed dict reads the frame of another period or game. `links` must be built from exactly
    # this `actions` frame, in this row order.
    frame_ids = pointers_by_action_row(actions, links)["frame_id"].to_numpy()
    return frame_ids, LinkedFrameRows(actions, frames)


def resolve_intended_receiver(
    actions: pd.DataFrame,
    frames: pd.DataFrame,
    *,
    model: ReceiverModel | None = None,
    links: pd.DataFrame | None = None,
) -> pd.Series:
    """Intended-receiver ``player_id`` per action (``model=None`` -> the geometric proxy).

    Pure (no input mutation). An action whose frame is unlinked, or whose inference yields nothing, gets
    ``pd.NA``. NOTE: ``model=None`` uses the geometric proxy, which needs the ball's release velocity. A
    velocity-less frame SET (no ``vx``/``vy`` columns at all, e.g. SB360 freeze frames) RAISES loud -- the
    proxy was misrouted; it never silently substitutes the outcome-selected pass-event angle. A single
    ball-less frame within a velocity provider yields ``pd.NA`` for that action (Q5). A public ``model`` is
    positions-only and velocity-free.

    Examples
    --------
    Intended-receiver id per action (``model=None`` uses the geometric proxy)::

        receivers = resolve_intended_receiver(actions, frames, model=model)
    """
    require_links_bound(actions, links)  # W9.5: caller links bind to `actions`
    frame_ids, frame_rows = _link_and_index(actions, frames, links)
    # One value per action ROW, indexed by action_id: a dict keyed on action_id keeps one entry for an id
    # that repeats (a second game, a gamestate slot).
    action_ids: list = []
    receivers: list = []
    for i, (_, act) in enumerate(actions.iterrows()):
        action_ids.append(act["action_id"])
        fr = frame_rows.get(i, frame_ids[i])
        if fr.empty:
            receivers.append(pd.NA)
            continue
        if model is None:
            try:
                rid = geometric_proxy_receiver(act, fr)
            except NoReleaseDirectionError:
                rid = None  # per-frame ball gap -> pd.NA (Q5); missing vx/vy COLUMNS still raises loud
            receivers.append(pd.NA if rid is None else rid)  # normalize proxy miss to pd.NA (L6)
        else:
            ranked = model.rank(act, fr)
            receivers.append(ranked.index[0] if not ranked.empty else pd.NA)
    if not action_ids:
        return pd.Series({}, name="intended_receiver_id")
    return pd.Series(receivers, index=pd.Index(action_ids), name="intended_receiver_id")


def intended_receiver_positions(
    actions: pd.DataFrame,
    frames: pd.DataFrame,
    *,
    model: ReceiverModel | None = None,
    links: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """``(action_id, x, y, source)`` -- the intended receiver's frame position, for de-leaking the
    failed-pass target. ``source`` in ``{intended_receiver, geometric_proxy}``. Pure; NaN on a miss.

    Examples
    --------
    The intended receiver's frame position, for de-leaking the failed-pass target::

        pos = intended_receiver_positions(actions, frames, model=model)
        # columns: action_id, receiver_id, x, y, source
    """
    require_links_bound(actions, links)  # W9.5: caller links bind to `actions`
    frame_ids, frame_rows = _link_and_index(actions, frames, links)
    source = "geometric_proxy" if model is None else "intended_receiver"
    rows = []
    for i, (_, act) in enumerate(actions.iterrows()):
        aid = act["action_id"]
        fr = frame_rows.get(i, frame_ids[i])
        x = y = np.nan
        rid = pd.NA
        if not fr.empty:
            if model is None:
                try:
                    rid = geometric_proxy_receiver(act, fr)
                except NoReleaseDirectionError:
                    rid = None  # per-frame ball gap -> pd.NA (Q5); missing vx/vy COLUMNS still raises loud
                if rid is None:
                    rid = pd.NA  # normalize proxy miss to pd.NA (L6)
            else:
                ranked = model.rank(act, fr)
                rid = ranked.index[0] if not ranked.empty else pd.NA
            if rid is not pd.NA:
                match = fr[ids_match(fr["player_id"], rid) & ~_flag(fr["is_ball"]).to_numpy()]
                if not match.empty:
                    x, y = float(match["x"].iloc[0]), float(match["y"].iloc[0])
        rows.append({"action_id": aid, "receiver_id": rid, "x": x, "y": y, "source": source})
    return pd.DataFrame(rows, columns=["action_id", "receiver_id", "x", "y", "source"])
