"""Ghost-substitution counterfactual engine (spec §4)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:  # pragma: no cover - typing only
    # TYPE_CHECKING-only, matching `_pin_defended_goal`'s function-local import of the seam:
    # `silly_kicks.tracking` is public (so the ADR-037 allowlist permits it), but gkdv keeps
    # tracking out of its module-level import graph. Annotations are strings here anyway --
    # `from __future__ import annotations` is on -- so nothing needs it at runtime.
    from silly_kicks.tracking import GoalMap

# ADR-019 mandates this seam repo-wide for every id comparison. It is a PUBLIC module
# (`silly_kicks.id_compat`, promoted in 4.53.0 from `tracking/_id_compat.py`) precisely
# because it is a repo-wide requirement rather than a tracking internal -- so importing it
# is not an exemption from gkdv's public-seams-only rule, it IS the rule.
#
# `home_team_id` is a caller-supplied scalar of uncontrolled dtype, and a raw `==`/`!=`
# against an id COLUMN is the single most damaging bug shape in this codebase (measured live
# at spadl/utils.py: an object-string `team_id` vs an int scalar makes `!=` True for EVERY
# row). The guard on that boundary is the ENUMERATED registry
# (`tests/invariants/conftest_id_scalar.py`'s `PUBLIC_ID_SCALAR_ENTRIES`, asserted by
# `tests/invariants/test_public_id_scalar_registry.py`), which calls each public entry point
# twice -- matched and mismatched-but-value-equal scalar -- and requires identical output.
# It replaced an AST lint that was incomplete by construction: safe and unsafe uses are the
# IDENTICAL AST, separable only by the scalar's provenance, which no syntactic rule can see.
from silly_kicks._flags import _flag
from silly_kicks._missing import by_number, float_columns, missing_rows
from silly_kicks.id_compat import align_join_keys, canonical_id, ids_equal, same_id
from silly_kicks.spadl import config as spadlconfig

#: Attacking-third predicate: ball within this distance of the attacked goal (spec §4.1).
_DOMAIN_BALL_TO_GOAL_M = 35.0

_FIELD_LENGTH = spadlconfig.field_length  # 105.0
_GOAL_Y = spadlconfig.field_width / 2.0  # 34.0

#: Frame-key grain. One (game_id, period_id, frame_id) triple is ONE unit of drop accounting.
_FRAME_KEYS = ["game_id", "period_id", "frame_id"]

# Drop reasons (spec §4.1). Frames with a missing/NaN GK block are dropped-and-COUNTED,
# never scored as Delta = 0 -- a zero delta from a missing keeper reads as "no deterrence"
# and biases keeper aggregates toward the null.
_DROP_BALL_MISSING = "ball_row_missing"
_DROP_BALL_NOT_ALIVE = "ball_not_alive"
_DROP_BALL_COORDS = "ball_coordinates_missing"
_DROP_NO_POSSESSION = "no_possession"
_DROP_NO_DEFENDING_TEAM = "no_defending_team"
_DROP_NO_GOAL_MAP = "no_goal_map_entry"
_DROP_GOAL_MAP_DEGENERATE = "goal_map_degenerate"
_DROP_BALL_FAR = "ball_far_from_attacked_goal"
_DROP_NO_DEFENDING_GK = "no_defending_gk"
# A defending keeper row with no position: the keeper is there and its place is not known, so the frame is
# dropped-and-counted under its own reason, never read as a frame with no keeper (ADR-143 point 7).
_DROP_DEFENDING_GK_POSITION_MISSING = "defending_gk_position_missing"
# TF-64: a keeper PRESENT with finite but extrapolated coordinates (visibility False on a
# detection-aware provider) passes the has_defending_gk finite-coord test; this reason drops-and-
# counts it so Delta is never scored on an ~80%-extrapolated keeper (E7, ADR-109). Distinct from
# _DROP_NO_DEFENDING_GK (keeper absent) and _DROP_DEFENDING_GK_POSITION_MISSING (keeper row, no position).
_DROP_KEEPER_UNDETECTED = "keeper_undetected"
_DROP_STRIDE = "stride_skipped"
# The serving seam returned no ghost for the frame, or (ADR-143) it served the DEFENDING keeper a ghost with no
# position. The token means both.
_DROP_NO_GHOST = "no_ghost_served"

#: The probe's ghost-target contract, DECLARED HERE rather than imported from
#: ``tracking/_model_eval.py``: gkdv consumes tracking's PUBLIC seams only, and
#: ``_TARGET_COLUMNS`` is private there. The two are pinned together by a cross-package
#: contract test (``tests/gkdv/test_provenance_to_targets.py``) that fails loudly if either
#: side drifts -- which is what a data contract between packages should look like.
_TARGET_COLUMNS = ("game_id", "period_id", "frame_id", "target_x", "target_y", "ghost_clamped", "ghost_out_of_box")

#: Provenance columns, in emission order. `drop_reason` is NaN on a SCORED row.
_PROVENANCE_COLUMNS = [
    "game_id",
    "period_id",
    "frame_id",
    "gk_team_id",
    "defending_team_id",
    "player_id",
    "is_goalkeeper_source",
    "ghost_gr_x",
    "ghost_gr_y",
    "ghost_x",
    "ghost_y",
    "displacement_m",
    "ghost_clamped",
    "ghost_out_of_box",
    "drop_reason",
]


@dataclass(frozen=True)
class GkdvParams:
    """Registered knobs for the GKDV v1 counterfactual. Frozen; echoed into GkdvReport.

    Examples
    --------
    >>> GkdvParams().possession_stride
    5
    """

    #: Sample every Nth eligible frame per possession (cost control, spec §5).
    possession_stride: int = 5
    #: Ball-to-attacked-goal distance bounding the domain, metres.
    domain_ball_to_goal_m: float = _DOMAIN_BALL_TO_GOAL_M
    #: Pitch-control method for the threat arm. HARD CONSTRAINT, not guidance: lambda_gk
    #: exists ONLY on SpearmanParams, so any other method silently produces a GK-BLIND arm.
    #: Validated fail-loud in __post_init__ -- the field is kept (rather than hard-wired) so
    #: the constraint is self-documenting and a future GK-aware method can join the allowlist.
    pitch_control_method: str = "spearman"
    #: GK control-rate multiplier. FORWARDED by the threat arm into
    #: ``SpearmanParams(lambda_gk=...)`` -- it is the ONLY mechanism by which the arm sees the
    #: keeper at all, which is what ``pitch_control_method``'s guard above is defending. The
    #: default equals ``SpearmanParams.lambda_gk``, so leaving it alone is byte-identical to
    #: passing no params; changing it genuinely changes the arm's keeper gain.
    lambda_gk: float = 3.0
    #: Ghost keeps the factual keeper's velocity (minimal-intervention counterfactual).
    ghost_keeps_actual_velocity: bool = True

    #: Methods that carry a GK term. Only these may score the threat arm.
    _GK_AWARE_METHODS = ("spearman",)

    def __post_init__(self) -> None:
        """Fail at CONSTRUCTION, not at call time, on a GK-blind pitch-control method."""
        if self.pitch_control_method not in self._GK_AWARE_METHODS:
            raise ValueError(
                f"pitch_control_method={self.pitch_control_method!r} is GK-BLIND: lambda_gk "
                f"exists only on SpearmanParams, so a ghost-GK substitution through it loses "
                f"the keeper's control-rate multiplier entirely and the threat arm would "
                f"measure nothing about the keeper. Allowed: {self._GK_AWARE_METHODS}."
            )


@dataclass(frozen=True)
class GkdvReport:
    """Run-level audit. Echoes the params actually used -- registration without
    traceability is not registration.

    Examples
    --------
    >>> GkdvReport(params=GkdvParams(), n_frames_in=0, n_frames_scored=0,
    ...            drop_reasons={}, n_clamped=0, n_out_of_box=0).n_frames_scored
    0
    """

    params: GkdvParams
    n_frames_in: int
    n_frames_scored: int
    drop_reasons: dict
    n_clamped: int
    n_out_of_box: int
    n_frame_rows_left_out: int = 0
    """The frame rows with no ``period_id``: each is in no frame, so ``n_frames_in`` does not count it (ADR-141)."""
    n_ball_state_unknown: int = 0
    """The frames with a ball row and no ball state: the source does not say it, and the frame stays (ADR-145). It is no
    drop reason."""


#: Module-level default so callers get the frozen params without a call in the signature
#: default (ruff B008 forbids that, and its own guidance is a module-level singleton).
_DEFAULT_PARAMS = GkdvParams()


def _id_key(values) -> pd.Series:
    """Canonical id key as an object Series, mapped through the SCALAR ``canonical_id`` truth.

    PRIMARY ROLE: building **hashable composite keys** for set membership -- the
    ``(game_id, period_id, frame_id, team_id)`` tuples this module zips into sets. There is
    no ``ids_equal`` equivalent for that: element-wise comparison helpers answer "are these
    two columns equal", not "give me one canonical scalar per row that hashes consistently
    across dtypes". Two frames carrying the same id as ``2`` and ``"2"`` must land on the
    same tuple key, and only a per-element canonicalization delivers that.

    It originally ALSO guarded ``_same_team`` against an integral float stored in an object
    column -- the shape ``infer_ball_carrier`` then emitted for ``ball_carrier_team_id``,
    which canonicalized to ``"2.0"`` against the frames' ``"2"`` and made ``ids_equal`` False
    for EVERY row. That defect is now fixed at the source (``infer_ball_carrier`` restores
    its source dtype; ``canonical_id_series`` probes object CONTENT), so ``_same_team`` no
    longer needs the pre-mapping -- but the set-key uses are not redundant and remain.
    """
    return pd.Series(values).map(canonical_id).astype(object)


def _same_team(a, b) -> np.ndarray:
    """Dtype-safe element-wise team identity (ADR-019).

    Calls ``ids_equal`` directly. The former ``_id_key`` pre-mapping here was verified
    redundant rather than assumed: a differential test over every ordered pair of ten id
    representations (int64, Int64, float64, object-of-float, object-of-int, object-of-str,
    string, mixed, NA-bearing, genuine string ids) found ZERO divergence between the bare and
    wrapped forms once ``silly_kicks.id_compat`` was fixed. Tolerance of a caller-supplied boxed-object
    ``carrier=`` is pinned by
    ``test_object_boxed_carrier_team_id_still_resolves_the_defending_keeper``.
    """
    return ids_equal(pd.Series(a), pd.Series(b)).to_numpy()


def _pin_defended_goal(frames: pd.DataFrame) -> GoalMap:
    """The ONE goal-map instance (spec §4.2), reused for the defended-goal flip AND for
    defending-keeper selection. Never re-derived on counterfactual frames -- goal-map drift
    across the two legs would contaminate the delta.

    Re-keyed on CANONICAL ids (ADR-019): the upstream map keys on raw groupby values, so a
    lookup with a differently-boxed-but-value-equal id would miss and present as a plausible
    pile of ``no_goal_map_entry`` drops rather than as the dtype bug it is.
    """
    from silly_kicks.tracking import resolve_defended_goals

    # The seam canonicalizes its own keys, so the local re-key this replaced is gone.
    return resolve_defended_goals(frames)


def _goal_lookup(goal_map, game_id, period_id, team_id) -> float:
    """Goal-map lookup returning NaN (a counted drop) rather than raising on a miss.

    The ``None -> NaN`` conversion is load-bearing: ``_DROP_NO_GOAL_MAP`` keys on NaN, and
    ``float(None)`` raises.
    """
    end = goal_map.get(game_id, period_id, team_id, allow_guess=True)
    return float("nan") if end is None else float(end)


def _apply_domain(
    frames: pd.DataFrame,
    *,
    carrier: pd.DataFrame,
    goal_map: GoalMap,
    params: GkdvParams,
    scored_frame_keys: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the frame keys into ``(eligible, dropped)`` per the spec §4.1 domain.

    Returns one row per ``(game_id, period_id, frame_id)`` on BOTH sides, so the two
    partition the input exactly -- that conservation is what makes the drop accounting
    trustworthy. ``eligible`` carries the pinned per-frame context (possession team,
    defending team, both goal ends) so nothing downstream re-derives it.
    """
    frames, carrier = float_columns(frames, "period_id"), float_columns(carrier, "period_id")
    players = frames[~_flag(frames["is_ball"])]
    ball = frames[_flag(frames["is_ball"])]

    keys = frames[_FRAME_KEYS].dropna(subset=["period_id"])  # a frame row with no period is in no frame (ADR-141)
    keys = keys.drop_duplicates()
    keys = keys.sort_values(["game_id", "period_id", "frame_id"], key=by_number).reset_index(drop=True)

    # --- ball facts -------------------------------------------------------------------
    ball_slim = ball.drop_duplicates(subset=_FRAME_KEYS, keep="first")[[*_FRAME_KEYS, "x", "y", "ball_state"]].rename(
        columns={"x": "ball_x", "y": "ball_y"}
    )
    work = keys.merge(ball_slim.assign(has_ball_row=True), on=_FRAME_KEYS, how="left")

    # --- possession (caller-suppliable => a cross-source join; ADR-019) -----------------
    carrier_slim = carrier[[*_FRAME_KEYS, "ball_carrier_team_id"]].drop_duplicates(subset=_FRAME_KEYS, keep="first")
    left, right = align_join_keys(work, carrier_slim, list(_FRAME_KEYS))
    # The work table keeps its own keys: the aligned copy may spell them as text, and the next join is with the
    # frames' own teams.
    found = left.merge(right, on=_FRAME_KEYS, how="left", validate="m:1")["ball_carrier_team_id"]
    work = work.assign(possession_team_id=found)

    # --- the defending team = the OTHER team on the pitch this (game, period) ----------
    team_keys = players[["game_id", "period_id", "team_id"]].dropna(subset=["team_id"]).drop_duplicates()
    cand = work[[*_FRAME_KEYS, "possession_team_id"]].merge(team_keys, on=["game_id", "period_id"], how="left")
    # ids_equal is column-vs-column and dtype-safe; a raw != would mark every row a
    # candidate under an Int64-vs-object mismatch and silently pick the WRONG keeper.
    # With nobody in possession no team defends, and of two candidates none is known to. Each such frame is
    # dropped, and its row names no team (ADR-145).
    cand = cand[cand["possession_team_id"].notna() & ~_same_team(cand["team_id"], cand["possession_team_id"])]
    if len(cand):
        n_cand = cand.groupby(_FRAME_KEYS, dropna=False).size().rename("n_defending")
        defending = (
            cand.drop_duplicates(subset=_FRAME_KEYS, keep=False)
            .set_index(_FRAME_KEYS)["team_id"]
            .rename("defending_team_id")
        )
        work = work.join(n_cand, on=_FRAME_KEYS).join(defending, on=_FRAME_KEYS)
        work["n_defending"] = work["n_defending"].fillna(0).astype(int)
    else:
        work["n_defending"] = 0
        work["defending_team_id"] = pd.NA

    # --- pinned goal ends ---------------------------------------------------------------
    # The ATTACKED goal is the goal the DEFENDING team defends -- NOT `goal_map[possession]`,
    # which is the goal the attackers defend at the OTHER end. Conflating the two puts every
    # in-domain frame ~85 m from its "attacked" goal and silently empties the domain.
    work["defended_goal_x"] = [
        _goal_lookup(goal_map, g, p, t)
        for g, p, t in zip(work["game_id"], work["period_id"], work["defending_team_id"], strict=True)
    ]
    work["possession_defends_x"] = [
        _goal_lookup(goal_map, g, p, t)
        for g, p, t in zip(work["game_id"], work["period_id"], work["possession_team_id"], strict=True)
    ]
    work["attacked_goal_x"] = work["defended_goal_x"]

    # --- defending GK presence (finite coordinates) -------------------------------------
    gk_rows = players[_flag(players["is_goalkeeper"])]
    # a keeper row of the frame, with or without a position: it tells a keeper with no position from no keeper
    gk_listed = set(
        zip(
            _id_key(gk_rows["game_id"]),
            _id_key(gk_rows["period_id"]),
            _id_key(gk_rows["frame_id"]),
            _id_key(gk_rows["team_id"]),
            strict=True,
        )
    )
    gk_ok = gk_rows[gk_rows["x"].notna() & gk_rows["y"].notna()]
    # Canonical keys on BOTH sides (ADR-019) -- a raw tuple-set membership test is a raw
    # `==` in disguise and would silently report "no defending GK" on a dtype mismatch.
    gk_present = set(
        zip(
            _id_key(gk_ok["game_id"]),
            _id_key(gk_ok["period_id"]),
            _id_key(gk_ok["frame_id"]),
            _id_key(gk_ok["team_id"]),
            strict=True,
        )
    )
    work["has_defending_gk"] = [
        (g, p, f, t) in gk_present
        for g, p, f, t in zip(
            _id_key(work["game_id"]),
            _id_key(work["period_id"]),
            _id_key(work["frame_id"]),
            _id_key(work["defending_team_id"]),
            strict=True,
        )
    ]

    # TF-64 detection-gate: a keeper present-but-undetected on a detection-aware provider
    # has finite EXTRAPOLATED coords, so it passes `has_defending_gk`; exclude it from the detected set
    # (function-local import -- the gkdv<->tracking idiom). Non-detection-aware providers and an empty
    # keeper set leave `gk_det == gk_ok`, so `has_detected_defending_gk == has_defending_gk` and the
    # new drop never fires (byte-identical).
    from silly_kicks.tracking import detected_mask, detection_aware_provider

    _gk_prov = detection_aware_provider(players)
    if _gk_prov is None or gk_ok.empty:
        gk_det = gk_ok
    else:
        gk_det = gk_ok[detected_mask(gk_ok["visibility"], provider=_gk_prov)]
    gk_detected_present = set(
        zip(
            _id_key(gk_det["game_id"]),
            _id_key(gk_det["period_id"]),
            _id_key(gk_det["frame_id"]),
            _id_key(gk_det["team_id"]),
            strict=True,
        )
    )
    work["has_detected_defending_gk"] = [
        (g, p, f, t) in gk_detected_present
        for g, p, f, t in zip(
            _id_key(work["game_id"]),
            _id_key(work["period_id"]),
            _id_key(work["frame_id"]),
            _id_key(work["defending_team_id"]),
            strict=True,
        )
    ]

    # --- first-failing-reason cascade ---------------------------------------------------
    ball_dist = np.hypot(
        work["ball_x"].to_numpy(dtype=float) - work["attacked_goal_x"].to_numpy(dtype=float),
        work["ball_y"].to_numpy(dtype=float) - _GOAL_Y,
    )
    reason = pd.Series(pd.NA, index=work.index, dtype="object")

    def _mark(mask: np.ndarray, why: str) -> None:
        reason.loc[reason.isna() & pd.Series(mask, index=work.index)] = why

    _mark(work["has_ball_row"].isna().to_numpy(), _DROP_BALL_MISSING)
    # a missing state is not known, and the frame stays (ADR-145); a known one that is not "alive" drops it
    _mark((work["ball_state"].notna() & (work["ball_state"] != "alive")).to_numpy(), _DROP_BALL_NOT_ALIVE)
    _mark((work["ball_x"].isna() | work["ball_y"].isna()).to_numpy(), _DROP_BALL_COORDS)
    _mark(work["possession_team_id"].isna().to_numpy(), _DROP_NO_POSSESSION)
    _mark((work["n_defending"] != 1).to_numpy(), _DROP_NO_DEFENDING_TEAM)
    _mark(
        (work["defended_goal_x"].isna() | work["possession_defends_x"].isna()).to_numpy(),
        _DROP_NO_GOAL_MAP,
    )
    # Both teams mapped to the SAME end: an unusable goal map for this frame (upstream
    # is_goalkeeper mis-flag). Dropped-and-counted rather than silently scored at one end.
    _mark(
        (work["defended_goal_x"] == work["possession_defends_x"]).to_numpy(dtype=bool),
        _DROP_GOAL_MAP_DEGENERATE,
    )
    _mark(~np.isfinite(ball_dist) | (ball_dist > float(params.domain_ball_to_goal_m)), _DROP_BALL_FAR)
    has_gk = work["has_defending_gk"].to_numpy(dtype=bool)
    has_gk_row = np.array(
        [
            key in gk_listed
            for key in zip(
                _id_key(work["game_id"]),
                _id_key(work["period_id"]),
                _id_key(work["frame_id"]),
                _id_key(work["defending_team_id"]),
                strict=True,
            )
        ],
        dtype=bool,
    )
    _mark(has_gk_row & ~has_gk, _DROP_DEFENDING_GK_POSITION_MISSING)
    _mark(~has_gk, _DROP_NO_DEFENDING_GK)
    # TF-64: keeper present (has_defending_gk) but undetected (extrapolated) -> counted drop, after
    # the absent-keeper reason so the two never collide in the first-failing cascade.
    _mark(
        work["has_defending_gk"].to_numpy(dtype=bool) & ~work["has_detected_defending_gk"].to_numpy(dtype=bool),
        _DROP_KEEPER_UNDETECTED,
    )

    # NOTE on `_DROP_NO_GOAL_MAP`: it is now a REACHABLE branch, and this note used to say the
    # opposite. Pre-ADR-055 the claim held -- `defended_goal_x` was total, returning some end for
    # every group, so a lookup drawn from the same `players` population could not miss. The seam
    # that replaced it is deliberately PARTIAL: a `(game, period, team)` with an NA team identity
    # or all-NaN coordinates lands in `unresolved` and `GoalMap.get` returns None, which
    # `_goal_lookup` converts to NaN precisely so this drop reason can key on it. Reaching it is
    # the correct outcome for a frame whose ends cannot be established -- the alternative is the
    # confident 105.0 the old code produced. Still deliberately WITHOUT an all-miss raise: an
    # untestable raise is not a guard, it is unexercised code.

    # --- stride (cost control, spec §5) OR injected whole-unit survivor set (ADR-119) ---
    # Counted as a drop reason, NOT silently discarded, so the report still conserves.
    # v1 does not segment possessions: the stride runs over the ordered eligible frames
    # within each (game_id, period_id). Documented limitation, not a hidden approximation.
    #
    # The stride survivor SELECTION is a whole-unit rank (a cumcount over the globally-ordered
    # eligible frames), so windowing the scoring shifts the phase and keeps a DIFFERENT set of
    # frames (idsse canary: whole-unit 12421,12426,... vs windowed 12420,12425,...). For windowed
    # Stage-2 scoring the caller computes the selection ONCE whole-unit
    # (``select_gkdv_scored_frames``) and injects it here as ``scored_frame_keys``: the per-frame
    # domain above still runs (pinning the context the serving/arms need), only the global
    # cumcount is bypassed. Eligible-pre-stride frames NOT in the injected set are stride-skipped
    # -- same drop reason, same conservation, just decided whole-unit. ``scored_frame_keys=None``
    # keeps the internal stride and is byte-identical for every existing caller.
    surviving = work.index[reason.isna()]
    if scored_frame_keys is not None:
        # Canonical composite keys on BOTH sides (ADR-019): a raw tuple-set membership test is a
        # raw `==` in disguise and would silently drop every frame on a dtype mismatch.
        keep = set(
            zip(
                _id_key(scored_frame_keys["game_id"]),
                _id_key(scored_frame_keys["period_id"]),
                _id_key(scored_frame_keys["frame_id"]),
                strict=True,
            )
        )
        surv_keys = zip(
            _id_key(work.loc[surviving, "game_id"]),
            _id_key(work.loc[surviving, "period_id"]),
            _id_key(work.loc[surviving, "frame_id"]),
            strict=True,
        )
        drop = np.array([k not in keep for k in surv_keys], dtype=bool)
        reason.loc[surviving[drop]] = _DROP_STRIDE
    else:
        stride = int(params.possession_stride)
        if stride > 1:
            rank = work.loc[surviving].groupby(["game_id", "period_id"], dropna=False).cumcount()
            reason.loc[surviving[(rank % stride != 0).to_numpy()]] = _DROP_STRIDE

    work["drop_reason"] = reason
    eligible = work[work["drop_reason"].isna()].drop(columns=["drop_reason"]).reset_index(drop=True)
    dropped = work[work["drop_reason"].notna()][[*_FRAME_KEYS, "defending_team_id", "drop_reason"]]
    return eligible, dropped.reset_index(drop=True)


def _build_provenance(
    frames: pd.DataFrame,
    *,
    served: pd.DataFrame,
    eligible: pd.DataFrame,
    dropped: pd.DataFrame,
) -> pd.DataFrame:
    """Per-(frame, gk_team) provenance for eligible frames + one row per dropped frame.

    Both teams' keepers are kept (that is what the serving seam returns, and ``_metric``
    consumes the pair); selecting the DEFENDING one is :func:`provenance_to_targets`'s job.
    """
    players = frames[~_flag(frames["is_ball"])]
    gk_rows = players[_flag(players["is_goalkeeper"])].drop_duplicates(subset=[*_FRAME_KEYS, "team_id"], keep="first")
    actual_cols = [*_FRAME_KEYS, "team_id", "x", "y", "player_id"]
    if "is_goalkeeper_source" in gk_rows.columns:
        actual_cols.append("is_goalkeeper_source")
    actual = gk_rows[actual_cols].rename(columns={"team_id": "gk_team_id", "x": "actual_x", "y": "actual_y"})

    ctx = eligible[[*_FRAME_KEYS, "defending_team_id"]]
    left, right = align_join_keys(served, ctx, list(_FRAME_KEYS))
    scored = left.merge(right, on=_FRAME_KEYS, how="inner")
    left, right = align_join_keys(scored, actual, [*_FRAME_KEYS, "gk_team_id"])
    scored = left.merge(right, on=[*_FRAME_KEYS, "gk_team_id"], how="left")

    if len(scored):
        # Frame coordinates come straight from the serve (ADR-089 both-axes inverse); gkdv no
        # longer re-derives them. The legacy `ghost_y = ghost_gr_y` was x-only and mislocated an
        # away-team keeper once the ghost-GK model became both-axes -- `scored` already carries the
        # serve's correct ghost_x/ghost_y (from serve_ghost_gk_positions, merged above).
        scored["displacement_m"] = np.hypot(
            scored["ghost_x"].to_numpy(dtype=float) - scored["actual_x"].to_numpy(dtype=float),
            scored["ghost_y"].to_numpy(dtype=float) - scored["actual_y"].to_numpy(dtype=float),
        )
    else:
        for col in ("ghost_x", "ghost_y", "displacement_m"):
            scored[col] = pd.Series(dtype=float)
    scored["drop_reason"] = pd.Series(pd.NA, index=scored.index, dtype="object")
    # A served ghost with no position is no ghost (ADR-143). A frame whose DEFENDING keeper has one leaves the
    # scored set, so the unserved path below drops and counts it once (``no_ghost_served``): never scored
    # with the actual keeper in the ghost's place (a made Delta of 0), and never a raise.
    if len(scored):
        defending_row = np.asarray(_same_team(scored["gk_team_id"], scored["defending_team_id"]), dtype=bool)
        ghost_ok = np.isfinite(scored[["ghost_x", "ghost_y"]].to_numpy(dtype=float)).all(axis=1)
        bad = defending_row & ~ghost_ok
        if bad.any():
            frame_key = list(
                zip(_id_key(scored["game_id"]), _id_key(scored["period_id"]), _id_key(scored["frame_id"]), strict=True)
            )
            bad_keys = {k for k, b in zip(frame_key, bad, strict=True) if b}
            scored = scored.loc[[k not in bad_keys for k in frame_key]].reset_index(drop=True)

    # Eligible frames the serving seam returned nothing for are DROPS, not silent absences.
    served_keys = set(
        zip(
            _id_key(scored["game_id"]),
            _id_key(scored["period_id"]),
            _id_key(scored["frame_id"]),
            strict=True,
        )
    )
    unserved_mask = np.array(
        [
            (g, p, f) not in served_keys
            for g, p, f in zip(
                _id_key(eligible["game_id"]),
                _id_key(eligible["period_id"]),
                _id_key(eligible["frame_id"]),
                strict=True,
            )
        ],
        dtype=bool,
    )
    unserved = eligible.loc[unserved_mask, [*_FRAME_KEYS, "defending_team_id"]].copy()
    unserved["drop_reason"] = _DROP_NO_GHOST

    drop_rows = pd.concat([dropped, unserved], ignore_index=True) if len(unserved) else dropped
    out = pd.concat([scored, drop_rows], ignore_index=True)
    for col in _PROVENANCE_COLUMNS:
        if col not in out.columns:
            out[col] = pd.NA
    # bool(NaN) is True, so a null flag would silently widen the probe's trusted stratum.
    # Nullable "boolean" keeps DROPPED rows honestly NA while scored rows stay real booleans.
    for col in ("ghost_clamped", "ghost_out_of_box"):
        out[col] = out[col].astype("boolean")
    prov = out[_PROVENANCE_COLUMNS]
    prov = prov.sort_values(["game_id", "period_id", "frame_id", "gk_team_id"], na_position="last", key=by_number)
    return prov.reset_index(drop=True)


def _write_back(frames: pd.DataFrame, *, provenance: pd.DataFrame, params: GkdvParams) -> pd.DataFrame:
    """Substitute the ghost for the DEFENDING keeper. PURE -- returns a new frame."""
    out = frames.copy()
    scored = provenance[provenance["drop_reason"].isna()]
    defending = scored[_same_team(scored["gk_team_id"], scored["defending_team_id"])]
    if not len(defending):
        return out

    gk_mask = (_flag(out["is_goalkeeper"]) & ~_flag(out["is_ball"])).to_numpy()
    gk_side = out.loc[gk_mask, [*_FRAME_KEYS, "team_id"]].rename(columns={"team_id": "gk_team_id"})
    ghost_side = defending[[*_FRAME_KEYS, "gk_team_id", "ghost_x", "ghost_y"]]
    # ADR-019: the join keys are canonicalized on BOTH sides before the merge. A raw merge
    # here would either raise on a numeric-vs-object key or silently match nothing, which
    # would return the FACTUAL frames labelled as counterfactual -- a silent Delta == 0.
    left, right = align_join_keys(gk_side, ghost_side, [*_FRAME_KEYS, "gk_team_id"])
    joined = left.merge(right, on=[*_FRAME_KEYS, "gk_team_id"], how="left")
    joined.index = gk_side.index

    # Every scored DEFENDING ghost is finite (``_build_provenance`` drops a frame whose defending keeper is served a
    # ghost with no position), so a keeper row with no ghost here is a keeper of a frame that is not scored, or the
    # attacking keeper, and it keeps its actual position.
    hit_mask = joined["ghost_x"].notna().to_numpy() & joined["ghost_y"].notna().to_numpy()
    hits = joined.index[hit_mask]
    if len(hits):
        # F1b (ADR-106): store the ghost coords back at the frame's own dtype (float32), else pandas 3's
        # masked setitem raises LossySetitemError on a float64 RHS.
        out.loc[hits, "x"] = joined.loc[hits, "ghost_x"].to_numpy(dtype=float).astype(str(out["x"].dtype))
        out.loc[hits, "y"] = joined.loc[hits, "ghost_y"].to_numpy(dtype=float).astype(str(out["y"].dtype))
        if not params.ghost_keeps_actual_velocity:
            # Registered sensitivity variant (spec §4.5): a teleported-but-still-moving
            # ghost projects the ACTUAL keeper's momentum from the ghost position.
            for col in ("vx", "vy", "speed"):
                if col in out.columns:
                    out.loc[hits, col] = 0.0
    return out


def select_gkdv_scored_frames(
    frames: pd.DataFrame,
    *,
    carrier: pd.DataFrame | None = None,
    goal_map: GoalMap | None = None,
    params: GkdvParams = _DEFAULT_PARAMS,
) -> pd.DataFrame:
    """The whole-unit frame keys that gkdv would score (the stride survivor selection).

    PURE: never mutates ``frames``.

    The ``possession_stride`` survivor set is a whole-unit rank -- a ``cumcount`` over the
    globally-ordered eligible frames of each ``(game_id, period_id)`` (spec §5). A windowed caller
    cannot reproduce it window-by-window: re-ranking over a smaller eligible set shifts the phase and
    keeps DIFFERENT frames. This runs the §4.1 domain + stride ONCE over the whole unit and returns
    the survivor keys, to inject into every window via
    :func:`build_ghost_frames`'s ``scored_frame_keys=``. It is cheap -- the domain has no
    pitch-control / DAS grids, so a positions-only whole-unit pass is bounded.

    ``carrier`` / ``goal_map`` default-``None`` resolve internally (mirroring
    :func:`build_ghost_frames`); pass the SAME instances you pass to the windowed
    ``build_ghost_frames`` calls so the whole-unit selection and the windowed domain agree.

    Returns
    -------
    pd.DataFrame
        One row per scored frame, columns ``game_id, period_id, frame_id``.

    Examples
    --------
    Score two windows under one whole-unit survivor set, byte-identical to whole-unit::

        from silly_kicks.gkdv import build_ghost_frames, select_gkdv_scored_frames
        from silly_kicks.tracking import infer_ball_carrier, resolve_defended_goals

        carrier = infer_ball_carrier(unit_frames)
        goal_map = resolve_defended_goals(unit_frames)
        survivors = select_gkdv_scored_frames(unit_frames, carrier=carrier, goal_map=goal_map)
        # per window:
        build_ghost_frames(window_frames, home_team_id=1, carrier=carrier, goal_map=goal_map,
                           scored_frame_keys=survivors)
    """
    from silly_kicks.tracking import infer_ball_carrier

    src = frames  # never mutated
    if carrier is None:
        carrier = infer_ball_carrier(src)
    if goal_map is None:
        goal_map = _pin_defended_goal(src)
    eligible, _dropped = _apply_domain(src, carrier=carrier, goal_map=goal_map, params=params)
    return eligible[list(_FRAME_KEYS)].reset_index(drop=True)


def build_ghost_frames(
    frames: pd.DataFrame,
    *,
    model=None,
    home_team_id: int | str,
    carrier: pd.DataFrame | None = None,
    goal_map: GoalMap | None = None,
    scored_frame_keys: pd.DataFrame | None = None,
    params: GkdvParams = _DEFAULT_PARAMS,
) -> tuple[pd.DataFrame, pd.DataFrame, GkdvReport]:
    """Build the ghost-keeper counterfactual frames plus per-frame provenance.

    PURE: never mutates ``frames``.

    Domain (spec §4.1): alive ball, in-possession team attacking, ball within
    ``params.domain_ball_to_goal_m`` of the attacked goal, defending-GK row present.
    Frames with no defending keeper row (``no_defending_gk``), or with such a row that has
    no position (``defending_gk_position_missing``), are **dropped-and-counted, never scored as
    Delta = 0** -- a zero delta from a missing keeper reads as "no deterrence" and biases
    keeper aggregates toward the null.

    ``counterfactual_frames`` is the FULL input with the defending keeper substituted, so
    consumers MUST restrict to the scored frames (``provenance["drop_reason"].isna()``, or
    :func:`provenance_to_targets`) rather than differencing every frame -- a dropped frame
    is byte-identical across the two legs and would contribute exactly the Delta = 0 this
    domain exists to exclude.

    The write-back rule above is prose; the gate that enforces it is
    ``tests/gkdv/test_engine.py::test_writeback_moves_the_DEFENDING_keeper_and_ONLY_that_keeper``.

    ``provenance`` keys per ``(game_id, period_id, frame_id, gk_team_id)`` and carries BOTH
    teams' served keepers on a scored frame, plus exactly ONE row per dropped frame. That row
    names no ``defending_team_id`` where no team, or more than one, can be the defending one (ADR-145). A frame
    whose DEFENDING keeper is served a ghost with no position is dropped as ``no_ghost_served``,
    the same token as a frame with no served ghost (ADR-143). The attacking keeper's ghost is
    carried as served (NaN = no ghost) and is never written back.
    ``report`` counts FRAMES (not provenance rows), so
    ``n_frames_scored + sum(drop_reasons.values()) == n_frames_in`` holds exactly.

    Parameters
    ----------
    carrier : pd.DataFrame, optional
        Precomputed :func:`~silly_kicks.tracking.infer_ball_carrier` output. Pinned ONCE
        and shared by the domain filter and the serving seam (spec §4.2). When omitted it
        is inferred here using the model's recorded ``carrier_params`` when ``model`` is a
        ``GhostGkModel`` instance; pass ``model`` as an instance (or supply ``carrier``) if
        those params matter, since a variant NAME cannot be resolved without reaching into
        tracking privates.
    goal_map : GoalMap, optional
        Precomputed :func:`~silly_kicks.tracking.resolve_defended_goals` output, pinned ONCE over
        the whole unit and reused for every window. The defended-goal end is a whole-unit estimator
        (the mean GK x per game/period/team); resolved per window it is a smaller-sample estimator
        that disagrees with the whole-unit value on sparse-detection providers (~7.1% of skillcorner
        team-frames), which shifts the delta. When omitted it is resolved here from ``frames`` --
        byte-identical for a caller that scores the whole unit in one call. The same instance feeds
        BOTH the §4.1 domain filter and the ghost-serving flip, so a windowed caller must inject it
        to keep both consistent.
    scored_frame_keys : pd.DataFrame, optional
        The whole-unit stride survivor selection (``game_id, period_id, frame_id``) from
        :func:`select_gkdv_scored_frames`, pinned ONCE over the whole unit. The ``possession_stride``
        survivor set is a whole-unit rank (a ``cumcount`` over the globally-ordered eligible frames),
        so scoring a window re-ranks over a smaller eligible set and keeps a DIFFERENT phase; a whole-
        unit GoalMap/carrier does not fix it (the rank is independent of both). When provided, the
        internal stride is replaced by "keep the eligible frames whose key is in this set" -- the
        per-frame §4.1 domain still runs, so a key outside the domain is NOT resurrected. When omitted
        (``None``) the internal stride runs and the result is byte-identical for every existing caller
        (ADR-119).

    Returns
    -------
    (counterfactual_frames, provenance, report)

    Examples
    --------
    The three returns are used together: the counterfactual frames feed the arms, the
    provenance says WHICH frames may be differenced, and the report is the audit trail::

        from silly_kicks.gkdv import build_ghost_frames

        ghost_frames, provenance, report = build_ghost_frames(frames, home_team_id=1)

        scored = provenance.loc[provenance["drop_reason"].isna()]
        report.n_frames_scored           # frames that passed the §4.1 domain
        report.drop_reasons              # {reason: count} for everything excluded

    ``ghost_frames`` is the FULL input with the defending keeper moved, NOT just the
    scored subset -- so differencing it against ``frames`` wholesale silently averages in
    a ``0.0`` for every out-of-domain frame. Restrict to ``scored`` (or use
    :func:`provenance_to_targets`) first.

    The frame counts reconcile exactly, which is the cheapest way to confirm nothing was
    quietly discarded::

        assert report.n_frames_scored + sum(report.drop_reasons.values()) == report.n_frames_in

    Pass ``model`` as a ``GhostGkModel`` INSTANCE (or supply ``carrier`` yourself) when the
    model's recorded ``carrier_params`` matter: a variant NAME cannot be resolved to those
    params without reaching into tracking privates, so the defaults would be used instead.
    """
    from silly_kicks.tracking import infer_ball_carrier, serve_ghost_gk_positions

    src = float_columns(frames, "period_id")  # never mutated; a missing period is read once, here (ADR-141)

    if carrier is None:
        carrier_params = getattr(model, "carrier_params", None)
        carrier = infer_ball_carrier(src, **carrier_params) if carrier_params else infer_ball_carrier(src)

    if goal_map is None:
        goal_map = _pin_defended_goal(src)  # ONE instance, spec §4.2
    eligible, dropped = _apply_domain(
        src, carrier=carrier, goal_map=goal_map, params=params, scored_frame_keys=scored_frame_keys
    )

    served = serve_ghost_gk_positions(
        src,
        model=model,
        home_team_id=home_team_id,
        carrier=carrier[[*_FRAME_KEYS, "ball_carrier_team_id"]],
        link_frame_ids=set(eligible["frame_id"].unique()),
        goal_map=goal_map,
    )
    prov = _build_provenance(src, served=served, eligible=eligible, dropped=dropped)
    cf = _write_back(frames, provenance=prov, params=params)  # the caller's own table, in its own dtypes

    scored_rows = prov[prov["drop_reason"].isna()]
    drop_reasons = {str(k): int(v) for k, v in prov["drop_reason"].dropna().value_counts().to_dict().items()}
    no_period = missing_rows(src, "period_id")  # a frame row with no period is in no frame (ADR-141)
    ball = src[_flag(src["is_ball"]) & ~no_period].drop_duplicates(_FRAME_KEYS)
    report = GkdvReport(
        params=params,
        n_frames_in=len(src.loc[~no_period, _FRAME_KEYS].drop_duplicates()),
        n_frames_scored=len(scored_rows[_FRAME_KEYS].drop_duplicates()),
        drop_reasons=drop_reasons,
        n_clamped=int(scored_rows["ghost_clamped"].fillna(False).astype(bool).sum()),
        n_out_of_box=int(scored_rows["ghost_out_of_box"].fillna(False).astype(bool).sum()),
        n_frame_rows_left_out=int(no_period.sum()),
        n_ball_state_unknown=int(ball["ball_state"].isna().sum()),
    )
    # The invariant guards the ghost that is written back: the DEFENDING keeper's (``_write_back``). The attacking
    # keeper's served ghost is carried in the provenance as served (NaN = no ghost for that keeper) and is never
    # written back or read for a value, so its NaN neither drops the frame nor raises (ADR-143).
    defending_scored = scored_rows[_same_team(scored_rows["gk_team_id"], scored_rows["defending_team_id"])]
    if len(defending_scored) and not np.isfinite(defending_scored[["ghost_x", "ghost_y"]].to_numpy(dtype=float)).all():
        raise ValueError(  # an invariant: _build_provenance drops a defending ghost with no position (ADR-143)
            "build_ghost_frames produced a non-finite ghost coordinate on a SCORED frame. "
            "Pitch control silently DROPS NaN-coordinate rows (_spearman.py dropna), so a "
            "NaN ghost would make the keeper vanish rather than error."
        )
    return cf, prov, report


def _select_defending_keeper(
    scored: pd.DataFrame,
    *,
    frames: pd.DataFrame,
    home_team_id: int | str,
) -> pd.DataFrame:
    """Keep the DEFENDING team's keeper per frame, using the §4.2 pinned goal map.

    ``home_team_id`` is cross-checked against the goal map: it is the same caller-supplied
    scalar :func:`build_ghost_frames` threads into the ghost feature extractor, so a
    mismatch (wrong match, or an id-dtype mismatch) means those features were built against
    a bogus home team. Failing here is the cheapest place to learn that.
    """
    goal_map = _pin_defended_goal(frames)
    # Both pools, and via the MAPPINGS rather than by iterating the GoalMap itself: a GoalMap is
    # not iterable (it is a frozen dataclass, not a dict), and `_goal_lookup` reads it with
    # `allow_guess=True`, so a team present only in `guessed` is still a team these frames map.
    mapped_teams = [key[2] for key in (*goal_map.resolved, *goal_map.guessed)]
    if not any(same_id(t, home_team_id) for t in mapped_teams):
        raise ValueError(
            f"provenance_to_targets: home_team_id={home_team_id!r} matches no team in these "
            f"frames (teams present: {sorted({str(t) for t in mapped_teams})}). Either the "
            "frames are from a different match, or the id dtypes disagree (ADR-019)."
        )
    if "defending_team_id" not in scored.columns:
        raise ValueError(
            "provenance_to_targets: provenance is missing 'defending_team_id'. The defending "
            "keeper is PINNED by the engine (spec §4.2) and must not be re-derived here."
        )
    return scored[_same_team(scored["gk_team_id"], scored["defending_team_id"])]


def provenance_to_targets(
    provenance: pd.DataFrame,
    *,
    frames: pd.DataFrame,
    home_team_id: int | str,
) -> pd.DataFrame:
    """Project the engine's provenance frame onto the probe's ``_TARGET_COLUMNS`` contract.

    The provenance frame and the targets frame are DIFFERENT views and this adapter is the
    only supported bridge (spec §4.6):

    * renames ``ghost_x``/``ghost_y`` -> ``target_x``/``target_y``;
    * DROPS dropped frames (the probe requires finite coordinates on every row);
    * selects the **defending-team** keeper via the pinned goal map, so the result carries
      exactly one row per ``(game_id, period_id, frame_id)`` -- the serving seam writes
      BOTH teams' keepers and a naive pass-through would either trip the probe's uniqueness
      check or silently select the wrong keeper;
    * guarantees both flags are non-null (``bool(NaN)`` is ``True``, which would silently
      shrink the probe's trusted stratum).

    Examples
    --------
    The supported bridge from the engine to the GK-substitution probe::

        from silly_kicks.gkdv import build_ghost_frames, provenance_to_targets

        _, provenance, _ = build_ghost_frames(frames, home_team_id=1)
        targets = provenance_to_targets(provenance, frames=frames, home_team_id=1)

        # exactly one row per scored frame, with finite coordinates on every row:
        assert not targets.duplicated(["game_id", "period_id", "frame_id"]).any()
        assert targets[["target_x", "target_y"]].notna().all().all()

    Passing ``provenance`` to the probe directly does NOT work and does not fail cleanly.
    The serving seam writes BOTH teams' keepers per scored frame, so a naive pass-through
    either trips the probe's uniqueness check or -- worse -- selects the ATTACKING
    keeper, silently measuring the wrong player. This adapter applies the pinned goal map
    to keep the defending one, drops the dropped frames, and forces both flags non-null
    (``bool(NaN)`` is ``True``, which would quietly inflate the probe's trusted stratum).
    """
    scored = provenance[provenance["drop_reason"].isna()].copy()
    defending = _select_defending_keeper(scored, frames=frames, home_team_id=home_team_id)
    out = defending.rename(columns={"ghost_x": "target_x", "ghost_y": "target_y"})
    out["ghost_clamped"] = out["ghost_clamped"].fillna(False).astype(bool)
    out["ghost_out_of_box"] = out["ghost_out_of_box"].fillna(False).astype(bool)
    out = out[list(_TARGET_COLUMNS)]
    if out.duplicated(subset=list(_FRAME_KEYS)).any():
        raise ValueError(
            "provenance_to_targets produced >1 row per (game_id, period_id, frame_id) -- "
            "the defending-keeper selection failed. Do NOT pass both teams' keepers."
        )
    return out.reset_index(drop=True)
