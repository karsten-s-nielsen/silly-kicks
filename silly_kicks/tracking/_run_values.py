"""TF-35 off-ball run detection + valuation (ADR-042).

Two pure primitives, kept apart so the expensive half is optional:

* :func:`detect_off_ball_runs` -- geometry only. One row per qualifying
  (action, runner) pair, positions emitted in SPADL action-LTR (ADR-028).
* :func:`value_off_ball_runs` -- attaches a pitch-control x threat value to each
  detected run, plus the run's role relative to the pass receiver.

The valuation answers "how much dangerous space did this runner own at the moment
of the pass", which is why it is a MAX over the region the runner controls rather
than an influence-weighted mean -- see :class:`RunValuationParams` for the
consequence (the region floor exists only because of that choice) and ADR-042 for
the recorded v2 fork.

Attribution: Sumpter / Twelve (Soccermatics Pro, module 16.2) as a practitioner
anchor for run valuation via controlled-space threat; Esposito et al. 2026 for the
target/disruptive framing. See NOTICE for full bibliographic citations.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

from silly_kicks._flags import _flag
from silly_kicks._frame_index import group_rows
from silly_kicks._missing import float_values, frame_times, numeric_key
from silly_kicks.id_compat import canonical_id, canonical_id_series, ids_equal, ids_match

from ..spadl import config as spadlconfig
from ._action_orientation import FIELD_LENGTH, FIELD_WIDTH, acting_team_attacks_rtl
from ._link_identity import require_links_bound
from ._off_ball_runs import _prepare_run_candidates
from ._warnings import RunValueCoverageWarning

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..xthreat import ExpectedThreat
    from .pitch_control import PitchControlCache

__all__ = [
    "RunValuationParams",
    "action_level_context",
    "detect_off_ball_runs",
    "value_off_ball_runs",
]

#: Per-method region floors. ONLY methods with a defensible floor appear here --
#: ``voronoi`` is deliberately absent because its per-player influence is binary
#: {0, 1}, so any floor in (0, 1] selects the same cells and the knob silently
#: stops meaning anything.
_FLOOR_BY_METHOD: dict[str, float] = {"spearman": 0.1}

#: Columns emitted by :func:`detect_off_ball_runs`, in order.
RUN_COLUMNS = [
    "game_id",
    "period_id",
    "action_id",
    "player_id",
    "run_start_x",
    "run_start_y",
    "run_end_x",
    "run_end_y",
    "displacement_m",
    "duration_s",
    "mean_speed_ms",
    "peak_speed_ms",
    "peak_speed_source",
    "toward_goal",
]

#: Columns added by :func:`value_off_ball_runs`.
RUN_VALUE_COLUMNS = ["role", "is_receiver", "run_value", "enabled_pass_credit"]

_PassRole = Literal["target", "disruptive"]


@dataclass(frozen=True)
class RunValuationParams:
    """Parameters for TF-35 off-ball run detection and valuation.

    Parameters
    ----------
    pre_seconds : float, default 1.5
        Length of the pre-action window a run is measured over. Matches TF-4's
        default so the two families describe the same window.
    min_displacement_m : float, default 3.0
        Straight-line first-to-last displacement a candidate must cover.
    min_peak_speed_ms : float, default 5.56
        Peak-speed gate (5.56 m/s == 20 km/h, the usual sprint threshold). Set to
        ``0.0`` to disable the gate and recover TF-4's displacement-only domain.
    region_influence_floor : float or None, default None
        Per-player pitch-control influence above which a cell counts as "owned by
        this runner". ``None`` resolves from ``pitch_control_method`` via
        :meth:`resolved_region_floor`.
    pitch_control_method : str, default "spearman"
        Pitch-control flavour used for the valuation surface.

    Notes
    -----
    **The 0.1 default floor is a spec-time starting value, NOT calibrated.** Its
    calibration is the sensitivity probe recorded in ADR-042 (0.05 / 0.1 / 0.2);
    treat cross-study comparisons of absolute ``run_value`` with that in mind.

    The floor apparatus exists ONLY because ``run_value`` is a max over a
    thresholded region. An influence-weighted mean would delete the knob entirely
    (every cell contributes in proportion to influence, so there is nothing to
    threshold). That trade -- peak opportunity vs average ownership -- is the
    recorded v2 fork in ADR-042, not an oversight.

    Examples
    --------
    Disable the sprint gate to reproduce TF-4's run domain::

        from silly_kicks.tracking import RunValuationParams

        params = RunValuationParams(min_peak_speed_ms=0.0)
    """

    pre_seconds: float = 1.5
    min_displacement_m: float = 3.0
    min_peak_speed_ms: float = 5.56
    region_influence_floor: float | None = None
    pitch_control_method: str = "spearman"

    def __post_init__(self) -> None:
        if not self.pre_seconds > 0:
            raise ValueError(f"RunValuationParams: pre_seconds must be > 0, got {self.pre_seconds!r}")
        if self.min_displacement_m < 0:
            raise ValueError(f"RunValuationParams: min_displacement_m must be >= 0, got {self.min_displacement_m!r}")
        if self.min_peak_speed_ms < 0:
            raise ValueError(f"RunValuationParams: min_peak_speed_ms must be >= 0, got {self.min_peak_speed_ms!r}")
        if self.region_influence_floor is not None and not 0.0 < self.region_influence_floor <= 1.0:
            raise ValueError(
                f"RunValuationParams: region_influence_floor must lie in (0, 1], got {self.region_influence_floor!r}"
            )

    def resolved_region_floor(self) -> float:
        """Return the effective region floor, failing loud when none is calibrated.

        Examples
        --------
        >>> from silly_kicks.tracking import RunValuationParams
        >>> RunValuationParams().resolved_region_floor()
        0.1
        """
        if self.region_influence_floor is not None:
            return float(self.region_influence_floor)
        try:
            return _FLOOR_BY_METHOD[self.pitch_control_method]
        except KeyError:
            raise ValueError(
                f"RunValuationParams: no calibrated floor for pitch_control_method="
                f"{self.pitch_control_method!r} (calibrated: {sorted(_FLOOR_BY_METHOD)}). "
                "Pass region_influence_floor= explicitly. Note that 'voronoi' per-player "
                "influence is binary {0, 1}, so every floor in (0, 1] selects the same "
                "cells -- the knob does not mean what it means for a continuous flavour."
            ) from None


def _empty_runs() -> pd.DataFrame:
    """Empty frame carrying the full detection schema (so consumers can chain)."""
    return pd.DataFrame(
        {
            "game_id": pd.Series(dtype="object"),
            "period_id": pd.Series(dtype="int64"),
            "action_id": pd.Series(dtype="object"),
            "player_id": pd.Series(dtype="object"),
            "run_start_x": pd.Series(dtype="float64"),
            "run_start_y": pd.Series(dtype="float64"),
            "run_end_x": pd.Series(dtype="float64"),
            "run_end_y": pd.Series(dtype="float64"),
            "displacement_m": pd.Series(dtype="float64"),
            "duration_s": pd.Series(dtype="float64"),
            "mean_speed_ms": pd.Series(dtype="float64"),
            "peak_speed_ms": pd.Series(dtype="float64"),
            "peak_speed_source": pd.Series(dtype="object"),
            # Nullable: an unresolved acting-team direction leaves `toward_goal` pd.NA rather
            # than a confident False (4.80.0). The populated path casts to match.
            "toward_goal": pd.Series(dtype="boolean"),
        }
    )


def _known_peak(speeds: pd.Series, blank: np.ndarray) -> float:
    """The largest finite speed of the samples of an incomplete candidate that have a position (NaN when there is
    none). A missing sample can only raise a peak, so this is a lower bound: it decides the gate when it clears it,
    and never stands as the peak value."""
    values = speeds.to_numpy(dtype="float64")
    known = values[~blank]
    known = known[np.isfinite(known)]
    return float(known.max()) if len(known) else np.nan


def detect_off_ball_runs(
    actions: pd.DataFrame,
    frames: pd.DataFrame,
    *,
    params: RunValuationParams | None = None,
) -> pd.DataFrame:
    """Detect qualifying off-ball runs in the pre-action window, one row per runner.

    Candidacy is the SHARED TF-4/TF-35 predicate
    (:func:`silly_kicks.tracking._off_ball_runs._prepare_run_candidates`): same team
    as the actor, not the actor, not a goalkeeper, positions present, ball alive. A
    candidate becomes a run when its first-to-last displacement clears
    ``min_displacement_m`` AND its peak speed clears ``min_peak_speed_ms``.

    Emitted positions are re-projected into SPADL **action-LTR** (ADR-028), so
    ``run_end_x > run_start_x`` means "toward the goal the acting team attacks" for
    both teams. Ids pass through at their source dtype (ADR-019).

    Parameters
    ----------
    actions : pd.DataFrame
        SPADL actions.
    frames : pd.DataFrame
        Long-form tracking frames.
    home_team_id : int or str
        Retained for signature symmetry with the TF-4 family; orientation itself is
        derived from the frames' own ``team_attacking_direction`` (ADR-028), never
        from home/away identity.
    params : RunValuationParams, optional

    Returns
    -------
    pd.DataFrame
        One row per qualifying (action, runner); see ``RUN_COLUMNS``. Empty (with
        the full schema) when nothing qualifies.

    Notes
    -----
    ``peak_speed_source`` records HOW the peak was obtained: ``"measured"`` from the
    frames' ``speed`` column, or ``"displacement_rate"`` when every window sample
    for that runner is NaN and the gate falls back to ``displacement / duration``, or
    ``"incomplete_frame"`` when a sample of the candidate has no position (or a measured
    peak has a missing speed sample): the candidate can neither pass nor fail its gates,
    so it stays as a record with ``peak_speed_ms`` NaN (and the displacement NaN when the
    first or last sample is the blank one), and its run value is NaN (ADR-143 point 7).
    ``"run_by_known_samples"`` marks a run whose known samples decide both gates although a
    sample is missing: its peak value is unknown, so ``peak_speed_ms`` is NaN, and every
    other field, its run value included, is read as for a complete run (ADR-143 point 7).
    A runner with no speed sample at all gates on ``"displacement_rate"``, which reads only
    the first and last sample, so a blank middle sample leaves its record complete.
    The fallback systematically UNDER-states peak speed (an average cannot exceed a
    maximum), so a provider with sparse speeds loses runs rather than gaining
    them -- the bias is emitted as data, not buried in a docstring.

    Examples
    --------
    Detect off-ball runs around each action from a linked match's frames::

        from silly_kicks.tracking import detect_off_ball_runs

        runs = detect_off_ball_runs(actions, frames)
        runs[["action_id", "player_id", "displacement_m", "peak_speed_ms"]].head()
    """
    from .utils import slice_around_event

    if params is None:
        params = RunValuationParams()
    if len(actions) == 0 or len(frames) == 0:
        return _empty_runs()

    records: list[dict] = []
    # ADR-068: build the per-game lookup ONCE instead of re-filtering `frames` per game (the lookup
    # canonicalises keys, so it is byte-identical to the ids_equal filter it replaces).
    frame_groups = group_rows(frames, "game_id")
    for game_id, game_actions in actions.groupby("game_id", sort=False):
        game_frames = frame_groups.get(game_id)
        if game_frames.empty:
            continue

        sliced = slice_around_event(game_actions, game_frames, pre_seconds=params.pre_seconds, post_seconds=0.0)
        if sliced.empty:
            continue

        # Dead-ball tagging must read the BALL rows, so it happens before they are dropped
        # (identical rule to the TF-4 kernel: the frame nearest the action clock decides).
        dead_actions: set = set()
        if "ball_state" in game_frames.columns:
            ball_in_window = sliced[_flag(sliced["is_ball"])]
            if not ball_in_window.empty:
                closest_idx = ball_in_window["time_offset_seconds"].abs().groupby(ball_in_window["action_id"]).idxmin()
                closest = ball_in_window.loc[closest_idx]
                dead_actions = set(closest.loc[closest["ball_state"] == "dead", "action_id"])

        # each row's frame time, from any row of its frame, read once for the game (ADR-141): a frame whose
        # first row has no time keeps its place in each run, and each group below sorts with no key
        sliced = sliced.assign(
            time_seconds=frame_times(sliced, ["action_id", "frame_id"], float_values(sliced["time_seconds"]))
        )
        sliced = sliced[~_flag(sliced["is_ball"])].copy()
        actor = game_actions[["action_id", "player_id", "team_id"]].rename(
            columns={"player_id": "actor_player_id", "team_id": "action_team_id"}
        )
        sliced = sliced.merge(actor, on="action_id", how="left")
        teammates = _prepare_run_candidates(sliced)
        if teammates.empty:
            continue

        flip_by_action = dict(
            zip(
                game_actions["action_id"].to_numpy(),
                acting_team_attacks_rtl(game_actions, game_frames),
                strict=False,
            )
        )
        period_by_action = dict(
            zip(game_actions["action_id"].to_numpy(), game_actions["period_id"].to_numpy(), strict=False)
        )

        for (aid, pid), grp in teammates.groupby(["action_id", "player_id"], sort=False):
            if aid in dead_actions or len(grp) < 2:
                continue
            ordered = grp.sort_values("time_seconds")
            blank = ordered["_blank"].to_numpy()
            x0, y0 = float(ordered["x"].iloc[0]), float(ordered["y"].iloc[0])
            x1, y1 = float(ordered["x"].iloc[-1]), float(ordered["y"].iloc[-1])
            # NaN when the first or last sample has no position: the displacement is unknown (ADR-143 point 7)
            displacement = float(np.hypot(x1 - x0, y1 - y0))
            if displacement < params.min_displacement_m:
                continue  # a known displacement below the gate: no run, whatever the other samples say

            run_t = ordered["time_seconds"].to_numpy(dtype="float64")
            duration = float(run_t[-1] - run_t[0])
            mean_speed = displacement / duration if duration > 0 else np.nan

            speeds = pd.to_numeric(ordered.get("speed", pd.Series(dtype="float64")), errors="coerce")
            finite = speeds[np.isfinite(speeds)] if len(speeds) else speeds
            # An incomplete candidate can neither pass nor fail its gates (ADR-143 point 7): a first or last sample
            # with no position (unknown displacement), a middle one (the peak reads every sample), or a measured
            # peak with a missing speed sample. It is kept as a record with NaN measures, never dropped (that
            # would read "no run") and never gated on the other samples (that would read "run" or "no run").
            # A runner with no speed sample at all gates on `displacement / duration`, which reads only the first and
            # last sample: a middle blank then leaves nothing the gates read missing, so the record is complete.
            incomplete = bool(np.isnan(displacement) or (len(finite) and (blank.any() or len(finite) < len(speeds))))
            if incomplete:
                peak_speed = np.nan
                peak_source = "incomplete_frame"
                if not np.isnan(displacement) and _known_peak(speeds, blank) >= params.min_peak_speed_ms:
                    # The known samples decide both gates: the displacement reads the first and last sample, and a
                    # missing sample can only raise the peak. A certain run stays a run; its peak value stays
                    # unknown, so no lower bound stands as a measure (ADR-143 point 7).
                    peak_source = "run_by_known_samples"
            elif len(finite):
                peak_speed = float(finite.max())
                peak_source = "measured"
            else:
                peak_speed = float(mean_speed)
                peak_source = "displacement_rate"
            if not incomplete and not (peak_speed >= params.min_peak_speed_ms):
                continue

            # ADR-028: emit in the ACTING team's LTR frame, never the frame convention.
            #
            # An unresolved direction keeps the RUN but NaNs its coordinates (ADR-042: coverage
            # must never masquerade as tactics -- dropping the record would silently shrink
            # `n_disruptive_runs`, making sparse orientation read as "fewer runs"). The
            # flip-invariant measurements -- displacement, duration, mean and peak speed -- are
            # emitted as measured; only the four coordinates and `toward_goal`, which have no
            # meaning without a convention, go NA.
            _flip = flip_by_action.get(aid)
            if pd.isna(_flip):
                sx = sy = ex = ey = np.nan
                toward_goal: bool | None = None
            elif _flip:
                sx, sy = FIELD_LENGTH - x0, FIELD_WIDTH - y0
                ex, ey = FIELD_LENGTH - x1, FIELD_WIDTH - y1
                toward_goal = bool(ex > sx)
            else:
                sx, sy, ex, ey = x0, y0, x1, y1
                toward_goal = bool(ex > sx)
            if np.isnan(sx) or np.isnan(ex):
                toward_goal = None  # an endpoint with no position: `NaN > x` is False, never "not toward goal"

            records.append(
                {
                    "game_id": game_id,
                    "period_id": period_by_action.get(aid),
                    "action_id": aid,
                    "player_id": pid,
                    "run_start_x": sx,
                    "run_start_y": sy,
                    "run_end_x": ex,
                    "run_end_y": ey,
                    "displacement_m": displacement,
                    "duration_s": duration,
                    "mean_speed_ms": mean_speed,
                    "peak_speed_ms": peak_speed,
                    "peak_speed_source": peak_source,
                    "toward_goal": pd.NA if toward_goal is None else toward_goal,
                }
            )

    if not records:
        return _empty_runs()
    out = pd.DataFrame.from_records(records, columns=RUN_COLUMNS).reset_index(drop=True)
    # Nullable, matching _empty_runs(): a mixed bool/pd.NA column infers as `object`, which would
    # make the populated and empty schemas disagree on dtype. `line_break` in _off_ball_runs.py
    # already uses this exact pattern, so nullable boolean is the house idiom here, not a novelty.
    out["toward_goal"] = out["toward_goal"].astype("boolean")
    return _restore_player_id_dtype(out, frames)


def _restore_player_id_dtype(runs: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
    """Emit ``player_id`` as Int64 when the frame column is a NaN-coded integer.

    Tracking frames carry ``player_id`` NaN on ball rows, which forces the whole column
    to float64 on every numeric-id provider -- so a naive passthrough would emit
    ``101.0`` and break every downstream id join. Same rule (and the same lossless,
    NA-safe conversion) as ``resolve_next_touch_receiver``'s dtype contract; genuine
    string ids pass through untouched.
    """
    dtype = frames["player_id"].dtype
    is_plain_int = pd.api.types.is_integer_dtype(dtype) and not isinstance(dtype, pd.Int64Dtype)
    if is_plain_int or pd.api.types.is_float_dtype(dtype):
        out = runs.copy()
        out["player_id"] = out["player_id"].astype("Int64")
        return out
    return runs


def _safe_index_of(player_ids: np.ndarray | None, player_id) -> int | None:
    """Position of ``player_id`` in ``player_ids`` (ADR-019 dtype-safe), or ``None`` if absent.

    A thin index-or-``None`` helper over the shared ``ids_match`` seam. The caller needs the
    *index* to slice ``per_player_influence`` and to degrade an absent runner to a NaN value,
    whereas ``PitchControlSurface.player_surface`` returns the array and RAISES on a miss. An
    NA id (e.g. a ball row) matches nothing and yields ``None`` (``ids_match`` resolves an NA
    scalar to an all-False mask).
    """
    if player_ids is None:
        return None
    idx = np.where(ids_match(player_ids, player_id).to_numpy())[0]
    return int(idx[0]) if len(idx) else None


def action_level_context(actions: pd.DataFrame, xt: ExpectedThreat) -> tuple[pd.Series, np.ndarray, np.ndarray]:
    """Per-action receiver, on-domain mask and floored pass threat gain.

    ONE authority for the valuation domain, shared by :func:`value_off_ball_runs` and
    the ``add_off_ball_run_values`` aggregator. They must not drift: the aggregator has
    to emit ``0`` for an on-domain action that produced no runs, which the runs frame
    cannot express (it has no row for that action at all), so it necessarily re-derives
    the mask -- and a second copy of the rule is exactly how the two would diverge.

    Domain: a ``pass``/``cross`` with ``result_id == success`` whose next same-team
    touch resolves to a receiver.

    Examples
    --------
    Resolve the per-action receiver, on-domain mask and floored pass-threat gain::

        from silly_kicks.tracking._run_values import action_level_context

        receiver, on_domain, credit = action_level_context(actions, xt)
    """
    from ..spadl.utils import resolve_next_touch_receiver
    from ..xthreat import values_at_points

    pass_ids = {spadlconfig.actiontype_id["pass"], spadlconfig.actiontype_id["cross"]}
    success_id = spadlconfig.result_id["success"]
    receiver = resolve_next_touch_receiver(actions)
    on_domain = (
        actions["type_id"].isin(pass_ids).to_numpy()
        & (actions["result_id"].to_numpy() == success_id)
        & receiver.notna().to_numpy()
    )
    # Floored at 0: a backward pass does not create negative run credit.
    gain = values_at_points(xt, actions["end_x"], actions["end_y"]) - values_at_points(
        xt, actions["start_x"], actions["start_y"]
    )
    return receiver, on_domain, np.maximum(0.0, gain)


#: Default off-ball chunk size (ADR-105 Task 3/4, VKS-PLAN-07): value runs in bounded action chunks so
#: the per-action pitch control is batched (a warmed cache HIT per chunk) but peak stays O(chunk)
#: surfaces. Bounded by default (the flip is gated on the batch-size byte-identity invariance test,
#: VKS-PLAN-03); ``batch_size=None`` restores the whole-loop path.
_DEFAULT_OFFBALL_BATCH = 64


def value_off_ball_runs(
    runs: pd.DataFrame,
    actions: pd.DataFrame,
    frames: pd.DataFrame,
    xt: ExpectedThreat,
    *,
    links: pd.DataFrame | None = None,
    pitch_control_cache: PitchControlCache | None = None,
    batch_size: int | None = _DEFAULT_OFFBALL_BATCH,
    params: RunValuationParams | None = None,
) -> pd.DataFrame:
    """Attach role + threat-weighted controlled-space value to detected runs.

    Domain is completed passes and crosses whose receiver resolves via
    :func:`silly_kicks.spadl.utils.resolve_next_touch_receiver`; every other action
    is off-domain and its runs come back with NaN values and ``<NA>`` roles.

    For an on-domain action, one decomposed pitch-control surface is computed at the
    linked frame and multiplied by the acting team's threat surface. Each runner's
    ``run_value`` is the MAXIMUM of that product over the cells the runner controls
    (per-player influence at or above the resolved region floor); a runner who
    controls nothing scores an honest ``0.0``.

    Parameters
    ----------
    runs : pd.DataFrame
        Output of :func:`detect_off_ball_runs`.
    actions, frames : pd.DataFrame
    xt : ExpectedThreat
        A FITTED model. Unfitted / ``None`` / a variant string fails loud.
    links : pd.DataFrame, optional
        Pre-computed ``link_actions_to_frames`` pointers (pipeline reuse).
    pitch_control_cache : PitchControlCache, optional
    params : RunValuationParams, optional

    Returns
    -------
    pd.DataFrame
        ``runs`` plus ``role`` (``"target"`` / ``"disruptive"``), ``is_receiver``,
        ``run_value`` and ``enabled_pass_credit``. A NEW frame (ADR-033).

    Warns
    -----
    RunValueCoverageWarning
        Once per call, when some runner was absent from the linked frame's pitch
        control (a tracking-visibility gap), or the linked frame has a needed row with
        no position or no velocity, so its pitch control is NaN (ADR-143 point 7). Those rows
        SURVIVE with ``run_value`` NaN and their role still assigned -- a gap is not a zero.

    Examples
    --------
    Value each detected off-ball run against a fitted expected-threat model::

        from silly_kicks.tracking import detect_off_ball_runs, value_off_ball_runs

        runs = detect_off_ball_runs(actions, frames)
        valued = value_off_ball_runs(runs, actions, frames, xt)
        valued[["player_id", "role", "run_value"]].head()
    """
    require_links_bound(actions, links)  # W9.5: caller links bind to `actions`
    from ..xthreat import require_fitted_xt
    from . import _kernels
    from .pitch_control import PitchControlCache as _PitchControlCache

    require_fitted_xt(xt, caller="value_off_ball_runs")
    if params is None:
        params = RunValuationParams()

    out = runs.copy()
    out["role"] = pd.array([pd.NA] * len(out), dtype="string")
    out["is_receiver"] = pd.array([pd.NA] * len(out), dtype="boolean")
    out["run_value"] = np.nan
    out["enabled_pass_credit"] = np.nan
    if len(out) == 0 or len(actions) == 0 or len(frames) == 0:
        return out

    receiver, on_domain, enabled_credit = action_level_context(actions, xt)

    # Nullable: <NA> marks an action whose direction the frames do not resolve. Such runs are
    # routed to the n_unvalued counter below, never valued against an unreflected threat grid.
    flip_rtl = acting_team_attacks_rtl(actions, frames)
    fid_by_pos = _kernels.resolve_frame_ids_by_position(actions, frames, links=links)
    cache = pitch_control_cache if pitch_control_cache is not None else _PitchControlCache()
    floor = params.resolved_region_floor()

    # Keys carry game_id: SPADL action_id restarts per game, so an action_id-only lookup
    # writes one game's roles and values onto another game's runs (ADR-042 review finding
    # 2). detect_off_ball_runs already partitions by game; the valuation must match.
    # Group on a CANONICALIZED game key, not the raw column (ADR-019): a raw tuple lookup
    # is dtype-sensitive, so on the documented lakehouse shape (actions int64 vs frames
    # native string) EVERY get_group missed, every run came back NaN, and the coverage
    # warning misattributed it to a tracking-visibility gap. detect_off_ball_runs is
    # dtype-safe on this same column via ids_equal, so detection succeeded and only the
    # valuation failed. Same idiom as _off_ball_runs.py::_line_break_kernel.
    has_game = "game_id" in frames.columns
    # The period and the frame by their numbers, as the lookups' int keys read them (numeric text is a spelling of
    # the number): a frame spelled one way here and another in the links is one frame.
    frames = frames.assign(_pid_key=numeric_key(frames["period_id"]), _fid_key=numeric_key(frames["frame_id"]))
    if has_game:
        frames["_gid_key"] = canonical_id_series(frames["game_id"])
    frame_group_cols = (["_gid_key"] if has_game else []) + ["_pid_key", "_fid_key"]
    frame_groups = frames.groupby(frame_group_cols)

    # The runs and the actions by canonical value: a key spelled one way in each table is one key (ADR-019).
    run_keys = list(zip(canonical_id_series(out["game_id"]), canonical_id_series(out["action_id"]), strict=True))
    runs_by_action: dict = {}
    for pos, key in enumerate(run_keys):
        runs_by_action.setdefault(key, []).append(out.index[pos])
    n_unvalued = 0

    # ADR-105 Task 3/4: value runs in bounded action CHUNKS. Per chunk, warm the canonical @team
    # decompose surfaces (batched via the vectorized kernel) so the per-action `cache.surface` below
    # HITS byte-identically, then run the unchanged per-action body; the chunk's surfaces release before
    # the next chunk (VKS-PLAN-07: peak = O(chunk), never O(all actions)). Byte-identical for any
    # batch_size (the body is per-action independent given frame_groups + out).
    action_rows = list(actions.iterrows())
    n_actions = len(action_rows)
    bs = batch_size if (batch_size and batch_size > 0) else (n_actions or 1)
    for cstart in range(0, n_actions, bs):
        chunk = range(cstart, min(cstart + bs, n_actions))
        warm_reqs: list = []
        for i in chunk:
            _idx, action_row = action_rows[i]
            key = (canonical_id(action_row["game_id"]), canonical_id(action_row["action_id"]))
            if runs_by_action.get(key) is None or not on_domain[i]:
                continue
            if np.isnan(fid_by_pos[i]) or pd.isna(flip_rtl.iloc[i]):
                continue
            warm_reqs.append(
                (
                    (action_row["game_id"], int(action_row["period_id"]), int(fid_by_pos[i])),
                    action_row["team_id"],
                    True,
                )
            )
        if warm_reqs:
            cache.warm(frames, warm_reqs, method=params.pitch_control_method)  # type: ignore[arg-type]
        for i in chunk:
            _idx, action_row = action_rows[i]
            n_unvalued = _value_off_ball_action(
                i,
                action_row,
                out,
                runs_by_action,
                on_domain,
                fid_by_pos,
                flip_rtl,
                receiver,
                enabled_credit,
                has_game,
                frame_groups,
                cache,
                params,
                xt,
                floor,
                n_unvalued,
            )

    if n_unvalued:
        warnings.warn(
            f"value_off_ball_runs: {n_unvalued} detected run(s) could not be valued -- the "
            "runner was absent from the linked frame's pitch control (a tracking-visibility "
            "gap), or the linked frame has a needed row with no position or no velocity (its "
            "pitch control is NaN). Those rows keep run_value=NaN rather than a fabricated 0.",
            RunValueCoverageWarning,
            stacklevel=2,
        )
    return out


def _value_off_ball_action(
    i,
    action_row,
    out,
    runs_by_action,
    on_domain,
    fid_by_pos,
    flip_rtl,
    receiver,
    enabled_credit,
    has_game,
    frame_groups,
    cache,
    params,
    xt,
    floor,
    n_unvalued,
):
    """One action's off-ball run valuation (extracted verbatim from the loop body, ADR-105 Task 3).
    Returns the updated ``n_unvalued`` running total."""
    from ..xthreat import physical_grid

    row_idx = runs_by_action.get((canonical_id(action_row["game_id"]), canonical_id(action_row["action_id"])))
    if row_idx is None or not on_domain[i]:
        return n_unvalued
    row_idx = pd.Index(row_idx)
    recv = receiver.iloc[i]
    is_recv = ids_equal(out.loc[row_idx, "player_id"], pd.Series(recv, index=row_idx)).to_numpy()
    out.loc[row_idx, "is_receiver"] = pd.array(is_recv, dtype="boolean")
    out.loc[row_idx, "role"] = pd.array(np.where(is_recv, "target", "disruptive"), dtype="string")
    out.loc[row_idx, "enabled_pass_credit"] = np.where(is_recv, np.nan, enabled_credit[i])
    incomplete = (out.loc[row_idx, "peak_speed_source"] == "incomplete_frame").to_numpy()
    if incomplete.any():
        # a run that can neither pass nor fail its gates keeps run_value NaN and counts as unvalued (ADR-143 point 7)
        n_unvalued += int(incomplete.sum())
        row_idx = row_idx[~incomplete]
        if row_idx.empty:
            return n_unvalued

    if np.isnan(fid_by_pos[i]) or pd.isna(flip_rtl.iloc[i]):
        # Unresolved direction joins the unlinked-frame route: the run keeps its row with
        # run_value NaN and is COUNTED (ADR-042), rather than being valued against a threat
        # grid that may need reflecting. Valuing it would put a real number on a surface
        # oriented by a guess -- the exact "coverage read as tactics" failure ADR-042 names.
        return n_unvalued + len(row_idx)
    group_key = (int(action_row["period_id"]), int(fid_by_pos[i]))
    if has_game:
        group_key = (canonical_id(action_row["game_id"]), *group_key)
    try:
        frame = frame_groups.get_group(group_key)
    except KeyError:
        return n_unvalued + len(row_idx)

    pc = cache.surface(
        frame,
        action_row["team_id"],
        method=params.pitch_control_method,  # type: ignore[arg-type]
        decompose=True,
    )
    if not np.isfinite(pc.surface).all():
        # an incomplete frame (a needed row with no position or no velocity) has a NaN surface: its runs stay NaN and
        # count as unvalued, never a 0.0 from an empty `>= floor` region (ADR-143 point 7)
        return n_unvalued + len(row_idx)
    # Pitch control lives in FRAME coordinates; the threat grid is built in action-LTR,
    # so it is POINT-reflected (both axes, ADR-028) for an RTL-attacking acting team.
    threat = physical_grid(xt, pc.grid_x, pc.grid_y)
    if flip_rtl.iloc[i]:
        threat = threat[::-1, ::-1]
    weighted = np.asarray(pc.surface) * threat

    for ridx in row_idx:
        pidx = _safe_index_of(pc.player_ids, out.at[ridx, "player_id"])
        if pidx is None or pc.per_player_influence is None:
            n_unvalued += 1
            continue
        region = pc.per_player_influence[pidx] >= floor
        out.at[ridx, "run_value"] = float(weighted[region].max()) if region.any() else 0.0
    return n_unvalued
