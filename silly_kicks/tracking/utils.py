"""Utility functions for silly_kicks.tracking.

Includes:
  - _derive_speed: per-row derived speed where provider doesn't supply it
  - play_left_to_right: tracking-variant L-to-R direction normalization
  - link_actions_to_frames: action <-> frame 1:1 nearest-time linkage
  - slice_around_event: action <-> frame 1:many windowed slice
"""

from __future__ import annotations

import dataclasses
import warnings
from typing import Literal, cast

import numpy as np
import pandas as pd

from silly_kicks._flags import _flag
from silly_kicks._frame_index import group_rows
from silly_kicks._missing import (
    by_number,
    float_values,
    frame_times,
    measured_times,
    missing_rows,
    warn_left_out,
    whole_micros,
    with_values,
)
from silly_kicks._nan_safety import nan_safe_enrichment
from silly_kicks.id_compat import (
    _as_bool,
    _raw_comparable,
    align_join_keys,
    canonical_id,
    canonical_id_series,
    ids_match,
)
from silly_kicks.reflection import TRACKING_REFLECTION_KINDS, reflect

from ._action_orientation import acting_team_attacks_rtl, reproject_to_action_ltr
from ._link_identity import FINGERPRINT_RECORD_FORMAT as FINGERPRINT_RECORD_FORMAT  # public re-export (W9.2)
from ._link_identity import (
    NA_TOKEN,
    _cached_fingerprints,
    append_pointer_columns,
    frame_join_keys,
    game_keys,
    has_game_key,
    iter_game_positions,
    pointers_with_action_columns,
    require_unambiguous_action_ids,
)
from ._link_identity import action_fingerprints as action_fingerprints  # public re-export (W9.2)
from ._link_identity import link_identity_scope as link_identity_scope  # public re-export (W9.5)
from ._link_identity import remap_links as remap_links  # public re-export (W9.5)
from ._link_identity import resolve_link_positions as resolve_link_positions  # public re-export (W9.5)
from ._provider_visibility import detected_mask, detection_aware_provider
from ._visibility import VISIBLE_AREA_OBSERVED
from ._warnings import GoalkeeperClampWarning, OrientationUnresolvedWarning, ZProvenanceWarning
from .frame_checks import rows_with_content
from .schema import (
    EMPTY,
    FOV_REGIME_ABSENT,
    FOV_REGIME_CROPPED,
    FOV_REGIME_EMPTY,
    FOV_REGIME_FULL,
    FOV_REGIME_MIXED,
    MIXED,
    POSITIONAL_ONLY,
    SPEED_SOURCE_UNAVAILABLE,
    VELOCITY_INFORMED,
    VELOCITY_MISSING,
    FovDiagnosis,
    GkClampDiagnosis,
    IdDtypeDiagnosis,
    LinkReport,
    TimeBaseDiagnosis,
    VelocityRegimeDiagnosis,
    ZProvenanceDiagnosis,
)

MISMATCH_OVERLAP_FLOOR: float = 0.2
"""Per-period action/frame range overlap below this is flagged a suspected
time-base mismatch (period-relative vs absolute). Decoupled from the linker's
min_link_rate: this governs the *cause hypothesis*, not the *symptom*. 0.2 is
specific to near-disjoint ranges (the GS bug was ~0.14) and stays quiet on
ordinary sparsity. See ADR-017."""


def filter_extratime_frames(frames: pd.DataFrame, *, label: str) -> pd.DataFrame:
    """Drop extra-time periods (3/4) from a frames/events DataFrame.

    **Calibration / sampling ONLY.** Calibration is sample-based, so dropping ET
    frames loses a little signal but never correctness. **Production must NOT
    filter ET** --- it must source ``home_team_start_left_extratime`` from provider
    metadata (e.g. via ``MatchMeta``) and pass it to the converter, validated by
    the public guard :func:`silly_kicks.tracking.require_et_direction`. Dropping ET
    in production would silently discard real match data. See ADR-010 §4 / spec §7.

    A no-op (no warning) when no ET periods are present. When ET periods are
    dropped, emits a ``UserWarning`` naming ``label`` so the skip is auditable.

    Parameters
    ----------
    frames : pd.DataFrame
        Long-form frames or events with a period column (``period_id`` for tracking
        frames; ``period`` for some events-input shapes --- both are accepted).
    label : str
        Human-readable context (e.g. ``"gradientsports 10517"``) for the warning.

    Returns
    -------
    pd.DataFrame
        ``frames`` with period ``in {3, 4}`` rows removed (a copy when any were
        dropped; otherwise the input is returned unchanged).

    Examples
    --------
    Drop ET for a calibration sample::

        from silly_kicks.tracking.utils import filter_extratime_frames
        rt_only = filter_extratime_frames(frames, label="gradientsports 10517")
    """
    period_col = "period_id" if "period_id" in frames.columns else "period"
    et_mask = frames[period_col].isin([3, 4])
    if not et_mask.any():
        return frames
    warnings.warn(
        f"{label}: extra-time periods (period_id in {{3, 4}}) present but dropped for "
        "calibration/sampling. Production must source home_team_start_left_extratime "
        "from metadata (see require_et_direction), not drop ET.",
        UserWarning,
        stacklevel=2,
    )
    return frames.loc[~et_mask].copy()


def _derive_speed(frames: pd.DataFrame) -> pd.DataFrame:
    """Compute speed = sqrt(dx^2 + dy^2) * frame_rate per (period, is_ball, player) group.

    Modifies a copy of ``frames``:
      - Where ``speed`` is NaN, fill with derived value and set
        ``speed_source="derived"``.
      - Where ``speed`` is populated, leave both columns unchanged.
      - First frame of each (player, period) group: speed remains NaN,
        speed_source unchanged (None / NaN).

    Vectorized via groupby+diff. Ball rows are treated as a single logical
    entity (their ``player_id`` is NaN; ``dropna=False`` puts them all in
    one group keyed on ``is_ball=True``).
    """
    out = frames.copy()
    sort_cols = ["period_id", "is_ball", "player_id", "frame_id"]
    out = out.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    grp_keys = ["period_id", "is_ball", "player_id"]
    dx = out.groupby(grp_keys, dropna=False)["x"].diff()
    dy = out.groupby(grp_keys, dropna=False)["y"].diff()
    derived = pd.Series(np.sqrt(dx**2 + dy**2) * out["frame_rate"], index=out.index)

    fill_mask = out["speed"].isna() & derived.notna()
    # F1b (ADR-106): `speed` is float32; `derived` (=sqrt(dx^2+dy^2)*frame_rate) is float64, so store it
    # back at the column dtype, else pandas 3's masked setitem raises LossySetitemError (pandas 2 upcast).
    out.loc[fill_mask, "speed"] = derived[fill_mask].astype(out["speed"].dtype)
    out.loc[fill_mask, "speed_source"] = "derived"
    return out


def play_left_to_right(frames: pd.DataFrame, home_team_id) -> pd.DataFrame:
    """Normalize tracking frames so the home team attacks left-to-right in every period.

    Performs **per-period** normalization: in any period where the home team's
    ``team_attacking_direction`` is ``"rtl"``, ALL rows in that period (home
    players, away players, AND ball) are mirrored around the SPADL pitch center
    (105/2, 68/2). Direction labels swap (``"ltr"`` <-> ``"rtl"``) for player
    rows in flipped periods; ball direction stays ``None``.

    This ensures all entities remain in a single consistent coordinate frame
    per period, preserving ball-player distances. After the call, the home team
    attacks toward high x in every period; the away team attacks toward low x.

    A row with no ``period_id`` is in no period (ADR-141): it puts no period
    into the set to flip, and no period's flip reaches it. A player row with no
    period is oriented by its own label; a ball row with no period keeps its
    coordinates, and an ``OrientationUnresolvedWarning`` counts it.

    .. versionchanged:: 3.15.3
       Changed from per-team flip (broke ball-player spatial relationships) to
       per-period flip. See CHANGELOG for migration notes.

    Parameters
    ----------
    frames : pd.DataFrame
        Long-form tracking frames matching TRACKING_FRAMES_COLUMNS.
    home_team_id : int | str
        ID of the home team. Used to identify which periods need flipping
        (periods where home-team player rows have direction ``"rtl"``).

    Returns
    -------
    pd.DataFrame
        Frames with per-period normalization applied. Home-team player rows
        have ``team_attacking_direction = "ltr"``; away-team rows have
        ``"rtl"``; ball rows have ``None``.

    Examples
    --------
    Normalize tracking frames so the home team always attacks left-to-right::

        from silly_kicks.tracking import metrica
        from silly_kicks.tracking.utils import play_left_to_right
        frames, _ = metrica.convert_to_frames(
            bronze, home_team_start_left=True, output_convention="absolute_frame",
        )
        ltr_frames = play_left_to_right(frames, home_team_id="Home")
        # Home-team rows now have team_attacking_direction == "ltr" in
        # all periods; away-team rows have "rtl"; ball rows have None.
    """
    out = frames.copy()
    if len(out) == 0 or "is_ball" not in out.columns or "team_id" not in out.columns:
        return out

    # Identify periods where the home team has "rtl" direction → need flipping. The periods are read as
    # numbers, and a row with no period is in no period (ADR-141): it adds no period to the set, and the set's flip
    # misses it.
    is_ball = _flag(out["is_ball"]).to_numpy()
    period = float_values(out["period_id"])
    timed = ~np.isnan(period)
    is_home = ids_match(out["team_id"], home_team_id).fillna(False).to_numpy(dtype=bool)
    says = out["team_attacking_direction"]
    says_rtl = (says == "rtl").fillna(False).to_numpy(dtype=bool)
    says_ltr = (says == "ltr").fillna(False).to_numpy(dtype=bool)
    rtl_periods = np.unique(period[timed & ~is_ball & is_home & says_rtl])
    # A player row with no period is oriented by its own label (a home row that says "rtl", an away row that says
    # "ltr"); a ball row with no period has no label, so it keeps its coordinates and is counted.
    own_flip = ~timed & ~is_ball & np.where(is_home, says_rtl, says_ltr)
    warn_left_out(
        ~timed & is_ball,
        "period_id",
        where="play_left_to_right's flip",
        category=OrientationUnresolvedWarning,
        what="ball row(s)",
    )
    period_flip = (timed & np.isin(period, rtl_periods)) | own_flip

    if not period_flip.any():
        return out  # Already period-normalized; no-op

    # ADR-045: reflect by DECLARED KIND. Previously this transformed x/y only, so vx/vy
    # (a vector), x_smoothed/y_smoothed (a point pair) and the direction label rode through
    # untransformed -- none is in TRACKING_FRAMES_COLUMNS, so all were invisible to a
    # schema-driven author. `direction_label` handles the ltr<->rtl swap: ball rows carry a
    # null label and _DIRECTION_SWAP.get(None, None) is None, so the swap is already a no-op
    # on them and no player/ball split is needed.
    return reflect(out, period_flip, kinds=TRACKING_REFLECTION_KINDS)


_ORIENT_REQUIRED_COLUMNS = ("x", "y", "team_id", "period_id", "is_ball", "team_attacking_direction")


def orient_frames_to_ltr(
    frames: pd.DataFrame,
    *,
    home_team_id,
    home_team_start_left: bool,
    home_team_start_left_extratime: bool | None = None,
) -> pd.DataFrame:
    """Orient *unlabeled* absolute-orientation tracking frames into the canonical
    home-attacks-right (LTR) frame, per period.

    This is the unlabeled-input sibling of :func:`play_left_to_right`. It populates
    ``team_attacking_direction`` from ``home_team_start_left`` (the physical pre-flip
    direction) and then per-period flips so the home team attacks x=105 in every
    period and the away team attacks x=0 --- byte-identical to
    a converter's ``output_convention="ltr"`` and exactly the convention the
    per-action geometry layer (ADR-028) expects.

    Intended for consumers that build frames from a non-kloppy source (e.g. the
    lakehouse metrica/skillcorner bronze builders) in absolute orientation. For frames
    that ALREADY carry a populated ``team_attacking_direction`` (labeled, e.g.
    ``kloppy.convert_to_frames(output_convention="absolute_frame")`` output), use
    :func:`play_left_to_right` directly --- this helper raises on labeled input.

    Parameters
    ----------
    frames : pd.DataFrame
        Unlabeled absolute tracking frames. Required columns: ``x``, ``y``,
        ``team_id``, ``period_id``, ``is_ball``, ``team_attacking_direction`` (which
        must be all-null on entry). ``team_id`` may be any dtype --- comparisons route
        through the ADR-019 dtype-safe ``ids_match``.
    home_team_id : int | str
        Identifies the home team in ``team_id``. The caller derives this; silly-kicks
        does not infer it.
    home_team_start_left : bool
        True iff the home team's own goal is on the left (x=0) in period 1, i.e. it
        attacks toward x=105 in period 1. Source of truth for the orientation; the
        helper is only as correct as this flag (validate it per game --- see ADR-029).
    home_team_start_left_extratime : bool | None, default None
        Required only when ET periods (3/4) are present.

    Returns
    -------
    pd.DataFrame
        A new DataFrame in home-attacks-right convention. Not idempotent --- a second
        call raises (the first populated ``team_attacking_direction``).

    Raises
    ------
    ValueError
        Missing required columns; ``team_attacking_direction`` non-null on entry (use
        ``play_left_to_right``); ``home_team_id`` matches zero player rows; ET periods
        present without ``home_team_start_left_extratime``.

    See ADR-029 for the single-source-of-truth orientation contract.

    Examples
    --------
    Orient absolute metrica/skillcorner frames into the canonical LTR convention::

        from silly_kicks.tracking import orient_frames_to_ltr
        ltr_frames = orient_frames_to_ltr(
            abs_frames, home_team_id=57, home_team_start_left=True,
        )
    """
    out = frames.copy()
    if len(out) == 0:
        return out

    missing = [c for c in _ORIENT_REQUIRED_COLUMNS if c not in out.columns]
    if missing:
        raise ValueError(f"orient_frames_to_ltr: frames missing required columns: {missing}")

    is_ball = _flag(out["is_ball"])
    players = out[~is_ball]
    if players.empty:
        return out

    # C2: labeled-input guard. Unlabeled absolute frames carry an all-null direction;
    # any non-null means the frames are already labeled -> route to play_left_to_right.
    if out["team_attacking_direction"].notna().any():
        raise ValueError(
            "orient_frames_to_ltr: frames already carry a populated "
            "team_attacking_direction (labeled). This helper is for UNLABELED absolute "
            "frames; use silly_kicks.tracking.play_left_to_right for labeled frames."
        )

    # C1: zero-match guard (ADR-019 dtype-safe compare). Zero home-player match means
    # play_left_to_right cannot identify flip periods -> definitely-wrong output.
    is_home = ids_match(players["team_id"], home_team_id).fillna(False)
    if not bool(is_home.any()):
        raise ValueError(
            f"orient_frames_to_ltr: home_team_id={home_team_id!r} matched ZERO player rows "
            "(id dtype mismatch vs frame team_id?) -- orientation would be wrong."
        )

    from .direction import compute_attacking_direction, require_et_direction

    require_et_direction(out["period_id"], home_team_start_left_extratime, source="orient_frames_to_ltr")

    out["team_attacking_direction"] = compute_attacking_direction(
        team_id=out["team_id"],
        period_id=out["period_id"],
        is_ball=out["is_ball"],
        home_team_id=home_team_id,
        home_team_start_left=home_team_start_left,
        home_team_start_left_extratime=home_team_start_left_extratime,
    )
    return play_left_to_right(out, home_team_id)


def _require_a_timed_frame(frames: pd.DataFrame, where: str) -> None:
    """Refuse by name when no frames row has a time (ADR-141, refusal i): then no action can link to a frame."""
    if len(frames) and "time_seconds" in frames.columns and frames["time_seconds"].isna().all():
        raise ValueError(f"{where}: no frames row has a time_seconds, so no action can be linked to a frame.")


def _frame_rows_left_out(frames: pd.DataFrame) -> int:
    """``LinkReport.n_frame_rows_left_out``: the frame rows with no ``period_id`` or no ``time_seconds`` (ADR-141).

    One count on every path of both linkers, the return for no action too. A table without one of the two columns
    has no value of it in any row.
    """
    if not {"period_id", "time_seconds"} <= set(frames.columns):
        return len(frames)
    return int(missing_rows(frames, "period_id", "time_seconds").sum())


def link_actions_to_frames(
    actions: pd.DataFrame,
    frames: pd.DataFrame,
    tolerance_seconds: float = 0.2,
    *,
    min_link_rate: float = 0.5,
    on_low_coverage: Literal["warn", "raise", "ignore"] = "warn",
) -> tuple[pd.DataFrame, LinkReport]:
    """Link each action to the nearest tracking frame in time within tolerance.

    Parameters
    ----------
    actions : pd.DataFrame
        SPADL actions with at least ``action_id``, ``period_id``,
        ``time_seconds``.
    frames : pd.DataFrame
        Long-form tracking frames matching TRACKING_FRAMES_COLUMNS.
        Multiple rows per (period_id, frame_id) --- internally
        deduplicated to one row per frame before merge.
    tolerance_seconds : float, default 0.2
        Maximum |time_offset| for a valid link. NaN frame_id otherwise.
    min_link_rate : float, default 0.5
        Per-period link-rate floor for the coverage guard. Evaluated
        **per period** (the worst period), never the match aggregate -- a
        match-aggregate floor would launder a catastrophically-unlinked period
        behind a healthy one (e.g. GS 10503: 60.6% whole-match vs 19% in p2).
        0.5 fires on structural defects (which crater coverage to 13-19%) while
        staying quiet on legitimate sparsity (0.7-0.95). Tighten for stricter
        consumers. See ADR-017.
    on_low_coverage : {"warn", "raise", "ignore"}, default "warn"
        Policy when any period's link rate is below ``min_link_rate``.
        ``"warn"`` emits one ``UserWarning`` per offending period (low coverage
        is a quality continuum, not a structurally-impossible input, so the
        default does not raise); ``"raise"`` raises ``ValueError``; ``"ignore"``
        is silent (the report is still populated). The message carries the
        per-period rate, unlinked count, and -- when the period's action/frame
        ranges are near-disjoint -- a suspected time-base mismatch hint.

    Notes
    -----
    **Time-base contract.** ``actions`` and ``frames`` MUST share a per-period
    time base. silly_kicks' canonical convention is that ``time_seconds`` is
    **seconds since the start of its period, resetting to 0 each period** --- NOT
    absolute match-clock / continuous across periods. Linking is per-period
    (``merge_asof`` within each ``period_id``), so cross-period continuity is
    irrelevant, but a period whose actions and frames use different origins
    (e.g. period-relative frames vs absolute actions) will not link and trips
    ``on_low_coverage``. For consumers that pre-filter / window / batch actions
    by time before linking, call :func:`validate_time_base` on the **unfiltered**
    inputs --- the guard here cannot see actions a pre-filter already dropped.
    See ADR-017.

    **Multi-game input.** Each action links only to frames of its own game:
    the frame index is built on (game_id, period_id, frame_id) and linking
    runs within each (game_id, period_id). The game keys are canonicalised
    (ADR-019), so an int ``game_id`` on one side and a str on the other still
    link; an NA game links only to NA-game frames. If either input has no
    ``game_id`` column, the call is treated as one game.

    **Empty frames.** A frame in which the source shows nobody and no ball
    (one ball row with no position) is no candidate: an action links to the
    nearest frame that holds something (ADR-145). A player row with no
    position keeps its frame a candidate.

    **Frames of events.** Frames with an ``original_event_id`` column (the
    StatsBomb 360 frames of ``silly_kicks.bridge.to_frames``) are pictures
    of events. An action then links to the frame of its own event, and to
    none where that event has no frame: the nearest frame in time can be the
    picture of another event (ADR-146). ``actions`` with no such column are
    refused with a ``ValueError``.

    **Binding contract.** ``links`` must be built from exactly this
    ``actions`` frame, in this row order. Every consumer that accepts
    ``links=`` finds each pointer's action by ``action_row`` and verifies
    ``action_fingerprint`` at that row; a mismatch raises ``ValueError``.

    Returns
    -------
    pointers : pd.DataFrame
        Rows in a stable (period_id, time_seconds, game rank) order, where the
        game rank is the game's first appearance in ``actions`` and only breaks
        ties in time. Columns:
        - ``action_id`` (int64)
        - ``frame_id`` (Int64; NaN if unlinked)
        - ``time_offset_seconds`` (float64; ``action_time - frame_time``;
          NaN if unlinked)
        - ``n_candidate_frames`` (int64; frames in the same game and period
          within tolerance. An action with no time, or with a time that is a
          limit (``time_source`` ``"reception"``), was not searched for: its
          count is missing, and the column is ``Int64``)
        - ``link_quality_score`` (float64; ``1 - |dt|/tolerance``;
          NaN if unlinked). The score orders the links by their distance in
          time; it is no probability that the frame is the true one. The check
          of that order, per provider, is in
          ``docs/research/link-score-order/``; for DFL it is on the event clock.
          The DFL actions of ``to_actions(tables, frames)`` hold the time of
          their ELASTIC frame (ADR-147), so the score is 1.0 on most of their
          rows and gives no order (1,337 of 1,375 rows of one match).
        - ``action_row`` (int64): the action's 0-based row position in
          ``actions``. Join pointers to actions by this position, never by
          ``action_id`` alone (VAEP gamestate slots repeat ``action_id``).
        - ``action_fingerprint`` (uint64): the frozen BLAKE2b-64 of the
          action's ``"{game}|{period}|{action}|{time}"`` record
          (:func:`action_fingerprints`). A change to this algorithm is a
          contract change.
    report : LinkReport
        Audit trail. ``per_game_period_link_rate`` holds the rate per
        (game, period); the coverage floor applies to the worst one.

    Examples
    --------
    Find the nearest frame for each SPADL action and inspect link rate::

        from silly_kicks.tracking.utils import link_actions_to_frames
        pointers, report = link_actions_to_frames(
            actions, frames, tolerance_seconds=0.1,
        )
        assert report.link_rate >= 0.95
    """
    if len(actions) == 0:
        return _empty_pointers(), LinkReport(
            0, 0, 0, 0, {}, 0.0, tolerance_seconds, n_frame_rows_left_out=_frame_rows_left_out(frames)
        )

    action_games, frame_games = _link_game_keys(actions, frames)
    multi_game = len(set(action_games)) > 1

    # One row per (game, period, frame): the index never folds one game's frames into another's (W9.1). A frame row
    # with no time is no candidate, and a frame that holds nothing is none (ADR-145). The period is its number, so one
    # frame whose rows spell it two ways is one row.
    by_event = "original_event_id" in frames.columns
    if by_event and "original_event_id" not in actions.columns:
        raise ValueError(
            "link_actions_to_frames: the frames are pictures of events (column original_event_id), and the actions "
            "have no column original_event_id. Keep that column of the converter: the nearest frame in time can be "
            "the picture of another event."
        )
    frame_index = (
        frames[["period_id", "frame_id", "time_seconds", "source_provider"]]
        .assign(
            _gk=frame_games,
            _event=canonical_id_series(frames["original_event_id"]) if by_event else None,
            period_id=float_values(frames["period_id"]),
            time_seconds=float_values(frames["time_seconds"]),
        )
        .loc[rows_with_content(frames)]
        .dropna(subset=["time_seconds"])
        .drop_duplicates(["_gk", "period_id", "frame_id"])
        .sort_values(["_gk", "period_id", "time_seconds"], kind="mergesort", key=by_number)
        .reset_index(drop=True)
    )
    frame_groups = group_rows(frame_index, ("_gk", "period_id"))

    # Row order: a stable sort on (period_id, time_seconds, game rank); the game rank (first appearance in
    # ``actions``) only breaks ties in time, so a single-game input keeps today's (period_id, time_seconds) order.
    actions_sorted = (
        actions[["action_id", "period_id", "time_seconds"]]
        .assign(
            _gk=action_games,
            _event=canonical_id_series(actions["original_event_id"]) if by_event else None,
            period_id=float_values(actions["period_id"]),
            time_seconds=measured_times(actions).to_numpy(),
            _grank=pd.factorize(action_games)[0],
            _row=np.arange(len(actions), dtype=np.int64),
        )
        .sort_values(["period_id", "time_seconds", "_grank"], kind="mergesort", key=by_number)
        .reset_index(drop=True)
    )

    parts: list[pd.DataFrame] = []
    # dropna=False: the actions with no period are one group, which has no frames
    for (_period, _grank), a_group in actions_sorted.groupby(["period_id", "_grank"], sort=False, dropna=False):
        f_group = frame_groups.get(a_group["_gk"].iloc[0], _period)
        # The rows that can link come first: the group is in time order, with the missing times last.
        n_timed = int(a_group["time_seconds"].notna().sum()) if len(f_group) else 0
        unlinked = a_group.iloc[n_timed:].copy()  # no frame in this game and period, or no time
        unlinked["frame_id"] = pd.array([pd.NA] * len(unlinked), dtype="Int64")
        unlinked["frame_time"] = float("nan")
        unlinked["source_provider"] = None
        if n_timed == 0:
            parts.append(unlinked)
            continue
        timed = a_group.iloc[:n_timed]
        times = f_group[["frame_id", "time_seconds", "source_provider"]].rename(columns={"time_seconds": "frame_time"})
        if by_event:
            own = times.assign(_event=f_group["_event"]).dropna(subset=["_event"]).drop_duplicates("_event")
            merged = timed.merge(own, on="_event", how="left")
        else:
            merged = pd.merge_asof(  # in whole microseconds: of two frames at one distance, the earlier one
                timed.assign(_us=whole_micros(timed["time_seconds"])).sort_values("_us", kind="stable"),
                times.assign(_us=whole_micros(times["frame_time"])).sort_values("_us", kind="stable"),
                on="_us",
                direction="nearest",
                tolerance=float(whole_micros(tolerance_seconds)),  # type: ignore[arg-type]  # numeric-on-column accepts float; pandas-stubs limitation
            ).drop(columns="_us")
        merged["frame_id"] = merged["frame_id"].astype("Int64")  # one dtype in every part
        parts += [merged, unlinked] if len(unlinked) else [merged]

    merged_all = pd.concat(parts, ignore_index=True)
    if multi_game:  # interleave the games by time; a single game is already in this order
        merged_all = merged_all.sort_values(["period_id", "time_seconds", "_grank"], kind="mergesort", key=by_number)
        merged_all = merged_all.reset_index(drop=True)

    time_offset = merged_all["time_seconds"] - merged_all["frame_time"]
    quality = 1.0 - time_offset.abs() / tolerance_seconds
    quality = quality.where(merged_all["frame_id"].notna(), other=float("nan"))
    time_offset = time_offset.where(merged_all["frame_id"].notna(), other=float("nan"))

    n_cand = (
        merged_all["frame_id"].notna()
        if by_event
        else _count_candidates_within_tolerance(merged_all, frame_index, tolerance_seconds)
    )

    rows = merged_all["_row"].to_numpy(dtype=np.int64)
    pointers = pd.DataFrame(
        {
            # a missing action id (ADR-003) links nothing and stays missing; else int64 as before
            "action_id": merged_all["action_id"].astype("int64" if merged_all["action_id"].notna().all() else "Int64"),
            "frame_id": merged_all["frame_id"].astype("Int64"),
            "time_offset_seconds": time_offset.astype("float64"),
            "n_candidate_frames": _counts(n_cand, merged_all["time_seconds"].notna()),
            "link_quality_score": quality.astype("float64"),
            "action_row": rows,
            "action_fingerprint": _cached_fingerprints(actions)[rows],
        }
    )

    per_period_link_rate: dict[int, float] = {
        int(p): float(s.notna().mean())  # type: ignore[arg-type]  # groupby key is Hashable; period_id is int
        for p, s in merged_all.groupby("period_id")["frame_id"]
    }
    per_game_period_link_rate = _per_game_period_rate(
        merged_all["_gk"], merged_all["period_id"], merged_all["frame_id"].notna()
    )

    n_in = len(actions)
    n_linked = int(pointers["frame_id"].notna().sum())
    n_unlinked = n_in - n_linked
    n_multi = int((pointers["n_candidate_frames"] > 1).sum())
    per_provider: dict[str, float] = {}
    if n_linked > 0:
        provider_col = merged_all.loc[merged_all["frame_id"].notna(), "source_provider"]
        for prov, count in provider_col.astype("object").value_counts().items():
            per_provider[str(prov)] = float(count) / n_in
    max_off = float(time_offset.abs().max()) if n_linked > 0 else 0.0

    report = LinkReport(
        n_actions_in=n_in,
        n_actions_linked=n_linked,
        n_actions_unlinked=n_unlinked,
        n_actions_multi_candidate=n_multi,
        per_provider_link_rate=per_provider,
        max_time_offset_seconds=max_off,
        tolerance_seconds=tolerance_seconds,
        per_period_link_rate=per_period_link_rate,
        per_game_period_link_rate=per_game_period_link_rate,
        n_frame_rows_left_out=_frame_rows_left_out(frames),
    )
    _enforce_link_coverage(
        actions,
        frames,
        report,
        min_link_rate=min_link_rate,
        on_low_coverage=on_low_coverage,
    )
    return pointers, report


def _counts(found: pd.Series, searched: pd.Series) -> pd.Series:
    """The count of candidate frames: missing where no frame was searched, and ``int64`` where each action was."""
    return found.astype("int64") if searched.all() else found.astype("Int64").where(searched)


#: The pointer schema (W9.2): the five pre-W9 columns, then ``action_row`` and ``action_fingerprint``.
_POINTER_DTYPES: dict[str, str] = {
    "action_id": "int64",
    "frame_id": "Int64",
    "time_offset_seconds": "float64",
    "n_candidate_frames": "int64",
    "link_quality_score": "float64",
    "action_row": "int64",
    "action_fingerprint": "uint64",
}


def _empty_pointers() -> pd.DataFrame:
    """Zero pointers with the full W9.2 schema and dtypes."""
    return pd.DataFrame({c: pd.Series([], dtype=t) for c, t in _POINTER_DTYPES.items()})


def _link_game_keys(actions: pd.DataFrame, frames: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """The canonical game key of each action and each frame row (``"<NA>"`` for an NA game), so an int ``game_id``
    on one side and a str on the other still link (ADR-019). When either side has no ``game_id`` column, every row
    gets the one key ``"<NA>"``: the call is treated as one game, as before W9."""
    if not has_game_key(actions, frames):
        return np.full(len(actions), NA_TOKEN, dtype=object), np.full(len(frames), NA_TOKEN, dtype=object)
    return game_keys(actions["game_id"]), game_keys(frames["game_id"])


def _candidate_game_key(game: object) -> str:
    """The linker game key of an elastic candidate key's ``canonical_id`` game (``"<NA>"`` for an NA game)."""
    return NA_TOKEN if game is pd.NA or game is None else str(game)


def _per_game_period_rate(games: pd.Series, periods: pd.Series, linked: pd.Series) -> dict[tuple[str, int], float]:
    """(game key, period_id) -> linked share, over the rows given (W9.1 ``per_game_period_link_rate``)."""
    frame = pd.DataFrame({"_gk": games.to_numpy(), "period_id": periods.to_numpy(), "_lk": linked.to_numpy()})
    return {
        (str(g), int(p)): float(v)  # type: ignore[arg-type]  # groupby key Hashable; period_id is int
        for (g, p), v in frame.groupby(["_gk", "period_id"], sort=False)["_lk"].mean().items()  # type: ignore[misc]
    }


def link_actions_to_frames_elastic(
    actions: pd.DataFrame,
    frames: pd.DataFrame,
    *,
    params=None,
    min_link_rate: float = 0.5,
    on_low_coverage: Literal["warn", "raise", "ignore"] = "warn",
) -> tuple[pd.DataFrame, LinkReport]:
    """ELASTIC-NW alternative to :func:`link_actions_to_frames`, under the SAME contract (ADR-004).

    Aligns actions to frames via the extended-Needleman-Wunsch engine
    (:func:`silly_kicks.tracking.align_events_to_frames`) and maps the result onto the canonical
    pointer schema + :class:`LinkReport`, so it is a drop-in for the ``links=`` kwarg across the
    ``add_*`` family. The guarded time-based :func:`link_actions_to_frames` stays the default; this
    is an *alternative strategy*, not a replacement. Requires continuous tracking with player
    identity + ``team_id`` (SB360 freeze-frames are unsupported).

    Semantics that DIFFER from the time-based linker (documented, deliberate):

    - ``link_quality_score`` is the NW match confidence in ``[0, 1]`` (NOT ``1 - |dt|/tolerance``). A match below
      ``ElasticSyncParams.min_confidence`` (0.5) gives no link. The score is no probability that the frame is the
      true one. On the 48 matches of the check, a link with a higher score lies more often within 0.2 s of the
      provider's own time (for DFL, of the frame that the feed gives a shot). That order is weak for Gradient
      Sports. For the exact frame it holds for SkillCorner alone. The numbers are in
      ``docs/research/link-score-order/``.
    - ``n_candidate_frames`` is the per-action count of ball-touch candidate frames in the action's
      time neighbourhood (``+/- 5 s``) that pass the actor-membership gate -- the event's viable
      competing candidates. Per-action and non-constant, so ``LinkReport.n_actions_multi_candidate``
      stays meaningful (it is NOT the canonical "frames within a time tolerance"). A 0 does not mean
      "no frame": the action has no player, or no candidate holds the player. An action with no time
      has no count, and the column is then ``Int64``.
    - ``LinkReport.tolerance_seconds`` is ``NaN``: elastic linking is confidence-gated, not
      time-tolerance-gated.
    - Pointer rows are in ``actions`` row order (``action_row`` is ``0 .. len(actions) - 1``).
    - An action with no frame of its game and period within 1.0 s of its time links to no frame
      and is no neighbour of the others in the alignment (ADR-147). It keeps its
      ``n_candidate_frames``: the count of the candidates in its window, as for any action.
    - An action with no time is aligned at three places (ADR-141, :func:`align_events_to_frames`).
      A row links to the frame on which the three agree. The offset of the action itself is missing.
    - An action with no ``action_id`` links to no frame and is no neighbour of the others in the
      alignment. Its pointer's ``action_id`` is ``<NA>`` and the column's dtype is ``Int64``, as in
      :func:`link_actions_to_frames`.

    Shared with the time-based linker (W9): each action links only to frames of its own game,
    the pointers carry ``action_row`` and ``action_fingerprint``, and ``links`` must be built
    from exactly this ``actions`` frame, in this row order.

    Examples
    --------
    Pre-link once with the NW strategy, then feed the pointers to any ``add_*`` tracking feature via
    ``links=`` -- a drop-in for the time-based default (a real match's ``actions`` and continuous
    ``frames`` are required; no docstring fixture can stand in for tracking data)::

        from silly_kicks.tracking import link_actions_to_frames_elastic, add_pressure_on_actor

        pointers, report = link_actions_to_frames_elastic(actions, frames)
        enriched = add_pressure_on_actor(actions, frames, links=pointers)
        # report.tolerance_seconds is NaN (confidence-gated, not time-tolerance-gated);
        # pointers["link_quality_score"] is the NW match confidence in [0, 1].
    """
    from silly_kicks.id_compat import canonical_id_series

    from ._elastic_sync import (
        _WINDOW_MARGIN_SECONDS,
        ElasticSyncParams,
        _detect_candidate_frames,
        _fit_frame_time_relationship,
        _period_clocks,
        align_events_to_frames,
    )

    if params is None:
        params = ElasticSyncParams()

    if len(actions) == 0:
        return _empty_pointers(), LinkReport(
            0, 0, 0, 0, {}, 0.0, float("nan"), n_frame_rows_left_out=_frame_rows_left_out(frames)
        )

    # The rate of each game and period (ADR-148): a given rate that contradicts the frames, or frames with no rate,
    # are refused here, before any work.
    clocks = _period_clocks(frames, params)
    # Detect candidates ONCE and thread them into the aligner (which would otherwise re-detect
    # internally) -- we need them here anyway for n_candidate_frames. Byte-identical, one fewer pass.
    candidates = _detect_candidate_frames(frames, params=params)
    action_games, frame_games = _link_game_keys(actions, frames)
    games = list(dict.fromkeys(action_games.tolist()))
    # The aligner keys its result on action_id alone, so each game is aligned on its own frames (W9.1). One game
    # whose frames are all its own is aligned in one call on the inputs as given (the pre-W9 call, byte-identical).
    if len(games) == 1 and set(frame_games.tolist()) <= set(games):
        aligned_by_game = {games[0]: align_events_to_frames(actions, frames, params=params, _candidates=candidates)}
    else:
        aligned_by_game = {
            g: align_events_to_frames(
                actions[action_games == g],
                frames[frame_games == g],
                params=params,
                _candidates={k: v for k, v in candidates.items() if _candidate_game_key(k[0]) == g},
            )
            for g in games
        }
    align_idx_by_game = {g: a.set_index("action_id") if len(a) else None for g, a in aligned_by_game.items()}
    fits = _fit_frame_time_relationship(frames)

    cand_by_gp = {
        gp: (np.array([c.frame_id for c in cl], dtype=np.int64), [c.players for c in cl])
        for gp, cl in candidates.items()
    }

    a_ids = actions["action_id"].to_numpy()
    a_periods = float_values(actions["period_id"])
    a_times = float_values(actions["time_seconds"])
    a_players = canonical_id_series(actions["player_id"]).to_numpy()
    a_games_canon = canonical_id_series(actions["game_id"]).to_numpy()

    rows = []
    for i in range(len(actions)):
        # An action with no action_id is no event of the alignment: it links to no frame, as in the time linker.
        a_id = int(a_ids[i]) if pd.notna(a_ids[i]) else None
        t = float(a_times[i])
        # An action with no period has no candidate list: it stays unlinked.
        gp = (a_games_canon[i], int(a_periods[i])) if a_periods[i] == a_periods[i] else None
        actor = a_players[i]
        fit = fits.get(gp) if gp is not None else None  # the candidates' key (ADR-019)
        # The rate of the action's game and period; with no frame of them the action gets no frame and no candidate.
        clock = clocks.get(gp) if gp is not None else None
        rate = clock.rate if clock is not None else float("nan")
        slope = fit[0] if fit is not None else rate
        intercept = fit[1] if fit is not None else 0.0

        frame: object = pd.NA
        conf = float("nan")
        offset = float("nan")
        align_idx = align_idx_by_game[action_games[i]]
        if align_idx is not None and a_id is not None and a_id in align_idx.index:
            fv = align_idx.at[a_id, "elastic_frame_id"]
            if pd.notna(fv):
                frame = int(fv)  # type: ignore[arg-type]  # .at[scalar] Scalar (pandas-stubs)
                conf = float(align_idx.at[a_id, "elastic_confidence"])  # type: ignore[arg-type]  # .at Scalar
                aligned = (frame - intercept) / slope if slope else frame / rate
                offset = t - aligned

        n_cand = 0
        gp_data = cand_by_gp.get(gp) if gp is not None else None
        if gp_data is not None and pd.notna(actor):  # no player, no candidate frame (owner ruling 140)
            cf, cplayers = gp_data
            nominal = slope * t + intercept
            margin = rate * _WINDOW_MARGIN_SECONDS
            lo = int(np.searchsorted(cf, nominal - margin, side="left"))
            hi = int(np.searchsorted(cf, nominal + margin, side="right"))
            for k in range(lo, hi):
                if actor in cplayers[k]:
                    n_cand += 1
        rows.append((pd.NA if a_id is None else a_id, frame, offset, n_cand, conf))

    ptr = pd.DataFrame(
        rows,
        columns=["action_id", "frame_id", "time_offset_seconds", "n_candidate_frames", "link_quality_score"],
    )
    ptr["action_id"] = ptr["action_id"].astype("int64" if ptr["action_id"].notna().all() else "Int64")
    ptr["frame_id"] = ptr["frame_id"].astype("Int64")
    ptr["time_offset_seconds"] = ptr["time_offset_seconds"].astype("float64")
    ptr["n_candidate_frames"] = _counts(ptr["n_candidate_frames"], pd.Series(~np.isnan(a_times)))
    ptr["link_quality_score"] = ptr["link_quality_score"].astype("float64")
    ptr["action_row"] = np.arange(len(actions), dtype=np.int64)  # input order: row i is actions.iloc[i]
    ptr["action_fingerprint"] = _cached_fingerprints(actions)

    n_in = len(actions)
    linked_mask = ptr["frame_id"].notna()
    n_linked = int(linked_mask.sum())
    n_multi = int((ptr["n_candidate_frames"] > 1).sum())
    max_off = float(ptr.loc[linked_mask, "time_offset_seconds"].abs().max()) if n_linked else 0.0
    _lk_by_period = actions.assign(_lk=linked_mask.to_numpy()).groupby("period_id")["_lk"].mean()
    per_period = {int(p): float(v) for p, v in _lk_by_period.items()}  # type: ignore[arg-type]  # groupby key Hashable
    per_game_period = _per_game_period_rate(pd.Series(action_games), actions["period_id"], linked_mask)
    per_provider: dict[str, float] = {}
    if n_linked and "source_provider" in frames.columns:
        prov = frames["source_provider"].dropna()
        if len(prov):
            per_provider[str(prov.mode().iloc[0])] = n_linked / n_in
    report = LinkReport(
        n_actions_in=n_in,
        n_actions_linked=n_linked,
        n_actions_unlinked=n_in - n_linked,
        n_actions_multi_candidate=n_multi,
        per_provider_link_rate=per_provider,
        max_time_offset_seconds=max_off,
        tolerance_seconds=float("nan"),
        per_period_link_rate=per_period,
        per_game_period_link_rate=per_game_period,
        n_frame_rows_left_out=_frame_rows_left_out(frames),
    )
    _enforce_link_coverage(
        actions,
        frames,
        report,
        min_link_rate=min_link_rate,
        on_low_coverage=on_low_coverage,
        suppress_time_base_hint=True,
    )
    return ptr, report


def _enforce_link_coverage(
    actions: pd.DataFrame,
    frames: pd.DataFrame,
    report: LinkReport,
    *,
    min_link_rate: float,
    on_low_coverage: Literal["warn", "raise", "ignore"],
    suppress_time_base_hint: bool = False,
) -> None:
    """Per-period low-coverage policy for link_actions_to_frames. See ADR-017.

    ``suppress_time_base_hint`` (opt-in, default False) drops the near-disjoint "suspected
    time-base mismatch" hint. It exists for the confidence-gated elastic linker
    (:func:`link_actions_to_frames_elastic`), where low coverage is a synchronization-confidence
    signal, not a time-base problem, so that hint would misattribute the cause. **The default path
    is byte-identical** (TF57-SPEC-08): with the default False the diagnosis runs and the hint fires
    exactly as before.

    A multi-game call (more than one game key in ``report.per_game_period_link_rate``) applies the
    floor to each (game, period) and names the game in each message (W9.1). A single-game call
    keeps the per-period messages unchanged.
    """
    if on_low_coverage == "ignore" or not report.per_period_link_rate:
        return
    if len({g for g, _ in report.per_game_period_link_rate}) > 1:
        _enforce_multigame_coverage(
            actions,
            frames,
            report,
            min_link_rate=min_link_rate,
            on_low_coverage=on_low_coverage,
            suppress_time_base_hint=suppress_time_base_hint,
        )
        return
    offending = {p: r for p, r in report.per_period_link_rate.items() if r < min_link_rate}
    if not offending:
        return

    if suppress_time_base_hint:
        diag = None
        suspected: set = set()
    else:
        diag = _diagnose_time_base(actions, frames)  # lazy: only on a tripped guard
        suspected = set(diag.suspected_mismatch_periods)
    worst_first = sorted(offending, key=lambda p: offending[p])

    a_periods = float_values(actions["period_id"])  # read once for every message (ADR-141)

    def _line(p: int) -> str:
        n_total = int((a_periods == p).sum())
        n_unlinked = round((1.0 - offending[p]) * n_total)
        msg = (
            f"link_actions_to_frames: period {p} link_rate {offending[p]:.2f} "
            f"({n_total} actions, {n_unlinked} unlinked) below min_link_rate {min_link_rate:g}."
        )
        if p in suspected and diag is not None:
            a_min, a_max = diag.per_period_action_range[p]
            frng = diag.per_period_frame_range.get(p)
            frames_desc = f"frames [{frng[0]:g}, {frng[1]:g}]" if frng else "no frames"
            msg += (
                f" period {p}: actions [{a_min:g}, {a_max:g}] vs {frames_desc} — "
                f"near-disjoint (overlap {diag.per_period_overlap_fraction[p]:.2f}); "
                "suspected period-relative/absolute time-base mismatch. "
                "See the time-base contract in the docstring."
            )
        return msg

    if on_low_coverage == "raise":
        raise ValueError(" ".join(_line(p) for p in worst_first))
    for p in worst_first:  # one warning per offending period (deduped per period)
        # stacklevel=3: warn site is _enforce_link_coverage (1) -> link_actions_to_frames (2)
        # -> the user's call site (3). NOT 2 — that would blame the linker's own internals.
        # (Contrast validate_time_base, which warns in its own body, so stacklevel=2 is correct
        # there. The project's "stacklevel=2" convention means "point at the user"; the literal
        # value depends on call-nesting depth.)
        warnings.warn(_line(p), UserWarning, stacklevel=3)


def _enforce_multigame_coverage(
    actions: pd.DataFrame,
    frames: pd.DataFrame,
    report: LinkReport,
    *,
    min_link_rate: float,
    on_low_coverage: Literal["warn", "raise"],
    suppress_time_base_hint: bool,
) -> None:
    """The W9.1 floor on the worst (game, period) of a multi-game call; one message per offending (game, period)."""
    offending = {gp: r for gp, r in report.per_game_period_link_rate.items() if r < min_link_rate}
    if not offending:
        return
    action_games, frame_games = _link_game_keys(actions, frames)
    diags: dict[str, TimeBaseDiagnosis] = {}

    def _diag(game: str) -> TimeBaseDiagnosis:  # lazy, once per game: only on a tripped guard
        if game not in diags:
            diags[game] = _diagnose_time_base(actions[action_games == game], frames[frame_games == game])
        return diags[game]

    a_periods = float_values(actions["period_id"])  # read once for every message (ADR-141)

    def _line(gp: tuple[str, int]) -> str:
        game, p = gp
        n_total = int(((action_games == game) & (a_periods == p)).sum())
        n_unlinked = round((1.0 - offending[gp]) * n_total)
        msg = (
            f"link_actions_to_frames: game {game} period {p} link_rate {offending[gp]:.2f} "
            f"({n_total} actions, {n_unlinked} unlinked) below min_link_rate {min_link_rate:g}."
        )
        if suppress_time_base_hint:
            return msg
        diag = _diag(game)
        if p in diag.suspected_mismatch_periods:
            a_min, a_max = diag.per_period_action_range[p]
            frng = diag.per_period_frame_range.get(p)
            frames_desc = f"frames [{frng[0]:g}, {frng[1]:g}]" if frng else "no frames"
            msg += (
                f" game {game} period {p}: actions [{a_min:g}, {a_max:g}] vs {frames_desc} — "
                f"near-disjoint (overlap {diag.per_period_overlap_fraction[p]:.2f}); "
                "suspected period-relative/absolute time-base mismatch. "
                "See the time-base contract in the docstring."
            )
        return msg

    worst_first = sorted(offending, key=lambda gp: offending[gp])
    if on_low_coverage == "raise":
        raise ValueError(" ".join(_line(gp) for gp in worst_first))
    for gp in worst_first:  # one warning per offending (game, period)
        # stacklevel=4: _enforce_multigame_coverage (1) -> _enforce_link_coverage (2) -> the linker (3) -> caller (4)
        warnings.warn(_line(gp), UserWarning, stacklevel=4)


def _diagnose_time_base(
    actions: pd.DataFrame, frames: pd.DataFrame, untimed: pd.DataFrame | None = None
) -> TimeBaseDiagnosis:
    """Pure per-period action-vs-frame time-range diagnosis. No warn/raise/I/O.

    Game-aware (W9.1): each game's actions are compared with that game's frames only. For a
    multi-game input each period reports the game with the lowest overlap, so one game's
    disjoint clock is never masked by another game's frames. A single-game input is diagnosed
    exactly as before. ``untimed`` holds the actions with a period and no time (``validate_time_base`` passes
    them): a period that holds one is unchecked, or suspected when it has no frames. More than one game: suspected
    when one game's period is certainly suspected, else unchecked when one game's period is unchecked.
    """
    untimed = actions.iloc[:0] if untimed is None else untimed
    action_games, frame_games = _link_game_keys(actions, frames)
    untimed_games = _link_game_keys(untimed, frames)[0]
    games = list(dict.fromkeys([*action_games.tolist(), *untimed_games.tolist()]))
    if len(games) <= 1 and set(frame_games.tolist()) <= set(games):
        return _diagnose_one_game(actions, frames, untimed)
    per_game = [
        _diagnose_one_game(actions[action_games == g], frames[frame_games == g], untimed[untimed_games == g])
        for g in games
    ]
    per_action: dict[int, tuple[float, float]] = {}
    per_frame: dict[int, tuple[float, float]] = {}
    overlap_frac: dict[int, float] = {}
    unchecked: set[int] = set()
    for diag in per_game:
        unchecked |= set(diag.unchecked_periods)
        for p, frac in diag.per_period_overlap_fraction.items():
            if p in diag.unchecked_periods:  # no fraction to compare; its frames' range stands until another's
                per_frame.setdefault(p, diag.per_period_frame_range[p])
                continue
            if p not in overlap_frac or frac < overlap_frac[p]:
                overlap_frac[p] = frac
                per_action[p] = diag.per_period_action_range[p]
                if p in diag.per_period_frame_range:
                    per_frame[p] = diag.per_period_frame_range[p]
                else:
                    per_frame.pop(p, None)
    suspected = sorted(
        (p for p, f in overlap_frac.items() if f < MISMATCH_OVERLAP_FLOOR), key=lambda p: overlap_frac[p]
    )
    left = tuple(sorted(unchecked - set(suspected)))  # a certainly suspected period stays suspected
    for p in left:
        per_action[p], overlap_frac[p] = (float("nan"), float("nan")), float("nan")
    message = _format_diagnosis(per_action, per_frame, overlap_frac, tuple(suspected), left)
    return TimeBaseDiagnosis(per_action, per_frame, overlap_frac, tuple(suspected), message, unchecked_periods=left)


def _diagnose_one_game(
    actions: pd.DataFrame, frames: pd.DataFrame, untimed: pd.DataFrame | None = None
) -> TimeBaseDiagnosis:
    """The per-period action-vs-frame time-range diagnosis of one game's actions and frames.

    Vectorized: per-period ranges via a single groupby().agg on each side
    (NOT the iterrows pattern in _count_candidates_within_tolerance). NaN
    time_seconds rows are dropped before computing ranges.
    """
    # The period and the time through the reader (ADR-141): numeric text is a spelling of its number.
    a = pd.DataFrame({c: float_values(actions[c]) for c in ("period_id", "time_seconds")}).dropna(
        subset=["time_seconds"]
    )
    f = pd.DataFrame({c: float_values(frames[c]) for c in ("period_id", "time_seconds")}).dropna(
        subset=["time_seconds"]
    )
    a_rng = a.groupby("period_id")["time_seconds"].agg(["min", "max"])
    f_rng = f.groupby("period_id")["time_seconds"].agg(["min", "max"])

    per_action: dict[int, tuple[float, float]] = {}
    per_frame: dict[int, tuple[float, float]] = {}
    overlap_frac: dict[int, float] = {}
    suspected: list[int] = []

    for p in a_rng.index:
        # pandas-stubs types .loc[scalar, col] as Scalar (incl. complex); these are real floats.
        a_min, a_max = float(a_rng.loc[p, "min"]), float(a_rng.loc[p, "max"])  # type: ignore[arg-type]
        per_action[int(p)] = (a_min, a_max)
        if p in f_rng.index:
            f_min, f_max = float(f_rng.loc[p, "min"]), float(f_rng.loc[p, "max"])  # type: ignore[arg-type]
            per_frame[int(p)] = (f_min, f_max)
            span = a_max - a_min
            if span <= 0.0:  # degenerate single-point action span
                frac = 1.0 if (f_min <= a_min <= f_max) else 0.0
            else:
                overlap = max(0.0, min(a_max, f_max) - max(a_min, f_min))
                frac = overlap / span
        else:
            frac = 0.0  # actions in this period but no frames at all
        overlap_frac[int(p)] = frac
        if frac < MISMATCH_OVERLAP_FLOOR:
            suspected.append(int(p))

    # An action with a period and no time is in no range, so its period's range is not known (ADR-141): the
    # period is unchecked (NaN range and fraction), or suspected when it has no frames (its 0.0 is certain).
    unchecked: list[int] = []
    for p in sorted({int(v) for v in float_values(untimed["period_id"])} if untimed is not None else set()):
        per_action[p] = (float("nan"), float("nan"))
        if p in f_rng.index:
            f_min, f_max = float(f_rng.loc[p, "min"]), float(f_rng.loc[p, "max"])  # type: ignore[arg-type]
            per_frame[p], overlap_frac[p] = (f_min, f_max), float("nan")
            unchecked.append(p)
            if p in suspected:
                suspected.remove(p)
        else:
            overlap_frac[p] = 0.0
            if p not in suspected:
                suspected.append(p)

    suspected.sort(key=lambda p: overlap_frac[p])  # worst (lowest overlap) first
    message = _format_diagnosis(per_action, per_frame, overlap_frac, tuple(suspected), tuple(unchecked))
    return TimeBaseDiagnosis(
        per_action, per_frame, overlap_frac, tuple(suspected), message, unchecked_periods=tuple(unchecked)
    )


def _format_diagnosis(
    per_action: dict[int, tuple[float, float]],
    per_frame: dict[int, tuple[float, float]],
    overlap_frac: dict[int, float],
    suspected: tuple[int, ...],
    unchecked: tuple[int, ...] = (),
) -> str:
    """Human-readable summary; enumerates suspected periods worst-first, then the unchecked periods."""
    if not suspected and not unchecked:
        return "no time-base mismatch detected (all periods overlap)"
    parts = []
    for p in suspected:
        a_min, a_max = per_action[p]
        if p in per_frame:
            f_min, f_max = per_frame[p]
            frames_desc = f"frames [{f_min:g}, {f_max:g}]"
        else:
            frames_desc = "no frames"
        parts.append(
            f"period {p}: actions [{a_min:g}, {a_max:g}] vs {frames_desc} "
            f"— near-disjoint (overlap {overlap_frac[p]:.2f})"
        )
    parts += [
        f"period {p}: unchecked -- an action has a period_id and no time_seconds, so the period's action range is "
        "not known"
        for p in unchecked
    ]
    tail = (
        "; suspected period-relative/absolute time-base mismatch "
        "(time_seconds must be period-relative; see the time-base contract)"
        if suspected
        else ""
    )
    return "; ".join(parts) + tail


def validate_velocity_regime(
    frames: pd.DataFrame,
    *,
    on_mismatch: Literal["warn", "raise", "ignore"] = "raise",
) -> VelocityRegimeDiagnosis:
    """Report whether ``frames`` carry usable kinematics, before anything is computed.

    Third member of the :func:`validate_time_base` / :func:`validate_id_dtypes` family
    (ADR-017, ADR-019). Takes ``frames`` only -- velocity regime is a property of frames alone, and
    an unread ``actions`` parameter would repeat the dead-parameter defect recorded against
    ``space_creation``.

    Parameters
    ----------
    frames : pd.DataFrame
        Tracking frames. Neither ``speed_source`` nor ``vx``/``vy`` need be present.
    on_mismatch : {"warn", "raise", "ignore"}, default "raise"
        What to do when the regime is ``mixed`` or ``velocity_missing``. An EMPTY frame set never
        raises.

    Returns
    -------
    VelocityRegimeDiagnosis

    Examples
    --------
    Check the regime before computing anything that consumes velocity::

        diagnosis = validate_velocity_regime(frames, on_mismatch="warn")
        if diagnosis.regime == "positional_only":
            ...  # pitch control et al. remain valid, but are positional-only
    """
    # Guard on COLUMN PRESENCE, not row count. `frames.get("speed_source")` returns None on a
    # missing key; `None == marker` is the Python bool False; `False.sum()` raises AttributeError.
    # A diagnostic whose job is to report on frames must not crash on the frames most likely to
    # need diagnosing -- third-party builders, derived frames, anything upstream of the schema.
    has_marker = "speed_source" in frames.columns
    counts: dict[str, int] = {}
    if has_marker:
        # .astype("object"): no-op now (speed_source is a dynamic object column, ADR-103), kept uniform
        # with the category-guarded provider site (line ~479) against the value_counts zero-count trap.
        counts = {str(k): int(v) for k, v in frames["speed_source"].astype("object").value_counts(dropna=False).items()}
    has_cols = "vx" in frames.columns and "vy" in frames.columns

    n = len(frames)
    if n == 0:
        return VelocityRegimeDiagnosis(EMPTY, counts, has_cols, "velocity regime: empty frame set.")

    n_unavailable = int((frames["speed_source"] == SPEED_SOURCE_UNAVAILABLE).sum()) if has_marker else 0

    if n_unavailable == n:
        regime = POSITIONAL_ONLY
    elif n_unavailable == 0 and has_cols:
        regime = VELOCITY_INFORMED
    elif n_unavailable == 0:
        regime = VELOCITY_MISSING
    else:
        regime = MIXED

    message = (
        f"velocity regime: {regime} ({n_unavailable}/{n} rows declare "
        f"speed_source={SPEED_SOURCE_UNAVAILABLE!r}; vx/vy columns "
        f"{'present' if has_cols else 'absent'})."
    )
    if regime == MIXED:
        message += (
            " A mixed frame set cannot be scored coherently: some rows can carry velocity and "
            "others structurally cannot. Fail-loud wins here."
        )
    elif regime == VELOCITY_MISSING:
        message += (
            " Nothing is structurally missing -- call derive_velocities() first, or declare "
            "speed_source unavailable if this source has no per-player temporal history."
        )
    if regime in (MIXED, VELOCITY_MISSING):
        if on_mismatch == "raise":
            raise ValueError(message)
        if on_mismatch == "warn":
            warnings.warn(message, stacklevel=2)
    return VelocityRegimeDiagnosis(regime, counts, has_cols, message)


def validate_gk_position_clamp(
    frames: pd.DataFrame,
    *,
    min_keeper_frames: int = 200,
    ceiling_tol_m: float = 0.1,
    pileup_threshold: float = 0.01,
    warn: bool = True,
) -> GkClampDiagnosis:
    """Report whether a provider clamps the goalkeeper to a hard maximum distance from its goal.

    Fifth member of the :func:`validate_time_base` / :func:`validate_velocity_regime` /
    :func:`validate_fov` diagnostic family. Some broadcast-tracking providers constrain the keeper to
    a fixed "goalkeeper zone": measured, Gradient Sports pins every keeper at exactly 27.5 m from its
    own goal and never beyond (verified on the raw provider data across matches), so any GK-depth /
    sweeper / ghost-GK analysis on that provider is invalid past the ceiling. The signature is a hard
    ceiling on the keeper's distance from the nearest goal line with an anomalous PILEUP at that
    ceiling -- a natural keeper spends ~0 frames at its single highest sweep, a clamped one is pinned
    at the ceiling in many frames. Distance is ``min(x, 105 - x)`` on ``x`` clipped to the pitch (the
    keeper is always near its OWN goal, the nearest one), so no orientation / goal-map is needed and
    the check is convention-free.

    Parameters
    ----------
    frames : pd.DataFrame
        Tracking frames with ``game_id``, ``team_id``, ``is_goalkeeper``, ``is_ball``, ``x``.
    min_keeper_frames : int, default 200
        Skip a ``(game_id, team_id)`` keeper with fewer frames -- the pileup fraction is noise below it.
    ceiling_tol_m : float, default 0.1
        A frame within this many metres of the observed ceiling counts as "at the ceiling". Tight by
        design: the clamp is a sharp SPIKE at the ceiling, so a wide window would count a natural
        taper's near-max frames and false-positive.
    pileup_threshold : float, default 0.01
        A unit is CLAMPED iff its at-the-ceiling fraction reaches this. A natural keeper is ~0.
    warn : bool, default True
        Emit :class:`GoalkeeperClampWarning` when any unit is clamped.

    Returns
    -------
    GkClampDiagnosis

    Examples
    --------
    Flag a clamped-keeper corpus before a GK-positioning study::

        diagnosis = validate_gk_position_clamp(frames)
        if diagnosis.clamped:
            ...  # GK depth is unreliable past diagnosis.ceiling_by_unit[unit]
    """
    req = {"game_id", "team_id", "is_goalkeeper", "is_ball", "x"}
    if not req.issubset(frames.columns) or len(frames) == 0:
        return GkClampDiagnosis(False, (), {}, {}, 0, "gk position clamp: no usable keeper data.")

    # `_as_bool` resolves NA to False and pins non-nullable np.bool_ (is_goalkeeper / is_ball are bool
    # per the frame schema, so this is the NA-safe coercion the family uses). A keeper is a non-ball
    # is_goalkeeper row.
    is_gk = _flag(frames["is_goalkeeper"]) & (~_flag(frames["is_ball"]))
    gk = frames.loc[is_gk, ["game_id", "team_id", "x"]]
    gk = gk[gk["x"].notna()]
    if gk.empty:
        return GkClampDiagnosis(False, (), {}, {}, 0, "gk position clamp: no keeper rows.")

    clipped = np.clip(gk["x"].to_numpy(float), 0.0, 105.0)
    gk = gk.assign(_dist=np.minimum(clipped, 105.0 - clipped))  # distance from the nearest goal line

    clamped_units: list[tuple[str, str]] = []
    ceiling_by_unit: dict[tuple[str, str], float] = {}
    pileup_by_unit: dict[tuple[str, str], float] = {}
    n_units = 0
    for (g, t), grp in gk.groupby(["game_id", "team_id"], sort=False, observed=True):
        d = grp["_dist"].to_numpy(float)
        if len(d) < min_keeper_frames:
            continue
        n_units += 1
        ceiling = float(d.max())
        pileup = float(np.mean(d >= ceiling - ceiling_tol_m))
        if pileup >= pileup_threshold:
            cg, ct = canonical_id(g), canonical_id(t)
            if not isinstance(cg, str) or not isinstance(ct, str):  # keeper ids are always real; narrows to str
                continue
            key = (cg, ct)
            clamped_units.append(key)
            ceiling_by_unit[key] = ceiling
            pileup_by_unit[key] = pileup

    clamped = len(clamped_units) > 0
    if clamped:
        worst = min(ceiling_by_unit.values())
        message = (
            f"gk position clamp: {len(clamped_units)} of {n_units} keeper unit(s) show a hard ceiling "
            f"with a pileup (min ceiling {worst:.1f} m from goal). The provider clamps the goalkeeper "
            f"to a 'keeper zone' (e.g. Gradient Sports clamps at 27.5 m); GK-depth analysis is invalid "
            f"past the ceiling."
        )
    else:
        message = f"gk position clamp: none of {n_units} keeper unit(s) clamped."
    if warn and clamped:
        warnings.warn(message, GoalkeeperClampWarning, stacklevel=2)
    return GkClampDiagnosis(clamped, tuple(clamped_units), ceiling_by_unit, pileup_by_unit, n_units, message)


def validate_z_provenance(
    frames: pd.DataFrame,
    *,
    off_ground_m: float = 0.1,
    persistent_off_ground_frac: float = 0.7,
    warn: bool = True,
) -> ZProvenanceDiagnosis:
    """Cross-check a frame set's declared ``z_source`` against its ball-z SIGNATURE (ADR-125).

    Validate-family guard (:func:`validate_gk_position_clamp` / :func:`validate_velocity_regime`): a
    provider adapter DECLARES ``z_source`` (measured / estimated / absent), and this catches a
    mis-declaration before it ships an unreliable ``is_aerial``. Flags a ``"measured"`` declaration
    whose ball z looks ESTIMATED -- persistently off-ground (off-ground fraction above
    ``persistent_off_ground_frac``, the broadcast-extrapolation tell) OR all-flat / all-NaN. **Ground
    -level negatives do NOT flag** -- Gradient Sports' negatives are below the aerial boundary and are
    legitimately measured. Thresholds are PRE-REGISTERED against the ball-z spike (IDSSE off-ground
    ~0.25-0.38 and GS ~0.39-0.51 both PASS; SkillCorner ~0.81-0.86 is flagged), never fit to an
    accuracy corpus. Signature-inference is a VALIDATION here, never the mechanism (that is the
    declared ``z_source``). Emits :class:`ZProvenanceWarning` when inconsistent and ``warn``.

    Examples
    --------
    A provider that declares measured z but ships a persistently off-ground (extrapolated)
    ball is flagged inconsistent:

    >>> import pandas as pd
    >>> frames = pd.DataFrame(
    ...     {"is_ball": [True, True, True], "z": [0.2, 0.3, 0.25], "z_source": ["measured"] * 3}
    ... )
    >>> validate_z_provenance(frames, warn=False).consistent
    False
    """
    if "z_source" in frames.columns and len(frames):
        vals = pd.unique(frames["z_source"].astype(object).dropna())
        declared = str(vals[0]) if len(vals) == 1 else ("mixed" if len(vals) > 1 else None)
    else:
        declared = None
    ball = frames.loc[_flag(frames["is_ball"]).to_numpy()] if "is_ball" in frames else frames.iloc[:0]
    z = ball["z"].to_numpy(dtype=float) if "z" in ball.columns else np.array([], dtype=float)
    z = z[np.isfinite(z)]
    if len(z) == 0:
        p50, off_frac, flat = float("nan"), 0.0, True
    else:
        p50 = float(np.median(z))
        off_frac = float(np.mean(z > off_ground_m))
        flat = bool(np.max(np.abs(z)) < off_ground_m)
    looks_estimated = off_frac > persistent_off_ground_frac or flat
    consistent = not (declared == "measured" and looks_estimated)
    message = f"z provenance: declared={declared!r}, ball-z p50={p50:.2f} m, off-ground fraction={off_frac:.2f}. " + (
        "consistent."
        if consistent
        else (
            "a 'measured' declaration is contradicted by a persistent-elevation / flat z signature -- "
            "the ball sits off-ground in most frames (the broadcast-extrapolation tell) or carries no "
            "live z. is_aerial from this z is NOT a measurement; re-declare z_source 'estimated'/'absent'."
        )
    )
    if not consistent and warn:
        warnings.warn(message, ZProvenanceWarning, stacklevel=2)
    return ZProvenanceDiagnosis(declared, p50, off_frac, consistent, message)


def validate_fov(
    visible_area: pd.DataFrame,
    *,
    links: pd.DataFrame | None = None,
    full_coverage_floor: float = 0.98,
    on_mismatch: Literal["warn", "raise", "ignore"] = "raise",
) -> FovDiagnosis:
    """Report the field-of-view regime of a per-action visible_area table, before scoring.

    Fourth member of the :func:`validate_time_base` / :func:`validate_velocity_regime` /
    :func:`validate_id_dtypes` family (ADR-017, ADR-019). Takes ``visible_area`` only (plus optional
    ``links`` for the ``unlinked`` overlay) -- FOV is a property of the per-action polygons alone, and
    an unread ``frames`` / ``actions`` parameter would repeat the dead-parameter defect recorded
    against ``space_creation``.

    Empty input never raises; a ``mixed`` set (some actions full-coverage, others cropped/absent)
    raises (default) / warns / is silent, exactly like :func:`validate_velocity_regime`'s ``mixed``.

    Parameters
    ----------
    visible_area : pd.DataFrame
        ``action_id`` -> ``polygon`` ``(N, 2)`` SPADL vertices, as produced by
        ``silly_kicks.bridge.to_visible_area``.
    links : pd.DataFrame or None
        Optional ``link_actions_to_frames`` pointers. When given, an action with no linked frame is
        tagged ``unlinked`` rather than ``no_polygon``.
    full_coverage_floor : float, default 0.98
        Observed pitch fraction at or above which an action counts as full-coverage.
    on_mismatch : {"warn", "raise", "ignore"}, default "raise"
        What to do when the regime is ``mixed``. An EMPTY visible_area never raises.

    Returns
    -------
    FovDiagnosis

    Examples
    --------
    Check the FOV regime before scoring anything that assumes whole-pitch observation::

        diagnosis = validate_fov(visible_area, on_mismatch="warn")
        if diagnosis.regime == "fov_cropped":
            ...  # the provider observed only part of the pitch on every action
    """
    # Local import: used only on this one code path, so keep the _visibility dependency out of
    # module import time (no cycle exists -- _visibility does not import utils).
    from ._visibility import add_visible_area_coverage

    n = 0 if visible_area is None else len(visible_area)
    if n == 0:
        return FovDiagnosis(FOV_REGIME_EMPTY, {}, {}, 0, "fov regime: empty visible_area.")
    actions = pd.DataFrame({"action_id": visible_area["action_id"].to_numpy()})
    cov = add_visible_area_coverage(actions, visible_area=visible_area, links=links)
    src = cov["visible_area_source"]
    frac = cov["visible_area_fraction"]
    source_counts = {str(k): int(v) for k, v in src.value_counts(dropna=False).items()}
    observed = src == VISIBLE_AREA_OBSERVED
    obs_frac = {aid: float(f) for aid, f, o in zip(cov["action_id"], frac, observed, strict=True) if o}
    n_obs = int(observed.sum())
    n_full = int((observed & (frac >= full_coverage_floor)).sum())
    # Discriminator = full-COEXISTS-with-not-full (P1). `mixed` is the fail-loud case the spec
    # defines as "full-coverage actions mixed with cropped/absent ones", reachable ONLY by
    # 0 < n_full < n -- a naive `elif n_full > 0` branch chain never reaches it.
    if n_obs == 0:
        regime = FOV_REGIME_ABSENT
    elif n_full == n:
        regime = FOV_REGIME_FULL
    elif n_full == 0:
        # No full action; partial polygons (plus any absent gaps of a partial provider).
        regime = FOV_REGIME_CROPPED
    else:  # 0 < n_full < n: full-coverage actions coexist with cropped/absent ones
        regime = FOV_REGIME_MIXED
    message = f"fov regime: {regime} ({n_obs}/{n} observed, {n_full} full >= {full_coverage_floor})."
    if regime == FOV_REGIME_MIXED:
        message += (
            " Some actions are full-coverage and others are cropped/absent; scoring the set as one FOV is incoherent."
        )
        if on_mismatch == "raise":
            raise ValueError(message)
        if on_mismatch == "warn":
            warnings.warn(message, stacklevel=2)
    return FovDiagnosis(regime, obs_frac, source_counts, n, message)


def validate_time_base(
    actions: pd.DataFrame,
    frames: pd.DataFrame,
    *,
    on_mismatch: Literal["warn", "raise", "ignore"] = "raise",
) -> TimeBaseDiagnosis:
    """Pre-link assertion that actions + frames share a per-period time base.

    silly_kicks' canonical ``time_seconds`` convention is **period-relative**
    (resets to 0 each period; see the link_actions_to_frames docstring). This
    helper runs the pure per-period range diagnosis and, on a suspected
    mismatch, raises (default), warns, or returns silently.

    **This is the primary guard for any consumer that pre-filters / windows /
    batches actions by time before linking.** ``link_actions_to_frames``'s own
    ``on_low_coverage`` guard only sees the actions that reach it -- a pre-filter
    that drops out-of-range actions upstream leaves the linker with
    ~100%-linkable survivors and the guard silent (exactly how the original GS
    period-2 bug stayed invisible). Call this on the **unfiltered** inputs at
    work-unit entry. See ADR-017.

    Parameters
    ----------
    actions, frames : pd.DataFrame
        SPADL actions / long-form tracking frames (need ``period_id`` +
        ``time_seconds``).
    on_mismatch : {"raise", "warn", "ignore"}, default "raise"
        Policy when a suspected mismatch is found. Default ``"raise"`` -- an
        explicitly-invoked assertion should fail loud (the asymmetry with the
        linker's ``warn`` default is intentional).

    Returns
    -------
    TimeBaseDiagnosis
        The per-period diagnosis (returned in all policies, including "raise"
        when no mismatch is found).

    Raises
    ------
    ValueError
        If ``on_mismatch="raise"`` and a suspected mismatch or an unchecked period (an action with a
        ``period_id`` and no ``time_seconds`` in a period with frames) is found; and in every policy when each row of
        ``actions`` or of ``frames`` misses its ``period_id`` or ``time_seconds``: no row is left to compare.

    Warns
    -----
    UserWarning
        A row with no ``period_id`` or no ``time_seconds`` is in no period's range: it is left out, and one
        warning per table counts it (ADR-141).

    Examples
    --------
    >>> from silly_kicks.tracking import validate_time_base
    >>> diag = validate_time_base(actions, frames, on_mismatch="warn")  # doctest: +SKIP
    >>> diag.has_suspected_mismatch  # doctest: +SKIP
    """
    used_actions = with_values(actions, "period_id", "time_seconds", where="validate_time_base (actions)")
    used_frames = with_values(frames, "period_id", "time_seconds", where="validate_time_base (frames)")
    for side, table, used in (("actions", actions, used_actions), ("frames", frames, used_frames)):
        if len(table) and used.empty:  # no row to compare: the check cannot run (ADR-141, refusal i)
            raise ValueError(
                f"validate_time_base: no {side} row has a period_id and a time_seconds, so the time base cannot be "
                "checked."
            )
    # an action with a period and no time: its period cannot be checked (ADR-141)
    untimed = actions[~np.isnan(float_values(actions["period_id"])) & np.isnan(float_values(actions["time_seconds"]))]
    diag = dataclasses.replace(
        _diagnose_time_base(used_actions, used_frames, untimed),
        n_actions_left_out=len(actions) - len(used_actions),
        n_frame_rows_left_out=len(frames) - len(used_frames),
    )
    if diag.has_suspected_mismatch or diag.has_unchecked_periods:
        if on_mismatch == "raise":
            raise ValueError(f"validate_time_base: {diag.message}")
        if on_mismatch == "warn":
            warnings.warn(f"validate_time_base: {diag.message}", UserWarning, stacklevel=2)
    return diag


_ID_COLUMNS = ("player_id", "team_id", "defending_gk_player_id")


def _diagnose_id_dtypes(
    actions: pd.DataFrame,
    frames: pd.DataFrame,
    home_team_id=None,
) -> IdDtypeDiagnosis:
    """Pure action-vs-frame id-dtype compatibility diagnosis (ADR-019)."""
    per_column: dict[str, tuple[str, str]] = {}
    coercion: list[str] = []
    for col in _ID_COLUMNS:
        if col in actions.columns and col in frames.columns:
            ad, fd = actions[col].dtype, frames[col].dtype
            per_column[col] = (str(ad), str(fd))
            if ad.kind != fd.kind:
                coercion.append(col)
    ht_dtype = None
    ht_coerce = False
    if home_team_id is not None and "team_id" in frames.columns:
        ht_dtype = type(home_team_id).__name__
        scal_kind = pd.Series([home_team_id]).dtype.kind
        ht_coerce = scal_kind != frames["team_id"].dtype.kind
    bits = [f"{c}: action={per_column[c][0]} vs frame={per_column[c][1]}" for c in coercion]
    if ht_coerce:
        bits.append(f"home_team_id={ht_dtype} vs frame team_id={frames['team_id'].dtype}")
    message = "id dtype mismatch (coercion applied at seams): " + "; ".join(bits) if bits else "id dtypes compatible"
    return IdDtypeDiagnosis(per_column, tuple(coercion), ht_dtype, ht_coerce, message)


def validate_id_dtypes(
    actions: pd.DataFrame,
    frames: pd.DataFrame,
    *,
    home_team_id=None,
    on_mismatch: Literal["warn", "raise", "ignore"] = "raise",
) -> IdDtypeDiagnosis:
    """Pre-flight guard that actions + frames share comparable id dtypes (ADR-019).

    The tracking-feature seams coerce id dtypes transparently, so this is an OPT-IN
    loud guard, not a required call. Mirrors :func:`validate_time_base`: ``on_mismatch``
    defaults to ``"raise"`` (an explicitly-invoked assertion fails loud); ``"warn"`` /
    ``"ignore"`` available. The diagnosis is returned under all policies.

    Parameters
    ----------
    actions, frames : pd.DataFrame
        SPADL actions / long-form tracking frames (id columns ``player_id`` /
        ``team_id`` / optional ``defending_gk_player_id``).
    home_team_id : int | str | None
        Optional scalar to check against the frame ``team_id`` dtype (the
        scalar-arg failure axis).
    on_mismatch : {"raise", "warn", "ignore"}, default "raise"
        Policy when an id-dtype mismatch is found.

    Returns
    -------
    IdDtypeDiagnosis
        The diagnosis (returned in all policies).

    Examples
    --------
    >>> from silly_kicks.tracking import validate_id_dtypes
    >>> diag = validate_id_dtypes(actions, frames, on_mismatch="warn")  # doctest: +SKIP
    >>> diag.has_mismatch  # doctest: +SKIP
    """
    diag = _diagnose_id_dtypes(actions, frames, home_team_id=home_team_id)
    if diag.has_mismatch:
        if on_mismatch == "raise":
            raise ValueError(f"validate_id_dtypes: {diag.message}")
        if on_mismatch == "warn":
            warnings.warn(f"validate_id_dtypes: {diag.message}", UserWarning, stacklevel=2)
    return diag


def _count_candidates_within_tolerance(
    actions_sorted: pd.DataFrame,
    frame_index: pd.DataFrame,
    tolerance: float,
) -> pd.Series:
    """For each action, count distinct frame_ids within +/-tolerance in the same (game, period).

    Both inputs carry the linker's game key ``_gk``; ``frame_index`` holds one row per (game, period, frame), sorted
    by time within each (game, period). Each (game, period) is one vectorised ``searchsorted`` pass (ADR-068: the
    frame groups are built once), never a per-action rescan.
    """
    counts = np.zeros(len(actions_sorted), dtype="int64")
    frame_groups = group_rows(frame_index, ("_gk", "period_id"))
    times = actions_sorted["time_seconds"].to_numpy(dtype=np.float64)
    for key, positions in actions_sorted.groupby(["_gk", "period_id"], sort=False).indices.items():
        game, period = cast(tuple, key)  # a two-key groupby gives tuple keys; the stubs type them Hashable
        frame_times = frame_groups.get(game, period)["time_seconds"].to_numpy(dtype=np.float64)
        if len(frame_times):
            counts[positions] = _count_within(frame_times, times[positions], tolerance)
    return pd.Series(counts, index=actions_sorted.index)


def _count_within(frame_times: np.ndarray, times: np.ndarray, tolerance: float) -> np.ndarray:
    """Per time ``t``: the number of ``frame_times`` (sorted; NaN last) with ``abs(f - t) <= tolerance``, in whole
    microseconds."""
    f, t, tol = whole_micros(frame_times), whole_micros(times), whole_micros(tolerance)
    return np.searchsorted(f, t + tol, side="right") - np.searchsorted(f, t - tol, side="left")


def _resolve_action_frame_context(
    actions: pd.DataFrame,
    frames: pd.DataFrame,
    *,
    links: pd.DataFrame | None = None,
) -> ActionFrameContext:  # type: ignore[name-defined]  # noqa: F821
    """Build the linked-context structure used by all 4 action_context features.

    Calls link_actions_to_frames once, then derives:
      - actor_rows: one row per action where the actor's player_id appears in the linked frame.
      - opposite_rows_per_action: long-form (action_row, opposite-team frame row) pairs,
        excluding ball rows (is_ball=True).

    Every pointer finds its action BY POSITION (``action_row``), and its frame on
    ``(game_id, period_id, frame_id)`` with the action's own ``game_id`` (spec 2026-11-08
    tracking-batch section 4.9 W9.4). ``links`` must be built from exactly this ``actions``
    frame, in this row order.

    After the inner join with frames using ``suffixes=("_action", "_frame")``, the
    overlapping columns ``team_id`` and ``player_id`` are renamed to
    ``team_id_action`` / ``team_id_frame`` and ``player_id_action`` /
    ``player_id_frame``. Per-feature kernels read the suffixed names.

    Internal helper. Public per-feature surface lives in silly_kicks.tracking.features
    and silly_kicks.atomic.tracking.features.

    Examples
    --------
    Build the linked context once and consume across multiple feature kernels::

        from silly_kicks.tracking.utils import _resolve_action_frame_context
        ctx = _resolve_action_frame_context(actions, frames)
        # ctx.actor_rows / ctx.opposite_rows_per_action drive the kernels.
    """
    from .feature_framework import ActionFrameContext  # avoid module-import cycle

    if links is not None:
        pointers = links
    else:
        pointers, _report = link_actions_to_frames(actions, frames)

    # Inner-join pointers <-> frames on (game_id, period_id, frame_id) to materialize linked frames per
    # action. Each pointer reads its action's keys BY POSITION (W9.4): an action_id join pairs an action
    # with another game's pointer, and it multiplies the rows of a repeated id (gamestate slots).
    frame_keys = frame_join_keys(actions, frames)
    projection_cols = [*frame_keys[:-1], "team_id", "player_id"]
    if "defending_gk_player_id" in actions.columns:
        projection_cols.append("defending_gk_player_id")
    pointer_with_period = pointers_with_action_columns(actions, pointers, projection_cols)
    # Align id-valued join keys before the merge so a string-id caller does not raise (ADR-019).
    pointer_with_period, frames = align_join_keys(pointer_with_period, frames, frame_keys)
    long = pointer_with_period.merge(
        frames,
        on=frame_keys,
        how="inner",
        suffixes=("_action", "_frame"),
    )

    # ADR-019: dtype-safe id comparisons at the actor / opponent / GK masks. Canonicalize each
    # suffixed id column AT MOST ONCE and reuse across masks (A1 de-dup); the fast path leaves a
    # same-kind/both-object pair raw-compared at zero cost.
    not_ball = ~_flag(long["is_ball"])
    _canon_cache: dict[str, pd.Series] = {}

    def _canon_col(col: str) -> pd.Series:
        # explicit membership check -- NOT setdefault, whose default arg is eagerly
        # evaluated every call and would defeat the de-dup (A1).
        if col not in _canon_cache:
            _canon_cache[col] = canonical_id_series(long[col])
        return _canon_cache[col]

    # `_raw_comparable`, NOT `_directly_comparable`: these compare an ACTION column against a
    # FRAME column, so the two sides come from different sources and a dtype-level answer is not
    # enough. `_directly_comparable` short-circuits object-vs-object to a raw `==`, which is the
    # exact shape that mis-resolved a boxed-numeric object column (an object id column holding
    # 2.0 raw-compares False against the string "2"). `_raw_comparable` probes content first, so
    # these masks agree with `ids_equal`/`ids_differ` on every input.
    def _ids_equal_cols(lcol: str, rcol: str) -> pd.Series:
        a, b = long[lcol], long[rcol]
        if _raw_comparable(a, b):
            return _as_bool((a == b) & a.notna() & b.notna())
        ca, cb = _canon_col(lcol), _canon_col(rcol)
        return _as_bool((ca == cb) & ca.notna() & cb.notna())

    def _ids_differ_cols(lcol: str, rcol: str) -> pd.Series:
        a, b = long[lcol], long[rcol]
        if _raw_comparable(a, b):
            return _as_bool(a.notna() & b.notna() & (a != b))
        ca, cb = _canon_col(lcol), _canon_col(rcol)
        return _as_bool(ca.notna() & cb.notna() & (ca != cb))

    # actor_rows: filter to rows where frame.player_id == action.player_id (and not ball)
    if "player_id_frame" in long.columns:
        actor_mask = _ids_equal_cols("player_id_frame", "player_id_action") & not_ball
        actor_long = long.loc[actor_mask].copy()
    else:
        actor_long = long.iloc[0:0].copy()

    # Build per-action actor row; left-join on action_row so unlinked actions also appear (with NaN cols)
    actor_rows = pd.DataFrame(
        {"action_row": np.arange(len(actions)), "action_id": actions["action_id"].to_numpy()}
    ).merge(actor_long.drop(columns="action_id"), on="action_row", how="left")

    # opposite_rows_per_action: filter to rows where frame.team_id != action.team_id and not ball.
    # ids_differ requires BOTH present, so an unmatched/NaN id is never mis-classified as opponent.
    if "team_id_frame" in long.columns:
        opp_mask = _ids_differ_cols("team_id_frame", "team_id_action") & not_ball
        opposite = long.loc[opp_mask].copy()
    else:
        opposite = long.iloc[0:0].copy()

    # defending_gk_rows (PR-S21): rows where frame.player_id == action.defending_gk_player_id
    # AND defending_gk_player_id is not NaN AND not ball. ids_equal's both-present rule subsumes
    # the explicit .notna() guard.
    if "defending_gk_player_id" in long.columns and "player_id_frame" in long.columns:
        gk_mask = _ids_equal_cols("player_id_frame", "defending_gk_player_id") & not_ball
        defending_gk_rows = long.loc[gk_mask].copy()
        # TF-64 detection-gate (owner decision 2026-10-01: pre_shot_gk_* is GATED): drop keeper rows
        # that are present-but-undetected on a detection-aware provider, so the six
        # pre_shot_gk_* features and both add_pre_shot_gk_* enrichers honest-NaN rather than read an
        # extrapolated keeper position (E7, ADR-109). One upstream gate feeds every consumer.
        # `source_provider`/`visibility` are frames-only columns -> unsuffixed through the merge.
        if not defending_gk_rows.empty and "visibility" in defending_gk_rows.columns:
            _gk_provider = detection_aware_provider(defending_gk_rows)
            if _gk_provider is not None:
                _detected = detected_mask(
                    defending_gk_rows["visibility"], provider=_gk_provider, x=defending_gk_rows["x"]
                )
                defending_gk_rows = defending_gk_rows.loc[_detected]
    else:
        defending_gk_rows = long.iloc[0:0].copy()

    # ADR-028: re-project the sampled frame positions into each action's LTR frame.
    # Frames are home-attacks-right; actions are per-acting-team-LTR. They are a
    # 180-degree mirror apart for away-team actions. After this, the kernels'
    # hardcoded goal at (105, 34) is correct because the acting team attacks x=105.
    flip = acting_team_attacks_rtl(actions, frames)  # index: actions.index
    # Key by action_row, the position in `actions` (the key of the frames above), which is unique.
    # NULLABLE boolean, deliberately not coerced: <NA> marks an action whose direction the frames
    # do not resolve, and _reproject_rows below NaNs that action's sampled geometry instead of
    # leaving it in the frame convention. This is the shared context behind eight kernels, so a
    # .fillna(False) here would reinstate the ADR-028 defect at all eight in one line.
    flip_by_action = pd.Series(flip.to_numpy(dtype=object), index=pd.RangeIndex(len(actions)), dtype="boolean")

    def _reproject_rows(rows: pd.DataFrame) -> pd.DataFrame:
        if rows.empty or "action_row" not in rows.columns:
            return rows
        row_flip = rows["action_row"].map(flip_by_action)
        # Rows whose action has no resolvable direction. Their POSITIONS are nulled after the
        # re-projection below, so every kernel downstream produces NaN for that action by
        # ordinary arithmetic -- the same result it already gives an action with no frame rows.
        # Row COUNT is preserved (the context stays aligned with `actions`); only the geometry
        # goes away, because a position in an unknown convention is not a measurement.
        _unresolved = row_flip.isna().to_numpy()
        row_flip = row_flip.fillna(False).astype(bool)
        row_flip.index = rows.index
        # ADR-045: velocities MUST be negated alongside positions. Omitting them made
        # _pressure_bekkers read action-LTR positions against frame-convention velocity,
        # modelling away defenders as running backwards (-38.9% on away actions).
        #
        # x_smoothed/y_smoothed are enumerated too, and that is NOT belt-and-braces:
        # derive_velocities REQUIRES them (preprocess/_velocity.py:41 raises without
        # them), so every frame that carries vx/vy -- i.e. every frame where this fix
        # matters at all -- also carries the smoothed pair. Enumerating x/y/vx/vy alone
        # would leave a mirrored position sitting next to an unmirrored copy of itself,
        # which is D3b reconstituted inside D1's own fix.
        # TF-65: accel_x/accel_y are vectors too -- they negate with the positions/velocities under the
        # action-LTR re-projection, exactly like vx/vy (ADR-045). accel (magnitude) + the variance
        # columns are invariant, so they are not enumerated here.
        _geometry_cols = ["x", "x_smoothed", "y", "y_smoothed", "vx", "vy", "accel_x", "accel_y"]
        out = reproject_to_action_ltr(
            rows,
            row_flip,
            x_cols=["x", "x_smoothed"],
            y_cols=["y", "y_smoothed"],
            vx_cols=["vx", "accel_x"],
            vy_cols=["vy", "accel_y"],
        )
        if _unresolved.any():
            # The SAME column list the re-projection covers: nulling a subset would leave a
            # mirrored position beside an unmirrored copy of itself, the exact shape the
            # enumeration comment above exists to prevent.
            for _c in _geometry_cols:
                if _c in out.columns:
                    out.loc[_unresolved, _c] = np.nan
        return out

    actor_rows = _reproject_rows(actor_rows)
    opposite = _reproject_rows(opposite)
    defending_gk_rows = _reproject_rows(defending_gk_rows)

    return ActionFrameContext(
        actions=actions,
        pointers=pointers,
        actor_rows=actor_rows,
        opposite_rows_per_action=opposite,
        flip_by_action=flip_by_action,
        defending_gk_rows=defending_gk_rows,
    )


def slice_around_event(
    actions: pd.DataFrame,
    frames: pd.DataFrame,
    pre_seconds: float = 0.0,
    post_seconds: float = 0.0,
) -> pd.DataFrame:
    """Return all frames within ``[t - pre_seconds, t + post_seconds]`` per action.

    Constrained to the same period; window does not cross period boundaries. When ``actions`` and ``frames``
    both have a ``game_id`` column, a window reads only the frames of its own game (canonical game keys,
    ADR-019), so a call over several games equals one call per game. Without ``game_id`` on both, the call
    must cover one game.
    Output is long-form (one row per (action_id, frame_id, player_or_ball))
    with ``action_id`` and ``time_offset_seconds`` joined in. Assumes the
    per-period ``time_seconds`` convention (resets each period); see
    :func:`link_actions_to_frames` / ADR-017.

    Parameters
    ----------
    actions : pd.DataFrame
        SPADL actions with ``action_id``, ``period_id``, ``time_seconds``.
    frames : pd.DataFrame
        Long-form tracking frames matching TRACKING_FRAMES_COLUMNS.
    pre_seconds, post_seconds : float
        Window extents on either side of the action time. Both default
        to 0.0, returning frames whose time exactly equals the action
        time (typically yields no rows unless action timestamps line up
        on a frame boundary).

    Returns
    -------
    pd.DataFrame
        Long-form slice with ``action_id`` and
        ``time_offset_seconds = frame_time - action_time``.

    Examples
    --------
    Pull the 0.5 s pre/post window around every shot::

        from silly_kicks.tracking.utils import slice_around_event
        shots = actions[actions["type_id"] == 11]  # shot type
        ctx = slice_around_event(shots, frames, pre_seconds=0.5, post_seconds=0.5)
    """
    if len(actions) == 0 or len(frames) == 0:
        cols = [*frames.columns, "action_id", "time_offset_seconds"]
        return pd.DataFrame(columns=cols)

    # The period and the time read once for the call (ADR-141; numeric text is a spelling of its number): each game
    # and period takes its rows of them by position.
    action_ids = actions["action_id"].to_numpy()
    a_periods, a_times = float_values(actions["period_id"]), measured_times(actions).to_numpy()
    f_periods, f_times = float_values(frames["period_id"]), float_values(frames["time_seconds"])
    parts: list[pd.DataFrame] = []
    for rows, frame_rows in iter_game_positions(actions, frames):
        game_frames = frames if frame_rows is None else frames.iloc[frame_rows]
        f_sel = slice(None) if frame_rows is None else frame_rows
        parts.extend(
            _slice_periods(
                action_ids[rows],
                a_periods[rows],
                a_times[rows],
                game_frames,
                f_periods[f_sel],
                f_times[f_sel],
                pre_seconds,
                post_seconds,
            )
        )

    if not parts:
        cols = [*frames.columns, "action_id", "time_offset_seconds"]
        return pd.DataFrame(columns=cols)

    return pd.concat(parts, ignore_index=True)


def _slice_periods(
    action_ids: np.ndarray,
    a_periods: np.ndarray,
    a_times: np.ndarray,
    frames: pd.DataFrame,
    f_periods: np.ndarray,
    f_times: np.ndarray,
    pre_seconds: float,
    post_seconds: float,
    keep_time_read: bool = False,
) -> list[pd.DataFrame]:
    """The window rows of :func:`slice_around_event` for the actions and frames of one game, per period.

    The actions' ids, periods and times, and the frames' periods and times, come read once by the caller (ADR-141), in
    the row order of the game's actions and of ``frames``. Each frame's time comes from any of its rows
    (``frame_times``), so a frame whose first row has no time keeps its place in the time order. With
    ``keep_time_read`` each row keeps its frame's time, in the column ``_slice_frame_time``.
    """
    parts: list[pd.DataFrame] = []
    a_pos = pd.Series(np.arange(len(a_periods)))

    for period_id, a_grp in a_pos.groupby(a_periods, sort=False):
        in_period = f_periods == period_id
        f_period = frames[in_period]
        if len(f_period) == 0:
            continue
        # the frame's time from any of its rows (ADR-141): the first row may have none
        f_period.insert(
            len(f_period.columns), "_slice_frame_time", frame_times(f_period, ["frame_id"], f_times[in_period])
        )

        # One row per unique frame, sorted by time for searchsorted
        frame_index = (
            f_period[["frame_id", "time_seconds", "_slice_frame_time"]]
            .drop_duplicates("frame_id")
            .sort_values("_slice_frame_time", kind="mergesort")  # the time as read: numeric text is its number
            .reset_index(drop=True)
        )
        ft = frame_index["_slice_frame_time"].to_numpy()
        fids = frame_index["frame_id"].to_numpy()

        at = a_grp.to_numpy()
        action_times = a_times[at]
        period_action_ids = action_ids[at]

        # O(A * log F) instead of O(A * F) cartesian merge
        f_us = whole_micros(ft)
        lo = np.searchsorted(f_us, whole_micros(action_times - pre_seconds), side="left")
        hi = np.searchsorted(f_us, whole_micros(action_times + post_seconds), side="right")
        # An action with no time has no place in the time order (ADR-141, 2b): no window. A NaN query would
        # otherwise reach the frames with no time, which sort last.
        counts = np.where(np.isnan(action_times), 0, hi - lo)
        total = counts.sum()
        if total == 0:
            continue

        # Vectorized expansion of (action_id, frame_id, action_time) triples
        a_idx = np.repeat(np.arange(len(action_times)), counts)
        cumstarts = np.empty(len(counts), dtype=np.intp)
        cumstarts[0] = 0
        np.cumsum(counts[:-1], out=cumstarts[1:])
        within = np.arange(total) - np.repeat(cumstarts, counts)
        frame_offsets = np.repeat(lo, counts) + within

        pair_df = pd.DataFrame(
            {
                "action_id": period_action_ids[a_idx],
                "_frame_id_key": fids[frame_offsets],
                "_action_time": action_times[a_idx],
            }
        )

        merged = pair_df.merge(
            f_period,
            left_on="_frame_id_key",
            right_on="frame_id",
            how="inner",
        )
        merged["time_offset_seconds"] = merged["_slice_frame_time"].to_numpy() - merged["_action_time"].to_numpy()
        merged = merged.drop(
            columns=["_action_time", "_frame_id_key", *([] if keep_time_read else ["_slice_frame_time"])]
        )
        parts.append(merged)
    return parts


# ---------------------------------------------------------------------------
# PR-S24 -- TF-6: sync_score per-action tracking<->events sync-quality
# ---------------------------------------------------------------------------


def sync_score(
    links: pd.DataFrame,
    *,
    high_quality_threshold: float = 0.85,
) -> pd.DataFrame:
    """Per-action sync-quality scores (3 aggregations).

    Returns a DataFrame indexed by ``action_id`` with columns:
      - ``sync_score_min`` -- min(link_quality_score) per action.
      - ``sync_score_mean`` -- mean(link_quality_score) per action.
      - ``sync_score_high_quality_frac`` -- fraction of links with
        ``link_quality_score >= high_quality_threshold``.

    One row per ACTION. Pointers from the current linker carry ``action_row``, and the links of one
    action are the rows with one ``action_row``: an ``action_id`` repeats across games and in VAEP
    gamestate slots, so it does not name one action (spec 2026-11-08 tracking-batch section 4.9
    W9.4). The rows are then in ``action_row`` order, and the index holds each action's
    ``action_id``. Legacy links without ``action_row`` group on ``action_id``, as before.

    Examples
    --------
    >>> import pandas as pd
    >>> from silly_kicks.tracking.utils import sync_score
    >>> links = pd.DataFrame({
    ...     "action_id": [1, 1],
    ...     "link_quality_score": [0.9, 0.8],
    ...     "frame_id": [10, 11],
    ...     "time_offset_seconds": [0.0, 0.04],
    ...     "n_candidate_frames": [2, 2],
    ... })
    >>> df = sync_score(links, high_quality_threshold=0.85)
    >>> float(df.loc[1, "sync_score_min"])
    0.8
    """
    if "link_quality_score" not in links.columns or "action_id" not in links.columns:
        raise ValueError("sync_score: links must contain 'action_id' and 'link_quality_score'")
    by_row = "action_row" in links.columns
    grp = links.groupby("action_row" if by_row else "action_id", dropna=False)["link_quality_score"]
    out = pd.DataFrame(
        {
            "sync_score_min": grp.min(),
            "sync_score_mean": grp.mean(),
            "sync_score_high_quality_frac": grp.apply(lambda s: float((s >= high_quality_threshold).mean())),
        }
    )
    if by_row:
        out.index = pd.Index(links.groupby("action_row")["action_id"].first().to_numpy(), name="action_id")
    return out


def _no_fraction_without_place(actions: pd.DataFrame, out: pd.DataFrame) -> pd.DataFrame:
    """An action with no period or no time links to no frame (ADR-141, Part 2), so its share of good links is
    missing, as its ``sync_score_min`` and ``sync_score_mean`` are (line B)."""
    unplaced = missing_rows(actions, *[c for c in ("period_id", "time_seconds") if c in actions.columns])
    if unplaced.any():
        out = out.assign(sync_score_high_quality_frac=out["sync_score_high_quality_frac"].mask(unplaced))
    return out


@nan_safe_enrichment
def add_sync_score(
    actions: pd.DataFrame,
    links: pd.DataFrame,
    *,
    high_quality_threshold: float = 0.85,
) -> pd.DataFrame:
    """Enrich ``actions`` with three ``sync_score_*`` columns.

    Each action reads the score of its own links by position (``action_row``; spec 2026-11-08
    tracking-batch section 4.9 W9.4). ``links`` must be built from exactly this ``actions`` frame,
    in this row order. Legacy links without ``action_row`` merge on ``action_id``, and only when
    that join is unambiguous: one game, and ``action_id`` unique in ``actions``. An action with no
    period or no time links to no frame: its three ``sync_score_*`` values are missing (ADR-141).

    Examples
    --------
    >>> # See tests/test_sync_score.py for runnable example.
    """
    # No generic entry check: legacy links may carry several rows per action (sync_score aggregates them), so the
    # W9.5 binding is checked below -- by position for current links, by an unambiguous action_id for legacy ones.
    if "action_id" not in actions.columns:
        raise ValueError("add_sync_score: actions must contain 'action_id'")
    scores = sync_score(links, high_quality_threshold=high_quality_threshold)
    if "action_row" not in links.columns:
        require_unambiguous_action_ids(actions)  # W9.5: refuse an ambiguous action_id join
        return _no_fraction_without_place(
            actions, actions.merge(scores, left_on="action_id", right_index=True, how="left")
        )
    # one identity row per action, in the row order of `scores` (action_row ascending)
    per_action = links.drop_duplicates("action_row").sort_values("action_row", kind="stable")
    scored = pd.concat([per_action.reset_index(drop=True), scores.reset_index(drop=True)], axis=1)
    return _no_fraction_without_place(actions, append_pointer_columns(actions, actions, scored, list(scores.columns)))
