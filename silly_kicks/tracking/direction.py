"""Direction-of-play helpers shared between Gradient Sports events + tracking adapters.

Extracted from ``silly_kicks/spadl/gradientsports.py`` (PR-S18) into the
tracking package so events Gradient Sports, tracking Gradient Sports, and
tracking Sportec can share one implementation. ``home_attacks_right_per_period`` is the load-bearing
helper; ``compute_attacking_direction`` is a higher-level wrapper used
by tracking adapters to populate the per-row ``team_attacking_direction``
column.

Pure refactor: zero behaviour change in events.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd

from silly_kicks._flags import _flag
from silly_kicks._missing import float_values
from silly_kicks.id_compat import ids_match
from silly_kicks.reflection import reflect_columns
from silly_kicks.spadl import config as _spadlconfig

from ._warnings import OrientationDisagreementWarning

_PITCH_LENGTH_M: float = _spadlconfig.field_length  # 105.0
_PITCH_WIDTH_M: float = _spadlconfig.field_width  # 68.0
_PITCH_MID_X: float = _PITCH_LENGTH_M / 2.0  # 52.5
_LTR_KNOWN_PERIODS: tuple[int, ...] = (1, 2, 3, 4)  # period 5 (PSO) direction undefined


def _flip_frames_by_flag(out: pd.DataFrame, flip_mask) -> pd.DataFrame:
    """Point-reflect flagged rows, vectors included (ADR-045 D4).

    The geometric leg at :284-289 already negates vx/vy. This leg did not, so the two
    legs had divergent vector semantics. They COMPOSE on a wrong-flag match (flag leg
    flips, geometric backstop flips back -> net identity), which is correct only when
    BOTH apply complete reflections.
    """
    return reflect_columns(out, flip_mask, point_x=["x"], point_y=["y"], vector_x=["vx"], vector_y=["vy"])


def require_et_direction(
    period_ids: pd.Series | np.ndarray | Sequence[int],
    home_team_start_left_extratime: bool | None,
    *,
    source: str,
) -> None:
    """Raise ``ValueError`` if ET periods are present but the ET direction is unset.

    Per-period-absolute converters (Sportec, Metrica, Gradient Sports --- tracking
    **and** events) flip coordinates per period by the home team's start direction.
    Extra time (periods 3/4) needs a separate ``home_team_start_left_extratime``
    flag; guessing it silently flips ET coordinates and corrupts every downstream
    geometric feature. This shared guard makes the failure loud and identical across
    all five converters. See ADR-010.

    Parameters
    ----------
    period_ids : pd.Series | np.ndarray | Sequence[int]
        The per-row / per-frame period identifiers of the data about to be converted.
    home_team_start_left_extratime : bool | None
        The ET start-direction flag from match metadata
        (e.g. ``homeTeamStartLeftExtraTime``). ``None`` means "not provided".
        ``False`` is a valid value and does **not** trigger the guard.
    source : str
        Human-readable converter identity for the error message, e.g.
        ``"sportec convert_to_frames"``.

    Raises
    ------
    ValueError
        If ``home_team_start_left_extratime is None`` and any period in
        ``period_ids`` is 3 or 4.

    Examples
    --------
    Validate a batch before converting::

        from silly_kicks.tracking import require_et_direction
        require_et_direction(frames["period_id"], meta_flag, source="sportec convert_to_frames")
    """
    if home_team_start_left_extratime is None and pd.Series(period_ids).isin([3, 4]).any():
        raise ValueError(
            f"{source}: data contains ET periods (period_id in {{3, 4}}) but "
            "home_team_start_left_extratime was not provided. Set it from the match "
            "metadata (e.g. homeTeamStartLeftExtraTime), or filter ET out before converting."
        )


def home_attacks_right_per_period(
    home_team_start_left: bool,
    home_team_start_left_extratime: bool | None = None,
) -> dict[int, bool]:
    """Per-period flag: True iff the home team attacks RIGHT (LTR) in that period.

    Mirrors the original Gradient Sports events convention: in period 1, the home team
    attacks right when ``home_team_start_left=True`` (its goal is on the
    left, so it shoots toward the right goal). Period 2 inverts period 1.
    Period 3/4 (extra time) follow ``home_team_start_left_extratime``,
    falling back to True for period 4 when ET is absent. Period 5 (PSO)
    is a single-end shootout: one flag cannot fit both teams --- conventionally
    True; ``to_spadl_ltr`` turns period-5 rows by role when the kicks face one end.

    Parameters
    ----------
    home_team_start_left : bool
        From Gradient Sports metadata ``homeTeamStartLeft`` / DFL match-info equivalent.
    home_team_start_left_extratime : bool | None
        From Gradient Sports metadata ``homeTeamStartLeftExtraTime`` / DFL equivalent.
        Only required when ET periods (3/4) are present in the data.

    Returns
    -------
    dict[int, bool]
        ``{1: ..., 2: ..., 3: ..., 4: ..., 5: True}``.

    Examples
    --------
    Map a per-period flip lookup for the home team::

        from silly_kicks.tracking.direction import home_attacks_right_per_period
        flips = home_attacks_right_per_period(
            home_team_start_left=True, home_team_start_left_extratime=False,
        )
        assert flips[1] is True and flips[2] is False
    """
    return {
        1: bool(home_team_start_left),
        2: not bool(home_team_start_left),
        3: bool(home_team_start_left_extratime),
        4: (not bool(home_team_start_left_extratime) if home_team_start_left_extratime is not None else True),
        5: True,
    }


def compute_attacking_direction(
    *,
    team_id: pd.Series,
    period_id: pd.Series,
    is_ball: pd.Series,
    home_team_id: Any,
    home_team_start_left: bool,
    home_team_start_left_extratime: bool | None = None,
) -> pd.Series:
    """Per-row pre-flip attacking direction (``"ltr"`` / ``"rtl"``).

    Returns ``"ltr"`` for the team attacking left-to-right in this period
    (i.e., the side whose ``home_attacks_right_per_period`` flag is True
    iff that side is the home team), ``"rtl"`` otherwise. Ball rows always
    get ``None``. Period 5 (PSO) leaves direction undefined (``None``).

    This is the per-row analogue of ``home_attacks_right_per_period``. The
    tracking adapters use this to populate the
    ``team_attacking_direction`` schema column for the unflipped raw input;
    the adapter then per-period flips x/y so the final output is in
    home-team-attacks-LTR coordinates.
    """
    is_ball = _flag(is_ball)  # the caller's flag column, read once (silly_kicks._flags)
    out = pd.Series([None] * len(team_id), dtype="object", index=team_id.index)
    flags = home_attacks_right_per_period(
        home_team_start_left=home_team_start_left,
        home_team_start_left_extratime=home_team_start_left_extratime,
    )
    for p in (1, 2, 3, 4):
        period_mask = (period_id == p) & ~is_ball
        if not period_mask.any():
            continue
        home_attacks_right = flags[p]
        is_home = ids_match(team_id, home_team_id)
        out.loc[period_mask & is_home] = "ltr" if home_attacks_right else "rtl"
        out.loc[period_mask & ~is_home] = "rtl" if home_attacks_right else "ltr"
    return out


def orient_frames_to_ltr_by_geometry(
    frames: pd.DataFrame,
    *,
    home_team_id: Any,
    source: str = "",
    game_id: Any = None,
    on_missing_home: Literal["raise", "warn"] = "raise",
    copy: bool = True,
    on_disagreement: Literal["reflect", "blank"] = "reflect",
) -> pd.DataFrame:
    """Flag-free geometric frame-LTR orientation: ensure home attacks +x every period.

    Per-period directional anchor = the home goalkeeper's median x. A GK sits deepest
    in its own half, so in the canonical home-attacks-right (LTR) frame the home GK
    must sit at LOW x (home defends x=0). Any period whose home-GK median x is on the
    attacking half (``> 52.5``) is mis-oriented; ALL its rows are point-reflected
    (``x->105-x``, ``y->68-y``, ``vx->-vx``, ``vy->-vy`` when present; ``speed`` is a
    magnitude, unchanged). ``team_attacking_direction`` is populated where null.

    Unlike :func:`silly_kicks.tracking.orient_frames_to_ltr` (flag-based), this reads
    orientation from the DATA, so it is robust to absent/defaulted
    ``home_team_start_left`` (no bronze field carries it) and to per-feed ET coordinate
    flips. **Idempotent** --- a no-op on already-correctly-oriented frames (home GK
    already at low x). Promoted from luxury-lakehouse ADR-053
    ``correct_frames_to_home_ltr``; see NOTICE.

    Orientation is the builder's owned, normal operation (every match flips ~half its
    periods), so normal flips are SILENT (unlike ADR-053's correctness-net logging);
    a period with no GK anchor warns; a ``home_team_id`` matching no player raises
    (ADR-019 --- mis-orienting is worse than failing).

    Parameters
    ----------
    frames : pd.DataFrame
        Long-form frames. Required: ``x``, ``y``, ``team_id``, ``period_id``,
        ``is_ball``, ``is_goalkeeper``. ``vx``/``vy`` flipped when present.
    home_team_id : Any
        Home-team id matching ``frames["team_id"]`` (compared via ADR-019 ``ids_match``).
    source, game_id : Any
        Diagnostic context only (warning messages).
    on_missing_home : {"raise", "warn"}, default "raise"
        Policy when ``home_team_id`` matches zero player rows (cannot anchor):
        ``"raise"`` (ADR-019 default --- mis-orienting is worse than failing; used by
        direct/lakehouse callers); ``"warn"`` emits a ``UserWarning`` and returns the frame
        un-oriented (the native adapters pass this via ``finalize_orientation`` so their
        established warn-don't-raise contract holds --- the flag-flip result stands).
    copy : bool, default True
        When True, operate on a defensive copy (input never mutated). Callers that already own
        a fresh frame (e.g. :func:`finalize_orientation`) pass ``False`` to avoid a redundant
        full-frame copy on tracking-scale data.
    on_disagreement : {"reflect", "blank"}, default "reflect"
        What a period whose goalkeeper sits on the wrong half gets. ``"reflect"`` (the default,
        ADR-035) point-reflects it. ``"blank"`` (the Gradient Sports adapter, the owner's decision of
        2026-12-13 03:23 EST) corrects nothing: the check is a detector only. Each ``x``, ``y``, ``vx``,
        ``vy`` of the period is missing, its ``team_attacking_direction`` is null, and one
        :class:`~silly_kicks.tracking.OrientationDisagreementWarning` (a ``UserWarning``) names the match,
        the period, the orientation of the frames as given and the goalkeeper's median ``x``. No row is
        dropped. ``z`` and ``speed`` do not depend on the direction and stay. The reason: with no event records this
        function cannot tell a wrong direction flag from player lists that the provider gives under the
        wrong teams, and a reflection is wrong for the second.

    Returns
    -------
    pd.DataFrame
        New DataFrame in home-attacks-right convention.

    Raises
    ------
    ValueError
        Missing required column, or ``home_team_id`` matches zero player rows.

    Examples
    --------
    Orient absolute metrica/skillcorner frames built from bronze::

        from silly_kicks.tracking.direction import orient_frames_to_ltr_by_geometry
        oriented = orient_frames_to_ltr_by_geometry(frames, home_team_id="Home")
    """
    required = {"x", "y", "team_id", "period_id", "is_ball", "is_goalkeeper"}
    missing = required - set(frames.columns)
    if missing:
        raise ValueError(f"orient_frames_to_ltr_by_geometry: required column(s) missing: {sorted(missing)}")
    if len(frames) == 0:
        return frames.copy()

    out = frames.copy() if copy else frames
    is_ball = _flag(out["is_ball"])
    is_player = ~is_ball
    is_home = ids_match(out["team_id"], home_team_id).fillna(False)
    is_gk = _flag(out["is_goalkeeper"])

    if not bool((is_player & is_home).any()):
        msg = (
            f"orient_frames_to_ltr_by_geometry: home_team_id={home_team_id!r} matched ZERO "
            f"player rows ({source} game={game_id})"
        )
        if on_missing_home == "raise":
            raise ValueError(msg + " --- refusing to guess orientation.")
        warnings.warn(msg + " --- orientation left as-is.", stacklevel=2)
        return out

    x_arr = out["x"].to_numpy(dtype="float64")
    period_arr = float_values(out["period_id"])
    home_arr = is_home.to_numpy(dtype=bool)
    player_arr = is_player.to_numpy(dtype=bool)
    gk_arr = is_gk.to_numpy(dtype=bool)

    def _gk_median(mask: np.ndarray) -> float:
        vals = x_arr[mask]
        vals = vals[~np.isnan(vals)]
        return float(np.median(vals)) if vals.size else float("nan")

    has_vx, has_vy = "vx" in out.columns, "vy" in out.columns
    blanked: list[float] = []
    for period in pd.Series(period_arr[player_arr]).dropna().unique():
        if period not in _LTR_KNOWN_PERIODS:  # period 5 (PSO): orientation undefined --- never flip
            continue
        psel = player_arr & (period_arr == period)
        home_gk_x = _gk_median(psel & home_arr & gk_arr)
        if not np.isnan(home_gk_x):
            needs_flip = home_gk_x > _PITCH_MID_X
        else:
            away_gk_x = _gk_median(psel & ~home_arr & gk_arr)
            if np.isnan(away_gk_x):
                warnings.warn(
                    f"orient_frames_to_ltr_by_geometry: {source} game={game_id} period={period} "
                    "has no GK anchor (home or away) --- orientation left as-is for this period.",
                    stacklevel=2,
                )
                continue
            needs_flip = away_gk_x < _PITCH_MID_X
        if needs_flip and on_disagreement == "blank":
            anchor = (
                f"the home goalkeeper's median x is {home_gk_x:.1f}"
                if not np.isnan(home_gk_x)
                else f"the away goalkeeper's median x is {away_gk_x:.1f}"
            )
            warnings.warn(
                f"orient_frames_to_ltr_by_geometry: {source} game={game_id} period={int(period)}: the frames as "
                "given (with the direction flag applied, where an adapter applies one) put the home team "
                f"attacking +x, but {anchor} (the goalkeeper check disagrees) --- the positions of the period "
                "are missing.",
                OrientationDisagreementWarning,
                stacklevel=2,
            )
            blanked.append(period)
            continue
        if needs_flip:
            fmask = period_arr == period
            # F1b (ADR-106): coords are float32; store the flipped float64 result back at the column's
            # own dtype, else pandas 3's masked setitem raises LossySetitemError (pandas 2 upcast).
            out.loc[fmask, "x"] = (_PITCH_LENGTH_M - x_arr[fmask]).astype(str(out["x"].dtype))
            out.loc[fmask, "y"] = (_PITCH_WIDTH_M - out["y"].to_numpy(dtype="float64")[fmask]).astype(
                str(out["y"].dtype)
            )
            if has_vx:
                out.loc[fmask, "vx"] = (-out["vx"].to_numpy(dtype="float64")[fmask]).astype(str(out["vx"].dtype))
            if has_vy:
                out.loc[fmask, "vy"] = (-out["vy"].to_numpy(dtype="float64")[fmask]).astype(str(out["vy"].dtype))

    if "team_attacking_direction" in out.columns and out["team_attacking_direction"].isna().all():
        known = is_player & np.isin(float_values(out["period_id"]), _LTR_KNOWN_PERIODS)
        out.loc[known & is_home, "team_attacking_direction"] = "ltr"
        out.loc[known & ~is_home, "team_attacking_direction"] = "rtl"
    if blanked:
        bmask = np.isin(period_arr, blanked)
        for col in ("x", "y", "vx", "vy"):
            if col in out.columns:
                out.loc[bmask, col] = np.nan
        if "team_attacking_direction" in out.columns:
            out.loc[bmask, "team_attacking_direction"] = None
    return out


def finalize_orientation(
    out: pd.DataFrame,
    *,
    home_team_id: Any,
    home_team_start_left: bool,
    home_team_start_left_extratime: bool | None,
    source: str,
    game_id: Any = None,
    on_missing_home: Literal["raise", "warn"] = "warn",
    on_disagreement: Literal["reflect", "blank"] = "reflect",
) -> pd.DataFrame:
    """Shared orientation tail for the sportec + gradientsports native tracking adapters.

    Single source of truth for the ET guard, the per-period flag flip, the post-flip
    period-gated ``team_attacking_direction`` label, and the TF-23b geometric backstop.
    Expects ``out`` to already carry canonical ``x``/``y`` (105x68 m) plus ``team_id``,
    ``period_id``, ``is_ball``, ``is_goalkeeper``. **Returns a NEW frame and does not mutate
    the input** (copy-at-entry). The output is in home-attacks-right (absolute) convention;
    the caller applies :func:`play_left_to_right` afterward for ``output_convention="ltr"``.

    The geometric backstop (:func:`orient_frames_to_ltr_by_geometry`) checks each period whose home GK
    sits on the attacking half --- e.g. a wrong ``home_team_start_left_extratime`` placeholder. With
    ``on_disagreement="reflect"`` (sportec) it corrects the period; with ``"blank"`` (Gradient Sports,
    ADR-142) it keeps the rows, makes the positions missing and warns
    (:class:`~silly_kicks.tracking.OrientationDisagreementWarning`). On a correct-flag match it is a
    byte-identical no-op.
    ``on_missing_home="warn"`` (the adapter default) preserves the adapters' warn-don't-raise
    contract without re-implementing the net's zero-home condition.

    Parameters
    ----------
    out : pd.DataFrame
        Frames with canonical ``x``/``y`` already constructed.
    home_team_id : Any
        Home-team id matching ``out["team_id"]`` (ADR-019 ``ids_match``).
    home_team_start_left, home_team_start_left_extratime : bool, bool | None
        Per-period flip flags (see :func:`home_attacks_right_per_period`).
    source : str
        Converter identity for guard/warning messages, e.g. ``"sportec convert_to_frames"``.
    game_id : Any
        Diagnostic context for the backstop's warnings.
    on_missing_home : {"raise", "warn"}, default "warn"
        Backstop zero-home policy (see :func:`orient_frames_to_ltr_by_geometry`).
    on_disagreement : {"reflect", "blank"}, default "reflect"
        Backstop policy for a period whose goalkeeper disagrees with the flag (see
        :func:`orient_frames_to_ltr_by_geometry`): the sportec adapter reflects it, the Gradient
        Sports adapter blanks it.

    Returns
    -------
    pd.DataFrame
        New frame in home-attacks-right convention.

    Examples
    --------
    Collapse a native adapter's orientation tail to one call::

        from silly_kicks.tracking import direction
        out = direction.finalize_orientation(
            out, home_team_id=home_team_id, home_team_start_left=True,
            home_team_start_left_extratime=None, source="sportec convert_to_frames",
        )
    """
    out = out.copy()  # clean value semantics --- never mutate the caller's frame
    require_et_direction(out["period_id"], home_team_start_left_extratime, source=source)

    flips = home_attacks_right_per_period(home_team_start_left, home_team_start_left_extratime)
    home_rtl_periods = {p for p, attacks_right in flips.items() if not attacks_right}
    flip_mask = np.isin(float_values(out["period_id"]), list(home_rtl_periods))  # numeric text reads as its number
    out = _flip_frames_by_flag(out, flip_mask)

    out["team_attacking_direction"] = None
    is_player = (~_flag(out["is_ball"])).to_numpy(dtype=bool)
    # ADR-019 dtype-safe is_home: a raw `==` silently matched ZERO players when home_team_id was
    # int and team_id object-string -> every player mislabeled -> play_left_to_right double-flip
    # -> mis-oriented frames (2026-06-09 fix). Do NOT "simplify" back to ==.
    is_home = ids_match(out["team_id"], home_team_id).fillna(False).to_numpy(dtype=bool)
    is_known = np.isin(float_values(out["period_id"]), _LTR_KNOWN_PERIODS)
    out.loc[is_player & is_home & is_known, "team_attacking_direction"] = "ltr"
    out.loc[is_player & ~is_home & is_known, "team_attacking_direction"] = "rtl"

    if is_player.any():  # all-ball frame: nothing to anchor; skip the net entirely
        # copy=False: `out` is already this function's private copy (copy-at-entry), so the
        # net can mutate in place -- avoids a redundant third full-frame copy (review #1).
        out = orient_frames_to_ltr_by_geometry(
            out,
            home_team_id=home_team_id,
            source=source,
            game_id=game_id,
            on_missing_home=on_missing_home,
            copy=False,
            on_disagreement=on_disagreement,
        )
    return out
