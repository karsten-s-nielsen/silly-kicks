"""Checks on a table of tracking frames: which rows hold something, which lie off the pitch, how many keepers."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from silly_kicks._flags import _flag
from silly_kicks._missing import float_values, missing_rows
from silly_kicks.id_compat import canonical_id_series

# A row FAR off the pitch is a warning and a count, never a change of the row. The two limits are metres beyond a line.
# A player: 3 m inside the bound of `derive_goalkeepers` (15 m). A keeper behind the goal line (about 11 m) is below it.
_TOL_PLAYER = 12.0
# The ball. Calibrated 2026-07-14 on the 10 PUBLIC pining matches (10.0M rows, correct transform):
# the largest real ball excursion is 9.00 m. The previous 30.0 m sat above every real value,
# so the ball tolerance could never fire. 15.0 m keeps 67% headroom over the worst observed
# and zero public rows exceed it. (Calibrating on the 98 private matches would be circular --
# they are the data under validation.)
_TOL_BALL = 15.0

# Per-match rate-gate thresholds, calibrated on the public 10:
#   worst clean player_frac(>3 m) = 0.00086  ->  0.005 leaves a 5.8x margin
#   worst clean ball_frac(>10 m)  = 0.00000  ->  0.0005 is the noise floor
# A catastrophic sign/origin break measures 0.34139 -- it exceeds the player threshold by 68x.
# A 4 m PITCH-DIMENSION error measures 0.00095 and does NOT trip: this gate cannot see one, and
# neither can action-frame co-location (events and tracking read the same metadata and move
# together). That limitation is deliberate, documented, and pinned by a test.
_PLAYER_OFF_PITCH_RATE_MAX = 0.005
_BALL_OFF_PITCH_RATE_MAX = 0.0005
_PLAYER_RATE_TOL = 3.0
_BALL_RATE_TOL = 10.0


def rows_with_content(frames: pd.DataFrame) -> np.ndarray:
    """Whether each row holds something: a player row, or a ball row with a position (ADR-145).

    A frame holds something when one of its rows does. A source can give a frame in which it shows nobody and no ball:
    its one row is a ball row with no position. Such a frame is no candidate for a link, no sample of a second and no
    edge of a period. A player row with no position says that the player was on the pitch, so it holds something.

    Parameters
    ----------
    frames : pd.DataFrame
        Tracking frames. A table with no ``is_ball``, ``x`` or ``y`` cannot show an empty frame: each row is true.

    Returns
    -------
    np.ndarray
        One bool for each row, in row order.

    Examples
    --------
    >>> import pandas as pd
    >>> nan = float("nan")
    >>> rows_with_content(pd.DataFrame({"is_ball": [False, True, True], "x": [nan, 50.0, nan], "y": [nan, 34.0, nan]}))
    array([ True,  True, False])
    """
    if not {"is_ball", "x", "y"} <= set(frames.columns):
        return np.ones(len(frames), dtype=bool)
    return ~(_flag(frames["is_ball"]).to_numpy() & missing_rows(frames, "x", "y"))


def _metres_off_pitch(frames: pd.DataFrame) -> np.ndarray:
    """How far each row lies beyond the nearest line of the pitch: 0 on the pitch, NaN with no position."""
    x, y = float_values(frames["x"]), float_values(frames["y"])
    return np.maximum(np.maximum(np.maximum(-x, x - 105.0), 0.0), np.maximum(-y, y - 68.0))


@dataclass(frozen=True)
class GeometryGateReport:
    """Outcome of the per-match geometry admission gate (:func:`geometry_rate_gate`)."""

    geometry_excluded: bool
    geometry_reason: str
    player_off_pitch_rate: float
    ball_off_pitch_rate: float


def geometry_rate_gate(frames: pd.DataFrame) -> GeometryGateReport:
    """Whether a SYSTEMATIC part of a match lies off the pitch: a sign or origin break of the coordinates.

    ``geometry_excluded`` is true when the share of player rows more than 3 m off the pitch, or of ball rows more than
    10 m off it, is over its limit. A row with no position is in neither share. The gate cannot see a wrong pitch
    dimension.

    Examples
    --------
    >>> import pandas as pd
    >>> frames = pd.DataFrame({"is_ball": [False, False], "x": [50.0, 125.0], "y": [34.0, 34.0]})
    >>> geometry_rate_gate(frames).geometry_reason
    'player off-pitch rate 0.50000 > 0.005'
    """
    held = frames[~missing_rows(frames, "x", "y")]
    off, is_ball = _metres_off_pitch(held), _flag(held["is_ball"]).to_numpy()
    players, balls = off[~is_ball], off[is_ball]
    p_rate = float((players > _PLAYER_RATE_TOL).mean()) if len(players) else 0.0
    b_rate = float((balls > _BALL_RATE_TOL).mean()) if len(balls) else 0.0
    reasons = []
    if p_rate > _PLAYER_OFF_PITCH_RATE_MAX:
        reasons.append(f"player off-pitch rate {p_rate:.5f} > {_PLAYER_OFF_PITCH_RATE_MAX}")
    if b_rate > _BALL_OFF_PITCH_RATE_MAX:
        reasons.append(f"ball off-pitch rate {b_rate:.5f} > {_BALL_OFF_PITCH_RATE_MAX}")
    return GeometryGateReport(
        geometry_excluded=bool(reasons),
        geometry_reason="; ".join(reasons),
        player_off_pitch_rate=p_rate,
        ball_off_pitch_rate=b_rate,
    )


@dataclass(frozen=True)
class OffPitchDiagnosis:
    """How many rows lie far off the pitch (:func:`validate_off_pitch_rows`)."""

    n_rows: int
    message: str


def validate_off_pitch_rows(frames: pd.DataFrame, *, warn: bool = True) -> OffPitchDiagnosis:
    """Report the rows FAR off the pitch: a player more than 12 m beyond a line, or a ball more than 15 m.

    A keeper behind the goal line and a ball out of play are inside these limits. No row is moved or dropped.
    :func:`geometry_rate_gate` tells a whole match with broken coordinates from one with a few such rows.

    Parameters
    ----------
    frames : pd.DataFrame
        Tracking frames with ``is_ball``, ``x`` and ``y`` (SPADL metres).
    warn : bool, default True
        Emit one ``UserWarning`` when there is such a row.

    Returns
    -------
    OffPitchDiagnosis

    Examples
    --------
    >>> import pandas as pd
    >>> frames = pd.DataFrame({"is_ball": [False, False], "x": [50.0, 125.0], "y": [34.0, 34.0]})
    >>> validate_off_pitch_rows(frames, warn=False).n_rows
    1
    """
    n = int((_metres_off_pitch(frames) > np.where(_flag(frames["is_ball"]), _TOL_BALL, _TOL_PLAYER)).sum())
    message = (
        f"off-pitch rows: {n} row(s) off-pitch beyond the tolerance (player {_TOL_PLAYER} m / ball {_TOL_BALL} m) -- "
        "possible coordinate-transform or ingestion issue upstream. Not clamped."
    )
    if warn and n:
        warnings.warn(message, stacklevel=2)
    return OffPitchDiagnosis(n, message)


@dataclass(frozen=True)
class KeeperCountDiagnosis:
    """The teams with no keeper or with more than two (:func:`validate_keeper_count`).

    ``over`` gives the number of keepers for each canonical ``(game_id, team_id)`` with more than two, and ``none`` the
    keys with no keeper.
    """

    over: dict[tuple[str, str], int]
    none: tuple[tuple[str, str], ...]
    message: str


def validate_keeper_count(frames: pd.DataFrame, *, warn: bool = True) -> KeeperCountDiagnosis:
    """Report each team of a match whose players hold no keeper, or more than two.

    A team has one keeper, or two with a substitution. A higher count says that field players have the keeper's mark;
    none says that the source gives no keeper.

    Parameters
    ----------
    frames : pd.DataFrame
        Tracking frames with ``game_id``, ``team_id``, ``player_id``, ``is_goalkeeper`` and ``is_ball``.
    warn : bool, default True
        Emit one ``UserWarning`` when there is such a team.

    Returns
    -------
    KeeperCountDiagnosis

    Examples
    --------
    >>> import pandas as pd
    >>> frames = pd.DataFrame({"game_id": 7, "team_id": [1, 1, 2], "player_id": [10, 11, 20],
    ...     "is_goalkeeper": [True, False, False], "is_ball": False})
    >>> validate_keeper_count(frames, warn=False).none
    (('7', '2'),)
    """
    players = frames[~_flag(frames["is_ball"])]
    keeper = _flag(players["is_goalkeeper"])
    teams = [canonical_id_series(players[k]) for k in ("game_id", "team_id")]
    n = canonical_id_series(players["player_id"]).where(keeper).groupby(teams).nunique()
    count = {(str(g), str(t)): c for (g, t), c in zip(n.index.tolist(), n.tolist(), strict=True)}
    over = {team: c for team, c in count.items() if c > 2}
    none = tuple(team for team, c in count.items() if c == 0)
    message = (
        f"keeper count: {len(over) + len(none)} team(s) with an implausible GK count -- >2: {over or '{}'}; "
        f"0: {list(none)}. Field players can have the keeper's mark, or the source gives no keeper."
    )
    if warn and (over or none):
        warnings.warn(message, stacklevel=2)
    return KeeperCountDiagnosis(over, none, message)
