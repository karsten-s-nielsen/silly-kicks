"""The bridge: the typed tables of one match as the frames that the calculations read (ADR-145).

:mod:`silly_kicks.ingest` turns a provider's files into typed tables and knows no calculation. The calculations read
pandas frames with the columns of ``TRACKING_FRAMES_COLUMNS``. This module is the one step between them, for each
provider in the same way. Neither side imports it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pyarrow as pa

from silly_kicks.id_compat import ids_match
from silly_kicks.spadl import config as spadlconfig
from silly_kicks.spadl.skillcorner import _PERIOD_START_SECONDS
from silly_kicks.tracking.schema import KLOPPY_TRACKING_FRAMES_COLUMNS

__all__ = ["FRAME_TABLES", "to_frames"]

#: The typed tables that :func:`to_frames` reads.
FRAME_TABLES = ("metadata", "players", "periods", "tracking", "tracking_absent", "tracking_unidentified")
_FRAME = ["period_id", "frame_id"]


@dataclass(frozen=True)
class _Provider:
    """What the frames of one provider need beside the common rules: its name, and three released forms.

    A result reads the last bit of a time and of a position, and the order of the rows (a sum in float, a tie). The
    three switches keep these as released, so that the bridge changes a result only where the data say something else.
    """

    name: str
    #: The time is the match clock minus the start of the period, in floating point. The SkillCorner actions have the
    #: same arithmetic, so a frame and an action at the same moment have the same bits. It goes when the actions move.
    match_clock: bool = False
    #: A position is stored as float32 in the source's direction, and then turned.
    turned_when_stored: bool = False
    #: The players of a frame are in the order of their ids as text.
    players_by_id: bool = False


_PROVIDERS = {
    "dfl": _Provider("sportec"),
    "gradientsports": _Provider("gradientsports"),
    "skillcorner": _Provider("skillcorner", match_clock=True, turned_when_stored=True, players_by_id=True),
}


def to_frames(tables: Mapping[str, pa.Table]) -> pd.DataFrame:
    """Return the tracking frames of one match from its typed tables.

    The columns are the ones of ``TRACKING_FRAMES_COLUMNS``, with text ids, on a pitch of 105 x 68 m. The home team
    attacks toward x = 105 in each period. The rows are in the order period, frame, players, ball.

    A value that the tables do not have is missing: no ball state, no height and no speed is made. A ball row with no
    position stays, also in a frame with no player. A player whom the provider's codes put on the pitch and who has no
    record has a row with no position, in each frame that holds a player record.

    Args:
        tables: The tables of :class:`~silly_kicks.ingest.MatchTables`; it reads the ones of :data:`FRAME_TABLES`.
            They are not changed.

    Returns:
        A new DataFrame with the columns and dtypes of ``KLOPPY_TRACKING_FRAMES_COLUMNS``.

    Raises:
        ValueError: for a provider whose frames do not come from the typed tables yet.

    Examples
    --------
    Read the files of one match, and then its frames::

        from silly_kicks.bridge import to_frames
        from silly_kicks.ingest.dfl import read_dfl_match

        match = read_dfl_match("info.xml", "events.xml", "positions.xml")
        frames = to_frames(match.tables)
    """
    meta = tables["metadata"].to_pylist()[0]
    provider = _PROVIDERS.get(meta["provider"])
    if provider is None:
        raise ValueError(f"to_frames has no rule for the provider {meta['provider']!r}; it reads {sorted(_PROVIDERS)}")
    rows = _ordered(_rows(tables), provider)
    ball = rows["is_ball"].to_numpy()
    attacks_right = rows["period_id"].map(tables["periods"].to_pandas().set_index("period_id")["home_attacks_right"])
    turned = attacks_right.eq(False).to_numpy(dtype=bool) & provider.turned_when_stored
    directed = (attacks_right.notna() & rows["team_id"].notna()).to_numpy() & ~ball
    home = ids_match(rows["team_id"], meta["home_team_id"]).to_numpy()
    players = tables["players"].to_pandas().set_index("player_id")
    frames = pd.DataFrame(
        {
            "game_id": meta["game_id"],
            "period_id": rows["period_id"],
            "frame_id": rows["frame_id"],
            "time_seconds": _seconds(rows, match_clock=provider.match_clock),
            "frame_rate": _frame_rate(rows) if meta["fps"] is None else meta["fps"],
            "player_id": _known(rows["player_id"], ~ball),
            "team_id": _known(rows["team_id"], ~ball),
            "is_ball": ball,
            "is_goalkeeper": rows["player_id"].map(players["is_goalkeeper"]).eq(True),
            "x": _on_pitch(rows["x"], meta["pitch_length"], spadlconfig.field_length, turned),
            "y": _on_pitch(rows["y"], meta["pitch_width"], spadlconfig.field_width, turned),
            "z": rows["z"],
            "speed": rows["speed"],
            "speed_source": np.where(rows["speed"].notna(), "native", None),
            "ball_state": _known(rows["ball_state"]),
            "team_attacking_direction": np.where(directed, np.where(home, "ltr", "rtl"), None),
            "visibility": _known(rows["is_detected"]),
            "source_provider": provider.name,
            "is_goalkeeper_source": _known(rows["player_id"].map(players["is_goalkeeper_source"])),
            "z_source": meta["z_source"],
        }
    )
    return frames[list(KLOPPY_TRACKING_FRAMES_COLUMNS)].astype(KLOPPY_TRACKING_FRAMES_COLUMNS)


def _rows(tables: Mapping[str, pa.Table]) -> pd.DataFrame:
    """The rows of ``tracking``, and one row for each absent player of a frame that holds a player record.

    An absent player has the time and the ball state of the frame: both are facts of the frame, not of a row.
    """
    columns = [*_FRAME, "timestamp", "player_id", "team_id", "x", "y", "z", "speed", "ball_state", "is_detected"]
    rows = tables["tracking"].select(columns).to_pandas()
    rows["is_ball"] = rows["player_id"].eq("ball").to_numpy(dtype=bool)
    absent = tables["tracking_absent"].select([*_FRAME, "player_id", "team_id"]).to_pandas()
    if absent.empty:
        return rows
    unidentified = tables["tracking_unidentified"].select(_FRAME).to_pandas()
    seen = pd.concat([rows.loc[~rows["is_ball"], _FRAME], unidentified]).drop_duplicates()
    facts = rows.drop_duplicates(_FRAME)[[*_FRAME, "timestamp", "ball_state"]]
    absent = absent.merge(seen, on=_FRAME).merge(facts, on=_FRAME).assign(is_ball=False)
    return pd.concat([rows, absent], ignore_index=True) if len(absent) else rows


def _ordered(rows: pd.DataFrame, provider: _Provider) -> pd.DataFrame:
    """The rows by period and frame, the ball last; the players in the order of the rows, or of their ids as text."""
    keys = [rows["is_ball"], rows["frame_id"], rows["period_id"]]  # the last key is the first one to sort by
    if provider.players_by_id:
        keys.insert(0, pd.Series(pd.factorize(rows["player_id"], sort=True)[0]))
    return rows.iloc[np.lexsort(keys)].reset_index(drop=True)


def _seconds(rows: pd.DataFrame, *, match_clock: bool) -> np.ndarray:
    """The time in the period: whole microseconds to seconds, or the released arithmetic of the match clock."""
    micros = rows["timestamp"].to_numpy().astype("timedelta64[us]").astype("int64")
    if not match_clock:
        return micros / 1e6
    start = rows["period_id"].map(_PERIOD_START_SECONDS).to_numpy(dtype="float64")
    return (micros + (start * 1e6).astype("int64")) / 1e6 - start


def _frame_rate(rows: pd.DataFrame) -> float:
    """The frames in one second, from the median time of one frame number in a period."""
    first = rows.drop_duplicates(_FRAME)
    step = first.groupby("period_id")[["frame_id", "timestamp"]].diff()
    return round(1.0 / float((step["timestamp"].dt.total_seconds() / step["frame_id"]).median()), 6)


def _on_pitch(centred: pd.Series, size: float, target: float, turned: np.ndarray) -> np.ndarray:
    """Centred metres on a pitch of ``size`` as float32 metres from 0 to ``target``.

    ``turned`` rows are stored in the source's direction first. The tables have them in the turned one already.
    """
    half = target / 2
    stored = (np.where(turned, -centred, centred) / (size / 2) * half + half).astype("float32")
    return np.where(turned, np.float32(target) - stored, stored)


def _known(values: pd.Series, where: np.ndarray | None = None) -> np.ndarray:
    """The values as Python objects, and ``None`` where one is missing or where ``where`` is false."""
    known = values.notna().to_numpy()
    out = values.to_numpy(dtype=object, copy=True)
    out[~known if where is None else ~(known & where)] = None
    return out
