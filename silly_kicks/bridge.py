"""The bridge: the typed tables of one match as the frames and actions that the calculations read (ADR-145, ADR-146).

:mod:`silly_kicks.ingest` turns a provider's files into typed tables and knows no calculation. The calculations read
pandas frames with the columns of ``TRACKING_FRAMES_COLUMNS``, and SPADL actions. This module is the one step between
them, for each provider in the same way. Neither side imports it.
"""

from __future__ import annotations

import io
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa

from silly_kicks.id_compat import canonical_id_series, ids_match
from silly_kicks.ingest.skillcorner._read import EVENTS_SOURCE
from silly_kicks.spadl import config as spadlconfig
from silly_kicks.spadl import skillcorner as _skillcorner
from silly_kicks.spadl._sb_coordinates import SB_FIELD_LENGTH, SB_FIELD_WIDTH, cell_side
from silly_kicks.tracking.schema import KLOPPY_TRACKING_FRAMES_COLUMNS, SPEED_SOURCE_UNAVAILABLE

__all__ = ["FRAME_TABLES", "to_actions", "to_frames", "to_visible_area"]

#: The typed tables that :func:`to_frames` reads for a provider with tracking data.
FRAME_TABLES = ("metadata", "players", "periods", "tracking", "tracking_absent", "tracking_unidentified")
_FRAME = ["period_id", "frame_id"]
_EVENT = ["event_id", "copy_index"]


@dataclass(frozen=True)
class _Provider:
    """What the frames of one provider need beside the common rules: its name, and two released forms.

    A result reads the last bit of a position, and the order of the rows (a sum in float, a tie). The two switches
    keep these as released, so that the bridge changes a result only where the data say something else. Two times
    compare in whole microseconds (``whole_micros``), so a link or a window does not read the last bit of a time.
    """

    name: str
    #: A position is stored as float32 in the source's direction, and then turned.
    turned_when_stored: bool = False
    #: The players of a frame are in the order of their ids as text.
    players_by_id: bool = False


_PROVIDERS = {
    "dfl": _Provider("sportec"),
    "gradientsports": _Provider("gradientsports"),
    "skillcorner": _Provider("skillcorner", turned_when_stored=True, players_by_id=True),
}


def to_frames(tables: Mapping[str, pa.Table]) -> pd.DataFrame:
    """Return the tracking frames of one match from its typed tables.

    The columns are the ones of ``TRACKING_FRAMES_COLUMNS``, with text ids, on a pitch of 105 x 68 m. The home team
    attacks toward x = 105 in each period. The rows are in the order period, frame, players, ball.

    A value that the tables do not have is missing: no ball state, no height and no speed is made. A ball row with no
    position stays, also in a frame with no player. A player whom the provider's codes put on the pitch and who has no
    record has a row with no position, in each frame that holds a player record.

    A StatsBomb match has one frame for each event with a 360 record of known direction, and the ``sequence`` of the
    event is the ``frame_id``. Two columns follow the others: ``is_actor``, and ``original_event_id``, by which
    :func:`~silly_kicks.tracking.utils.link_actions_to_frames` gives each action its own frame. The record names no
    player, so ``player_id`` is a number that counts the rows, and no player has one id in two frames (ADR-146).

    Args:
        tables: The tables of :class:`~silly_kicks.ingest.MatchTables`; it reads the ones of :data:`FRAME_TABLES`,
            and for StatsBomb the events and the 360 tables. They are not changed.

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
    if meta["provider"] == "statsbomb":
        return _freeze_frames(tables, meta)
    provider = _PROVIDERS.get(meta["provider"])
    if provider is None:
        read = sorted([*_PROVIDERS, "statsbomb"])
        raise ValueError(f"to_frames has no rule for the provider {meta['provider']!r}; it reads {read}")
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
            "time_seconds": _seconds(rows),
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


def to_visible_area(tables: Mapping[str, pa.Table], actions: pd.DataFrame) -> pd.DataFrame:
    """Return the area that the camera saw at each StatsBomb action that has a 360 record.

    Each area has the acting team to the right, as the places of the action have it, also where the frames of
    :func:`to_frames` show that team to the left. A point of the area takes the step from its cell to the cell's centre,
    as the players of the frames do, so a player on the edge of the area stays on it. The area is not clipped: a camera
    sees past the touchline. A published area with no usable point gives an empty polygon. An action with no area, or
    whose record has no known direction, has no row.

    Args:
        tables: The tables of :class:`~silly_kicks.ingest.MatchTables` of a StatsBomb match. They are not changed.
        actions: The actions of the match, with ``action_id`` and ``original_event_id``.

    Returns:
        A new DataFrame with ``action_id`` and ``polygon``, an ``(N, 2)`` array of SPADL places.

    Examples
    --------
    Read the share of the pitch that the camera saw at each action::

        from silly_kicks.bridge import to_visible_area
        from silly_kicks.tracking import add_visible_area_coverage

        seen = add_visible_area_coverage(actions, visible_area=to_visible_area(match.tables, actions))
    """
    meta = tables["metadata"].to_pylist()[0]
    shown = tables["three_sixty_frames_statsbomb"].to_pandas()
    shown = shown[shown["visible_area_state"].isin(["published", "malformed"]) & shown["direction_team_id"].notna()]
    shown = shown.merge(tables["events"].select([*_EVENT, "team_id"]).to_pandas(), on=_EVENT)
    points = tables["visible_areas_statsbomb"].select([*_EVENT, "x", "y"]).to_pandas().merge(shown, on=_EVENT)
    xy = np.column_stack(_cell_centres(points, tables, meta))
    away = points["team_id"].eq(meta["away_team_id"]).to_numpy()
    xy[away] = [spadlconfig.field_length, spadlconfig.field_width] - xy[away]
    none = np.empty((0, 2))
    polygons = dict.fromkeys(shown["event_id"], none)
    polygons |= {str(event): xy[rows] for event, rows in points.groupby("event_id").indices.items()}
    own = actions[actions["original_event_id"].isin(polygons)]
    polygon = pd.Series([polygons[e] for e in own["original_event_id"]], index=own.index, dtype=object)
    return pd.DataFrame({"action_id": own["action_id"], "polygon": polygon}).reset_index(drop=True)


def to_actions(tables: Mapping[str, pa.Table], frames: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return the SPADL actions of one SkillCorner match from its typed tables.

    The converter :func:`silly_kicks.spadl.skillcorner.convert_to_actions` holds the rules. This function gives it the
    facts of ``events`` and ``events_skillcorner`` in the form of the provider's file.

    An event with no period or no start time is not in these tables: ``left_out`` holds its record. Its possession
    took place, so it is read from there, and its action stays (ADR-141).

    Args:
        tables: The tables of :class:`~silly_kicks.ingest.MatchTables`: ``metadata``, ``events``, ``players``,
            ``events_skillcorner``, ``players_skillcorner``, ``match_information_skillcorner`` and ``left_out``. They
            are not changed.
        frames: The frames of the match (:func:`to_frames`). The ball then gives the time of each restart that it
            shows, and the side of a corner. Without them each restart has the mark ``"reception"``, or no time.

    Returns:
        A new DataFrame with the columns and dtypes of ``SKILLCORNER_SPADL_COLUMNS``.

    Raises:
        ValueError: for a provider whose actions do not come from the typed tables yet.

    Examples
    --------
    Read the actions of one match, with no tracking file::

        from silly_kicks.bridge import to_actions
        from silly_kicks.ingest.skillcorner import read_skillcorner_match

        match = read_skillcorner_match("match.json", None, events_path="dynamic_events.csv")
        actions = to_actions(match.tables)
    """
    meta = tables["metadata"].to_pylist()[0]
    if meta["provider"] != "skillcorner":
        raise ValueError(f"to_actions has no rule for the provider {meta['provider']!r}; it reads ['skillcorner']")
    key = ["event_id", "copy_index"]
    facts = tables["events"].select([*key, "sequence", "period_id", "type", "team_id", "player_id"]).to_pandas()
    rows = facts.merge(tables["events_skillcorner"].to_pandas(), on=key, validate="one_to_one")
    # The file gives the reception of a pass in the direction of the acting team, and the tables in the home team's.
    away = ids_match(rows["team_id"], meta["away_team_id"]).to_numpy()
    reception = ["player_targeted_x_reception", "player_targeted_y_reception"]
    rows.loc[away, reception] = -rows.loc[away, reception]
    for column in ("time_start", "time_end"):
        rows[column] = _clock_text(rows[column])
    rows = rows.rename(columns={"type": "event_type", "period_id": "period"})
    left_out = tables["left_out"].to_pandas()
    untimed = left_out[left_out["source"].eq(EVENTS_SOURCE) & left_out["reason"].isin(["no_period", "no_time"])]
    if len(untimed):
        rows = pd.concat([rows, _as_file(untimed)], ignore_index=True)
    result = tables["match_information_skillcorner"].to_pylist()[0]
    team = dict(zip(*tables["players"].select(["player_id", "team_id"]).to_pydict().values(), strict=True))
    own_goals = tables["players_skillcorner"].select(["player_id", "goal", "own_goal"]).to_pylist()
    match = {name: meta[name] for name in ("pitch_length", "pitch_width")} | {"id": meta["game_id"]}
    for side in ("home", "away"):
        match |= {f"{side}_team": {"id": meta[f"{side}_team_id"]}, f"{side}_team_score": result[f"{side}_score"]}
    match["players"] = [p | {"id": p["player_id"], "team_id": team[p["player_id"]]} for p in own_goals]
    actions, _ = _skillcorner.convert_to_actions(rows.sort_values("sequence", ignore_index=True), match, frames=frames)
    return actions


def _clock_text(times: pd.Series) -> pd.Series:
    """The match clock as the text ``MM:SS.ffffff`` that the converter reads."""
    micros = times.to_numpy().astype("timedelta64[us]").astype("int64")
    text = [f"{m // 60_000_000:02d}:{m % 60_000_000 / 1e6:09.6f}" for m in micros]
    return pd.Series(text, index=times.index, dtype=object).where(times.notna())


def _as_file(left_out: pd.DataFrame) -> pd.DataFrame:
    """The records of ``left_out`` rows with the types that a read of the events file gives them."""
    text = pd.DataFrame([json.loads(record) for record in left_out["record"]]).to_csv(index=False)
    rows = pd.read_csv(io.StringIO(text), low_memory=False).assign(sequence=left_out["record_index"].to_numpy())
    return rows.assign(**{column: canonical_id_series(rows[column]) for column in ("team_id", "player_id")})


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


def _seconds(rows: pd.DataFrame) -> np.ndarray:
    """The time in the period: whole microseconds to seconds."""
    return rows["timestamp"].to_numpy().astype("timedelta64[us]").astype("int64") / 1e6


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


def _freeze_frames(tables: Mapping[str, pa.Table], meta: Mapping[str, object]) -> pd.DataFrame:
    """The frames of the 360 records. The ball is at the start of the event. A player with no known team or place is
    no row."""
    events = tables["events"].select([*_EVENT, "sequence", "period_id", "timestamp", "team_id", "x", "y"]).to_pandas()
    seen = tables["freeze_frames_statsbomb"].select([*_EVENT, "x", "y", "teammate", "actor", "keeper"]).to_pandas()
    shown = tables["three_sixty_frames_statsbomb"].select([*_EVENT, "direction_team_id"]).to_pandas()
    rows = seen.dropna(subset=["x", "teammate"]).merge(events.drop(columns=["x", "y"]), on=_EVENT)
    rows = rows.merge(shown, on=_EVENT)
    ball = events[events["sequence"].isin(rows["sequence"])].assign(keeper=False, actor=False)
    rows = pd.concat([rows, ball.assign(direction_team_id=ball["team_id"])], ignore_index=True)
    is_ball = rows["teammate"].isna().to_numpy()
    own = rows["team_id"].eq(meta["home_team_id"]).to_numpy()
    home = own == rows["teammate"].eq(True).to_numpy()
    x, y = _cell_centres(rows, tables, meta)
    frames = pd.DataFrame(
        {
            "game_id": meta["game_id"],
            "period_id": rows["period_id"],
            "frame_id": rows["sequence"],
            "time_seconds": rows["timestamp"].to_numpy().astype("timedelta64[us]").astype("int64") / 1e6,
            "frame_rate": np.nan,
            "player_id": np.where(is_ball, None, np.arange(len(rows)).astype(str).astype(object)),
            "team_id": np.where(is_ball, None, np.where(home, meta["home_team_id"], meta["away_team_id"])),
            "is_ball": is_ball,
            "is_goalkeeper": rows["keeper"].eq(True),
            "x": x,
            "y": y,
            "z": np.nan,
            "speed": np.nan,
            "speed_source": SPEED_SOURCE_UNAVAILABLE,
            "ball_state": None,
            "team_attacking_direction": np.where(is_ball, None, np.where(home, "ltr", "rtl")),
            "visibility": None,
            "source_provider": "snapshot",
            "is_goalkeeper_source": np.where(is_ball, None, "native"),
            "z_source": "absent",
        }
    )
    frames = frames[list(KLOPPY_TRACKING_FRAMES_COLUMNS)].astype(KLOPPY_TRACKING_FRAMES_COLUMNS)
    return frames.assign(is_actor=rows["actor"].astype("boolean"), original_event_id=rows["event_id"])


def _cell_centres(
    rows: pd.DataFrame, tables: Mapping[str, pa.Table], meta: Mapping[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """The ``x`` and ``y`` of ``rows`` on the pitch. A StatsBomb place names a cell, counted in the direction of
    ``direction_team_id``. The actions take its centre (``sb_xy_to_spadl``), so the frames do the same. A match file
    that states no fidelity has whole cells here; no file of a match with 360 records is known to be one."""
    given = tables["match_information_statsbomb"].to_pylist()[0]["xy_fidelity_version"]
    half = np.where(rows["direction_team_id"].eq(meta["home_team_id"]), 1, -1) * cell_side(given or 1) / 2
    x = rows["x"].to_numpy(dtype=float) + spadlconfig.field_length * (1 / 2 - half / SB_FIELD_LENGTH)
    y = rows["y"].to_numpy(dtype=float) + spadlconfig.field_width * (1 / 2 + half / SB_FIELD_WIDTH)
    return x, y
