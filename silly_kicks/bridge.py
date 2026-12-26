"""The bridge: the typed tables of one match as the frames and actions that the calculations read (ADR-145, ADR-146).

:mod:`silly_kicks.ingest` turns a provider's files into typed tables and knows no calculation. The calculations read
pandas frames with the columns of ``TRACKING_FRAMES_COLUMNS``, and SPADL actions. This module is the one step between
them, for each provider in the same way. Neither side imports it.
"""

from __future__ import annotations

import io
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa

from silly_kicks._flags import _flag
from silly_kicks._missing import float_values
from silly_kicks.id_compat import canonical_id, canonical_id_series, ids_match, same_id
from silly_kicks.ingest.dfl._event_paths import EVENT_ATTRIBUTE_PATHS, FLAG_ELEMENT_PATHS
from silly_kicks.ingest.dfl._map import _EVENTS_SOURCE as _DFL_EVENTS_SOURCE
from silly_kicks.ingest.gradientsports._read import EVENTS_SOURCE as _GS_EVENTS_SOURCE
from silly_kicks.ingest.schema import Kind
from silly_kicks.ingest.skillcorner._read import EVENTS_SOURCE
from silly_kicks.providers.sportec.parse import (
    _events_bronze,
    _EventSnapshot,
    _MatchMetadata,
    _snapshot_rows,
    derive_idsse_home_team_start_left,
    derive_idsse_home_team_start_left_extratime,
    shape_events_to_native,
)
from silly_kicks.spadl import config as spadlconfig
from silly_kicks.spadl import gradientsports as _gradientsports
from silly_kicks.spadl import skillcorner as _skillcorner
from silly_kicks.spadl import sportec as _sportec
from silly_kicks.spadl import statsbomb as _statsbomb
from silly_kicks.spadl import wyscout as _wyscout
from silly_kicks.spadl._restart_kicks import restart_kicks
from silly_kicks.spadl._sb_coordinates import SB_FIELD_LENGTH, SB_FIELD_WIDTH, cell_side
from silly_kicks.spadl._skillcorner_inference import infer_restarts
from silly_kicks.tracking._action_time import sync_action_times
from silly_kicks.tracking.preprocess._dedup import fill_held_samples
from silly_kicks.tracking.schema import KLOPPY_TRACKING_FRAMES_COLUMNS, SPEED_SOURCE_UNAVAILABLE

_LOG = logging.getLogger(__name__)
_DFL_KIND = dict(EVENT_ATTRIBUTE_PATHS)
_DFL_FLAGS = frozenset(FLAG_ELEMENT_PATHS)
_GS_FILE_REASONS = ("no_period", "no_time", "period_outside_domain", "type_outside_domain", "id_not_integer")
"""The Gradient Sports events that a typed table leaves out and the converter reads from the events file."""
_GS_PATHS = {
    "period_id": "gameEvents.period",
    "time_seconds": "gameEvents.startGameClock",
    "start_time": "startTime",
    "event_time": "eventTime",
    "game_event_type": "gameEvents.gameEventType",
    "set_piece_type": "gameEvents.setpieceType",
    "ball_x": "ball[].x",
    "ball_y": "ball[].y",
    "foul_type": "fouls.foulType",
    "on_field_offense_type": "fouls.onFieldOffenseType",
    "final_offense_type": "fouls.finalOffenseType",
    "on_field_foul_outcome_type": "fouls.onFieldFoulOutcomeType",
    "final_foul_outcome_type": "fouls.finalFoulOutcomeType",
    "possession_event_type": "possessionEvents.possessionEventType",
    "body_type": "possessionEvents.bodyType",
    "ball_height_type": "possessionEvents.ballHeightType",
    "pass_outcome_type": "possessionEvents.passOutcomeType",
    "pass_type": "possessionEvents.passType",
    "incompletion_reason_type": "possessionEvents.incompletionReasonType",
    "cross_outcome_type": "possessionEvents.crossOutcomeType",
    "cross_type": "possessionEvents.crossType",
    "cross_zone_type": "possessionEvents.crossZoneType",
    "shot_outcome_type": "possessionEvents.shotOutcomeType",
    "nonEvent": "possessionEvents.nonEvent",
    "shot_type": "possessionEvents.shotType",
    "shot_nature_type": "possessionEvents.shotNatureType",
    "shot_initial_height_type": "possessionEvents.shotInitialHeightType",
    "save_height_type": "possessionEvents.saveHeightType",
    "save_rebound_type": "possessionEvents.saveReboundType",
    "carry_type": "possessionEvents.carryType",
    "ball_carry_outcome": "possessionEvents.ballCarryOutcome",
    "carry_intent": "possessionEvents.carryIntent",
    "carry_defender_player_id": "possessionEvents.carryDefenderPlayerId",
    "challenge_type": "possessionEvents.challengeType",
    "challenge_outcome_type": "possessionEvents.challengeOutcomeType",
    "challenger_player_id": "possessionEvents.challengerPlayerId",
    "challenge_winner_player_id": "possessionEvents.challengeWinnerPlayerId",
    "tackle_attempt_type": "possessionEvents.tackleAttemptType",
    "clearance_outcome_type": "possessionEvents.clearanceOutcomeType",
    "rebound_outcome_type": "possessionEvents.reboundOutcomeType",
    "keeper_touch_type": "possessionEvents.keeperTouchType",
    "touch_outcome_type": "possessionEvents.touchOutcomeType",
    "touch_type": "possessionEvents.touchType",
}
"""The flat column of the Gradient Sports converter and the path of its field, as ``events_gradientsports`` names it."""

_GS_NULLABLE_IDS = (
    "possession_event_id",
    "player_id",
    "team_id",
    "carry_defender_player_id",
    "challenger_player_id",
    "challenger_team_id",
    "challenge_winner_player_id",
    "challenge_winner_team_id",
)

_GS_ID_KINDS = {
    "team_id": "team",
    "player_id": "player",
    "tackle_winner_player_id": "player",
    "tackle_winner_team_id": "team",
    "tackle_loser_player_id": "player",
    "tackle_loser_team_id": "team",
}
"""Each id column of the Gradient Sports actions, and the kind of id that it holds (id form 1, ADR-146)."""

_EVENT_ID_KINDS = {"team_id": "team", "player_id": "player"}
_SB_ENDS = {"Pass": "pass", "Carry": "carry", "Shot": "shot", "Goal Keeper": "goalkeeper"}
"""The StatsBomb event types with an end, and the field that holds it."""

_WY_FACTS = ("sequence", "period_id", "timestamp", "team_id", "player_id", "x", "y", "end_x", "end_y")

__all__ = [
    "FRAME_TABLES",
    "on_pitch_view",
    "to_actions",
    "to_estimated_corner_kicks",
    "to_frames",
    "to_possession_starts",
    "to_shot_frames",
    "to_visible_area",
]

#: The typed tables that :func:`to_frames` reads for a provider with tracking data.
FRAME_TABLES = ("metadata", "players", "periods", "tracking", "tracking_absent", "tracking_unidentified")
_FRAME = ["period_id", "frame_id"]
_EVENT = ["event_id", "copy_index"]
_MARK_KEY = ["period_id", "frame_id", "player_id"]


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

    A value that the tables do not have is missing: no ball state, no height and no speed is made. A feed that holds
    each sample for some frames repeats it: the bridge puts the position, the height and the speed of a held sample on
    the line between the feed sample that it copies and the next feed sample. Where that line does not exist (a row
    with no position or a gap of frames between them, no next feed sample, or no value at one of them), the held
    sample keeps the provider's value. The typed tables keep the provider's values (ADR-148). A ball row with no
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
            "x": _pitch_coordinate(rows["x"], meta["pitch_length"], spadlconfig.field_length, turned),
            "y": _pitch_coordinate(rows["y"], meta["pitch_width"], spadlconfig.field_width, turned),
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
    return _fill_held(frames)[list(KLOPPY_TRACKING_FRAMES_COLUMNS)].astype(KLOPPY_TRACKING_FRAMES_COLUMNS)


def _fill_held(frames: pd.DataFrame) -> pd.DataFrame:
    """The frames with each held sample of a track on the line between its feed samples (ADR-148).

    A track is a player, or the ball, in one period: the ball's x, y, height and speed, and a player's x, y and speed.
    A track whose samples are not held (the hold count is 1) is not changed. ``speed_source`` is not changed.
    """
    ball = frames["is_ball"].to_numpy(dtype=bool)
    track = frames["player_id"].astype(object).where(~ball, "")
    fids = frames["frame_id"].to_numpy(dtype=np.int64)
    x, y, z, speed = (frames[c].to_numpy(dtype=np.float64).copy() for c in ("x", "y", "z", "speed"))
    for idx in frames.groupby([frames["period_id"], track], sort=False, dropna=False).indices.values():
        if ball[idx[0]]:
            x[idx], y[idx], z[idx], speed[idx] = fill_held_samples(fids[idx], x[idx], y[idx], z[idx], speed[idx])
        else:
            x[idx], y[idx], speed[idx] = fill_held_samples(fids[idx], x[idx], y[idx], speed[idx])
    return frames.assign(x=x, y=y, z=z, speed=speed)


def on_pitch_view(frames: pd.DataFrame, tables: Mapping[str, pa.Table]) -> pd.DataFrame:
    """Return ``frames`` without the player rows that the typed mark puts off the pitch (ADR-144).

    A player row goes where the ``tracking`` table has ``on_pitch`` false for its period, frame and player. A row whose
    mark is true or null stays: a null mark (within 1 s of a coded change of the player) means "not known", so a frame
    keeps each row that the mark does not rule out. The row of an absent player has no mark and stays, and so does
    each ball row. A row with no period or no frame (ADR-141) has no mark and stays. ``is_ball`` is read as a flag
    (ADR-139): a missing value is false, and text with no meaning is refused. Tables whose ``tracking`` table has no
    row (StatsBomb 360) hold no mark, so the frames come back with equal values. The frames of the DFL branch of
    :func:`to_actions` go through this view.

    Args:
        frames: The frames of the tables' match, as :func:`to_frames` gives them, with any id form. They are not
            changed.
        tables: The tables of :class:`~silly_kicks.ingest.MatchTables`; it reads ``metadata`` and ``tracking``. They
            are not changed.

    Returns:
        A new DataFrame with the columns and dtypes of ``frames``, the rows that stay in their order, and a new index.
        Applied twice, it gives the result of one call.

    Raises:
        ValueError: where the tables hold a mark and the frames hold a row of another match or no row of the tables'
            match (also frames with no row). The text names the game ids of both sides.

    Examples
    --------
    The frames of one match without the players whom the provider's codes put off the pitch::

        from silly_kicks.bridge import on_pitch_view, to_frames
        from silly_kicks.ingest.dfl import read_dfl_match

        match = read_dfl_match("info.xml", "events.xml", "positions.xml")
        frames = on_pitch_view(to_frames(match.tables), match.tables)
    """
    keep = np.ones(len(frames), dtype=bool)
    track = tables.get("tracking")
    if track is not None and track.num_rows:
        game = canonical_id(tables["metadata"]["game_id"][0].as_py())
        games = set(canonical_id_series(frames["game_id"].astype(object)).dropna())
        if games != {game}:
            raise ValueError(
                f"on_pitch_view reads the frames of the tables' match {game!r} only; the frames hold the game ids "
                f"{sorted(games)}"
            )
        on = track["on_pitch"].fill_null(True).to_numpy()
        off = track.select(_MARK_KEY).take(np.flatnonzero(~on)).to_pandas()
        marked = pd.MultiIndex.from_arrays(_mark_key(off))
        rows = pd.MultiIndex.from_arrays(_mark_key(frames))
        keep = ~rows.isin(marked) | _flag(frames["is_ball"]).to_numpy()
    return frames.loc[keep].reset_index(drop=True)


def _mark_key(rows: pd.DataFrame) -> list[np.ndarray]:
    """The period, frame and player of each row, in one form for any id form of the player and any spelling of a
    missing period or frame (NaN: a mark always has both, so such a row matches no mark)."""
    player = canonical_id_series(rows["player_id"].astype(object)).to_numpy(dtype=object)
    return [float_values(rows["period_id"]), float_values(rows["frame_id"]), player]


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
    """Return the SPADL actions of one match from its typed tables.

    The converter of the provider holds the rules (``convert_to_actions`` of :mod:`silly_kicks.spadl.skillcorner`,
    :mod:`~silly_kicks.spadl.sportec` for DFL, :mod:`~silly_kicks.spadl.gradientsports`,
    :mod:`~silly_kicks.spadl.statsbomb` or :mod:`~silly_kicks.spadl.wyscout`). This function gives it the facts of the
    tables in the form of the provider's file.

    An event that a typed table leaves out (``left_out``) is read from its record where the provider's file gives the
    converter that event: a SkillCorner event with no period or no start time (its possession took place, ADR-141),
    and a DFL or Gradient Sports event whose type, period or id is outside the declared domain.

    Args:
        tables: The tables of :class:`~silly_kicks.ingest.MatchTables`: ``metadata``, ``players``, ``events``,
            ``left_out`` and the provider's event tables. They are not changed. A StatsBomb or Wyscout event of
            ``left_out`` gives no action (ADR-142).
        frames: The frames of the match (:func:`to_frames`). SkillCorner: the ball then gives the time of each restart
            that it shows, and the side of a corner; without them each restart has the mark ``"reception"``, or no
            time. DFL: each action then takes the time of the frame that ELASTIC aligns it to in the frames of
            :func:`on_pitch_view`, with the mark ``"elastic"`` (ADR-147); without them the times are those of the
            events file. Gradient Sports reads no frames: the direction of its actions comes from the direction flag of
            the metadata file, and a null flag reads as "the home team starts on the left". The frames of such a match
            take their direction from the keepers, so there the two can have opposite directions (ADR-148).

    Returns:
        A new DataFrame with the columns and dtypes of the provider's SPADL schema (``SKILLCORNER_SPADL_COLUMNS``,
        ``SPORTEC_SPADL_COLUMNS``, ``GRADIENTSPORTS_SPADL_COLUMNS``, or ``SPADL_COLUMNS`` for StatsBomb and Wyscout),
        except that the ids of Gradient Sports, StatsBomb and Wyscout (``game_id``, ``team_id``, ``player_id`` and the
        four tackle columns of Gradient Sports) are text of dtype ``object``, the id form of the frames (ADR-146). An
        action of a player whom the Wyscout file does not name (``playerId`` 0) has no ``player_id``.

    Raises:
        ValueError: for a provider with no rule here. SkillCorner and DFL: if ``frames`` are not the frames of the
            match. Gradient Sports, StatsBomb and Wyscout: if a typed id and the integer id of the converter are not
            one to one. Gradient Sports: if a player has two teams; if a period has no kickoff event; if an event has
            no event time or lies before the kickoff of its period; if the match has extra-time events and no
            extra-time direction (ADR-010).
        RuntimeError: DFL, if no kickoff event gives the side of the home team, in the first half or in extra time.

    Examples
    --------
    Read the actions of one match, with no tracking file::

        from silly_kicks.bridge import to_actions
        from silly_kicks.ingest.skillcorner import read_skillcorner_match

        match = read_skillcorner_match("match.json", None, events_path="dynamic_events.csv")
        actions = to_actions(match.tables)
    """
    meta = tables["metadata"].to_pylist()[0]
    read = _ACTIONS.get(meta["provider"])
    if read is None:
        raise ValueError(f"to_actions has no rule for the provider {meta['provider']!r}; it reads {sorted(_ACTIONS)}")
    return read(tables, meta, frames)


def to_possession_starts(tables: Mapping[str, pa.Table]) -> pd.DataFrame:
    """The start of each possession of one SkillCorner match. Its row in :func:`to_actions` has the time of its end.

    One row has ``game_id``, ``original_event_id``, ``period_id`` and ``time_seconds`` from the start of the period.
    ``identify_corners(..., possessions=...)`` reads this table for the first touch after a corner.

    Raises:
        ValueError: if the match is of another provider.

    Examples
    --------
    Give each corner its first touch::

        from silly_kicks.bridge import to_possession_starts
        corners = identify_corners(actions, provider="skillcorner", possessions=to_possession_starts(match.tables))
    """
    rows = _skillcorner_possessions(tables, "to_possession_starts")
    names = {"event_id": "original_event_id", "period": "period_id", "start_seconds": "time_seconds"}
    return rows[["game_id", *names]].rename(columns=names)


def to_estimated_corner_kicks(tables: Mapping[str, pa.Table], frames: pd.DataFrame) -> pd.DataFrame:
    """The kick of each SkillCorner corner that the provider's estimate of the ball alone shows (ADR-146).

    A corner whose kick no detected ball of ``frames`` shows is searched again on each ball row, by the same rules.
    :func:`to_actions` holds no such kick; ``identify_corners(..., estimated_kicks=...)`` reads this table. SkillCorner
    codes no kick, so the accuracy is not measured there. On Gradient Sports the rule lies within 0.5 s of the coded
    kick on 74% of 125 corners, and within 1 s on 92% (exploratory).

    Returns:
        ``game_id``, ``original_event_id`` of the corner row, ``period_id`` and ``time_seconds`` of the kick, and
        ``start_y``, the side of the corner in the direction of its team.

    Raises:
        ValueError: if the match is of another provider, or ``frames`` are not the frames of the match.

    Examples
    --------
    Give a corner the kick that only the estimated ball shows::

        from silly_kicks.bridge import to_estimated_corner_kicks
        kicks = to_estimated_corner_kicks(match.tables, frames)
        corners = identify_corners(actions, provider="skillcorner", estimated_kicks=kicks)
    """
    rows, meta = _skillcorner_possessions(tables, "to_estimated_corner_kicks"), tables["metadata"].to_pylist()[0]
    if {canonical_id(g) for g in frames["game_id"].dropna().unique()} != {canonical_id(meta["game_id"])}:
        raise ValueError("to_estimated_corner_kicks: the frames are not those of the match of the tables.")
    restarts = restart_kicks(
        infer_restarts(_skillcorner._places(rows, meta["pitch_length"], meta["pitch_width"])), frames
    )
    corner = restarts["type_id"].isin([spadlconfig.actiontype_id[t] for t in ("corner_crossed", "corner_short")])
    unseen = restarts[corner & restarts["time_source"].ne("kick")]
    estimate = frames[["period_id", "time_seconds", "x", "y", "is_ball", "frame_rate"]].assign(visibility=True)
    found = restart_kicks(unseen, estimate).query("time_source == 'kick'").assign(game_id=str(meta["game_id"]))
    return found[["game_id", "original_event_id", "period_id", "time_seconds", "start_y"]].reset_index(drop=True)


def _skillcorner_possessions(tables: Mapping[str, pa.Table], reader: str) -> pd.DataFrame:
    """The possessions of one SkillCorner match as the converter reads them, with the id of the match."""
    meta = tables["metadata"].to_pylist()[0]
    if meta["provider"] != "skillcorner":
        raise ValueError(f"{reader} has no rule for the provider {meta['provider']!r}; it reads ['skillcorner']")
    rows = _skillcorner._possessions(_skillcorner_events(tables, meta))
    return rows.assign(game_id=str(meta["game_id"])).reset_index(drop=True)


def _skillcorner_events(tables: Mapping[str, pa.Table], meta: Mapping[str, Any]) -> pd.DataFrame:
    """The rows of ``events_skillcorner`` as the converter reads the events file, in the order of the file."""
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
    return rows.sort_values("sequence", ignore_index=True)


def _skillcorner_actions(
    tables: Mapping[str, pa.Table], meta: Mapping[str, Any], frames: pd.DataFrame | None
) -> pd.DataFrame:
    """The SkillCorner actions of one match."""
    result = tables["match_information_skillcorner"].to_pylist()[0]
    team = dict(zip(*tables["players"].select(["player_id", "team_id"]).to_pydict().values(), strict=True))
    own_goals = tables["players_skillcorner"].select(["player_id", "goal", "own_goal"]).to_pylist()
    match = {name: meta[name] for name in ("pitch_length", "pitch_width")} | {"id": meta["game_id"]}
    for side in ("home", "away"):
        match |= {f"{side}_team": {"id": meta[f"{side}_team_id"]}, f"{side}_team_score": result[f"{side}_score"]}
    match["players"] = [p | {"id": p["player_id"], "team_id": team[p["player_id"]]} for p in own_goals]
    actions, _ = _skillcorner.convert_to_actions(_skillcorner_events(tables, meta), match, frames=frames)
    return actions


def _dfl_actions(tables: Mapping[str, pa.Table], meta: Mapping[str, Any], frames: pd.DataFrame | None) -> pd.DataFrame:
    """The DFL actions: each event as the XML parse captures it, through the parse's own rows (ADR-147)."""
    side = {meta["home_team_id"]: "home", meta["away_team_id"]: "away"}
    players = tables["players"].select(["player_id", "team_id"]).to_pydict()
    team = {p: side.get(t, "unknown") for p, t in zip(players["player_id"], players["team_id"], strict=True)}
    info = tables["match_information_dfl"].to_pylist()[0]
    match = _MatchMetadata(
        competition_id=info["competition_id"],
        season_id=info["season_id"],
        home_team_id=meta["home_team_id"],
        away_team_id=meta["away_team_id"],
        pitch_x=meta["pitch_length"],
        pitch_y=meta["pitch_width"],
    )
    snapshots, untyped = _dfl_snapshots(tables)
    game = str(meta["game_id"]).removeprefix("DFL-MAT-")
    rows = _snapshot_rows(snapshots, untyped, f"the typed tables of {game}", team, game, _LOG, match)
    native = shape_events_to_native(_events_bronze(rows))
    actions, _ = _sportec.convert_to_actions(
        native,
        home_team_id="home",  # the bronze `team` holds the label; the frames hold the DFL club id
        home_team_start_left=derive_idsse_home_team_start_left(native, meta["home_team_id"]),
        home_team_start_left_extratime=derive_idsse_home_team_start_left_extratime(native, meta["home_team_id"]),
    )
    actions["team_id"] = (  # the declared dtype: a mapped text column is `str` on pandas 3
        actions["team_id"]
        .map({"home": meta["home_team_id"], "away": meta["away_team_id"]})
        .fillna(actions["team_id"])
        .astype(object)
    )
    # the parse keys the bare DFL MatchId; the frames key the game's id
    actions["game_id"] = pd.Series(meta["game_id"], index=actions.index, dtype=object)
    return actions if frames is None else sync_action_times(actions, on_pitch_view(frames, tables))


def _dfl_snapshots(tables: Mapping[str, pa.Table]) -> tuple[list[_EventSnapshot], int]:
    """The event records in file order as the XML parse captures them, and the count of records with no type element.

    ``events_dfl`` holds the attributes of each event row, and ``left_out`` the records of the events left out for
    their type or id. The XML parse reads those too; it drops an event with no time or no period, as the tables do.
    """
    columns = tables["events_dfl"].to_pydict()
    paths = [path for path in columns if path in _DFL_KIND]
    flags = [path for path in columns if path in _DFL_FLAGS]
    events = tables["events"].select(["sequence", "type"]).to_pydict()
    records = [
        (
            index,
            kind,
            {path: _dfl_text(columns[path][i], _DFL_KIND[path]) for path in paths if columns[path][i] is not None},
            [path for path in flags if columns[path][i]],
        )
        for i, (index, kind) in enumerate(zip(events["sequence"], events["type"], strict=True))
    ]
    left_out = tables["left_out"].to_pylist()
    for row in left_out:
        if row["source"] == _DFL_EVENTS_SOURCE and row["reason"] in ("type_outside_domain", "id_not_integer"):
            record = json.loads(row["record"])
            records.append((row["record_index"], record["type"], record["attributes"], record["bare_elements"]))
    records.sort(key=lambda record: record[0])
    snapshots = [_dfl_snapshot(kind, attributes, bare) for _, kind, attributes, bare in records if kind is not None]
    return snapshots, sum(kind is None for _, kind, _, _ in records)


def _dfl_snapshot(kind: str, attributes: Mapping[str, str], bare: Sequence[str]) -> _EventSnapshot:
    """One event as the XML parse captures it: its attributes, its type element's, and those of each child of it."""
    own: dict[str, str] = {}
    child: dict[str, str] = {}
    nested: dict[str, dict[str, str]] = {}
    for path, text in attributes.items():
        head, name = path.split("@", 1)
        parts = head.split("/")
        if parts == ["Event"]:
            own[name] = text
        elif parts[0] == kind and len(parts) == 1:
            child[name] = text
        elif parts[0] == kind and len(parts) == 2:
            nested.setdefault(parts[1], {})[name] = text
    for path in bare:
        parts = path.split("/")
        if parts[0] == kind and len(parts) == 2:
            nested.setdefault(parts[1], {})
    return _EventSnapshot(attrs=own, tag=kind, child_attrs=child, nested=list(nested.items()))


def _dfl_text(value: object, kind: Kind) -> str:
    """A typed value as the attribute text of the events XML."""
    if kind is Kind.INSTANT:
        return value.isoformat()  # type: ignore[attr-defined]
    if kind is Kind.REAL:
        return repr(float(value))  # type: ignore[arg-type]
    return str(value)


def _gradientsports_actions(
    tables: Mapping[str, pa.Table], meta: Mapping[str, Any], frames: pd.DataFrame | None
) -> pd.DataFrame:
    """The Gradient Sports actions: the rows of ``events_gradientsports`` as the converter reads the flat events."""
    key = ["event_id", "copy_index"]
    ids = tables["events"].select([*key, "sequence", "team_id", "player_id"]).to_pandas()
    rows = tables["events_gradientsports"].to_pandas().merge(ids, on=key, how="left", validate="one_to_one")
    game, possession = rows["event_id"].str.split(":", n=1, expand=True)[0], rows["event_id"].str.split(":", n=1).str[1]
    flat = pd.DataFrame(
        {
            "game_id": meta["game_id"],
            "event_id": game,
            "possession_event_id": possession.replace("", None),
            "team_id": rows["team_id"],
            "player_id": rows["player_id"],
            **{column: _seconds_of(rows[path]) for column, path in _GS_PATHS.items()},
            "sequence": rows["sequence"],
        }
    )
    left_out = tables["left_out"].to_pandas()
    left_out = left_out[left_out["source"].eq(_GS_EVENTS_SOURCE) & left_out["reason"].isin(_GS_FILE_REASONS)]
    if len(left_out):
        records = [json.loads(record) for record in left_out["record"]]
        flat = pd.concat([flat, _gs_flat(records).assign(sequence=left_out["record_index"].to_numpy())])
    flat = flat.sort_values("sequence", kind="stable", ignore_index=True).drop(columns="sequence")
    team = dict(zip(*tables["players"].select(["player_id", "team_id"]).to_pydict().values(), strict=True))
    info = tables["match_information_gradientsports"].to_pylist()[0]
    actions, _ = _gradientsports.convert_to_actions(
        _gs_typed(flat, {int(p): int(t) for p, t in team.items()}),
        home_team_id=int(meta["home_team_id"]),
        home_team_start_left=True if info["home_team_start_left"] is None else bool(info["home_team_start_left"]),
        home_team_start_left_extratime=info["home_team_start_left_extra_time"],
    )
    return _with_typed_ids(actions, tables, meta, _GS_ID_KINDS)


def _statsbomb_actions(
    tables: Mapping[str, pa.Table], meta: Mapping[str, Any], frames: pd.DataFrame | None
) -> pd.DataFrame:
    """The StatsBomb actions: the rows of ``events_statsbomb`` as the converter reads the events file."""
    own = _sb_nested(tables["events_statsbomb"])
    records = []
    for event in sorted(tables["events"].to_pylist(), key=lambda row: row["sequence"]):
        extra = own[event["event_id"], event["copy_index"]]
        away = same_id(event["team_id"], meta["away_team_id"])
        end = _sb_location(event["end_x"], event["end_y"], away)
        if end is not None:  # a third value is the height of a shot: the converter then reads the finer cell
            part = extra.setdefault(_SB_ENDS[event["type"]], {})
            part["end_location"] = [*end, *part.get("end_location", {}).values()]
        records.append(
            {
                "game_id": int(meta["game_id"]),
                "event_id": event["event_id"],
                "period_id": event["period_id"],
                "timestamp": event["timestamp"],
                "team_id": None if event["team_id"] is None else int(event["team_id"]),
                "player_id": None if event["player_id"] is None else int(event["player_id"]),
                "type_name": event["type"],
                "location": _sb_location(event["x"], event["y"], away),
                "extra": extra,
            }
        )
    info = tables["match_information_statsbomb"].to_pylist()[0]
    actions, _ = _statsbomb.convert_to_actions(
        pd.DataFrame(records),
        home_team_id=int(meta["home_team_id"]),
        xy_fidelity_version=info["xy_fidelity_version"],
        shot_fidelity_version=info["shot_fidelity_version"],
    )
    return _with_typed_ids(actions, tables, meta, _EVENT_ID_KINDS)


def _sb_nested(table: pa.Table) -> dict[tuple[str, int], dict[str, Any]]:
    """The fields of each event as the nested record of the file. A location is in the common columns, but for the
    height of a shot. Most fields are null on most events, so the walk is by column over the values that are there."""
    records: list[dict[str, Any]] = [{} for _ in range(table.num_rows)]
    for path in table.drop_columns(["game_id", *_EVENT]).column_names:
        column = table.column(path)
        *parents, leaf = path.split(".")
        for row, value in zip(np.flatnonzero(column.is_valid()), column.drop_null().to_pylist(), strict=True):
            at = records[row]
            for parent in parents:
                at = at.setdefault(parent, {})
            at[leaf] = value
    return dict(zip(zip(*(table.column(key).to_pylist() for key in _EVENT), strict=True), records, strict=True))


def _sb_location(x: float | None, y: float | None, away: bool) -> list[float] | None:
    """A typed position as the file gives it: the grid of 120 x 80, ``y`` down, the acting team to the right.

    The way back is rounded. A match file that states no fidelity leaves it to the converter, and the converter reads
    it from whole numbers.
    """
    if x is None or y is None:
        return None
    x, y = (-x, -y) if away else (x, y)
    return [
        round((x / spadlconfig.field_length + 0.5) * SB_FIELD_LENGTH, 6),
        round((0.5 - y / spadlconfig.field_width) * SB_FIELD_WIDTH, 6),
    ]


def _wyscout_actions(
    tables: Mapping[str, pa.Table], meta: Mapping[str, Any], frames: pd.DataFrame | None
) -> pd.DataFrame:
    """The Wyscout actions: the rows of ``events_wyscout`` as the converter reads the events file."""
    facts = tables["events"].select([*_EVENT, *_WY_FACTS]).to_pandas()
    rows = facts.merge(tables["events_wyscout"].to_pandas(), on=_EVENT, validate="one_to_one")
    rows = rows.sort_values("sequence", ignore_index=True)
    tags: dict[tuple[str, int], list[dict[str, int]]] = {}
    for tag in tables["events_wyscout_tags"].to_pylist():
        tags.setdefault((tag["event_id"], tag["copy_index"]), []).append({"id": int(tag["tag_id"])})
    turned = np.where(ids_match(rows["team_id"], meta["away_team_id"]), -1.0, 1.0)
    places = [_wy_places(rows, side, turned) for side in ("start", "end")]
    flat = pd.DataFrame(
        {
            "game_id": int(meta["game_id"]),
            "event_id": rows["event_id"].astype("int64"),
            "period_id": rows["period_id"],
            "milliseconds": (rows["timestamp"] / pd.Timedelta(milliseconds=1)).round().astype("int64"),
            "team_id": rows["team_id"].astype("int64"),
            "player_id": pd.to_numeric(rows["player_id"]).fillna(0).astype("int64"),  # the file's own word for none
            "type_id": pd.to_numeric(rows["eventId"]),
            "subtype_id": pd.to_numeric(rows["subEventId"]),
            "positions": [[place for place in pair if place is not None] for pair in zip(*places, strict=True)],
            "tags": [tags.get(event, []) for event in zip(rows["event_id"], rows["copy_index"], strict=True)],
        }
    )
    actions, _ = _wyscout.convert_to_actions(flat, int(meta["home_team_id"]))
    actions["player_id"] = actions["player_id"].astype("Int64").mask(actions["player_id"].eq(0))
    return _with_typed_ids(actions, tables, meta, _EVENT_ID_KINDS)


def _wy_places(rows: pd.DataFrame, side: str, turned: np.ndarray) -> list[dict[str, float] | None]:
    """The start or the end of each event in the percent of the file: the given numbers of a placeholder slot, else
    the typed position, the acting team to the right."""
    prefix = "" if side == "start" else "end_"
    x = (rows[f"{prefix}x"] * turned / spadlconfig.field_length + 0.5) * 100
    y = (0.5 - rows[f"{prefix}y"] * turned / spadlconfig.field_width) * 100
    x, y = (rows[f"given_{side}_{axis}"].fillna(way.round(6)) for axis, way in (("x", x), ("y", y)))
    return [None if pd.isna(a) else {"x": a, "y": b} for a, b in zip(x, y, strict=True)]


def _with_typed_ids(
    actions: pd.DataFrame, tables: Mapping[str, pa.Table], meta: Mapping[str, Any], kinds: Mapping[str, str]
) -> pd.DataFrame:
    """The actions with the ids of the typed tables in place of the converter's integers (id form 1, ADR-146).

    The converter keeps its integer contract for its direct callers. The actions of the bridge carry the ids of its
    frames, so one match has one id form. A missing id stays missing (``NaN``, as in the DFL actions).

    Raises:
        ValueError: if two typed ids of one kind are one integer, or if an action holds an integer with no typed id.
    """
    events = tables["events"].select(["team_id", "player_id"]).to_pydict()
    players = tables["players"].select(["team_id", "player_id"]).to_pydict()
    typed = {
        "team": _typed_id_map(
            "team", [*tables["teams"].column("team_id").to_pylist(), *players["team_id"], *events["team_id"]]
        ),
        "player": _typed_id_map("player", [*players["player_id"], *events["player_id"]]),
    }
    actions["game_id"] = pd.Series(meta["game_id"], index=actions.index, dtype=object)  # an array is `str` on pandas 3
    for column, kind in kinds.items():
        values = actions[column]
        unknown = sorted(set(values.dropna().astype("int64")) - typed[kind].keys())
        if unknown:
            raise ValueError(f"to_actions: {column} holds {kind} ids with no typed id: {unknown[:5]}")
        typed_ids = values.astype(object).map(typed[kind]).to_numpy(dtype=object)
        actions[column] = pd.Series(typed_ids, index=actions.index, dtype=object)  # an array is `str` on pandas 3
    return actions


def _typed_id_map(kind: str, texts: Sequence[str | None]) -> dict[int, str]:
    """The typed id of each integer id of one kind; a typed id that is no integer reaches no action of the converter."""
    typed: dict[int, str] = {}
    for text in dict.fromkeys(text for text in texts if text is not None):
        try:
            number = int(text)
        except ValueError:
            continue
        if typed.setdefault(number, text) != text:
            raise ValueError(f"to_actions: the {kind} ids {typed[number]!r} and {text!r} are one integer, {number}")
    return typed


def _seconds_of(values: pd.Series) -> pd.Series:
    """A duration column in the seconds of the file."""
    return values.dt.total_seconds() if values.dtype.kind == "m" else values


def _gs_flat(records: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """The flat events of Gradient Sports event records, as the provider's events file gives them."""
    return pd.DataFrame(
        [
            {
                "game_id": record["gameId"],
                "event_id": record["gameEventId"],
                "possession_event_id": record.get("possessionEventId"),
                "team_id": _gs_field(record, "gameEvents.teamId"),
                "player_id": _gs_field(record, "gameEvents.playerId"),
                **{column: _gs_field(record, path) for column, path in _GS_PATHS.items()},
            }
            for record in records
        ]
    )


def _gs_field(record: Mapping[str, Any], path: str) -> Any:
    """The value at a field path of an event record; ``ball[].x`` reads the first ball."""
    value: Any = record
    for name in path.split("."):
        value = (value.get(name[:-2]) or [{}])[0] if name.endswith("[]") else value.get(name)
        if value is None:
            return None
    return value


def _gs_typed(flat: pd.DataFrame, team: Mapping[int, int]) -> pd.DataFrame:
    """The flat events with the dtypes that the converter reads, and the team of each challenger and winner."""
    out = flat.copy()
    for column, source in (
        ("challenger_team_id", "challenger_player_id"),
        ("challenge_winner_team_id", "challenge_winner_player_id"),
    ):
        out[column] = out[source].map(lambda p: pd.NA if p is None or pd.isna(p) else team.get(int(p), pd.NA))
    for column in _GS_NULLABLE_IDS:
        out[column] = pd.to_numeric(out[column]).astype("Int64")
    for column in ("game_id", "event_id", "period_id"):
        out[column] = pd.to_numeric(out[column]).astype("int64")
    for column in ("time_seconds", "start_time", "event_time", "ball_x", "ball_y"):
        out[column] = out[column].astype("float64")
    return out


_ACTIONS = {
    "dfl": _dfl_actions,
    "gradientsports": _gradientsports_actions,
    "skillcorner": _skillcorner_actions,
    "statsbomb": _statsbomb_actions,
    "wyscout": _wyscout_actions,
}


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


def _pitch_coordinate(centred: pd.Series, size: float, target: float, turned: np.ndarray) -> np.ndarray:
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
    """The frames of the 360 records."""
    seen = tables["freeze_frames_statsbomb"].select([*_EVENT, "x", "y", "teammate", "actor", "keeper"]).to_pandas()
    shown = tables["three_sixty_frames_statsbomb"].select([*_EVENT, "direction_team_id"]).to_pandas()
    return _event_frames(tables, meta, seen, shown)


def to_shot_frames(tables: Mapping[str, pa.Table]) -> pd.DataFrame:
    """Return the frames of the shots of a StatsBomb match, from the freeze frame that its events file gives a shot.

    The rows are those of :func:`to_frames` for a StatsBomb match. The list of a shot does not hold the shooter, so
    ``is_actor`` is false in each row.

    Args:
        tables: The tables of :class:`~silly_kicks.ingest.MatchTables`. They are not changed.

    Returns:
        A new DataFrame with one frame for each shot that has a freeze frame.

    Raises:
        ValueError: for a provider other than StatsBomb.

    Examples
    --------
    Give each shot of a match an xG from the players around it::

        from silly_kicks.bridge import to_actions, to_shot_frames
        from silly_kicks.xg import add_xg

        actions = add_xg(to_actions(match.tables), to_shot_frames(match.tables), model=model)
    """
    meta = tables["metadata"].to_pylist()[0]
    if meta["provider"] != "statsbomb":
        raise ValueError(f"to_shot_frames reads the shots of StatsBomb, not of {meta['provider']!r}")
    columns = [*_EVENT, "x", "y", "teammate", "position.name"]
    seen = tables["shot_freeze_frame_players_statsbomb"].select(columns).to_pandas()
    seen = seen.assign(actor=False, keeper=seen["position.name"].eq("Goalkeeper"))
    shown = tables["events"].select([*_EVENT, "team_id"]).to_pandas().rename(columns={"team_id": "direction_team_id"})
    given = tables["match_information_statsbomb"].to_pylist()[0]["shot_fidelity_version"]
    if given is None:  # as the converter does it: a place between two whole cells shows the finer cell
        cells = seen["x"].to_numpy(dtype=float) * SB_FIELD_LENGTH / spadlconfig.field_length
        given = 1 if np.isclose(cells, np.round(cells), atol=1e-3).all() else 2
    return _event_frames(tables, meta, seen.drop(columns="position.name"), shown, given)


def _event_frames(
    tables: Mapping[str, pa.Table],
    meta: Mapping[str, Any],
    seen: pd.DataFrame,
    shown: pd.DataFrame,
    fidelity: int | None = None,
) -> pd.DataFrame:
    """One frame for each event with ``seen`` players. The ball is at the start of the event. A player with no known
    team or place is no row."""
    events = tables["events"].select([*_EVENT, "sequence", "period_id", "timestamp", "team_id", "x", "y"]).to_pandas()
    rows = seen.dropna(subset=["x", "teammate"]).merge(events.drop(columns=["x", "y"]), on=_EVENT)
    rows = rows.merge(shown, on=_EVENT)
    ball = events[events["sequence"].isin(rows["sequence"])].assign(keeper=False, actor=False)
    rows = pd.concat([rows, ball.assign(direction_team_id=ball["team_id"])], ignore_index=True)
    is_ball = rows["teammate"].isna().to_numpy()
    own = rows["team_id"].eq(meta["home_team_id"]).to_numpy()
    home = own == rows["teammate"].eq(True).to_numpy()
    x, y = _cell_centres(rows, tables, meta, fidelity)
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
    rows: pd.DataFrame, tables: Mapping[str, pa.Table], meta: Mapping[str, Any], fidelity: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """The ``x`` and ``y`` of ``rows`` on the pitch. A StatsBomb place names a cell, counted in the direction of
    ``direction_team_id``. The actions take its centre (``sb_xy_to_spadl``), so the frames do the same. A match file
    that states no fidelity has whole cells here; no file of a match with 360 records is known to be one."""
    given = fidelity or tables["match_information_statsbomb"].to_pylist()[0]["xy_fidelity_version"]
    half = np.where(rows["direction_team_id"].eq(meta["home_team_id"]), 1, -1) * cell_side(given or 1) / 2
    x = rows["x"].to_numpy(dtype=float) + spadlconfig.field_length * (1 / 2 - half / SB_FIELD_LENGTH)
    y = rows["y"].to_numpy(dtype=float) + spadlconfig.field_width * (1 / 2 + half / SB_FIELD_WIDTH)
    return x, y
