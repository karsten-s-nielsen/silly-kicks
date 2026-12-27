"""DFL / Sportec parse+shape port for the EVENTS --- bytes -> bronze -> silly-kicks converter input.

The tracking frames of a DFL match do not come from here: ``read_dfl_match`` reads the position file, and
``silly_kicks.bridge.to_frames`` makes the frames (ADR-145).

ADR-031 (T3). This module **originated** as a verbatim lift of the luxury-lakehouse
DFL/Sportec parser at commit ``0efac60`` (see ``tests/datasets/sportec/idsse_slice/SOURCE_SHA``).
**silly-kicks now OWNS this parser outright:** the lakehouse's ADR-055 delete-and-depend removed
its own copy and depends on this port, so there is no longer a live upstream to diverge from or
re-lift. ``0efac60`` is therefore the historical origin, not a maintained mirror; the committed DFL
**golden** (``tests/providers/sportec/test_parse_port_parity.py``, byte-identical vs the frozen
lakehouse output) is the parity authority. silly-kicks-local optimizations that keep that golden
green are sanctioned. See ``docs/superpowers/specs/2026-06-16-dfl-parse-port-design.md``.

Provenance of the lifted bodies (luxury-lakehouse @ 0efac60):

* Parse layer --- ``src/ingestion/idsse.py``: ``_SECTION_TO_PERIOD``,
  ``_to_snake_case`` + the event prefix maps, ``_parse_teams``, ``_MatchMetadata`` +
  ``_parse_match_metadata``, ``_parse_float_or_none``,
  ``_build_event_row``, ``_scan_kickoff_times`` / ``_derive_period_from_kickoffs``,
  ``_parse_events_xml``.
* ``idsse_native_match_id`` --- ``src/shared/identifiers.py``.
* ``finalize_bronze_df`` --- ``src/ingestion/utils.py``.
* ``_IDSSE_EVENTS_BRONZE_COLS`` --- **materialised** from the lakehouse's
  ``_compute_idsse_events_bronze_cols()`` (which derives it from
  ``ingestion._dfl_event_schema``) rather than lifting that derivation; pinned as a
  literal here. Re-pin via the SOURCE_SHA file.
* Shape layer --- ``adapt_idsse_events_for_silly_kicks`` + ``derive_idsse_home_team_start_left`` /
  ``...extratime`` (``src/ingestion/spadl_adapter.py``).

The bodies are lifted byte-for-byte; the ONLY adaptations are (a) the lakehouse
``logger`` argument defaults to this module's logger, (b) the two cross-module helpers
above are inlined, (c) the events bronze-column set is materialised, and (d) the
silly-kicks-local hardening helper marked ``LOCAL HARDENING`` below
(:func:`_resolve_period_column`), which closes a *silent-degradation* path in the lifted bodies.
Adaptation (d) is output-neutral on valid input, so the golden parity gate stays the authority. (There is no
live upstream to re-pin from -- see the ownership note above; these are now silly-kicks-owned.) The parse
layer is faithful ``bytes -> RAW bronze``. The Phase-2.1 golden parity test
(``tests/providers/sportec/test_parse_port_parity.py``) guards the lift.
"""

from __future__ import annotations

import logging
import math
import re
import xml.etree.ElementTree as ET  # nosemgrep: use-defused-xml -- trusted local DFL XML files, not untrusted input
from collections.abc import Iterable
from dataclasses import dataclass

import pandas as pd

from silly_kicks.id_compat import ids_equal

from ._dfl_tables import (
    _EVENT_TYPE_PREFIX,
    _NESTED_PREFIX_MAP,
    _SECTION_TO_PERIOD,  # noqa: F401 -- the lakehouse reads it here (docs/PRIVATE_CONSUMERS.md)
    _to_snake_case,
)
from ._event_derivation import (
    _collect_kickoffs,
    _dfl_actor_rule,
    _parse_event_time,
    _period_outcome,
    _second_half_unseen,
    _timestamp_seconds,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lifted helper: idsse_native_match_id (luxury-lakehouse src/shared/identifiers.py)
# ---------------------------------------------------------------------------
_IDSSE_MATCH_ID_PATTERN = re.compile(r"^[A-Z0-9]+$")


def idsse_native_match_id(raw_dfl_match_id: str) -> str:
    """Canonical IDSSE native match id --- bare DFL MatchId (e.g. ``J03WMX``).

    Lifted verbatim from luxury-lakehouse ``src/shared/identifiers.py`` @ 0efac60.
    """
    if not _IDSSE_MATCH_ID_PATTERN.match(raw_dfl_match_id):
        raise ValueError(f"invalid IDSSE match id: {raw_dfl_match_id!r} (expected bare DFL MatchId like 'J03WMX')")
    return raw_dfl_match_id


# ---------------------------------------------------------------------------
# Lifted helper: finalize_bronze_df (luxury-lakehouse src/ingestion/utils.py)
# ---------------------------------------------------------------------------
def finalize_bronze_df(
    df: pd.DataFrame,
    expected_cols: Iterable[str],
    dtype_overrides: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Add any missing ``expected_cols`` as typed all-NA columns + cast all-null object
    columns to an explicit nullable dtype.

    Lifted verbatim from luxury-lakehouse ``src/ingestion/utils.py`` @ 0efac60 (the
    pandas->Arrow->Spark NullType-drop guard; pure pandas, no spark).
    """
    overrides = dtype_overrides or {}
    n_rows = len(df)

    for col in expected_cols:
        if col not in df.columns:
            target = overrides.get(col, "string")
            df[col] = pd.array([None] * n_rows, dtype=target)  # type: ignore[call-overload]

    for col in list(df.columns):
        if df[col].dtype == object and df[col].isna().all():
            target = overrides.get(col, "string")
            df[col] = df[col].astype(target)  # type: ignore[call-overload]

    return df


# --- lifted: idsse.py L188-213 (luxury-lakehouse @ 0efac60) ---
# Raw DFL <Event>-level XML attribute names → bronze column names.
# Thirteen DFL attributes map to thirteen bronze columns. ``match_id`` on the
# row (derived: ``idsse_{match_id}``) is DISTINCT from ``match_id_raw`` (the
# DFL-MAT-* identifier captured here) — both land in bronze per
# bronze-completeness.
_EVENT_LEVEL_ATTR_MAP: dict[str, str] = {
    "MatchId": "match_id_raw",
    "EventId": "event_id",
    "EventTime": "event_time",
    "StartFrame": "start_frame",
    "EndFrame": "end_frame",
    "CalculatedFrame": "calculated_frame",
    "CalculatedTimestamp": "calculated_timestamp",
    "X-Position": "x",
    "Y-Position": "y",
    "X-Source-Position": "x_source_position",
    "Y-Source-Position": "y_source_position",
    "X-PositionFromTracking": "x_position_from_tracking",
    "Y-PositionFromTracking": "y_position_from_tracking",
}

# Event-level bronze cols that must be cast float / int (vs. pass-through string).
_EVENT_LEVEL_FLOAT_COLS: frozenset[str] = frozenset(
    {"x", "y", "x_source_position", "y_source_position", "x_position_from_tracking", "y_position_from_tracking"},
)
_EVENT_LEVEL_INT_COLS: frozenset[str] = frozenset({"start_frame", "end_frame", "calculated_frame"})

# Shot-outcome nested tag name → disambiguator value emitted on
# ``shot_outcome_type`` when a ShotAtGoal event has one of these nested.
_SHOT_OUTCOME_NAMES: dict[str, str] = {
    "SuccessfulShot": "successful",
    "SavedShot": "saved",
    "ShotWide": "wide",
    "ShotWoodWork": "woodwork",
    "BlockedShot": "blocked",
    "OtherShot": "other",
}


# --- lifted: idsse.py L437-482 (luxury-lakehouse @ 0efac60) ---
def _parse_teams(info_path: str) -> tuple[str, str, dict[str, str], set[str]]:
    """Parse match info XML to get home/away team IDs, player-to-team mapping, and GK IDs.

    Args:
        info_path: Path to match info XML file.

    Returns:
        Tuple of (home_team_id, away_team_id, {person_id: "home"|"away"}, gk_player_ids).
        ``gk_player_ids`` contains PersonIds of players with ``PlayingPosition="TW"``
        (DFL standard for Torwart/goalkeeper).

    Note:
        The per-row DFL ``TeamId`` that lands in bronze is NOT sourced from
        this mapping — it is taken directly from the enclosing FrameSet's
        ``TeamId`` attribute during position parsing, which is always
        available and avoids an extra map plumb-through.
    """
    tree = ET.parse(info_path)  # noqa: S314  # nosemgrep: use-defused-xml-parse
    root = tree.getroot()

    home_team_id = ""
    away_team_id = ""
    player_team_map: dict[str, str] = {}
    gk_player_ids: set[str] = set()

    for team_el in root.iter("Team"):
        team_id = team_el.get("TeamId", "")
        role = team_el.get("Role", "")

        if role == "home":
            home_team_id = team_id
            team_label = "home"
        elif role == "guest":
            away_team_id = team_id
            team_label = "away"
        else:
            continue

        for player_el in team_el.iter("Player"):
            person_id = player_el.get("PersonId", "")
            if person_id:
                player_team_map[person_id] = team_label
                if player_el.get("PlayingPosition") == "TW":
                    gk_player_ids.add(person_id)

    return home_team_id, away_team_id, player_team_map, gk_player_ids


# --- lifted: idsse.py L485-581 (luxury-lakehouse @ 0efac60) ---
@dataclass(frozen=True)
class _MatchMetadata:
    """Match-level metadata sourced from the DFL ``<General>`` and
    ``<Environment>`` elements in the matchinformation XML.

    PR-LL2 Path B: previously the SPADL/VAEP pipeline had no way to access
    the per-match competition / season / pitch dimensions because none of
    these landed in ``bronze.idsse_events``. This dataclass + parser
    surface them so the bronze writer can populate the LL2-added columns
    (``competition_native_id``, ``season_native_id``,
    ``home_team_id_native``, ``away_team_id_native``).
    """

    competition_id: str
    """DFL CompetitionId, e.g. ``DFL-COM-000001``. Format ``DFL-COM-XXXXXX``."""

    season_id: str
    """DFL SeasonId, e.g. ``DFL-SEA-0001K6``. Format ``DFL-SEA-XXXXXX``."""

    home_team_id: str
    """DFL HomeTeamId, e.g. ``DFL-CLU-000008``. Format ``DFL-CLU-XXXXXX``."""

    away_team_id: str
    """DFL GuestTeamId (DFL spec calls the away team "guest")."""

    pitch_x: float | None
    """Pitch length in meters (e.g. 105.0). NULL if absent from XML."""

    pitch_y: float | None
    """Pitch width in meters (e.g. 68.0). NULL if absent from XML."""


def _parse_match_metadata(info_path: str) -> _MatchMetadata:
    """Parse the ``<General>`` + ``<Environment>`` elements of a DFL
    matchinformation XML, returning competition / season / pitch metadata.

    DFL spec, ``DFL_02_01_matchinformation_*.xml`` shape::

        <PutDataRequest>
          <MatchInformation>
            <General CompetitionId="DFL-COM-000001"
                     SeasonId="DFL-SEA-0001K6"
                     HomeTeamId="DFL-CLU-000008"
                     GuestTeamId="DFL-CLU-00000G"
                     ... />
            <Environment PitchX="105.00" PitchY="68.00" ... />
            <Teams>...</Teams>
            ...

    Args:
        info_path: Filesystem path (or UC Volume path) to the matchinformation XML.

    Returns:
        Populated ``_MatchMetadata``. Empty strings for any missing IDs
        (callers tolerate empty home_team_id today; we surface that as
        empty string rather than raising so a malformed XML doesn't kill
        the whole batch).
    """
    tree = ET.parse(info_path)  # noqa: S314  # nosemgrep: use-defused-xml-parse
    root = tree.getroot()

    general = root.find(".//General")
    environment = root.find(".//Environment")

    competition_id = general.get("CompetitionId", "") if general is not None else ""
    season_id = general.get("SeasonId", "") if general is not None else ""
    home_team_id = general.get("HomeTeamId", "") if general is not None else ""
    away_team_id = general.get("GuestTeamId", "") if general is not None else ""

    pitch_x: float | None = None
    pitch_y: float | None = None
    if environment is not None:
        pitch_x = _parse_float_or_none(environment.get("PitchX", ""))
        pitch_y = _parse_float_or_none(environment.get("PitchY", ""))

    return _MatchMetadata(
        competition_id=competition_id,
        season_id=season_id,
        home_team_id=home_team_id,
        away_team_id=away_team_id,
        pitch_x=pitch_x,
        pitch_y=pitch_y,
    )


# Sentinel used by ``_parse_events_xml`` / ``_build_event_row`` when callers
# don't have a real matchinformation XML available (e.g. unit tests with
# synthetic event XML, no companion matchinfo). Production ingestion always
# passes a populated metadata via ``_parse_match_metadata``.
_EMPTY_MATCH_METADATA: _MatchMetadata = _MatchMetadata(
    competition_id="",
    season_id="",
    home_team_id="",
    away_team_id="",
    pitch_x=None,
    pitch_y=None,
)


# --- lifted: idsse.py L595-617 (luxury-lakehouse @ 0efac60) ---
def _parse_float_or_none(raw: str) -> float | None:
    """Parse an XML attribute into a float, returning None on empty/NaN."""
    if not raw:
        return None
    try:
        value = float(raw)
    except (ValueError, TypeError):
        return None
    if math.isnan(value):
        return None
    return round(value, 4)


@dataclass(frozen=True)
class _EventSnapshot:
    """One DFL ``<Event>`` captured during the single XML pass (spec 2026-11-08 tracking-batch W8.5): its attributes,
    its first child's tag and attributes, and the first child's children, so the element can be cleared at once. The
    children of a nested ``ShotAtGoal`` (the outcome of a penalty or a direct free kick) stand in ``nested`` too."""

    attrs: dict[str, str]
    tag: str
    child_attrs: dict[str, str]
    nested: list[tuple[str, dict[str, str]]]

    def actor_attrs(self) -> dict[str, str]:
        """The attributes the actor rule reads: for a KickOff the FIRST nested ``Play`` whenever one exists (even
        without a ``Player``), else the KickOff itself; for every other type the first child."""
        if self.tag == "KickOff":
            for nested_tag, nested_attrs in self.nested:
                if nested_tag == "Play":
                    return nested_attrs
        return self.child_attrs


# --- lifted: idsse.py L1147-1268 (luxury-lakehouse @ 0efac60) ---
def _build_event_row(
    snap: _EventSnapshot,
    canonical_match_id: str,
    current_period: int,
    timestamp_seconds: float,
    player_team_map: dict[str, str],
    metadata: _MatchMetadata = _EMPTY_MATCH_METADATA,
) -> dict[str, object]:
    """Build one bronze row from a DFL <Event> snapshot.

    Per the bronze-completeness principle, this extracts EVERY XML attribute
    on the Event + first-child + nested-child elements into a prefixed
    bronze column. Type-casts event-level cols that downstream analysis
    treats as numeric (x/y coords, frame numbers). Returns the full row
    dict; callers need not pre-populate any columns.

    Args:
        ...
        current_period, timestamp_seconds: from the shared period rule
            (``_event_derivation``; spec 2026-11-08 tracking-batch W8.1).
        metadata: Match-level metadata from ``_parse_match_metadata``.
            PR-LL2 Path B: lifts ``competition_native_id`` /
            ``season_native_id`` / ``home_team_id_native`` /
            ``away_team_id_native`` onto every row. ``team_id_native`` is
            derived per-row from the ``team`` label.
    """
    event_type = snap.tag
    row: dict[str, object] = {
        "match_id": canonical_match_id,
        "event_type": event_type,
        "period": current_period,
        "player_id": "",
        "team": "unknown",
        # PR-LL2: match-level metadata (same value for every row of a match).
        "competition_native_id": metadata.competition_id,
        "season_native_id": metadata.season_id,
        "home_team_id_native": metadata.home_team_id,
        "away_team_id_native": metadata.away_team_id,
        # team_id_native filled below after `team` label resolves.
    }

    # --- Event-level attrs → bronze cols via EVENT_LEVEL_ATTR_MAP ---
    for dfl_attr, bronze_col in _EVENT_LEVEL_ATTR_MAP.items():
        raw_val = snap.attrs.get(dfl_attr)
        if raw_val is None or raw_val == "":
            row[bronze_col] = None
            continue
        if bronze_col in _EVENT_LEVEL_FLOAT_COLS:
            try:
                fv = float(raw_val)
            except (ValueError, TypeError):
                row[bronze_col] = None
                continue
            row[bronze_col] = round(fv, 4) if not math.isnan(fv) else None
        elif bronze_col in _EVENT_LEVEL_INT_COLS:
            try:
                row[bronze_col] = int(raw_val)
            except (ValueError, TypeError):
                row[bronze_col] = None
        else:
            row[bronze_col] = raw_val

    # --- timestamp_seconds: period-relative, from the shared period rule ---
    row["timestamp_seconds"] = timestamp_seconds

    # --- Primary player_id + team label (the shared actor rule; KickOff reads its first nested Play) ---
    row["player_id"] = _dfl_actor_rule(event_type, snap.actor_attrs())
    pid_val = row["player_id"]
    if isinstance(pid_val, str) and pid_val:
        row["team"] = player_team_map.get(pid_val, "unknown")

    # PR-LL2: derive `team_id_native` (DFL CLU id of the acting team) from
    # the resolved home/away label. NULL when team is unknown.
    team_label = row["team"]
    if team_label == "home":
        row["team_id_native"] = metadata.home_team_id
    elif team_label == "away":
        row["team_id_native"] = metadata.away_team_id
    else:
        row["team_id_native"] = None

    # --- First-child attrs → {prefix}_{snake(attr)} bronze cols ---
    prefix = _EVENT_TYPE_PREFIX.get(event_type)
    if prefix is not None:
        for attr_name, attr_val in snap.child_attrs.items():
            row[f"{prefix}_{_to_snake_case(attr_name)}"] = attr_val

    # --- Nested children attrs → {nested_prefix}_{snake(attr)} bronze cols (a later Play overwrites an earlier) ---
    for nested_tag, nested_attrs in snap.nested:
        nested_prefix = _NESTED_PREFIX_MAP.get(nested_tag)
        if nested_prefix is None:
            continue
        for attr_name, attr_val in nested_attrs.items():
            row[f"{nested_prefix}_{_to_snake_case(attr_name)}"] = attr_val
        # Disambiguator for the six mutually-exclusive outcome tags of a ShotAtGoal, the event's own or a nested one.
        if nested_tag in _SHOT_OUTCOME_NAMES:
            row["shot_outcome_type"] = _SHOT_OUTCOME_NAMES[nested_tag]

    return row


# --- lifted: idsse.py L1356-1469 (luxury-lakehouse @ 0efac60); single XML pass since 2026-11 (W8.5) ---
def _parse_events_xml(
    event_path: str,
    player_team_map: dict[str, str],
    match_id: str,
    logger: logging.Logger,
    metadata: _MatchMetadata = _EMPTY_MATCH_METADATA,
) -> list[dict[str, object]]:
    """Parse DFL event XML (DFL_03_02 series) into bronze-completeness row dicts.

    ONE XML pass (spec 2026-11-08 tracking-batch W8.5) snapshots every ``<Event>``; the periods then come from the
    shared period rule (``_event_derivation``, the same code path as ``derive_dfl_event_periods``) and the actors
    from the shared actor rule. The rule is the ADR-018 / Bug #6 one: an event's period is derived from its
    ``event_time`` against the KickOff times, NOT from stream order -- DFL XML emits secondary blocks
    (BallClaiming, RefereeBall, etc.) AFTER the secondHalf KickOff with first-half event_times.

    Each ``<Event>`` in the DFL XML has exactly one first-child element
    whose tag name determines the event type (``Play``, ``ShotAtGoal``,
    ``TacklingGame``, etc.). This parser extracts:

    - **Event-level attrs (13)**: renamed to bronze cols via
      ``_EVENT_LEVEL_ATTR_MAP``.
    - **First-child attrs**: prefixed per ``_EVENT_TYPE_PREFIX`` + snake_cased.
    - **Nested-child attrs**: prefixed per ``_NESTED_PREFIX_MAP`` + snake_cased.
      Six shot-outcome tags share ``shot_outcome_*`` columns with
      ``shot_outcome_type`` as the disambiguator.
    - **Derived cols**: ``match_id`` (canonical bare DFL MatchId per
      ``shared.identifiers.idsse_native_match_id``), ``event_type``,
      ``period`` and ``timestamp_seconds`` (the period rule),
      ``player_id`` (primary actor via ``_PLAYER_ATTR_ORDER``), ``team``
      (``home``/``away``/``unknown`` via ``player_team_map``).

    Rows are dropped, and counted in the log: an Event with no first child, an event before every KickOff
    (pre-match warmup; INFO), and an event whose time is missing, unparseable, or incomparable with the kickoffs
    (WARNING). No KickOff at all returns no rows.

    Coordinate system: DFL pitch-origin meters (x 0-105, y 0-68). Staging
    transforms to the shared 120x80 system.
    """
    snapshots: list[_EventSnapshot] = []
    n_no_first_child = 0
    for _ev, elem in ET.iterparse(event_path, events=("end",)):  # noqa: S314
        if elem.tag != "Event":
            if elem.tag == "PutDataRequest":
                elem.clear()
            continue
        first_child: ET.Element | None = None
        for child in elem:
            first_child = child
            break
        if first_child is None:
            n_no_first_child += 1
            elem.clear()
            continue
        snapshots.append(
            _EventSnapshot(
                attrs=dict(elem.attrib),
                tag=first_child.tag,
                child_attrs=dict(first_child.attrib),
                nested=[
                    (e.tag, dict(e.attrib)) for c in first_child for e in (c, *(c if c.tag == "ShotAtGoal" else ()))
                ],
            )
        )
        elem.clear()
    return _snapshot_rows(snapshots, n_no_first_child, event_path, player_team_map, match_id, logger, metadata)


def _snapshot_rows(
    snapshots: list[_EventSnapshot],
    n_no_first_child: int,
    event_path: str,
    player_team_map: dict[str, str],
    match_id: str,
    logger: logging.Logger,
    metadata: _MatchMetadata = _EMPTY_MATCH_METADATA,
) -> list[dict[str, object]]:
    """The bronze rows of the event snapshots: the period rule, the drops and :func:`_build_event_row`. The events
    XML and the typed tables (:func:`silly_kicks.bridge.to_actions`) both give their events here (ADR-147)."""
    canonical_match_id = idsse_native_match_id(match_id)
    times = [_parse_event_time(snap.attrs.get("EventTime", "")) for snap in snapshots]
    kickoffs, _skipped, unrecognized, n_restart = _collect_kickoffs(
        [snap.tag for snap in snapshots], [snap.child_attrs.get("GameSection", "") for snap in snapshots], times
    )
    for section in unrecognized:  # a section-less restart after a period start is routine and not logged
        logger.warning("Unrecognized GameSection %r in %s — skipping KickOff event", section, event_path)
    if _second_half_unseen(kickoffs, n_restart):
        logger.warning(
            "No recognised secondHalf KickOff in %s, but %d section-less KickOff(s): one may be the second-half "
            "start without its GameSection",
            event_path,
            n_restart,
        )
    if not kickoffs:
        logger.warning("No KickOff events found in %s — skipping match", event_path)
        return []

    rows: list[dict[str, object]] = []
    dropped = {"unparseable": 0, "incomparable": 0, "pre_kickoff": 0}
    for snap, t in zip(snapshots, times, strict=True):
        period, start, outcome = _period_outcome(t, kickoffs)
        if outcome != "ok":
            dropped[outcome] += 1
            continue
        rows.append(
            _build_event_row(
                snap,
                canonical_match_id,
                period,  # type: ignore[arg-type]
                _timestamp_seconds(t, start),  # type: ignore[arg-type]
                player_team_map,
                metadata,
            )
        )

    if dropped["pre_kickoff"]:
        logger.info("Dropped %d pre-kickoff event(s) in %s", dropped["pre_kickoff"], event_path)
    if dropped["unparseable"] or dropped["incomparable"] or n_no_first_child:
        logger.warning(
            "Dropped events in %s: %d with an unparseable or missing time, %d with a time incomparable with the "
            "kickoffs, %d with no first child",
            event_path,
            dropped["unparseable"],
            dropped["incomparable"],
            n_no_first_child,
        )
    logger.info("Parsed %d events for IDSSE match %s", len(rows), match_id)
    return rows


# --- lifted: spadl_adapter.py L251-349 (luxury-lakehouse @ 0efac60) ---
def adapt_idsse_events_for_silly_kicks(events_pdf: pd.DataFrame) -> pd.DataFrame:
    """Convert bronze ``idsse_events`` rows to silly-kicks 1.7.0 sportec input.

    Near-identity passthrough — bronze already stores the column names
    silly-kicks expects (``match_id, event_id, event_type, period,
    timestamp_seconds, player_id, team, x, y`` + optional qualifier columns
    via the DFL ``_RECOGNIZED_QUALIFIER_COLUMNS`` set). Returns a copy so
    silly-kicks's internal mutations don't leak back to the caller.

    DFL XML set-piece / foul events store team/player attribution in
    event-type-specific qualifier columns (``play_team``, ``throwin_team``,
    ``foul_team_fouler``, ``play_player``, ``foul_fouler``) rather than the
    generic ``team`` / ``player_id`` attributes.  This adapter resolves
    ``team='unknown'`` and empty ``player_id`` from those qualifiers so that
    silly-kicks receives proper values and the downstream SPADL output has
    correct team/player attribution for all event types.

    Args:
        events_pdf: DataFrame read from the ``bronze.idsse_events`` Delta
            table.

    Returns:
        Adapted DataFrame ready for ``silly_kicks.spadl.sportec.
        convert_to_actions(events, home_team_id='home')``.
    """
    # silly-kicks's converter mutates+writes intermediate columns on its
    # input — return a copy to honor the "input not mutated" contract that
    # silly-kicks's own tests assert.
    df = events_pdf.copy()

    _resolve_idsse_team_from_qualifiers(df)
    _resolve_idsse_player_from_qualifiers(df)

    return df


# -- DFL qualifier column priority for team resolution --------------------
# Each tuple: (qualifier_column, contains_dfl_clu_id).
# Columns that carry a DFL CLU id need home/away resolution; columns that
# already carry 'home'/'away' labels do not (none exist today, but the
# structure supports it).
_TEAM_QUALIFIER_PRIORITY: list[str] = [
    "play_team",
    "throwin_team",
    "freekick_team",
    "goalkick_team",
    "corner_team",
    "penalty_team",
    "foul_team_fouler",
]

# -- DFL qualifier column priority for player resolution ------------------
_PLAYER_QUALIFIER_PRIORITY: list[str] = [
    "play_player",
    "shot_player",
    "foul_fouler",
]


def _resolve_idsse_team_from_qualifiers(df: pd.DataFrame) -> None:
    """Fill ``team`` from qualifier columns where it is ``'unknown'``.

    A DFL XML set-piece with no nested ``<Play>`` -- a *direct* ThrowIn /
    FreeKick / GoalKick / CornerKick / Penalty, plus Foul -- arrives with
    ``team='unknown'`` and stores the acting (executor) team's CLU id in a
    ``{type}_team`` qualifier column.  This function resolves that CLU id to
    ``'home'`` / ``'away'`` by comparing against the match-level
    ``home_team_id_native`` / ``away_team_id_native``.  Filling from the full
    set-piece executor class is inert where a qualifier is absent and correct
    where present; an unlisted set-piece type would leave ``team='unknown'``
    and crash the downstream opponent guards.

    Mutates *df* in place.
    """
    for qual_col in _TEAM_QUALIFIER_PRIORITY:
        if qual_col not in df.columns:
            continue
        still_unknown = (df["team"] == "unknown") & df[qual_col].notna() & (df[qual_col] != "")
        if not still_unknown.any():
            continue
        # ADR-019 (spec 2026-11-08 tracking-batch W8.6, R2): a dtype-safe comparison. A raw `==` silently missed an
        # int CLU id against a str one.
        is_home = still_unknown & ids_equal(df[qual_col], df["home_team_id_native"]).to_numpy()
        is_away = still_unknown & ids_equal(df[qual_col], df["away_team_id_native"]).to_numpy()
        df.loc[is_home, "team"] = "home"
        df.loc[is_away, "team"] = "away"


def _resolve_idsse_player_from_qualifiers(df: pd.DataFrame) -> None:
    """Fill ``player_id`` from qualifier columns where it is empty/null.

    DFL XML set-piece events store the acting player's OBJ id in
    qualifier columns (``play_player``, ``shot_player``, ``foul_fouler``).

    Mutates *df* in place.
    """
    mask = df["player_id"].isna() | (df["player_id"].astype(str) == "")
    if not mask.any():
        return

    for qual_col in _PLAYER_QUALIFIER_PRIORITY:
        if qual_col not in df.columns:
            continue
        still_empty = mask & (df["player_id"].isna() | (df["player_id"].astype(str) == ""))
        if not still_empty.any():
            break
        qual_vals = df.loc[still_empty, qual_col]
        has_qual = still_empty & qual_vals.notna() & (qual_vals != "")
        if not has_qual.any():
            continue
        df.loc[has_qual, "player_id"] = df.loc[has_qual, qual_col]


# ---------------------------------------------------------------------------
# LOCAL HARDENING (silly-kicks-local, NOT part of the 0efac60 lift) --- period column.
# ---------------------------------------------------------------------------
# Period lives under DIFFERENT names depending on the input shape: ``period_id`` on
# tracking frames, ``period`` on the DFL events bronze (see
# ``_IDSSE_EVENTS_DTYPE_OVERRIDES``, and every frame produced by
# ``shape_events_to_native``). Same both-names precedent as
# ``silly_kicks.tracking.utils.filter_extratime_frames``.
_PERIOD_COLUMN_CANDIDATES: tuple[str, ...] = ("period_id", "period")


def _resolve_period_column(events: pd.DataFrame, *, context: str) -> str:
    """Return the period column name, or RAISE if the frame carries none.

    Raising on "no period column at all" is the point of this helper. The lifted body
    inlined ``"period_id" in events.columns and ...``, which silently evaluates to
    ``False`` on the events shape --- whose column is ``period`` --- permanently disabling
    the ET integrity check downstream of it. *"I could not perform the check"* must never
    be indistinguishable from *"the check passed"*.

    Raises
    ------
    RuntimeError
        Neither ``period_id`` nor ``period`` is present.
    """
    for col in _PERIOD_COLUMN_CANDIDATES:
        if col in events.columns:
            return col
    msg = (
        f"IDSSE {context}: events carry no period column --- looked for "
        f"{list(_PERIOD_COLUMN_CANDIDATES)} (``period_id`` for tracking-frame shapes, "
        "``period`` for the DFL events bronze / shape_events_to_native output), found none. "
        "Cannot determine whether this match has extra-time periods, so the ET integrity "
        "check cannot be performed --- refusing to report a silent pass. Pass the adapted "
        "events frame (see shape_events_to_native), not a column subset."
    )
    raise RuntimeError(msg)


# --- lifted: spadl_adapter.py L438-479 (luxury-lakehouse @ 0efac60) ---
def derive_idsse_home_team_start_left(events: pd.DataFrame, home_team_id_native: str) -> bool:
    """Derive ``home_team_start_left`` for an IDSSE / Sportec match from bronze.

    Reads the firstHalf ``KickOff`` event's ``kickoff_team_left`` attribute
    (captured by the IDSSE bronze parser from the DFL XML) and compares it to
    the home team's native id. AUTHORITATIVE — ground truth from the source
    XML, not derived from event positions.

    Parameters
    ----------
    events : pd.DataFrame
        IDSSE adapted DataFrame (post ``adapt_idsse_events_for_silly_kicks``).
        Must contain ``event_type``, ``kickoff_game_section``,
        ``kickoff_team_left`` columns.
    home_team_id_native : str
        Home team's DFL native id (e.g., ``"DFL-CLU-000008"``).

    Returns
    -------
    bool
        True iff the home team is positioned on the LEFT side of the pitch
        in the first half (and thus attacks toward the right goal).

    Raises
    ------
    RuntimeError
        No firstHalf KickOff row found, or its ``kickoff_team_left`` is null.
    """
    first_half_kickoffs = events[
        (events["event_type"] == "KickOff")
        & (events["kickoff_game_section"] == "firstHalf")
        & events["kickoff_team_left"].notna()
    ]
    if first_half_kickoffs.empty:
        msg = (
            "IDSSE: no firstHalf KickOff row with kickoff_team_left found. "
            "Cannot derive home_team_start_left for silly-kicks 3.0.1 "
            "convert_to_actions(...)."
        )
        raise RuntimeError(msg)
    team_left = str(first_half_kickoffs["kickoff_team_left"].iloc[0])
    return team_left == home_team_id_native


# --- lifted: spadl_adapter.py L562-621 (luxury-lakehouse @ 0efac60) ---
def derive_idsse_home_team_start_left_extratime(events: pd.DataFrame, home_team_id_native: str) -> bool | None:
    """Derive ``home_team_start_left_extratime`` for an IDSSE / Sportec match.

    Reads the ``extraTimeFirstHalf`` (or fallback ``extraTimeSecondHalf``)
    KickOff event's ``kickoff_team_left`` attribute. AUTHORITATIVE — ground
    truth from DFL XML, not derived from positions.

    Returns ``None`` when the match has no ET periods (none of the ET
    KickOff sections present); a ``None`` value is safe to pass to silly-kicks
    4.0+ because its guard only raises when ET periods AND flag-is-None
    coincide. Raises if ET periods are recorded but the KickOff metadata is
    missing — that's an ingestion-data-integrity error, not a no-op.

    Parameters
    ----------
    events : pd.DataFrame
        IDSSE adapted DataFrame (post ``adapt_idsse_events_for_silly_kicks``).
        Must contain ``event_type``, ``kickoff_game_section``,
        ``kickoff_team_left``, and a period column --- ``period_id`` (tracking-frame
        shape) or ``period`` (DFL events bronze / ``shape_events_to_native``
        output). A frame carrying NEITHER is an error, not a no-ET match.
    home_team_id_native : str
        Home team's DFL native id.

    Returns
    -------
    bool | None
        True iff the home team is on the LEFT side at the start of ET.
        None when this match has no ET periods.

    Raises
    ------
    RuntimeError
        ET periods recorded in the period column but no ET KickOff row with
        non-null ``kickoff_team_left`` found in ``events``; or ``events``
        carries no period column at all (the check cannot be performed).
    """
    # No-op: match has no ET periods (zero IDSSE matches in lakehouse bronze
    # have ET as of 2026-05-30; this branch is the steady-state today).
    period_col = _resolve_period_column(events, context="derive_idsse_home_team_start_left_extratime")
    has_et_periods = bool(events[period_col].isin([3, 4]).any())

    et_kickoffs = events[
        (events["event_type"] == "KickOff")
        & (events["kickoff_game_section"].isin(("extraTimeFirstHalf", "extraTimeSecondHalf")))
        & events["kickoff_team_left"].notna()
    ]
    if et_kickoffs.empty:
        if has_et_periods:
            msg = (
                "IDSSE: events contain ET periods (period_id in {3, 4}) but no "
                "ET KickOff event (GameSection in {extraTimeFirstHalf, extraTimeSecondHalf}) "
                "with non-null kickoff_team_left found. Cannot derive "
                "home_team_start_left_extratime — ingestion-data-integrity error."
            )
            raise RuntimeError(msg)
        return None

    # Prefer period-3 (extraTimeFirstHalf) KickOff; fall back to period-4.
    p3_kickoffs = et_kickoffs[et_kickoffs["kickoff_game_section"] == "extraTimeFirstHalf"]
    chosen = p3_kickoffs.iloc[0] if not p3_kickoffs.empty else et_kickoffs.iloc[0]
    team_left = str(chosen["kickoff_team_left"])
    return team_left == home_team_id_native


# ---------------------------------------------------------------------------
# Materialised events bronze-column contract (see header).
# ---------------------------------------------------------------------------
_IDSSE_EVENTS_BRONZE_COLS: tuple[str, ...] = (
    "away_team_id_native",
    "calculated_frame",
    "calculated_timestamp",
    "caution_card_color",
    "caution_card_rating",
    "caution_official_card_color",
    "caution_official_person_sent_off",
    "caution_official_team",
    "caution_other_reason",
    "caution_player",
    "caution_reason",
    "caution_ref_decision_evaluation",
    "caution_team",
    "chance_assist_action",
    "chance_chance_assist",
    "chance_chance_assist_type",
    "chance_counter_attack",
    "chance_player",
    "chance_prevention_goalkeeper",
    "chance_setup_origin",
    "chance_sitter",
    "chance_situation",
    "chance_taker_setup",
    "chance_team",
    "claim_ball_possession_phase",
    "claim_player",
    "claim_team",
    "claim_type",
    "competition_native_id",
    "corner_decision_timestamp",
    "corner_placing",
    "corner_post_marking",
    "corner_rotation",
    "corner_side",
    "corner_target_area",
    "corner_team",
    "cross_goal_keeper",
    "cross_goal_keeper_interference",
    "cross_side",
    "deflection_player",
    "deflection_team",
    "deflection_type",
    "delete_reason",
    "end_frame",
    "event_id",
    "event_time",
    "event_type",
    "fairplay_ball_possession_phase",
    "fairplay_player",
    "fairplay_team",
    "fault_execution_ball_possession_phase",
    "fault_execution_player",
    "fault_execution_team",
    "foul_committing_player_action",
    "foul_foul_type",
    "foul_fouled",
    "foul_fouler",
    "foul_team_fouled",
    "foul_team_fouler",
    "freekick_decision_timestamp",
    "freekick_execution_mode",
    "freekick_team",
    "goaldis_player",
    "goaldis_reason",
    "goaldis_ref_decision_evaluation",
    "goaldis_team",
    "goalkick_decision_timestamp",
    "goalkick_team",
    "home_team_id_native",
    "kickoff_game_section",
    "kickoff_team_left",
    "kickoff_team_right",
    "match_id",
    "match_id_raw",
    "not_sent_off_player",
    "not_sent_off_reason",
    "not_sent_off_ref_decision_evaluation",
    "not_sent_off_team",
    "not_sent_off_type",
    "nutmeg_affected_player",
    "nutmeg_affected_team",
    "nutmeg_player",
    "nutmeg_team",
    "offside_player",
    "offside_team",
    "other_action_change_contingent_exhausted",
    "other_action_change_of_captain",
    "other_action_player",
    "other_action_player_becomes_goalkeeper",
    "other_action_team",
    "otherball_ball_possession_phase",
    "otherball_defensive_clearance",
    "otherball_player",
    "otherball_team",
    "pass_direction",
    "pass_free_kick_layup",
    "pass_one_two",
    "penalty_causing_player",
    "penalty_decision_timestamp",
    "penalty_fouled_player",
    "penalty_goalkeeper_behaviour",
    "penalty_goalkeeper_movement",
    "penalty_not_causing_player",
    "penalty_not_player_to_be_awarded",
    "penalty_not_reason",
    "penalty_not_ref_decision_evaluation",
    "penalty_not_team",
    "penalty_players_in_box",
    "penalty_prospective_taker",
    "penalty_ref_decision_evaluation",
    "penalty_retaken_penalty",
    "penalty_team",
    "period",
    "play_ball_possession_phase",
    "play_distance",
    "play_evaluation",
    "play_flat_cross",
    "play_from_open_play",
    "play_goal_keeper_action",
    "play_height",
    "play_penalty_box",
    "play_play_angle",
    "play_play_origin",
    "play_player",
    "play_recipient",
    "play_rotation",
    "play_semi_field",
    "play_team",
    "player_id",
    "possloss_player",
    "possloss_possession_loss_origin",
    "possloss_team",
    "possloss_type_of_possession_loss",
    "run_player",
    "run_team",
    "season_native_id",
    "shot_after_free_kick",
    "shot_amount_of_defenders",
    "shot_angle_to_goal",
    "shot_assist_action",
    "shot_assist_shot_at_goal",
    "shot_assist_type_shot_at_goal",
    "shot_ball_possession_phase",
    "shot_build_up",
    "shot_chance_evaluation",
    "shot_counter_attack",
    "shot_direct_free_kick_intention",
    "shot_distance_to_goal",
    "shot_extended_type_of_shot",
    "shot_goal_distance_goalkeeper",
    "shot_inside_box",
    "shot_outcome_assist",
    "shot_outcome_assist_contribution",
    "shot_outcome_assist_fouled_player",
    "shot_outcome_assist_type",
    "shot_outcome_blocked_by_own_team",
    "shot_outcome_current_result",
    "shot_outcome_deflection_keeper",
    "shot_outcome_deflection_player",
    "shot_outcome_error",
    "shot_outcome_goal_keeper",
    "shot_outcome_goal_prevented",
    "shot_outcome_goal_zone",
    "shot_outcome_location",
    "shot_outcome_pitch_marking",
    "shot_outcome_placing",
    "shot_outcome_player",
    "shot_outcome_ref_decision_evaluation",
    "shot_outcome_save_evaluation",
    "shot_outcome_save_result",
    "shot_outcome_save_type",
    "shot_outcome_solo",
    "shot_outcome_type",
    "shot_penalty_direction",
    "shot_penalty_execution",
    "shot_player",
    "shot_player_speed",
    "shot_pressure",
    "shot_rotation",
    "shot_setup_origin",
    "shot_shot_assist_fouled_player",
    "shot_shot_condition",
    "shot_shot_contribution",
    "shot_shot_origin",
    "shot_significance_evaluation",
    "shot_sitter_contribution",
    "shot_taker_ball_control",
    "shot_taker_setup",
    "shot_team",
    "shot_type_of_shot",
    "shot_x_g",
    "sitter_prev_player",
    "sitter_prev_reason",
    "sitter_prev_ref_decision_evaluation",
    "sitter_prev_team",
    "spectacular_player",
    "spectacular_team",
    "spectacular_type",
    "start_frame",
    "sub_player_in",
    "sub_player_out",
    "sub_playing_position",
    "sub_team",
    "tackle_ball_possession_phase",
    "tackle_dribble_evaluation",
    "tackle_dribbling_side",
    "tackle_dribbling_type",
    "tackle_goal_keeper_involved",
    "tackle_loser",
    "tackle_loser_role",
    "tackle_loser_team",
    "tackle_possession_change",
    "tackle_type",
    "tackle_winner",
    "tackle_winner_action",
    "tackle_winner_result",
    "tackle_winner_role",
    "tackle_winner_team",
    "team",
    "team_id_native",
    "throwin_decision_timestamp",
    "throwin_side",
    "throwin_team",
    "timestamp_seconds",
    "var_final_decision",
    "var_linesman1",
    "var_linesman2",
    "var_opponent_team",
    "var_proofed_event",
    "var_ref_decision",
    "var_ref_decision_evaluation",
    "var_referee",
    "var_refereein_rra",
    "var_team_challenged",
    "var_timestamp_end_action",
    "var_timestamp_start_action",
    "var_video_assistant",
    "whistle_breaking_off",
    "whistle_final_result",
    "whistle_game_section",
    "x",
    "x_position_from_tracking",
    "x_source_position",
    "y",
    "y_position_from_tracking",
    "y_source_position",
)

_IDSSE_EVENTS_DTYPE_OVERRIDES: dict[str, str] = {
    "period": "Int64",
    "start_frame": "Int64",
    "end_frame": "Int64",
    "calculated_frame": "Int64",
    "timestamp_seconds": "Float64",
    "x": "Float64",
    "y": "Float64",
    "x_source_position": "Float64",
    "y_source_position": "Float64",
    "x_position_from_tracking": "Float64",
    "y_position_from_tracking": "Float64",
}


# ---------------------------------------------------------------------------
# Public port surface (ADR-031 N1 --- silly-kicks' own domain names; the bronze
# frame is field-identical to the lakehouse ``bronze.idsse_events`` today, a
# versioned cross-repo contract).
# ---------------------------------------------------------------------------
# A pd.DataFrame whose column SET equals ``_IDSSE_EVENTS_BRONZE_COLS``: a type alias, so callers treat it
# as an ordinary DataFrame. ``parse_dfl_events`` checks the columns on return.
SportecEventBronze = pd.DataFrame


@dataclass(frozen=True)
class MatchInfo:
    """Match-level facts parsed from the DFL matchinformation XML.

    ``home_team_start_left`` / ``...extratime`` are NOT here --- DFL sources them from
    the ``<KickOff>`` events, so derive them from the shaped events via
    :func:`derive_idsse_home_team_start_left` / :func:`derive_idsse_home_team_start_left_extratime`.
    """

    home_team_id: str
    away_team_id: str
    player_team_map: dict[str, str]
    gk_player_ids: frozenset[str]
    competition_id: str
    season_id: str
    pitch_x: float | None
    pitch_y: float | None


def _validate_bronze_columns(df: pd.DataFrame, expected: tuple[str, ...], *, kind: str) -> None:
    missing = set(expected) - set(df.columns)
    if missing:
        raise ValueError(f"sportec {kind} bronze missing columns: {sorted(missing)}")


def parse_dfl_match_info(info_path: str) -> MatchInfo:
    """Parse a DFL matchinformation XML -> :class:`MatchInfo` (teams, roster, pitch).

    Examples
    --------
    >>> mi = parse_dfl_match_info("DFL_02_01_matchinformation_DFL-MAT-XXXX.xml")  # doctest: +SKIP
    >>> mi.home_team_id  # doctest: +SKIP
    'DFL-CLU-000008'
    """
    home_team_id, away_team_id, player_team_map, gk_player_ids = _parse_teams(info_path)
    meta = _parse_match_metadata(info_path)
    return MatchInfo(
        home_team_id=home_team_id,
        away_team_id=away_team_id,
        player_team_map=player_team_map,
        gk_player_ids=frozenset(gk_player_ids),
        competition_id=meta.competition_id,
        season_id=meta.season_id,
        pitch_x=meta.pitch_x,
        pitch_y=meta.pitch_y,
    )


def _match_metadata(match_info: MatchInfo) -> _MatchMetadata:
    """Build the lifted ``_MatchMetadata`` (consumed by the parsers for the per-match
    ``*_native_id`` bronze columns) from the public :class:`MatchInfo`."""
    return _MatchMetadata(
        competition_id=match_info.competition_id,
        season_id=match_info.season_id,
        home_team_id=match_info.home_team_id,
        away_team_id=match_info.away_team_id,
        pitch_x=match_info.pitch_x,
        pitch_y=match_info.pitch_y,
    )


def parse_dfl_events(
    events_path: str,
    *,
    match_info: MatchInfo,
    match_id: str,
) -> SportecEventBronze:
    """Parse a DFL event XML -> RAW ``bronze.idsse_events``-shaped DataFrame.

    Faithful ``bytes -> bronze``. The result column SET equals ``_IDSSE_EVENTS_BRONZE_COLS``.
    ``match_id`` is the bare DFL MatchId (e.g. ``"J03WMX"``).

    Examples
    --------
    >>> mi = parse_dfl_match_info("info.xml")  # doctest: +SKIP
    >>> bronze = parse_dfl_events("events.xml", match_info=mi, match_id="J03WMX")  # doctest: +SKIP
    """
    rows = _parse_events_xml(
        events_path,
        match_info.player_team_map,
        match_id,
        logger,
        _match_metadata(match_info),
    )
    return _events_bronze(rows)


def _events_bronze(rows: list[dict[str, object]]) -> SportecEventBronze:
    """The bronze frame of the event rows, with the columns and dtypes of ``bronze.idsse_events``."""
    df = finalize_bronze_df(pd.DataFrame(rows), _IDSSE_EVENTS_BRONZE_COLS, _IDSSE_EVENTS_DTYPE_OVERRIDES)
    _validate_bronze_columns(df, _IDSSE_EVENTS_BRONZE_COLS, kind="events")
    return df


def shape_events_to_native(bronze: SportecEventBronze) -> pd.DataFrame:
    """Map RAW ``bronze.idsse_events`` -> ``silly_kicks.spadl.sportec`` input
    (resolves set-piece/foul team + player from DFL qualifier columns).

    Examples
    --------
    >>> native = shape_events_to_native(bronze)  # doctest: +SKIP
    """
    return adapt_idsse_events_for_silly_kicks(bronze)
