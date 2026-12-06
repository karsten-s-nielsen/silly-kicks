"""Oracle reference (refit spec 5.8b): the DFL position-XML parse as it stood before that change (a row dict per
player frame, then one DataFrame from the row dicts). Source: silly_kicks/providers/sportec/parse.py at main 6eee84ce
(`_PlayerFrame`, `_parse_positions_xml`, `parse_dfl_tracking`), copied verbatim; only the two function names differ.
Test-only: tests/oracles/test_dfl_positions_oracle.py and scripts/oracles/dfl_positions.py.
"""

# ruff: noqa
# fmt: off
from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from typing import NamedTuple

import pandas as pd

from silly_kicks.providers.sportec.parse import (
    _EMPTY_MATCH_METADATA,
    _FRAME_RATE,
    _IDSSE_TRACKING_BRONZE_COLS,
    _IDSSE_TRACKING_DTYPE_OVERRIDES,
    _SECTION_TO_PERIOD,
    MatchInfo,
    SportecTrackingBronze,
    _match_metadata,
    _MatchMetadata,
    _parse_bool_or_none,
    _parse_float_or_none,
    _validate_bronze_columns,
    finalize_bronze_df,
    idsse_native_match_id,
    logger,
)


class _PlayerFrame(NamedTuple):
    """One collected player tracking frame (ADR-068 single-pass): typed so the deferred replay in
    :func:`_parse_positions_xml` keeps int/float types instead of a ``dict[str, object]``."""

    period: int
    n: int
    x: float
    y: float
    person_id: str
    team_id: str | None
    team_label: str
    t: str | None
    s: float | None
    a: float | None
    d: float | None
    m: bool | None


def parse_positions_xml_reference(
    pos_path: str,
    player_team_map: dict[str, str],
    match_id: str,
    logger: logging.Logger,
    gk_player_ids: set[str] | None = None,
    metadata: _MatchMetadata = _EMPTY_MATCH_METADATA,
) -> dict[int, list[dict[str, object]]]:
    """Parse DFL position XML into bronze-complete row dicts, split by period.

    Uses TWO-PASS iterative XML parsing.

    1. **First pass (ball-only)**: Scans ball FrameSets
       (``TeamId="BALL"``) and populates ``ball_by_frame`` keyed on
       ``(period, frame_n)``. Each ball entry captures EVERY DFL
       ``<Frame>`` attribute (X, Y, Z, S, A, D, M, T, BallPossession,
       BallStatus) so downstream joins see the full source schema.
       Also populates ``period_first_frame`` for period-relative timestamps.
    2. **Second pass (players-only)**: Emits one row per player per frame
       with every DFL ``<Frame>`` attribute (X, Y, S, A, D, M, T), the
       player's DFL ``TeamId`` (directly from the enclosing FrameSet),
       and a ``ball_*`` join from pass 1.

    **Bronze-completeness:** every attribute enumerated in
    ``src/tests/fixtures/idsse_dfl_tracking_attr_enumeration.json`` lands
    in a dedicated bronze column. Nothing is dropped silently.

    **Single pass, deferred row build (ADR-068):** real DFL position XMLs have
    ball FrameSets AFTER all player / referee FrameSets, so player rows cannot be
    joined to ball coordinates inline. The file is read ONCE: ball FrameSets fill
    ``ball_by_frame`` + the period ball-min while player FrameSets are collected in
    file order; player rows are then built in a post-stream replay once the ball
    join is complete. Byte-identical to the prior two-pass parser (validated by the
    lakehouse DFL golden), at one file read instead of two. (Was two-pass, PR 1.7.)

    Returns rows grouped by period so callers can process and release each
    half independently, halving peak DataFrame memory.

    Args:
        pos_path: Path to position XML file.
        player_team_map: Mapping of PersonId to "home"/"away".
        match_id: Raw match identifier (without ``idsse_`` prefix).
        logger: Structured logger instance.
        gk_player_ids: Set of PersonIds identified as goalkeepers. When
            provided, each tracking row carries an ``is_goalkeeper`` bool.

    Returns:
        Mapping of period number → list of row dicts. Each row carries all
        DFL tracking attributes per the bronze-completeness contract.
    """
    rows_by_period: dict[int, list[dict[str, object]]] = {p: [] for p in _SECTION_TO_PERIOD.values()}
    # PR-LL2 Path B close-out (2026-04-29): bronze.idsse_events.match_id /
    # bronze.idsse_tracking.match_id now use the bare DFL MatchId (e.g.
    # 'J03WMX'). Pre-close-out the format was 'idsse_J03WMX' which
    # produced 100% NULL match_key on fct_action_values for IDSSE rows
    # because dim_matches strips the 'idsse_' prefix. ADR-018 + Bug #1.
    canonical_match_id = idsse_native_match_id(match_id)

    # Ball data per (period, frame_n). Each entry is a dict carrying every
    # DFL ball Frame attribute plus the ball-only ones. Populated during the single pass.
    ball_by_frame: dict[tuple[int, int], dict[str, object]] = {}
    ball_miss_count = 0  # Player frames where ball lookup returned None

    # First-seen frame number per period — used to compute period-relative
    # timestamps (see PR 1.6).
    period_first_frame: dict[int, int] = {}

    # ── SINGLE PASS (ADR-068): read the position file ONCE. Ball FrameSets populate ball_by_frame
    #    + period_first_frame (ball-min per period); player FrameSets are COLLECTED in file order,
    #    with row building DEFERRED. DFL position XMLs place the ball FrameSets AFTER the player
    #    FrameSets, so a single pass emitting player rows inline would see an empty ball lookup --
    #    hence collect-then-replay: player rows are built below, once ball_by_frame and the ball-min
    #    seed are COMPLETE. Byte-identical to the prior two-pass parser (ball then players): the
    #    replay processes player frames in the SAME file order, seeded from the SAME complete
    #    ball-min, with the SAME inline period_first_frame update. Was two full file reads. ──
    player_frames: list[_PlayerFrame] = []  # file order == the old pass-2 processing order
    for _event, elem in ET.iterparse(pos_path, events=("end",)):  # noqa: S314
        if elem.tag != "FrameSet":
            continue

        team_id_lower = elem.get("TeamId", "").lower()
        section = elem.get("GameSection", "")
        period = _SECTION_TO_PERIOD.get(section)

        if team_id_lower == "ball":
            if period is None:
                logger.warning(
                    "Unrecognized GameSection %r in match %s — skipping FrameSet",
                    section,
                    match_id,
                )
                elem.clear()
                continue
            for frame_el in elem.iter("Frame"):
                n = int(frame_el.get("N", "0"))
                ball_by_frame[(period, n)] = {
                    "ball_x": _parse_float_or_none(frame_el.get("X", "")),
                    "ball_y": _parse_float_or_none(frame_el.get("Y", "")),
                    "ball_z": _parse_float_or_none(frame_el.get("Z", "")),
                    "ball_s": _parse_float_or_none(frame_el.get("S", "")),
                    "ball_a": _parse_float_or_none(frame_el.get("A", "")),
                    "ball_d": _parse_float_or_none(frame_el.get("D", "")),
                    "ball_m": _parse_bool_or_none(frame_el.get("M", "")),
                    "ball_t": frame_el.get("T", "") or None,
                    "ball_possession": frame_el.get("BallPossession", "") or None,
                    "ball_status": frame_el.get("BallStatus", "") or None,
                }
                cur = period_first_frame.get(period)
                if cur is None or n < cur:
                    period_first_frame[period] = n
            elem.clear()
            continue

        # Referee FrameSets are not tracked (and, matching the old pass 2, are never warned on section).
        if team_id_lower == "referee":
            elem.clear()
            continue

        # Player FrameSet: collect per-frame data; row building is deferred to the replay below.
        if period is None:
            logger.warning(
                "Unrecognized GameSection %r in match %s — skipping FrameSet",
                section,
                match_id,
            )
            elem.clear()
            continue

        team_id = elem.get("TeamId", "") or None
        person_id = elem.get("PersonId", "")
        team_label = player_team_map.get(person_id, "unknown")

        for frame_el in elem.iter("Frame"):
            n = int(frame_el.get("N", "0"))
            x = _parse_float_or_none(frame_el.get("X", ""))
            y = _parse_float_or_none(frame_el.get("Y", ""))

            # Require at least X/Y to emit a player row — a player tracking
            # row without position is meaningless. Other attrs default to
            # None if missing (bronze-completeness tolerates sparse data).
            if x is None or y is None:
                continue

            player_frames.append(
                _PlayerFrame(
                    period=period,
                    n=n,
                    x=x,
                    y=y,
                    person_id=person_id,
                    team_id=team_id,
                    team_label=team_label,
                    t=frame_el.get("T", "") or None,
                    s=_parse_float_or_none(frame_el.get("S", "")),
                    a=_parse_float_or_none(frame_el.get("A", "")),
                    d=_parse_float_or_none(frame_el.get("D", "")),
                    m=_parse_bool_or_none(frame_el.get("M", "")),
                )
            )
        elem.clear()

    # ── REPLAY: build player rows in the collected (file) order, seeded from the now-COMPLETE
    #    ball-min, updating period_first_frame inline exactly as the old pass 2 did (byte-identical). ──
    for pf in player_frames:
        period = pf.period
        n = pf.n

        cur = period_first_frame.get(period)
        if cur is None or n < cur:
            period_first_frame[period] = n
        period_start = period_first_frame[period]
        timestamp = (n - period_start) / _FRAME_RATE

        ball_lookup = ball_by_frame.get((period, n))
        if ball_lookup is None:
            ball_miss_count += 1
        ball_entry: dict[str, object] = (
            ball_lookup
            if ball_lookup is not None
            else {
                "ball_x": None,
                "ball_y": None,
                "ball_z": None,
                "ball_s": None,
                "ball_a": None,
                "ball_d": None,
                "ball_m": None,
                "ball_t": None,
                "ball_possession": None,
                "ball_status": None,
            }
        )

        row: dict[str, object] = {
            # Existing columns
            "period": period,
            "frame": n,
            "timestamp": round(timestamp, 4),
            "player_id": pf.person_id,
            "team": pf.team_label,
            "x": pf.x,
            "y": pf.y,
            "match_id": canonical_match_id,
            "frame_rate": _FRAME_RATE,
            # New per-player DFL Frame attrs
            "team_id": pf.team_id,
            "t": pf.t,
            "s": pf.s,
            "a": pf.a,
            "d": pf.d,
            "m": pf.m,
            # Per-match metadata (sourced from <General> in matchinformation XML).
            # Same value for every row of a given match — replicated here for
            # parity with bronze.idsse_events (asserted by
            # test_idsse_match_metadata_parity.py). Empty string when the
            # XML lacked the attribute or the caller passed _EMPTY_MATCH_METADATA
            # (test path with no companion matchinfo).
            "competition_native_id": metadata.competition_id,
            "season_native_id": metadata.season_id,
            "home_team_id_native": metadata.home_team_id,
            "away_team_id_native": metadata.away_team_id,
            # Ball-joined cols
            **ball_entry,
        }
        if gk_player_ids is not None:
            row["is_goalkeeper"] = pf.person_id in gk_player_ids
        rows_by_period[period].append(row)

    logger.info("Parsed %d ball frames for match %s", len(ball_by_frame), match_id)
    if ball_miss_count > 0 and len(ball_by_frame) > 0:
        total_player_frames = sum(len(rows) for rows in rows_by_period.values())
        miss_pct = 100.0 * ball_miss_count / max(total_player_frames, 1)
        log_fn = logger.warning if miss_pct > 5.0 else logger.info
        log_fn(
            "Ball coordinate lookup missed %d of %d player frames for match %s (%.1f%%)",
            ball_miss_count,
            total_player_frames,
            match_id,
            miss_pct,
        )

    return rows_by_period


def parse_dfl_tracking_reference(
    positions_path: str,
    *,
    match_info: MatchInfo,
    match_id: str,
) -> SportecTrackingBronze:
    """Parse a DFL position XML -> RAW ``bronze.idsse_tracking``-shaped DataFrame.

    Faithful ``bytes -> bronze``; NO smoothing (data-quality is consumer-side --- see the
    module docstring). The result column SET equals ``_IDSSE_TRACKING_BRONZE_COLS``.
    ``match_id`` is the bare DFL MatchId (e.g. ``"J03WMX"``, NOT ``"DFL-MAT-J03WMX"``).

    Examples
    --------
    >>> mi = parse_dfl_match_info("info.xml")  # doctest: +SKIP
    >>> bronze = parse_dfl_tracking("positions.xml", match_info=mi, match_id="J03WMX")  # doctest: +SKIP
    """
    rows_by_period = parse_positions_xml_reference(
        positions_path,
        match_info.player_team_map,
        match_id,
        logger,
        gk_player_ids=set(match_info.gk_player_ids),
        metadata=_match_metadata(match_info),
    )
    rows = [row for period_rows in rows_by_period.values() for row in period_rows]
    df = pd.DataFrame(rows)
    df = finalize_bronze_df(df, _IDSSE_TRACKING_BRONZE_COLS, _IDSSE_TRACKING_DTYPE_OVERRIDES)
    _validate_bronze_columns(df, _IDSSE_TRACKING_BRONZE_COLS, kind="tracking")
    return df
