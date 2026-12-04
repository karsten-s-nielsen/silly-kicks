"""StatsBomb 360 freeze-frames -> the ``snapshot_to_tracking_frames`` contract.

**Shape, never fetch.** ``providers/sportec/parse.py`` is the precedent and it fetches nothing
(measured: zero references to ``requests``/``urllib``/``http``); the caller owns I/O and hands this
module already-loaded payloads. ``statsbombpy`` is deliberately not imported here -- it is a script
dependency, lazily imported by ``scripts/build_sb360_coverage.py``, and declared nowhere in
``pyproject.toml``.

EXTRACTED from that script rather than written beside it. The script had already grown most of the
parse half while producing ``docs/research/sb360_coverage/``, and a second implementation would be
exactly the fork ``tracking.defended_goal_x``'s docstring names as a defect class ("a second
implementation is a fork that can disagree with the first"). The script now imports from here, so
its published numbers and this port cannot drift.

Three properties of the source shape the API:

* **The 360 file carries no event type.** Its records are ``event_uuid`` + ``visible_area`` +
  the exploded freeze-frame, so every question about coverage is a JOIN against the events file.
  Measured on the real corpus, 3 of 22 open matches ship a 360 file whose ``event_uuid``s have
  ZERO overlap with their own events file while claiming the same ``match_id`` -- upstream, not a
  join defect, and COUNTED rather than silently averaged over (see :class:`JoinReport`).
* **Player flags are ACTOR-relative** -- ``teammate`` / ``actor`` / ``keeper``, with no player
  identity at all. ``is_goalkeeper`` comes from ``keeper``. ``team_id`` is RESOLVED to the real
  match team ids: the freeze-frame gives no team labels, but ``actions`` names the event's actor
  team, and in a 2-team match the ``teammate`` flag then fixes every player's real team -- a
  derivation from context, not a fabricated identity. When the two teams cannot be resolved (no
  ``team_id`` column, or not exactly two distinct teams) it falls back to a synthetic
  actor-relative pair.
* **``visible_area`` is a FLAT ``[x1, y1, x2, y2, ...]`` polygon in StatsBomb 120x80** -- not a
  list of pairs, and not 105x68.

See NOTICE for the StatsBomb Public Data License.
"""

from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pandas as pd

from silly_kicks import _polygon
from silly_kicks.id_compat import same_id
from silly_kicks.spadl import _sb_coordinates as _sb_coords

#: Synthetic, ACTOR-RELATIVE team ids -- the FALLBACK used only when the real match teams cannot
#: be resolved from ``actions`` (no ``team_id`` column, or not exactly two distinct teams). SB360
#: freeze-frames record no team labels; when ``actions`` names both teams ``shape_snapshots``
#: resolves the real ids instead (see the module docstring), because the synthetic pair breaks the
#: action<->frame team join and silently NaNs every direction-dependent tracking feature.
ACTING_TEAM_ID = 0
OPPONENT_TEAM_ID = 1


#: The columns of :func:`parse_shot_freeze_frames`, in order.
SHOT_FREEZE_FRAME_COLUMNS = ("event_id", "teammate", "keeper", "location", "fidelity_version")

#: StatsBomb's position id of a goalkeeper.
_SB_GOALKEEPER_POSITION_ID = 1


def parse_shot_freeze_frames(events: list[dict], *, shot_fidelity_version: int | None = None) -> pd.DataFrame:
    """The players StatsBomb recorded around each shot (the event's ``shot.freeze_frame``), one row per shot and player.

    Columns :data:`SHOT_FREEZE_FRAME_COLUMNS`: the shot's ``event_id`` (a string, as the converter's
    ``original_event_id``), ``teammate`` (the shooter's side), ``keeper`` (the player's position is the goalkeeper),
    the raw StatsBomb ``location``, and ``fidelity_version``: the grid the converter reads this match's shot locations
    on (``shot_fidelity_version`` of :func:`silly_kicks.spadl.statsbomb.convert_to_actions`; when not given, inferred
    from ``events`` by the converter's own rule), so a scene converts the players exactly as the shot's
    ``start_x``/``start_y`` were converted. A shot without a freeze frame gives no row. Shape only: the caller owns
    I/O.

    A shot freeze frame is not an SB360 frame: it lists the players StatsBomb placed around the shot, with no camera
    polygon, so it does not take the snapshot contract of :func:`shape_snapshots` (whose field of view and visibility
    semantics it does not have; ADR-062/077).

    Examples
    --------
    >>> shot = {"id": "s1", "type": {"name": "Shot"}, "location": [100.0, 40.0], "shot": {"freeze_frame": [
    ...     {"location": [110.0, 40.0], "position": {"id": 1, "name": "Goalkeeper"}, "teammate": False}]}}
    >>> parse_shot_freeze_frames([shot])[["event_id", "teammate", "keeper", "fidelity_version"]].values.tolist()
    [['s1', False, True, 1]]
    """
    if shot_fidelity_version is None:
        from silly_kicks.spadl.statsbomb import _infer_xy_fidelity_versions

        typed = pd.DataFrame(
            {
                "type_name": [(e.get("type") or {}).get("name") for e in events],
                "location": [e.get("location") for e in events],
            }
        )
        shot_fidelity_version = _infer_xy_fidelity_versions(typed)[0]
    rows: list[tuple] = []
    for event in events:
        if (event.get("type") or {}).get("name") != "Shot":
            continue
        for player in (event.get("shot") or {}).get("freeze_frame") or []:
            position = player.get("position") or {}
            keeper = position.get("id") == _SB_GOALKEEPER_POSITION_ID or position.get("name") == "Goalkeeper"
            rows.append(
                (
                    str(event["id"]),
                    bool(player.get("teammate")),
                    bool(keeper),
                    player.get("location"),
                    shot_fidelity_version,
                )
            )
    out = pd.DataFrame(rows, columns=list(SHOT_FREEZE_FRAME_COLUMNS))
    return out.astype({"event_id": object, "teammate": bool, "keeper": bool, "fidelity_version": "int64"})


@dataclasses.dataclass(frozen=True)
class JoinReport:
    """How well the 360 file joined to its own events file.

    ``join_rate`` is emitted rather than raised on because a zero-overlap match is real upstream
    data, and a consumer needs to EXCLUDE and COUNT it. The audit learned this expensively: such a
    match previously produced a one-row shard visually indistinguishable from a quiet match, which
    would have diluted every aggregate it entered.

    Examples
    --------
    Exclude and COUNT a match whose 360 file does not join to its own events::

        snapshots, visible_area, report = shape_snapshots(frames_raw, actions)
        if report.join_rate == 0.0:
            excluded.append(match_id)   # counted, never averaged over
    """

    n_frames: int
    n_mapped: int
    join_rate: float


def defending_gk_visible(players: list[dict]) -> bool:
    """The keeper being ATTACKED -- correct for shots and crosses.

    ``keeper`` alone answers "a keeper is visible", a different question. Freeze-frame flags are
    relative to the ACTOR, so the defending keeper is the keeper who is not a teammate.

    Examples
    --------
    Measure keeper coverage on shots::

        players = freeze_frame["freeze_frame"]
        covered = defending_gk_visible(players)   # the keeper being SHOT AT
    """
    return any(bool(p.get("keeper")) and not bool(p.get("teammate")) for p in players)


def acting_side_gk_visible(players: list[dict]) -> bool:
    """The keeper on the ACTOR's own side -- correct for GK distribution and saves.

    Which keeper is "the" keeper depends on the action. On a goal kick or a save the keeper IS the
    actor, so ``keeper AND NOT teammate`` excludes them BY CONSTRUCTION and reports 0% however good
    the coverage actually is. Measured on MLS 2023 match 3877060: ``goalkick`` and ``keeper_save``
    both read exactly 0.000 defending-keeper visibility -- a definitional artefact, not a
    measurement, and one that would have told a club its goal-kick coverage was nil.

    Reported ALONGSIDE the defending rate rather than replacing it, because the two answer
    different questions and the right one depends on the action type.

    Examples
    --------
    Measure keeper coverage on a goal kick, where the keeper IS the actor::

        players = freeze_frame["freeze_frame"]
        covered = acting_side_gk_visible(players)   # NOT defending_gk_visible, which is 0 here
    """
    return any(bool(p.get("keeper")) and bool(p.get("teammate")) for p in players)


def observed_pitch_fraction(flat: list[float]) -> float:
    """Share of the SB pitch the broadcast camera observed, CLIPPED to the pitch, in ``[0, 1]``.

    Works in NATIVE 120x80 -- it never needs SPADL coordinates, and applies no cell-centre
    correction and no y-inversion.

    .. versionchanged:: ADR-055
       Renamed from ``visible_fraction``, which is DELETED rather than kept as an alias, and the
       value changes on the common case. Two changes, both corrections:

       * **It now CLIPS to the pitch.** A broadcast polygon routinely extends past the touchline
         (which is why :func:`polygon_to_spadl` deliberately does not clip its VERTICES -- ADR-054
         D5 is about the vertices, not about this ratio), so the unclipped shoelace could exceed
         1.0 and report more pitch observed than the pitch has. Its only caller already names the
         result ``mean_visible_pitch_fraction``, i.e. meant the clipped quantity all along.
       * **A degenerate polygon is NaN, not 0.0.** Zero claims "observed, and none of it"; NaN
         says no measurement exists. The distinction is the entire point of the seam this joins.
         "Degenerate" covers fewer than 3 vertices, a non-finite vertex, AND an odd-length
         flat list -- all three are unusable data rather than a measured absence.

       The rename is what makes both safe: a function that kept its name while changing value on
       the common case would be undetectable by any consumer, whereas a deleted name fails loud
       at import. The same argument retired ``defended_goal_x``.

    Examples
    --------
    >>> from silly_kicks.providers.statsbomb import observed_pitch_fraction
    >>> observed_pitch_fraction([0.0, 0.0, 120.0, 0.0, 120.0, 80.0, 0.0, 80.0])
    1.0
    >>> observed_pitch_fraction([0.0, 0.0, 60.0, 0.0, 60.0, 80.0, 0.0, 80.0])
    0.5
    >>> observed_pitch_fraction([])   # nothing published -- not "none of it observed"
    nan
    """
    # An ODD-length flat list is malformed provider data, not a polygon. Guarded here rather
    # than left to `reshape`, which raises: this function is called per-event by
    # `build_sb360_coverage.py` across a whole corpus, so one bad record would kill a
    # multi-hour pass, and "unusable" is a value this function already knows how to report.
    # (The retired `visible_fraction` also crashed here, with an IndexError -- so this is a
    # hardening, not a regression the rename introduced.)
    usable = len(flat) >= 6 and len(flat) % 2 == 0
    poly = _polygon.as_polygon(np.asarray(flat, dtype=float).reshape(-1, 2) if usable else None)
    pitch = np.array(
        [
            [0.0, 0.0],
            [_sb_coords.SB_FIELD_LENGTH, 0.0],
            [_sb_coords.SB_FIELD_LENGTH, _sb_coords.SB_FIELD_WIDTH],
            [0.0, _sb_coords.SB_FIELD_WIDTH],
        ]
    )
    return _polygon.covered_fraction(poly, pitch)


def polygon_to_spadl(flat: list[float], *, fidelity_version: int = 1) -> np.ndarray:
    """Flat ``[x1, y1, x2, y2, ...]`` -> ``(N, 2)`` SPADL vertices. Scaled and inverted, NOT clipped.

    Two deliberate departures from the events path:

    * **Reshape to (N, 2) FIRST.** A flat polygon satisfies ``_convert_locations``' ``len >= 2``
      guard and yields only the FIRST vertex -- measured, a 4-vertex polygon returns shape
      ``(1, 2)`` with no error and no NaN.
    * **No clip.** A broadcast camera legitimately sees past the touchline, so clamping would
      silently shrink the observed region -- and the observed region is the entire quantity this
      column carries. ADR-038 already separates the affine from the clamp for exactly this reason.

    The 3-element shot form's ``y_offset`` of 0.05 is event semantics and is NOT applied here.

    **The cell-centre correction IS applied, for a measured reason.** ``crc`` exists because SB
    EVENT locations are cell-based ("1,1 is the top-left square yard"), and a continuous polygon is
    arguably not a cell reference -- so whether it belongs here was an open question. Two
    measurements settle it:

    * It does NOT create a conflict with :func:`observed_pitch_fraction`, which omits ``crc``. That
      function returns an AREA RATIO and ``crc`` is a pure translation, so it is invisible there
      (measured: 0.625 either way). The two readings of this polygon cannot disagree.
    * It DOES matter for player/polygon alignment. Players reach SPADL through the same
      :func:`~silly_kicks.spadl._sb_coordinates.sb_xy_to_spadl` **with** ``crc``; omitting it here
      would offset the polygon by **0.4375 m** (fidelity 1) relative to the players it bounds, so a
      player exactly on the boundary would read as outside it.

    Consistency between the players and the region that bounds them is the binding constraint, not
    the philosophical question. Pinned by
    ``test_players_and_polygon_share_one_transform``.

    Examples
    --------
    Convert one record's observed region to SPADL vertices::

        poly = polygon_to_spadl(record["visible_area"])   # (N, 2), NOT clipped to the pitch
    """
    # An ODD-length flat list is malformed provider data. Report it unusable rather than raising:
    # this runs per-event across a corpus, and `reshape(-1, 2)` on an odd length raises
    # ValueError, so a single malformed record would kill a whole multi-hour pass. Reporting
    # unusable is not the same as reporting ABSENT -- `shape_snapshots` still emits a row for
    # anything that WAS published, so the consumer sees `degenerate_polygon`, not `no_polygon`.
    if len(flat) < 6 or len(flat) % 2:
        return np.empty((0, 2), dtype=float)
    xy = np.asarray(flat, dtype=float).reshape(-1, 2)
    return _sb_coords.sb_xy_to_spadl(xy, fidelity_version=fidelity_version)


def shape_snapshots(
    frames_raw: list[dict],
    actions: pd.DataFrame,
    *,
    fidelity_version: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame, JoinReport]:
    """SB360 records + SPADL actions -> ``(snapshots, visible_area, report)``.

    ``snapshots`` is one row per player per event, in the shape
    :func:`silly_kicks.tracking.snapshot_to_tracking_frames` expects. ``visible_area`` is one row
    per ACTION (a polygon is a per-action quantity, so it would repeat per player as a column).

    **``player_id`` is deliberately absent.** SB360 carries no player identity, and
    ``snapshot_to_tracking_frames`` assigns a synthetic sequential int over the WHOLE table -- so
    the same physical player receives a DIFFERENT id in every freeze-frame. That forecloses
    per-player aggregation, which for GK work is the first thing someone will try; it is stated
    here rather than discovered downstream.

    Parameters
    ----------
    frames_raw : list[dict]
        StatsBomb 360 records: ``event_uuid``, ``freeze_frame``, ``visible_area``.
    actions : pd.DataFrame
        SPADL actions carrying ``action_id`` and ``original_event_id``.
    fidelity_version : int, default 1
        ``xy_fidelity_version`` from the match metadata.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, JoinReport]

    Examples
    --------
    Shape a match's 360 payload into tracking frames::

        from silly_kicks.providers.statsbomb import shape_snapshots
        from silly_kicks.tracking import snapshot_to_tracking_frames
        snapshots, visible_area, report = shape_snapshots(frames_raw, actions)
        if report.join_rate == 0.0:
            ...  # upstream 360<->events inconsistency; exclude and COUNT the match
        frames, links = snapshot_to_tracking_frames(snapshots, actions)
    """
    by_uuid = dict(zip(actions["original_event_id"].astype(str), actions["action_id"], strict=True))

    n_frames = len(frames_raw)
    mapped = [ff for ff in frames_raw if str(ff.get("event_uuid")) in by_uuid]
    join_rate = len(mapped) / n_frames if n_frames else float("nan")
    if n_frames and not mapped:
        warnings.warn(
            f"{n_frames} freeze-frames and NONE join to an action (`event_uuid` has zero overlap "
            f"with the events file). Upstream data inconsistency -- a JoinReport with "
            f"join_rate=0.0 is returned so a consumer can exclude and COUNT this match rather "
            f"than averaging over it.",
            stacklevel=2,
        )
    report = JoinReport(n_frames=n_frames, n_mapped=len(mapped), join_rate=join_rate)

    # Resolve each action's teammate/opponent flag to the REAL match team ids. The freeze-frame
    # gives no team labels, but `actions` names the event's actor team and a match has two teams,
    # so `teammate` fixes every player's real team -- a derivation, not a fabricated identity. Real
    # ids are what the action<->frame team join (`acting_team_attacks_rtl`, ADR-028) needs; the
    # synthetic {0,1} pair breaks that join and silently NaNs every direction-dependent tracking
    # feature (ADR-051 D3). Fall back to the synthetic pair only when the two teams are not
    # resolvable (no `team_id` column, or not exactly two distinct teams).
    action_team_pair: dict[object, tuple[object, object]] = {}
    if "team_id" in actions.columns:
        match_teams = list(pd.unique(actions["team_id"].dropna()))
        if len(match_teams) == 2:
            a_team, b_team = match_teams
            for aid, acting in zip(actions["action_id"], actions["team_id"], strict=False):
                if pd.isna(acting):
                    continue
                opponent = b_team if same_id(acting, a_team) else a_team
                action_team_pair[aid] = (acting, opponent)

    snap_rows: list[dict] = []
    poly_rows: list[dict] = []
    for ff in mapped:
        action_id = by_uuid[str(ff["event_uuid"])]
        acting_team, opponent_team = action_team_pair.get(action_id, (ACTING_TEAM_ID, OPPONENT_TEAM_ID))
        players = ff.get("freeze_frame") or []
        locs = [p.get("location") for p in players]
        keep = [i for i, loc in enumerate(locs) if isinstance(loc, list) and len(loc) >= 2]
        if keep:
            xy = np.asarray([locs[i][:2] for i in keep], dtype=float)
            spadl_xy = _sb_coords.sb_xy_to_spadl(xy, fidelity_version=fidelity_version)
            for row, (x, y) in zip((players[i] for i in keep), spadl_xy, strict=True):
                snap_rows.append(
                    {
                        "action_id": action_id,
                        "team_id": acting_team if bool(row.get("teammate")) else opponent_team,
                        "is_goalkeeper": bool(row.get("keeper")),
                        # SB360 marks exactly one actor per freeze-frame; it is the only reliable
                        # outfield identity (the acting player's real id is on the SPADL action), so
                        # re-plumb it here for the actor bridge (TF-54b). Absent key -> False.
                        "is_actor": bool(row.get("actor")),
                        "x": float(x),
                        "y": float(y),
                    }
                )
        raw_area = ff.get("visible_area") or []
        poly = polygon_to_spadl(raw_area, fidelity_version=fidelity_version)
        # Emit a row whenever something WAS published, even if it converted to nothing usable.
        # Dropping it collapses "published and unusable" into "nothing published" -- and those
        # are the distinct `degenerate_polygon` / `no_polygon` tokens `tracking._visibility`
        # exists to keep apart (ADR-055). A short or malformed polygon yields an empty (0, 2)
        # array, which is below MIN_VERTICES and therefore reads as degenerate downstream.
        if len(poly) or raw_area:
            poly_rows.append({"action_id": action_id, "polygon": poly})

    snapshots = pd.DataFrame(snap_rows, columns=["action_id", "team_id", "is_goalkeeper", "is_actor", "x", "y"])
    # `player_id` is REQUIRED by the tests' contract check but must not claim identity: emit it as
    # a per-row synthetic so a consumer sees the column and its docstring, not a silent absence.
    snapshots["player_id"] = np.arange(len(snapshots))
    visible_area = pd.DataFrame(poly_rows, columns=["action_id", "polygon"])
    return snapshots, visible_area, report
