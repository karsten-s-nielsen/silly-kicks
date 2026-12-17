"""The shape of StatsBomb 360 records: who attacks in a picture, which keeper it shows, how much of the pitch.

**Shape, never fetch.** The caller owns I/O and hands this module already-loaded payloads. ``statsbombpy`` is
deliberately not imported here -- it is a script dependency, lazily imported by ``scripts/build_sb360_coverage.py``.
The frames and the seen area of a match come from the typed reader
(:func:`silly_kicks.ingest.statsbomb.read_statsbomb_match`) through :func:`silly_kicks.bridge.to_frames` and
:func:`silly_kicks.bridge.to_visible_area`.

Three properties of the source shape the API:

* **The 360 file carries no event type.** Its records are ``event_uuid`` + ``visible_area`` + the exploded
  freeze-frame, so every question about coverage is a JOIN against the events file. Measured on the real corpus, 3 of
  22 open matches ship a 360 file whose ``event_uuid``s have ZERO overlap with their own events file while claiming
  the same ``match_id``.
* **Player flags are ACTOR-relative** -- ``teammate`` / ``actor`` / ``keeper``, with no player identity at all. The
  actor is not always the player of the record's own event (:func:`picture_teams`).
* **``visible_area`` is a FLAT ``[x1, y1, x2, y2, ...]`` polygon in StatsBomb 120x80** -- not a list of pairs, and not
  105x68.

See NOTICE for the StatsBomb Public Data License.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from silly_kicks import _polygon
from silly_kicks.spadl import _sb_coordinates as _sb_coords


def defending_gk_visible(players: list[dict]) -> bool:
    """The keeper being ATTACKED -- correct for shots and crosses.

    ``keeper`` alone answers "a keeper is visible", a different question. Freeze-frame flags are
    relative to the ACTOR, so the defending keeper is the keeper who is not a teammate. A record can show the picture of
    an event of the other team, and then the two keepers are exchanged: :func:`picture_teams` names the team.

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
    different questions and the right one depends on the action type. A record with the picture of an event of the other
    team exchanges the two, as for :func:`defending_gk_visible`.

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
         (which is why :func:`silly_kicks.bridge.to_visible_area` deliberately does not clip its VERTICES -- ADR-054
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


#: The actor of a 360 record stands at the place of its event within this distance, and two records show one picture
#: when each player of one is this close to a player of the other, in StatsBomb units (ADR-146).
_AT_EVENT, _SAME_PLACE = 2.0, 0.5


def picture_teams(records: Sequence[Mapping], events: Sequence[Mapping]) -> dict[str, tuple[object, object]]:
    """For each 360 record the team whose attack gives its direction, and the team that its ``teammate`` names.

    The events of one moment share one picture. The provider turned it for one of them: the event whose place the
    actor has. Each record of the moment shows that direction, and its marks are of that event's team or of its own
    (ADR-146). A record whose actor fits no event of its moment is not in the result: its direction is not known. Nor is
    a record that is damaged, or whose event has no team.

    Examples
    --------
    >>> event = {"id": "e", "period": 1, "timestamp": "00:00:01.000", "team": {"id": 7}, "location": [60.0, 40.0]}
    >>> actor = {"actor": True, "teammate": True, "keeper": False, "location": [60.0, 40.0]}
    >>> picture_teams([{"event_uuid": "e", "freeze_frame": [actor]}], [event])
    {'e': (7, 7)}
    >>> picture_teams([{"event_uuid": "e", "freeze_frame": [actor | {"location": [90.0, 40.0]}]}], [event])
    {}
    """
    of = {str(e["id"]): e for e in reversed(events)}  # the first copy of an event holds its record
    team = {u: t["id"] for u, e in of.items() if (t := e.get("team")) and t.get("id") is not None}
    clock = {u: (e.get("period"), e.get("timestamp")) for u, e in of.items()}
    moment = {u: u if None in at else at for u, at in clock.items()}  # an event with no period or no time is alone
    xy: dict[str, np.ndarray] = {}
    mate: dict[str, np.ndarray] = {}
    owners: dict[object, list[str]] = {}
    seen: set[str] = set()
    for record in records:
        u, frame = str(record.get("event_uuid")), record.get("freeze_frame")
        repeated = u in seen  # the first record of an event counts
        seen.add(u)
        if repeated or u not in team or not frame:
            continue
        try:
            players = [p for p in frame if p.get("location")]
            places = np.array([p["location"][:2] for p in players], dtype=float).reshape(-1, 2)
        except (AttributeError, TypeError, ValueError):
            continue  # this is no picture: the typed reader refuses the record and names the field
        xy[u], mate[u] = places, np.array([bool(p.get("teammate")) for p in players])
        actor, place = places[[bool(p.get("actor")) for p in players]], of[u].get("location")
        if len(actor) == 1 and place and np.hypot(*(actor[0] - place[:2])) < _AT_EVENT:
            owners.setdefault(moment[u], []).append(u)
    out: dict[str, tuple[object, object]] = {}
    for u in xy:
        same_moment, own = owners.get(moment[u], []), team[u]
        if u in same_moment:
            out[u] = own, own
            continue
        for v in same_moment:
            if team[v] == own or len(xy[u]) != len(xy[v]):
                continue
            away = np.hypot(*(xy[u][:, None] - xy[v][None]).transpose(2, 0, 1))
            if away.min(axis=1).max() >= _SAME_PLACE:
                continue
            alike = (mate[u] == mate[v][away.argmin(axis=1)]).mean()
            if not 0.1 <= alike <= 0.9:
                out[u] = team[v], team[v] if alike > 0.9 else own
                break
    return out
