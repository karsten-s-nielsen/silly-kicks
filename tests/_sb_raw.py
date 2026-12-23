"""The StatsBomb event file as the input of ``silly_kicks.spadl.statsbomb``: the reference of the tests.

The library reads the file through ``silly_kicks.ingest.statsbomb`` and ``silly_kicks.bridge.to_actions``. The tests of
the converter, and the tests that compare the bridge with it, need the converter's own input. ``flatten_events`` is the
ONE copy of a body that existed six times. It maps raw StatsBomb event dicts -- the shape of ``events.json`` and of
``statsbombpy.sb.events(fmt="dict")`` -- to the ``EXPECTED_INPUT_COLUMNS`` of the converter.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import pandas as pd

#: Raw event keys that map to dedicated SPADL-input columns; everything else on an event goes
#: into ``extra`` verbatim, where ``silly_kicks.spadl.statsbomb._flatten_extra`` reads it.
_TOP_LEVEL_KEYS = frozenset({"id", "period", "timestamp", "team", "player", "type", "location"})


def flatten_events(
    events: Sequence[dict],
    match_id: int,
    *,
    surface_native: Iterable[str] = (),
) -> pd.DataFrame:
    """Raw StatsBomb event dicts -> the ``silly_kicks.spadl.statsbomb`` input contract.

    Parameters
    ----------
    events
        Raw StatsBomb events for ONE match (``events.json`` decoded, or
        ``statsbombpy.sb.events(match_id, fmt="dict")``).
    match_id
        The match id, written to every row's ``game_id``.
    surface_native
        Raw top-level event keys to ALSO surface as dedicated columns, appended after ``extra``
        (they remain inside ``extra`` too). ``("possession",)`` is for a caller that passes
        ``convert_to_actions(..., preserve_native=["possession"])``. Empty (the default) adds no column.
    """
    surface = tuple(surface_native)
    rows = []
    for e in events:
        row = {
            "game_id": match_id,
            "event_id": e.get("id"),
            "period_id": e.get("period"),
            "timestamp": e.get("timestamp"),
            "team_id": (e.get("team") or {}).get("id"),
            "player_id": (e.get("player") or {}).get("id"),
            "type_name": (e.get("type") or {}).get("name"),
            "location": e.get("location"),
            "extra": {k: v for k, v in e.items() if k not in _TOP_LEVEL_KEYS},
        }
        for key in surface:
            row[key] = e.get(key)
        rows.append(row)
    return pd.DataFrame(rows)


def parse_metadata(raw: dict | Sequence[dict]) -> dict:
    """Extract ``home_team_id`` + fidelity versions from a StatsBomb match-metadata payload.

    Accepts a single match row (a dict) or a one-element list of match rows. ``home_team_id``
    is read from the nested ``home_team.home_team_id`` (falling back to a flat ``home_team_id``).
    Fidelity versions stand at the top of the row, or one level lower in its ``metadata``. One that
    the row does not state is None, and the converter then reads it from the places. The JSON encodes
    them as strings (``"2"``), so they are coerced to ``int``.
    """
    if isinstance(raw, dict):
        row: dict = raw
    else:
        if len(raw) != 1:
            raise ValueError(
                f"parse_metadata expects a single match row; got a sequence of {len(raw)}. "
                "Select the row for this match before calling."
            )
        row = raw[0]

    home = row.get("home_team")
    if isinstance(home, dict):
        home_team_id = home.get("home_team_id", home.get("id"))
    else:
        home_team_id = row.get("home_team_id")

    def _fidelity(key: str) -> int | None:
        given = [v for v in (row.get(key), (row.get("metadata") or {}).get(key)) if v is not None]
        return int(given[0]) if given else None

    return {
        "home_team_id": int(home_team_id) if home_team_id is not None else None,
        "xy_fidelity_version": _fidelity("xy_fidelity_version"),
        "shot_fidelity_version": _fidelity("shot_fidelity_version"),
    }


def with_a_made_shot(events: list[dict]) -> list[dict]:
    """The events with a made shot at the end (the 360 slice holds none). Its xG is 0.1."""
    kick = next(e for e in events if e["type"]["name"] == "Pass")
    shot = {"end_location": [120.0, 41.3, 1.2], "outcome": {"id": 97, "name": "Goal"}, "statsbomb_xg": 0.1}
    made = {
        "id": "made-shot",
        "index": max(e["index"] for e in events) + 1,
        "type": {"id": 16, "name": "Shot"},
        "shot": shot,
    }
    return [*events, {k: v for k, v in kick.items() if k != "pass"} | made]


def with_shots_with_no_xg(events: list[dict]) -> list[dict]:
    """The events with three made shots at the end: ``made-shot`` has the xG 0.1, ``null-shot`` has a null, and
    ``no-shot`` has no such field."""
    *given, made = with_a_made_shot(events)
    bare = {k: v for k, v in made["shot"].items() if k != "statsbomb_xg"}
    others = {"null-shot": bare | {"statsbomb_xg": None}, "no-shot": bare}
    at = made["index"]
    return [*given, made, *(made | {"id": k, "index": at + n, "shot": s} for n, (k, s) in enumerate(others.items(), 1))]
