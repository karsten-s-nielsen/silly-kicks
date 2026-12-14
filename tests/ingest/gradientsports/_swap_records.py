"""Made GS event records that vote in the team-list swap test (C-394, C-398, C-402): shared by the GS test files.

Each record has an acting team, a ball, and an item of each list. The item at the ball is in the acting team's list
(a vote "own": the lists are as they should be) or in the other list (a vote "other": the lists are swapped)."""

from __future__ import annotations

import copy
from typing import Any

HOME, AWAY = "100", "200"
"""The team ids of the synthetic delivered match (``homeTeam.id``, ``awayTeam.id``)."""
AT_BALL = (11.0, 6.0)
FAR = (35.0, -25.0)


def _item(position: tuple[float, float], player_id: int, jersey: int) -> dict[str, Any]:
    x, y = position
    return {
        "confidence": "HIGH",
        "jerseyNum": jersey,
        "playerId": player_id,
        "positionGroupType": "CM",
        "speed": 2.0,
        "visibility": "VISIBLE",
        "x": x,
        "y": y,
    }


def voters(template: dict[str, Any], period: int, count: int, *, swapped: bool, first_id: int) -> list[dict]:
    """``count`` made records of ``period`` from a fixture record of that period, each with the home team acting, the
    ball at :data:`AT_BALL` (in the provider's frame), and one item in each list. Event ids from ``first_id``."""
    home_item, away_item = (FAR, AT_BALL) if swapped else (AT_BALL, FAR)
    records = []
    for i in range(count):
        record = copy.deepcopy(template)
        time_s = template["startTime"] + 0.01 * (i + 1)
        record.update(gameEventId=first_id + i, possessionEventId=None, startTime=time_s, eventTime=time_s)
        record["possessionEvents"] = dict.fromkeys(record["possessionEvents"])
        record["gameEvents"].update(gameEventType="OTB", period=period, teamId=int(HOME))
        record["ball"] = [{"visibility": "VISIBLE", "x": AT_BALL[0], "y": AT_BALL[1], "z": 0.0}]
        record["homePlayers"] = [_item(home_item, 1002, 2)]
        record["awayPlayers"] = [_item(away_item, 2002, 2)]
        records.append(record)
    return records


def template_of(events: list[dict[str, Any]], period: int) -> dict[str, Any]:
    """A fixture record of ``period`` that is not its kickoff."""
    return next(
        r for r in events if r["gameEvents"]["period"] == period and "KICKOFF" not in r["gameEvents"]["gameEventType"]
    )
