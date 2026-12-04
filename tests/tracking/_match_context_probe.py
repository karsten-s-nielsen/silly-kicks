"""The fixed probe of the ``match_context_revision`` gate (ADR-138).

It exercises each rule the tag names: the period key; the goal rule with a penalty, a direct free kick, an own
goal on a bad touch and a shoot-out row; the phase codes and the 10 s window. The outputs are the inputs of the
ghost-GK and ghost-outfield models, so a change of any of them changes what the bundles were fitted on.
"""

from __future__ import annotations

import pandas as pd

from silly_kicks.spadl import config as spadlconfig

_T = spadlconfig.actiontype_id
_R = spadlconfig.result_id


def _row(period, t, team, type_name="pass", result="success", game="g", **extra) -> dict:
    return {
        "game_id": game,
        "period_id": period,
        "time_seconds": t,
        "team_id": team,
        "player_id": 7,
        "type_id": _T[type_name],
        "result_id": _R[result],
        **extra,
    }


def goal_row_probe() -> pd.DataFrame:
    """Match ``g``: both teams, goals of every class across four periods and a shoot-out; set pieces for the phase."""
    rows = [
        _row(1, 0.0, 1),
        _row(1, 1.0, 2),
        _row(1, 30.0, 1, "shot"),
        _row(1, 100.0, 2, "corner_crossed"),
        _row(2, 10.0, 2, "shot_penalty"),
        _row(2, 50.0, 1, "goalkick"),
        _row(3, 5.0, 2, "shot_freekick"),
        _row(3, 40.0, 2, "freekick_short"),
        _row(4, 20.0, 1, "bad_touch", "owngoal"),
        _row(5, 1.0, 1, "shot_penalty", "fail"),  # one-sided, so a counted shoot-out would move the score
        _row(5, 2.0, 2, "shot_penalty"),
    ]
    return pd.DataFrame(rows)


#: The query points ``(game, period, time)``: inside, at and across each rule's boundary.
SCORE_QUERIES: tuple[tuple[str, int, float], ...] = (
    ("g", 1, 29.0),
    ("g", 1, 30.0),
    ("g", 1, 3000.0),
    ("g", 2, 9.0),
    ("g", 2, 10.0),
    ("g", 3, 6.0),
    ("g", 4, 21.0),
    ("g", 5, 0.5),
    ("g", 5, 3.0),
)
PHASE_QUERIES: tuple[tuple[str, int, float], ...] = (
    ("g", 1, 99.0),
    ("g", 1, 101.0),
    ("g", 1, 105.0),
    ("g", 1, 110.0),
    ("g", 1, 111.0),
    ("g", 2, 101.0),
    ("g", 2, 55.0),
    ("g", 3, 45.0),
    ("g", 3, 51.0),
)


def probe_outputs() -> dict[str, list[float]]:
    """The score (home = team 1) and phase lookups on the probe, in query order."""
    from silly_kicks.tracking._ghost_gk import _build_phase_lookup, _build_score_lookup

    score = _build_score_lookup(goal_row_probe(), home_team_id=1)
    phase = _build_phase_lookup(goal_row_probe())
    scores = [float(score(game, p, t)) for game, p, t in SCORE_QUERIES]
    phases = [float(phase(game, p, t)) for game, p, t in PHASE_QUERIES]
    return {"score_diff": scores, "phase": phases}
