"""A goal with no time (ADR-146): each function that reads the goal rule has one answer for it.

A SkillCorner penalty with no possession of its own is a row with no time. When it is a goal, a score by time is not
known between the rows beside it, and a count or a reader of the row order counts it as any other goal. A window by
time holds it where each second between the rows beside it is in the window (ADR-141).
"""

from __future__ import annotations

import ast
import pathlib
from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from silly_kicks.spadl import config as C
from silly_kicks.spadl._goals import match_goal_counts
from silly_kicks.typed_ids import to_typed_ids

_T, _R = C.actiontype_id, C.result_id
_PENALTY = 3  # the action id of the goal with no time


def _rows(time_of_the_penalty: float = np.nan) -> pd.DataFrame:
    """Team 1 scores at 100 s of period 1, then from a penalty between 1,000 s and 1,060 s; team 2 scores at 1,500 s."""
    rows = [
        (1, 10.0, 2, "pass"),
        (1, 100.0, 1, "shot"),
        (1, 1000.0, 1, "pass"),
        (1, time_of_the_penalty, 1, "shot_penalty"),
        (1, 1060.0, 2, "pass"),
        (1, 1500.0, 2, "shot"),
        (2, 5.0, 1, "pass"),
        (2, 2700.0, 2, "pass"),
    ]
    table = pd.DataFrame(rows, columns=["period_id", "time_seconds", "team_id", "type_name"])
    return table.assign(
        game_id=7,
        action_id=range(len(table)),
        original_event_id=[f"e{i}" for i in range(len(table))],
        player_id=[20, 10, 10, 10, 20, 20, 10, 20],
        type_id=table["type_name"].map(_T),
        result_id=_R["success"],
        result_name="success",
        bodypart_id=0,
        start_x=50.0,
        start_y=34.0,
        end_x=50.0,
        end_y=34.0,
    )


# ---- the readers of a score by time ----------------------------------------------------------


def _score_lookup():
    from silly_kicks.tracking._ghost_gk import _build_score_lookup

    score = _build_score_lookup(_rows(), home_team_id=1)
    at = [(1, 99.0), (1, 100.0), (1, 1059.9), (1, 1060.0), (1, 1499.0), (1, 1500.0), (2, 0.0)]
    np.testing.assert_array_equal([score(7, p, t) for p, t in at], [0.0, 1.0, np.nan, 2.0, 2.0, 1.0, 1.0])


def _win_probability_fit():
    from silly_kicks.win_probability import WinProbabilityParams
    from silly_kicks.win_probability._model import _build_interval_training

    games = pd.DataFrame({"game_id": [7], "home_team_id": [1]})
    params = WinProbabilityParams.default()
    (x, y, _), (want_x, want_y, _) = (
        _build_interval_training(table, games, None, params) for table in (_rows(), _rows(1060.0))
    )
    # The penalty is between 16:40 and 17:40. It can be the goal of team 1 in the minute 16, and it can move the score
    # of both teams at 17:00. Each other row equals the row of a penalty at 1,060 s.
    lost = np.isnan(x).any(axis=1) | np.isnan(y)
    assert {(90 - left, home) for left, home in x[lost][:, [1, 3]]} == {(16.0, 1.0), (17.0, 0.0), (17.0, 1.0)}
    np.testing.assert_array_equal(x[~lost], want_x[~lost])
    np.testing.assert_array_equal(y[~lost], want_y[~lost])
    assert (want_y.sum(), y[~lost].sum()) == (3, 2)


# ---- the readers of the row order --------------------------------------------------------------------------------


def _win_probability_states():
    from silly_kicks.win_probability import WinProbabilityParams
    from silly_kicks.win_probability._state import derive_match_states

    games = pd.DataFrame({"game_id": [7], "home_team_id": [1]})
    states = derive_match_states(_rows(), games=games, params=WinProbabilityParams.default()).set_index("action_id")
    assert states["own_score"].tolist() == [0, 0, 1, 1, 0, 0, 2, 1]
    assert states["opp_score"].tolist() == [0, 0, 0, 0, 2, 2, 1, 2]


def _game_state():
    from silly_kicks.spadl.utils import add_game_state

    got = add_game_state(_rows()).set_index("action_id")["game_state"].drop(index=_PENALTY)
    assert got.tolist() == ["drawing", "winning", "winning", "losing", "losing", "winning", "losing"]
    without = add_game_state(_rows().drop(index=[_PENALTY])).set_index("action_id")["game_state"]
    assert without[6] == "drawing"  # the penalty is what puts team 1 in front


def _goalscore():
    from silly_kicks.vaep.features import gamestates, goalscore

    got = goalscore(gamestates(_rows(), nb_prev_actions=1))
    assert got["goalscore_team"].tolist() == [0, 0, 1, 1, 0, 0, 2, 1]
    assert got["goalscore_opponent"].tolist() == [0, 0, 0, 0, 2, 2, 1, 2]


def _labels():
    from silly_kicks.vaep import labels

    for function in (labels.scores, labels.concedes):
        pd.testing.assert_frame_equal(function(_rows()), function(_rows(1030.0)))


def _missing_where_the_ends_differ(function, n_open):
    """The answer of the goal at its earliest and at its latest second, for each row where the two are the same."""
    got, earliest, latest = (function(t).tolist() for t in (_rows(), _rows(1000.0), _rows(1060.0)))
    want = [one if one == other else None for one, other in zip(earliest, latest, strict=True)]
    assert [None if pd.isna(value) else value for value in got] == want
    assert want.count(None) == n_open


def _labels_by_time():
    from silly_kicks.vaep.labels import _concedes_time, _scores_time

    _missing_where_the_ends_differ(lambda t: _scores_time(t, 45.0, None)["scores"], 1)  # the row before the goal
    _missing_where_the_ends_differ(lambda t: _concedes_time(t, 45.0, None)["concedes"], 0)


def _value_after_the_goal():
    from silly_kicks.vaep.formula import defensive_value, offensive_value

    p = pd.Series(np.linspace(0.1, 0.8, 8))
    _missing_where_the_ends_differ(lambda t: offensive_value(t, p, p / 2), 0)  # a penalty reads no gap
    _missing_where_the_ends_differ(lambda t: defensive_value(t, p, p / 2), 1)


def _atomic_goal():
    from silly_kicks.atomic.spadl import config as A
    from silly_kicks.atomic.spadl import convert_to_atomic

    atoms = convert_to_atomic(_rows())
    goal = (atoms["type_id"] == A.actiontype_id["goal"]).to_numpy()
    untimed = goal & atoms["time_seconds"].isna().to_numpy()
    assert (goal.sum(), untimed.sum()) == (3, 1)
    assert atoms["type_id"].tolist()[int(untimed.argmax()) - 1] == A.actiontype_id["shot_penalty"]


# ---- the readers of a window or a span ------------------------------------------------------------------------------


def _coordination_spans():
    from silly_kicks.coordination._windows import _event_intervals

    spans, others = (_event_intervals(t, 30.0)[0] for t in (_rows(), _rows().drop(index=[_PENALTY])))
    assert spans.keys() == others.keys() == {(7, 1)}
    np.testing.assert_array_equal(spans[7, 1], others[7, 1])


def _stoppage_spans():
    from silly_kicks.tracking._stoppages import event_stoppage_spans

    # From the first goal to the next action the ball is dead. Before the penalty and after it the ball can be dead.
    spans = event_stoppage_spans(_rows()).spans.drop_duplicates()
    assert spans.drop(columns="period_id").to_numpy().tolist() == [[100.0, 1000.0, "dead"], [1000.0, 1060.0, "unknown"]]


def _corner_window():
    from silly_kicks.corners import compute_corner_chance_quality

    corners = pd.DataFrame({"game_id": "7", "corner_id": [0, 1], "period_id": 1, "t_kick": 999.0})
    counts = compute_corner_chance_quality(corners.assign(t_outcome=[1100.0, 1030.0]), to_typed_ids(_rows()))
    assert counts["n_goals"].fillna(-1).tolist() == [1, -1]


def _end_frames():
    from silly_kicks.tracking._elastic_sync import _end_terminations

    period = _rows().query("period_id == 1")
    timed = period.dropna(subset=["time_seconds"])
    start = {i: (int(t * 10), 1.0, 0.0) for i, t in zip(timed["action_id"], timed["time_seconds"], strict=True)}
    receive = dict.fromkeys(period["action_id"], (0, 1.0, 0.0))
    _end_terminations(period, start, receive, {}, 10.0, 0.0, 5.0)
    assert _PENALTY not in receive  # no start frame, so no end frame


# ---- the readers that count goals, or ask about one row ------------------------------------------------------------


def _goals_of_the_match():
    assert match_goal_counts(_rows()) == match_goal_counts(_rows(1030.0)) == {2: 1, 1: 2}


_LABELS = "silly_kicks/vaep/labels.py"
#: Each function outside ``spadl/_goals.py`` that calls the goal rule, with its case, or the reason that it needs none.
_READERS: dict[tuple[str, str], Callable[[], None] | str] = {
    ("silly_kicks/tracking/_ghost_gk.py", "_goal_row_changes"): _score_lookup,
    ("silly_kicks/win_probability/_model.py", "_team_goal_minutes"): _win_probability_fit,
    ("silly_kicks/win_probability/_state.py", "derive_match_states"): _win_probability_states,
    ("silly_kicks/spadl/utils.py", "add_game_state"): _game_state,
    ("silly_kicks/vaep/features/context.py", "goalscore"): _goalscore,
    (_LABELS, "_scores_action"): _labels,
    (_LABELS, "_concedes_action"): _labels,
    (_LABELS, "_scores_time"): _labels_by_time,
    (_LABELS, "_concedes_time"): _labels_by_time,
    (_LABELS, "_scores_xg"): "the row order of _scores_action, with an xG in place of the goal",
    (_LABELS, "_concedes_xg"): "the row order of _concedes_action, with an xG in place of the goal",
    (_LABELS, "_scores_possession"): "the rows of one possession; it reads no time",
    (_LABELS, "_concedes_possession"): "the rows of one possession; it reads no time",
    (_LABELS, "goal_from_shot"): "a mask of the row itself",
    ("silly_kicks/spadl/_skillcorner_inference.py", "infer_goals"): "it makes the goals with no time",
    ("silly_kicks/vaep/formula.py", "_offensive_value"): _value_after_the_goal,
    ("silly_kicks/vaep/formula.py", "_defensive_value"): _value_after_the_goal,
    ("silly_kicks/atomic/spadl/base.py", "_compute_shot_extras"): _atomic_goal,
    ("silly_kicks/atomic/spadl/base.py", "_compute_pass_extras"): "it reads an own goal on a pass; a penalty is none",
    ("silly_kicks/coordination/_windows.py", "_event_intervals"): _coordination_spans,
    ("silly_kicks/tracking/_stoppages.py", "event_stoppage_spans"): _stoppage_spans,
    ("silly_kicks/corners/_effectiveness.py", "compute_corner_chance_quality"): _corner_window,
    ("silly_kicks/tracking/_elastic_sync.py", "_end_terminations"): _end_frames,
    ("silly_kicks/win_probability/_training.py", "_final_goals"): _goals_of_the_match,
    ("silly_kicks/match_outcome/_training.py", "_match_scorelines"): _goals_of_the_match,
    ("silly_kicks/match_outcome/_compute.py", "_census"): "a count of own goals",
    ("silly_kicks/shot_stopping/_compute.py", "compute_shot_stopping"): "a sum for each keeper; it reads no time",
    ("silly_kicks/tracking/defensive_credit/_orchestration.py", "_ensure_on_target"): "open-play shots only",
    ("silly_kicks/xg/_features.py", "prepare_xg_training_data"): "a mask of the row itself",
    ("silly_kicks/xthreat/_grid.py", "_goal_zone_counts"): "a count for each zone, open-play shots only",
}


def _callers() -> set[tuple[str, str]]:
    root = pathlib.Path(__file__).resolve().parents[2]
    rule = {"goal_mask", "owngoal_mask", "scoring_team_keys", "match_goal_counts", "_is_goal", "_is_owngoal"}
    found = set()
    for path in sorted((root / "silly_kicks").rglob("*.py")):
        name = path.relative_to(root).as_posix()
        if name == "silly_kicks/spadl/_goals.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.FunctionDef) and any(
                isinstance(c, ast.Call) and getattr(c.func, "id", getattr(c.func, "attr", None)) in rule
                for c in ast.walk(node)
            ):
                found.add((name, node.name))
    return found


@pytest.mark.repo_guard
def test_each_reader_of_the_goal_rule_has_an_answer():
    assert _callers() == set(_READERS)


@pytest.mark.parametrize("case", dict.fromkeys(c for c in _READERS.values() if not isinstance(c, str)))
def test_the_reader_answers_a_goal_with_no_time(case):
    case()
