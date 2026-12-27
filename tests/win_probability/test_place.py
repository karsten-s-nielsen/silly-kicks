"""Win probability with a goal whose time is missing, by its place in the row order (ADR-141).

A goal between two timed rows of its period keeps its place: every other state equals the complete input's, and the
fit leaves out only the intervals that the gap between its neighbours straddles. A goal at the end of its period, where
a converter of 4.154.0 or a sort by time puts it, can stand anywhere in the period: no state of the period is resolved,
and no kept state or training row is wrong.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from silly_kicks.spadl import config as C
from silly_kicks.win_probability import WinProbabilityModel, WinProbabilityParams
from silly_kicks.win_probability._model import _build_interval_training
from silly_kicks.win_probability._state import derive_match_states

_GAMES = pd.DataFrame({"game_id": ["g1"], "home_team_id": ["A"]})
_P = WinProbabilityParams.default()
_STATE = ["own_score", "opp_score", "score_diff", "man_advantage"]
_GOAL = 15  # A scores at 15:00 of the first half


def _actions() -> pd.DataFrame:
    """One game, two halves of 45 actions a minute apart; teams A (home) and B take turns; A's goal is row 15."""
    n = 90
    period = np.repeat([1, 2], 45)
    return pd.DataFrame(
        {
            "game_id": ["g1"] * n,
            "action_id": range(n),
            "period_id": period,
            "team_id": ["A" if i % 2 else "B" for i in range(n)],
            "time_seconds": np.tile(np.arange(45) * 60.0 + 30.0, 2),
            "type_id": [C.actiontype_id["shot"] if i == _GOAL else C.actiontype_id["pass"] for i in range(n)],
            "result_id": C.result_id["success"],
        }
    )


def _untimed(actions: pd.DataFrame) -> pd.DataFrame:
    return actions.assign(time_seconds=actions["time_seconds"].mask(actions["action_id"] == _GOAL))


_ORIGIN = [i for i in range(90) if i != _GOAL]
_ORIGIN.insert(44, _GOAL)  # the goal after the last row of the first half


def _at_period_end(actions: pd.DataFrame) -> pd.DataFrame:
    """The goal where a converter of 4.154.0 puts it, and numbers it: its action_id follows that place (ADR-065)."""
    return actions.iloc[_ORIGIN].reset_index(drop=True).assign(action_id=range(len(actions)))


def _by_origin(states: pd.DataFrame) -> pd.DataFrame:
    """States of ``_at_period_end``'s table, keyed by the action_id of the complete input."""
    return states.set_axis(pd.Index(np.asarray(_ORIGIN)[states.index.to_numpy()], name="action_id"))


def _states(actions: pd.DataFrame) -> pd.DataFrame:
    return derive_match_states(actions, games=_GAMES, params=_P).set_index("action_id")


def _training(actions: pd.DataFrame) -> tuple[dict, list[str]]:
    """The training rows of the game with no open value, keyed by (minutes remaining, home); and the warnings of the
    call."""
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        x, y, _ = _build_interval_training(actions, _GAMES, None, _P)
    rows = {
        (round(float(r[1]), 6), float(r[3])): (tuple(r), int(v))
        for r, v in zip(x, y, strict=True)
        if not np.isnan([*r, v]).any()
    }
    return rows, [str(w.message) for w in seen]


_ORDERS = {
    "by team": lambda a: a.sort_values("team_id", kind="mergesort"),
    "reversed": lambda a: a.iloc[::-1],
    "shuffled": lambda a: a.sample(frac=1.0, random_state=3),
}


@pytest.mark.parametrize("order", list(_ORDERS))
def test_the_fit_does_not_depend_on_the_row_order(order):
    base, _ = _training(_untimed(_actions()))
    got, _ = _training(_ORDERS[order](_untimed(_actions())).reset_index(drop=True))
    assert got == base


_OTHER_GOAL = 60  # B scores at 15:30 of the second half


def _two_goals() -> pd.DataFrame:
    actions = _actions()
    return actions.assign(type_id=actions["type_id"].mask(actions["action_id"] == _OTHER_GOAL, C.actiontype_id["shot"]))


@pytest.mark.parametrize("column", ["time_seconds", "period_id"])
def test_a_goal_with_no_minute_has_an_unresolved_own_state(column):
    """Line B (ADR-141): the state of a goal whose time or period is missing is unresolved: its minute is unknown."""
    actions = _actions()
    table = actions.assign(**{column: actions[column].astype("float64").mask(actions["action_id"] == _GOAL)})
    assert _states(table).at[_GOAL, "state_source"] == "unresolved"


@pytest.mark.parametrize("order", list(_ORDERS))
def test_the_states_with_a_goal_with_no_time_do_not_depend_on_the_row_order(order):
    """The function sorts its input: the same rows in another row order give the same states, with a goal whose time
    is missing too."""
    untimed = _untimed(_actions())
    got = _states(_ORDERS[order](untimed).reset_index(drop=True))
    pd.testing.assert_frame_equal(got.sort_index(), _states(untimed).sort_index())
    assert (got["state_source"] != "resolved").sum() == 1  # only the goal's own state: its minute is unknown


def test_a_goal_with_no_time_counts_from_the_row_after_it():
    """The goal has only its place in the action_id order: the score moves at that place, not at the period's end."""
    got = _states(_untimed(_actions()))
    assert got.loc[got.index <= _GOAL, "score_diff"].eq(0).all()
    assert got.loc[got.index > _GOAL, "score_diff"].abs().eq(1).all()


def test_a_goal_with_its_time_read_at_the_end_of_its_period_keeps_every_state():
    """A complete input: the goal's row stands after the last row of its period, with its time. The function orders by
    time, so every state equals the complete input's in time order."""
    complete = _states(_actions())
    read_there = _by_origin(_states(_at_period_end(_actions())))
    assert (read_there[_STATE] == complete.loc[read_there.index, _STATE]).all(axis=None)


@pytest.mark.parametrize("column", ["time_seconds", "period_id"])
def test_the_fit_keeps_training_rows_with_a_goal_with_no_minute(column):
    """The fit answers a game with a goal whose time or period is missing: it keeps training rows."""
    actions = _actions()
    rows, _ = _training(
        actions.assign(**{column: actions[column].astype("float64").mask(actions["action_id"] == _GOAL)})
    )
    assert rows


def _keys(rows: dict) -> set:
    """The training rows by the minute at which the interval begins, and the team: 90 minutes less those that remain."""
    return {(round(90 - left), home) for left, home in rows}


@pytest.mark.parametrize(
    ("kind", "result", "lost"),
    [
        # A's action has no time: it is between 14:30 and 16:30, so it can be in each interval from the minute 14 on
        ("shot", "success", {(14, 1.0), (15, 0.0), (15, 1.0), (16, 0.0), (16, 1.0)}),
        ("foul", "red_card", {(15, 0.0), (15, 1.0), (16, 0.0), (16, 1.0)}),
    ],
)
def test_the_fit_leaves_out_the_intervals_that_hang_on_an_action_with_no_time(kind, result, lost):
    """A goal is the label of its own interval, and from the next one on it moves the score for both teams. A red card
    is no label. Each row that stays equals the row of the complete table."""
    actions = _actions()
    own = actions["action_id"] == _GOAL
    actions = actions.assign(
        type_id=actions["type_id"].mask(own, C.actiontype_id[kind]),
        result_id=actions["result_id"].mask(own, C.result_id[result]),
    )
    complete, _ = _training(actions)
    got, _ = _training(_untimed(actions))
    assert _keys(complete) - _keys(got) == lost
    assert all(complete[key] == row for key, row in got.items())


def test_the_fit_reads_no_open_row_and_counts_them():
    from sklearn.linear_model import LogisticRegression

    x, y, _ = _build_interval_training(_two_goals(), _GAMES, None, _P)
    minute = np.round(90 - x[:, 1])
    known = ~(np.isin(minute, [15, 16]) | (minute == 14) & (x[:, 3] == 1))
    want = LogisticRegression(max_iter=1000).fit(x[known], y[known])
    with pytest.warns(UserWarning, match=r"^WinProbabilityModel\.fit: 5 sample\(s\) have no known score") as seen:
        model = WinProbabilityModel(params=_P).fit(_untimed(_two_goals()), games=_GAMES)
    assert len(seen) == 1
    np.testing.assert_array_equal(model._beta, want.coef_[0])


def test_the_fit_leaves_out_a_match_whose_end_has_no_time():
    actions = _actions()
    last = actions["action_id"].eq(actions["action_id"].max())
    rows, told = _training(actions.assign(time_seconds=actions["time_seconds"].mask(last)))
    assert not rows and any("1 game(s)" in one for one in told)


def test_the_own_state_of_an_action_with_no_time_needs_one_interval():
    """The minute of the action is from 14:30 to 16:30. With neighbours at 15:10 and 15:50 it is in one interval."""
    actions = _untimed(_actions())
    assert _states(actions).at[_GOAL, "state_source"] == "unresolved"
    close = actions.assign(
        time_seconds=actions["time_seconds"].mask(actions["action_id"].eq(_GOAL - 1), 910.0)
        .mask(actions["action_id"].eq(_GOAL + 1), 950.0)
    )  # fmt: skip
    got = _states(close)
    assert got.at[_GOAL, "state_source"] == "resolved"
    assert int(np.ceil(got.at[_GOAL, "minutes_remaining"])) == 75


@pytest.mark.parametrize(("half", "is_open"), [(1, False), (2, True)])
def test_the_last_action_of_the_last_half_alone_opens_the_end_of_the_match(half, is_open):
    actions = _actions()
    last = actions["action_id"].eq(actions.loc[actions["period_id"].eq(half), "action_id"].max())
    states = _states(actions.assign(time_seconds=actions["time_seconds"].mask(last)))
    assert states["end_unknown"].eq(is_open).all()
