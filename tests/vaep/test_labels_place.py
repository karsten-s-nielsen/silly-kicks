"""The action-window labels with an action whose time or period is missing, by its place in the row order (ADR-141).

An action between two rows of its block keeps its place: each label equals the complete input's. An action at the
end of its block, where a converter of 4.154.0 or a sort by time puts it, can stand at any place of the block: each
label it can change is missing, and no label is wrong.
"""

import itertools

import numpy as np
import pandas as pd
import pytest

from silly_kicks.atomic.spadl import config as atomicspadl
from silly_kicks.atomic.vaep import labels as atomic_labels
from silly_kicks.spadl import config as spadlconfig
from silly_kicks.spadl._goals import goal_mask, owngoal_mask
from silly_kicks.vaep import labels

_FUNCTIONS = {
    "scores": labels.scores,
    "concedes": labels.concedes,
    "atomic scores": atomic_labels.scores,
    "atomic concedes": atomic_labels.concedes,
}


def _table(name: str, spadl_actions: pd.DataFrame, atomic_spadl_actions: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """The fixture's table, with an xG column on its goals, and R: its first goal."""
    actions = atomic_spadl_actions if name.startswith("atomic") else spadl_actions
    goal = (
        (actions["type_id"] == atomicspadl.actiontype_id["goal"]).to_numpy()
        if name.startswith("atomic")
        else goal_mask(actions).to_numpy(dtype=bool)
    )
    return actions.assign(xg=np.where(goal, 0.4, np.nan)), int(np.flatnonzero(goal)[0])


def _missing(actions: pd.DataFrame, r: int, column: str) -> pd.DataFrame:
    """The table with R's value of ``column`` missing, in place."""
    values = actions[column].to_numpy(dtype=np.float64, copy=True)
    values[r] = np.nan
    return actions.assign(**{column: values})


def _at_block_end(actions: pd.DataFrame, r: int, column: str) -> pd.DataFrame:
    """The table with R after the last row of its block (its period for a time, its game for a period)."""
    block = (actions["game_id"] == actions["game_id"].iloc[r]).to_numpy(copy=True)
    if column == "time_seconds":
        block &= (actions["period_id"] == actions["period_id"].iloc[r]).to_numpy()
    order = [i for i in range(len(actions)) if i != r]
    last = max(i for i in order if block[i])
    order.insert(order.index(last) + 1, r)
    return actions.iloc[order]


@pytest.mark.parametrize("xg_column", [None, "xg"])
@pytest.mark.parametrize("column", ["time_seconds", "period_id"])
@pytest.mark.parametrize("name", list(_FUNCTIONS))
def test_an_action_between_two_rows_of_its_block_keeps_every_label(
    name, column, xg_column, spadl_actions, atomic_spadl_actions
):
    actions, r = _table(name, spadl_actions, atomic_spadl_actions)
    fn = _FUNCTIONS[name]
    complete = fn(actions, xg_column=xg_column)
    pd.testing.assert_frame_equal(fn(_missing(actions, r, column), xg_column=xg_column), complete)


_SHOT, _PASS = spadlconfig.actiontype_id["shot"], spadlconfig.actiontype_id["pass"]
_SUCCESS, _FAIL, _OWNGOAL = (spadlconfig.result_id[r] for r in ("success", "fail", "owngoal"))


def _rows(rows: list[tuple]) -> pd.DataFrame:
    """Actions from ``(game, period, time, team, event, xg)``: event "goal", "owngoal" or "pass"."""
    return pd.DataFrame(
        {
            "game_id": [str(r[0]) for r in rows],
            "period_id": [r[1] for r in rows],
            "time_seconds": [r[2] for r in rows],
            "team_id": [str(r[3]) for r in rows],
            "player_id": "7",
            "type_id": [_SHOT if r[4] == "goal" else _PASS for r in rows],
            "result_id": [{"goal": _SUCCESS, "owngoal": _OWNGOAL}.get(r[4], _FAIL) for r in rows],
            "xg": [r[5] for r in rows],
            "action_id": range(len(rows)),
        }
    )


_TIMED = [(1, 1, 10.0 * i, 1 + i % 2, "goal" if i == 2 else "pass", 0.3 if i == 2 else np.nan) for i in range(6)]
_LOOSE = [(1, 1, np.nan, 1, "goal", 0.7), (1, 1, np.nan, 2, "pass", np.nan), (1, 1, np.nan, 2, "owngoal", 0.2)]


def _game(game: int, untimed: bool) -> list[tuple]:
    """30 actions of one period, a goal of team 1 at action 12; with a pass with no time at the end of the period."""
    rows = [
        (game, 1, 10.0 * i, 1 + i % 2, "goal" if i == 12 else "pass", 0.5 if i == 12 else np.nan) for i in range(30)
    ]
    return rows + ([(game, 1, np.nan, 1, "pass", np.nan)] if untimed else [])


@pytest.mark.parametrize("n_games", [1, 2, 5, 9, 12])
@pytest.mark.parametrize("xg_column", [None, "xg"])
@pytest.mark.parametrize("fn", [labels.scores, labels.concedes], ids=["scores", "concedes"])
def test_the_labels_of_a_game_do_not_depend_on_the_rows_with_no_place_of_other_games(fn, xg_column, n_games):
    """ADR-141: a row with no place in one game changes no label of another game. (A window runs on past the end of
    its game in the row order, as on 4.154.0; here no event of the next game is in reach.)"""
    alone = fn(_rows(_game(1, untimed=True)), xg_column=xg_column).iloc[:, 0]
    many = _rows([r for g in range(1, n_games + 1) for r in _game(g, untimed=True)])
    got = fn(many, xg_column=xg_column).iloc[:, 0]
    np.testing.assert_array_equal(got.iloc[: len(alone)].to_numpy(dtype=float), alone.to_numpy(dtype=float))


@pytest.mark.parametrize("name", list(_FUNCTIONS))
def test_a_window_of_one_action_labels_each_row(name, spadl_actions, atomic_spadl_actions):
    """A window of one action holds the row alone: one label for each row, also for a complete input (4.154.0 gave
    ``concedes`` no row)."""
    actions, _ = _table(name, spadl_actions, atomic_spadl_actions)
    out = _FUNCTIONS[name](actions, nr_actions=1)
    assert out.shape == (len(actions), 1)
    assert out.columns.tolist() == [name.split()[-1]]
    assert out.iloc[:, 0].notna().all()
    if not name.startswith("atomic"):
        own = goal_mask(actions) if name == "scores" else owngoal_mask(actions)
        np.testing.assert_array_equal(out.iloc[:, 0].to_numpy(dtype=bool), own.to_numpy(dtype=bool))


# Rows of two kinds in one table: rows with no time at the edge of their period, and rows with no period at the edge
# of their game. Each row can be in reach of one block or of two.
_P1 = [(1, 1, 10.0 * i, 1 + i % 2, "goal" if i == 1 else "pass", 0.4 if i == 1 else np.nan) for i in range(3)]
_P2 = [
    (1, 2, 100.0 + 10.0 * i, 1 + i % 2, "owngoal" if i == 1 else "pass", 0.2 if i == 1 else np.nan) for i in range(3)
]
_NO_TIME = [(1, 1, np.nan, 2, "goal", 0.6), (1, 1, np.nan, 1, "pass", np.nan), (1, 1, np.nan, 1, "owngoal", 0.1)]
_NO_PERIOD = [(1, np.nan, np.nan, 1, "goal", 0.5), (1, np.nan, np.nan, 2, "pass", np.nan)]


def _completions(n_p1: int, n: int, no_time: list[int], no_period: list[int]):
    """Each row order that a complete input can give: the timed rows in their order, a row with no time at any gap of
    its period (gaps 0 to ``n_p1``), a row with no period at any gap of its game (0 to ``n``), loose rows of one gap
    in any order."""
    loose = no_time + no_period
    span = {r: n_p1 for r in no_time} | {r: n for r in no_period}
    for gaps in itertools.product(*(range(span[r] + 1) for r in loose)):
        for order in itertools.permutations(loose):
            if any(gaps[loose.index(a)] > gaps[loose.index(b)] for a, b in itertools.pairwise(order)):
                continue  # a permutation that does not keep its rows in the order of their gaps
            at = {g: [r for r in order if gaps[loose.index(r)] == g] for g in range(n + 1)}
            yield [r for g in range(n + 1) for r in (*at[g], *([g] if g < n else []))]


def _real_size() -> list[tuple]:
    """A table of real size: two periods of 40 timed rows, the last row of each period with no time, and the last
    row of the game with no period (83 rows)."""
    rows = []
    for half in (1, 2):
        rows += [
            (1, half, 3000.0 * (half - 1) + 10.0 * i, 1 + i % 2, "goal" if i == 5 else "pass", 0.3) for i in range(40)
        ]
        rows.append((1, half, np.nan, 2, "pass", np.nan))
    return [*rows, (1, np.nan, np.nan, 1, "goal", 0.5)]


@pytest.mark.parametrize("nr", [2, 10])
@pytest.mark.parametrize(
    "rows",
    [
        [(1, 1, 10.0, 1, "goal", 0.4), (1, 1, np.nan, 2, "pass", np.nan), (1, np.nan, np.nan, 1, "goal", 0.5)],
        [(1, 1, 10.0, 1, "goal", 0.4), (1, 1, np.nan, 2, "pass", np.nan), (1, 2, np.nan, 1, "goal", 0.5)],
        _real_size(),
        _P1 + _P2 + _NO_TIME + _NO_PERIOD,
    ],
    ids=["no-period", "two-periods", "real-size", "both-kinds"],
)
@pytest.mark.parametrize("name", list(_FUNCTIONS))
def test_a_table_with_rows_with_no_place_keeps_a_label_row_for_each_action(name, rows, nr):
    """Line A (ADR-141): each action keeps its row in the labels, also a row with no time or no period and a row that
    two blocks reach."""
    table = _rows(rows)
    out = _FUNCTIONS[name](table, nr_actions=nr, xg_column=None if name.startswith("atomic") else "xg")
    assert out.index.equals(table.index)
