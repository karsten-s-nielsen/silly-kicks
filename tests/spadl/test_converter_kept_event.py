"""A converter keeps an event with no period (ADR-141, Part 3): its action stays, last in its game.

For each converter case, one event of the fixture gets its period missing. Its actions keep their rows with a missing
``period_id``, last in their game, and every other action equals the result with that event removed. A row that a
converter derives or synthesizes from an event keeps that event's missing period or time, in each spelling: each
path that builds a row from another native row has its case, reached by a one-event change of the fixture.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from silly_kicks.spadl import config as spadlconfig
from tests.spadl._converter_cases import CONVERTER_CASES

#: kloppy takes a dataset object, not a frame: its events have no period column to blank.
_NAMES = [n for n in CONVERTER_CASES if n != "kloppy"]


def _event_of_a_third(native: pd.DataFrame, full: pd.DataFrame) -> int:
    """The position in ``native`` of the event of the action at a third of the complete result (one native row)."""
    ids = native["event_id"].astype(str)
    for eid in full["original_event_id"].astype(str).iloc[len(full) // 3 :]:
        if (ids == eid).sum() == 1:
            return int(np.flatnonzero(ids.to_numpy() == eid)[0])
    raise AssertionError("no action of the fixture comes from one event")


@pytest.mark.parametrize("name", _NAMES)
def test_an_event_with_no_period_is_the_last_row_of_its_game(name):
    case = CONVERTER_CASES[name]
    native = case.build_input()
    period = case.sort_key_columns[0]
    full = case.run(native)
    r = _event_of_a_third(native, full)
    eid = str(native["event_id"].iloc[r])
    broken = native.assign(**{period: native[period].astype("float64")})
    broken.iloc[r, broken.columns.get_loc(period)] = np.nan
    got = case.run(broken)
    own = (got["original_event_id"].astype(str) == eid).to_numpy()
    assert own.any()  # the event keeps its action
    assert got.loc[own, "period_id"].isna().all()
    game = (got["game_id"].astype(str) == str(got.loc[own, "game_id"].iloc[0])).to_numpy()
    positions = np.flatnonzero(game)
    assert np.flatnonzero(own).tolist() == positions[-int(own.sum()) :].tolist()  # last in its game
    absent = case.run(native.drop(index=native.index[r]))
    pd.testing.assert_frame_equal(
        got[~own].reset_index(drop=True), absent.reset_index(drop=True), check_dtype=False, check_exact=True
    )


#: The keeper of the Metrica fixture: his pass synthesizes a second pass.
_KEEPER = "Home_3"


def _at(events: pd.DataFrame, column: str, values: dict[int, object]) -> pd.DataFrame:
    """``events`` with ``column`` set at the given positions (an object column holds a dict or a list as one value)."""
    out = events[column].to_numpy(dtype=object, copy=True)
    for pos, value in values.items():
        out[pos] = value
    return events.assign(**{column: pd.Series(out, index=events.index, dtype=object)})


def _position(events: pd.DataFrame, column: str, value: object) -> int:
    return int(np.flatnonzero((events[column] == value).to_numpy())[0])


def _metrica_run(goalkeeper_ids: set[str] | None) -> Callable[[pd.DataFrame], pd.DataFrame]:
    def run(events: pd.DataFrame) -> pd.DataFrame:
        from silly_kicks.spadl import metrica

        actions, _ = metrica.convert_to_actions(
            events, home_team_id="Home", home_team_start_left=True, goalkeeper_ids=goalkeeper_ids
        )
        return actions

    return run


def _statsbomb_interception() -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """The pass ``e3`` also an interception: the converter splits it into an interception and a pass."""
    events = CONVERTER_CASES["statsbomb"].build_input()
    r = _position(events, "event_id", "e3")
    extra = copy.deepcopy(events["extra"].iloc[r])
    extra["pass"]["type"] = {"name": "Interception"}
    return _at(events, "extra", {r: extra}), events, r


def _wyscout_interception() -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """The pass ``3`` with the interception tag (1401): the converter splits it into an interception and a pass."""
    events = CONVERTER_CASES["wyscout"].build_input()
    r = _position(events, "event_id", 3)
    return _at(events, "tags", {r: [{"id": 1801}, {"id": 1401}]}), events, r


def _gradientsports_foul() -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """The pass ``3`` with a foul: the converter keeps the pass and synthesizes a foul row."""
    events = CONVERTER_CASES["gradientsports"].build_input()
    r = _position(events, "event_id", 3)
    return _at(_at(events, "foul_type", {r: "I"}), "final_foul_outcome_type", {r: "Y"}), events, r


def _gradientsports_cross_goal() -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """The pass ``3`` a cross that scores: the converter keeps the cross and synthesizes a shot."""
    events = CONVERTER_CASES["gradientsports"].build_input()
    r = _position(events, "event_id", 3)
    return _at(_at(events, "possession_event_type", {r: "CR"}), "shot_outcome_type", {r: "G"}), events, r


def _skillcorner_save() -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """The fixture's shot ``8_4`` is followed by a possession of the other team, ``8_5``: a keeper save read from
    ``8_5``. Without the shot (``8_4`` a pass) that save is not there."""
    events = CONVERTER_CASES["skillcorner"].build_input()
    shot = _position(events, "event_id", "8_4")
    return events, _at(events, "end_type", {shot: "pass"}), shot + 1


def _skillcorner_recovery() -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """The possession at a third won by a recovery: the converter derives an interception."""
    events = CONVERTER_CASES["skillcorner"].build_input()
    r = len(events) // 3
    return _at(events, "start_type", {r: "recovery"}), events, r


def _sportec_throw_out() -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """The second ``Play`` a keeper's throw-out: the converter synthesizes a pass."""
    events = CONVERTER_CASES["sportec"].build_input()
    r = int(np.flatnonzero((events["event_type"] == "Play").to_numpy())[1])
    return _at(events, "play_goal_keeper_action", {r: "throwOut"}), events, r


def _metrica_keeper_pass() -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """The pass of the keeper: the converter synthesizes a second pass."""
    events = CONVERTER_CASES["metrica"].build_input()
    return events, events, _position(events, "player", _KEEPER)


def _of_type(name: str) -> Callable[[pd.DataFrame], int]:
    return lambda actions: int((actions["type_id"] == spadlconfig.actiontype_id[name]).sum())


def _synthesized(actions: pd.DataFrame) -> int:
    return int(actions["original_event_id"].astype(str).str.endswith("_synth_pass").sum())


@dataclass(frozen=True)
class _Path:
    """One path that builds a row from another native row."""

    build: Callable[[], tuple[pd.DataFrame, pd.DataFrame, int]]  # (reaches the path, does not, the read event)
    run: Callable[[pd.DataFrame], pd.DataFrame]
    run_without: Callable[[pd.DataFrame], pd.DataFrame]  # the run of the input that does not reach the path
    derived: Callable[[pd.DataFrame], int]  # the rows of the path in a result
    period: str
    time: str | None  # None where the converter keeps no event with no time (Gradient Sports refuses one)
    n_own: int  # the rows of the read event in the complete result
    n_untimed: int  # the rows of the read event with no time when its time is missing


_SC, _GS = CONVERTER_CASES["skillcorner"].run, CONVERTER_CASES["gradientsports"].run
_PATHS = {
    "statsbomb interception": _Path(
        _statsbomb_interception,
        CONVERTER_CASES["statsbomb"].run,
        CONVERTER_CASES["statsbomb"].run,
        _of_type("interception"),
        "period_id",
        "timestamp",
        2,
        2,
    ),
    "wyscout interception": _Path(
        _wyscout_interception,
        CONVERTER_CASES["wyscout"].run,
        CONVERTER_CASES["wyscout"].run,
        _of_type("interception"),
        "period_id",
        "milliseconds",
        2,
        2,
    ),
    "gradientsports foul": _Path(_gradientsports_foul, _GS, _GS, _of_type("foul"), "period_id", None, 2, 0),
    "gradientsports cross-goal": _Path(_gradientsports_cross_goal, _GS, _GS, _of_type("shot"), "period_id", None, 2, 0),
    "skillcorner keeper save": _Path(
        _skillcorner_save, _SC, _SC, _of_type("keeper_save"), "period", "time_start", 1, 0
    ),
    "skillcorner recovery": _Path(
        _skillcorner_recovery, _SC, _SC, _of_type("interception"), "period", "time_start", 2, 1
    ),
    "sportec keeper throw-out": _Path(
        _sportec_throw_out,
        CONVERTER_CASES["sportec"].run,
        CONVERTER_CASES["sportec"].run,
        _synthesized,
        "period",
        "timestamp_seconds",
        2,
        2,
    ),
    "metrica keeper pass": _Path(
        _metrica_keeper_pass, _metrica_run({_KEEPER}), _metrica_run(None), _synthesized, "period", "start_time_s", 2, 2
    ),
}

_SPELLINGS = {"nan": np.nan, "none": None, "na": pd.NA}
_CASES = [
    (path, side, spelling)
    for path, p in _PATHS.items()
    for side in (["period", "time"] if p.time else ["period"])
    for spelling in _SPELLINGS
]


def _own(actions: pd.DataFrame, eid: str) -> np.ndarray:
    """The actions of the event ``eid``: its own and any derived or synthesized from it."""
    return actions["original_event_id"].astype(str).str.startswith(eid).to_numpy()


@pytest.mark.parametrize(("path", "side", "spelling"), _CASES)
def test_a_derived_row_keeps_the_missing_period_or_time_of_its_event(path, side, spelling):
    """ADR-141, Part 3, for each path that builds a row from another native row. 4.154.0 raised ``ValueError`` or
    ``TypeError`` with no column named on the SkillCorner, Sportec and Metrica paths. A SkillCorner keeper save is
    read from two possessions next to each other in time order: a possession with no place in that order gives none.
    """
    p = _PATHS[path]
    events, without, r = p.build()
    eid = str(events["event_id"].iloc[r])
    complete = p.run(events)
    assert p.derived(complete) == p.derived(p.run_without(without)) + 1  # non-vacuity: the input reaches the path
    assert int(_own(complete, eid).sum()) == p.n_own
    assert complete.loc[_own(complete, eid), "period_id"].notna().all()
    column = p.period if side == "period" else p.time
    assert column is not None
    got = p.run(_at(events, column, {r: _SPELLINGS[spelling]}))
    pd.testing.assert_frame_equal(got, p.run(_at(events, column, {r: np.nan})), check_exact=True)  # one result
    own = _own(got, eid)
    assert int(own.sum()) == p.n_own  # the event's rows stay
    if side == "period":
        assert got.loc[own, "period_id"].isna().all()
        assert int(got["period_id"].isna().sum()) == p.n_own
        absent = p.run(events.drop(index=events.index[r]))
        pd.testing.assert_frame_equal(
            got[~own].reset_index(drop=True), absent.reset_index(drop=True), check_dtype=False, check_exact=True
        )
    else:
        assert int(got.loc[own, "time_seconds"].isna().sum()) == p.n_untimed
