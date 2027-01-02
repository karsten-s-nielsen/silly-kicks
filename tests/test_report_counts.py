"""The mark of the missing-value rule (ADR-141): where a function returns a report, the report counts each row that the
function leaves out for a missing period or time. A counted warning may stay beside the report.

One case for each place that leaves a row out and returns a report, the sites and the callers: the complete input
counts 0, and the input with the missing values counts each row that is left out.
"""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from silly_kicks.coordination import CoordinationParams, compute_team_coordination
from silly_kicks.duels import compute_duel_ratings
from silly_kicks.duels._extract import extract_duels
from silly_kicks.gk_decision import GkDecisionParams, ReconstructedOptionSet, compute_gk_decision_value
from silly_kicks.gkdv import build_ghost_frames
from silly_kicks.keeper_identity import resolve_keeper_identities
from silly_kicks.restdefense._compute import compute_rest_defense
from silly_kicks.restdefense._counterfactual import build_restdefense_ghost_frames
from silly_kicks.tracking import validate_time_base
from silly_kicks.tracking.utils import link_actions_to_frames, link_actions_to_frames_elastic
from silly_kicks.typed_ids import to_typed_ids
from tests.coordination._fixtures import make_coordination_match
from tests.gk_decision.test_report_conservation_reconstruct import _ball, _FakeXPass, _keeper_row, _p
from tests.gkdv._fixtures import multi_frame_in_domain
from tests.restdefense._fixtures import make_rest_defense_fixture
from tests.restdefense.test_counterfactual import _carrier, _committed_frame
from tests.tracking.test_elastic_linker_contract import _alignable
from tests.tracking.test_ghost_gk import _fitted_model
from tests.tracking.test_ghost_outfield_model import _fit_toy
from tests.tracking.test_time_base_contract import _action_row, _frame_row


def _quiet(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """The call with its warnings ignored: these cases read the report, not the warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _missing(table: pd.DataFrame, at: dict[int, str]) -> pd.DataFrame:
    """``table`` with the column ``at[row]`` missing at each position ``row`` (float NaN)."""
    out = table.copy()
    for row, col in at.items():
        out[col] = out[col].astype("float64")
        out.loc[out.index[row], col] = np.nan
    return out


def _two_players(n_frames: int) -> pd.DataFrame:
    """``n_frames`` frames, one second apart, with two player rows each: a frame keeps a time through either row."""
    rows = [_frame_row(1, f, float(f)) | {"player_id": p} for f in range(n_frames) for p in (7, 8)]
    return pd.DataFrame(rows)


def test_the_ghost_frames_report_counts_a_frame_row_with_no_period_and_keeps_its_identity() -> None:
    frames = multi_frame_in_domain(6)
    model = _fitted_model()[0]
    full = _quiet(build_ghost_frames, frames, model=model, home_team_id="1")[2]
    got = _quiet(build_ghost_frames, _missing(frames, {len(frames) // 3: "period_id"}), model=model, home_team_id="1")[
        2
    ]
    # the row is in no frame, so it adds no frame in: the report's identity holds
    assert got.n_frames_scored + sum(got.drop_reasons.values()) == got.n_frames_in == full.n_frames_in
    assert full.n_frame_rows_left_out == 0
    assert got.n_frame_rows_left_out == 1


def test_the_link_report_counts_a_frame_row_with_no_period_or_no_time() -> None:
    frames = _two_players(4)
    actions = pd.DataFrame([_action_row(a, 1, float(a)) for a in range(4)])
    full = _quiet(link_actions_to_frames, actions, frames)[1]
    got = _quiet(link_actions_to_frames, actions, _missing(frames, {3: "time_seconds", 5: "period_id"}))[1]
    assert full.n_frame_rows_left_out == 0
    assert got.n_frame_rows_left_out == 2
    assert got.n_actions_linked == full.n_actions_linked  # each frame keeps its other row


def test_the_time_base_diagnosis_counts_the_rows_of_each_table() -> None:
    frames = _two_players(4)
    actions = pd.DataFrame([_action_row(a, 1, float(a)) for a in range(4)])
    full = _quiet(validate_time_base, actions, frames, on_mismatch="ignore")
    got = _quiet(
        validate_time_base,
        _missing(actions, {1: "time_seconds", 2: "period_id"}),
        _missing(frames, {2: "period_id", 5: "time_seconds"}),
        on_mismatch="ignore",
    )
    assert (full.n_actions_left_out, full.n_frame_rows_left_out) == (0, 0)
    # counts, not flags: the gate's every-row variant cannot see them, since validate_time_base refuses a table with
    # no row left
    assert (got.n_actions_left_out, got.n_frame_rows_left_out) == (2, 2)


def _roster_actions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "action_id": [0, 1],
            "game_id": [1, 1],
            "period_id": [1, 1],
            "time_seconds": [5.0, 60.0],
            "team_id": [10, 20],
            "player_id": [101, 777],
            "type_name": ["shot", "goalkick"],
        }
    )


def _roster_frames() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "game_id": [1, 1, 1, 1],
            "period_id": [1, 1, 1, 1],
            "frame_id": [0, 0, 0, 1],
            "team_id": [10, 20, pd.NA, 10],
            "player_id": [1, 2, pd.NA, 1],
            "is_ball": [False, False, True, False],
            "is_goalkeeper": [True, True, False, True],
        }
    ).astype({"team_id": "Int64", "player_id": "Int64"})


def test_the_keeper_report_counts_the_rows_of_the_roster_path() -> None:
    roster = {10: 901, 20: 902}
    full = resolve_keeper_identities(_roster_actions(), _roster_frames(), identity="roster", roster=roster)[1]
    got = resolve_keeper_identities(
        _missing(_roster_actions(), {1: "period_id"}),  # the goal kick keys no override
        _missing(_roster_frames(), {3: "period_id"}),  # a seed row of team 10
        identity="roster",
        roster=roster,
    )[1]
    events = resolve_keeper_identities(
        _missing(_roster_actions(), {1: "period_id"}), None, identity="roster", roster=roster
    )[1]
    assert (full.n_actions_left_out, full.n_frame_rows_left_out) == (0, 0)
    assert (got.n_actions_left_out, got.n_frame_rows_left_out) == (1, 1)
    assert (events.n_actions_left_out, events.n_frame_rows_left_out) == (1, 0)


def _kicks() -> pd.DataFrame:
    """``_roster_actions`` with a second goal kick of team 20: taker 777 at 60 s, taker 888 at 100 s."""
    second = {**_roster_actions().iloc[1].to_dict(), "action_id": 2, "time_seconds": 100.0, "player_id": 888}
    return pd.concat([_roster_actions(), pd.DataFrame([second])], ignore_index=True)


def test_a_goal_kick_with_no_time_is_never_the_latest_and_is_counted() -> None:
    # two goal kicks of team 20 in period 1: taker 777 at 60 s, taker 888 at 100 s; the latest (888) wins. A goal
    # kick with no time is never the latest.
    kicks = _kicks()
    roster = {10: 901, 20: 902}
    for frames in (_roster_frames(), None):
        full_map, full = resolve_keeper_identities(kicks, frames, identity="roster", roster=roster)
        got_map, got = resolve_keeper_identities(
            _missing(kicks, {1: "time_seconds"}), frames, identity="roster", roster=roster
        )
        removed_map, _ = resolve_keeper_identities(
            kicks.drop(index=1).reset_index(drop=True), frames, identity="roster", roster=roster
        )
        assert [k.gk_id for k in got_map.values()] == [k.gk_id for k in removed_map.values()]
        assert [k.gk_id for k in full_map.values()] == [901, 888]  # non-vacuity: the override is read
        assert (full.n_actions_left_out, got.n_actions_left_out) == (0, 1)


def test_each_keeper_count_of_actions_counts_every_row_it_leaves_out() -> None:
    """A count, not a flag: on each path, two actions left out count 2. ``resolve_keeper_identities``
    is no gate call (NeedInput), so the gate's every-row variant cannot see these counts."""
    roster = {10: 901, 20: 902}
    no_time = _missing(_kicks(), {1: "time_seconds", 2: "time_seconds"})  # both goal kicks
    for frames in (_roster_frames(), None):
        assert (
            _quiet(resolve_keeper_identities, no_time, frames, identity="roster", roster=roster)[1].n_actions_left_out
            == 2
        )
    no_period = _missing(_kicks(), {1: "period_id", 2: "period_id"})
    assert (
        _quiet(resolve_keeper_identities, no_period, _roster_frames(), identity="roster", roster=roster)[
            1
        ].n_actions_left_out
        == 2
    )
    events = _quiet(
        resolve_keeper_identities,
        _missing(_roster_actions(), {0: "period_id", 1: "period_id"}),
        None,
        identity="roster",
        roster=roster,
    )[1]
    assert events.n_actions_left_out == 2
    native = _quiet(
        resolve_keeper_identities,
        _missing(_native_actions(), {1: "period_id", 2: "period_id"}),
        _native_frames(),
        identity="native",
    )[1]
    assert native.n_actions_left_out == 2


def _native_actions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "action_id": [0, 1, 2],
            "game_id": [1, 1, 1],
            "period_id": [1, 1, 1],
            "time_seconds": [5.0, 6.0, 6.0],
            "team_id": [10, 20, 20],
            "player_id": [101, 201, 202],
            "type_name": ["pass", "pass", "pass"],
        }
    )


def _native_frames() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "game_id": [1] * 5,
            "period_id": [1] * 5,
            "frame_id": [0, 0, 0, 1, 1],
            "time_seconds": [5.0, 5.0, 5.0, 6.0, 6.0],
            "team_id": [10, 20, pd.NA, 10, 20],
            "player_id": [910, 920, pd.NA, 910, 920],
            "is_ball": [False, False, True, False, False],
            "is_goalkeeper": [True, True, False, True, True],
            "is_goalkeeper_source": ["native"] * 5,
        }
    ).astype({"team_id": "Int64", "player_id": "Int64"})


def test_the_keeper_report_counts_the_rows_of_the_native_path() -> None:
    full = _quiet(resolve_keeper_identities, _native_actions(), _native_frames(), identity="native")[1]
    got = _quiet(
        resolve_keeper_identities,
        _missing(_native_actions(), {2: "period_id"}),  # keys no witness
        _missing(_native_frames(), {3: "time_seconds"}),  # no candidate of the link; frame 1 keeps its other row
        identity="native",
    )[1]
    assert (full.n_actions_left_out, full.n_frame_rows_left_out) == (0, 0)
    assert (got.n_actions_left_out, got.n_frame_rows_left_out) == (1, 1)


def test_the_duel_report_counts_an_action_with_no_period_or_no_time() -> None:
    base = {"game_id": "1", "period_id": 1, "team_id": "10", "player_id": "100", "result_id": 1}
    rows = [
        {"type_id": 9, "time_seconds": 5.0},
        {"type_id": 7, "time_seconds": 5.1, "team_id": "20", "player_id": "200", "result_id": 0},
        {"type_id": 9, "time_seconds": 59.0, "player_id": "300"},
        {"type_id": 7, "time_seconds": 60.0, "team_id": "20", "player_id": "400", "result_id": 0},
    ]
    actions = pd.DataFrame([{**base, **r, "action_id": i} for i, r in enumerate(rows)])
    assert extract_duels(actions)[1].n_actions_left_out == 0
    got = _quiet(extract_duels, _missing(actions, {0: "period_id", 2: "time_seconds"}))[1]
    assert got.n_actions_left_out == 2


def test_the_coordination_report_counts_a_frame_row_with_no_period_or_no_time() -> None:
    frames = make_coordination_match(seconds=60.0, hz=10.0, provider="sportec")
    params = dataclasses.replace(CoordinationParams(), n_surrogates=5, welch_segment_s=20.0)
    full = _quiet(compute_team_coordination, frames, params=params).report
    n = len(frames)
    got = _quiet(
        compute_team_coordination, _missing(frames, {n // 3: "period_id", n // 2: "time_seconds"}), params=params
    ).report
    assert full.n_frame_rows_left_out == 0
    assert got.n_frame_rows_left_out == 2
    assert full.merge(got).n_frame_rows_left_out == 2  # a merged report sums the count


def test_the_elastic_link_report_counts_a_frame_row_with_no_period_or_no_time() -> None:
    frames, actions = _alignable()
    players = np.flatnonzero(~frames["is_ball"].astype(bool).to_numpy())  # positions of the player rows
    at = {int(players[len(players) // 3]): "period_id", int(players[len(players) // 2]): "time_seconds"}
    full = _quiet(link_actions_to_frames_elastic, actions, frames)[1]
    got = _quiet(link_actions_to_frames_elastic, actions, _missing(frames, at))[1]
    assert full.n_frame_rows_left_out == 0
    assert got.n_frame_rows_left_out == 2


def test_the_rest_defense_ghost_frames_read_no_phantom_frame_and_count_the_row() -> None:
    model, _ = _fit_toy()
    frames = _committed_frame()
    r = 2  # "h1": a non-keeper row of team 1
    full_cf, full_prov, full = build_restdefense_ghost_frames(
        frames, which="rearguard", model=model, home_team_id="1", carrier=_carrier()
    )
    cf, prov, got = build_restdefense_ghost_frames(
        _missing(frames, {r: "period_id"}), which="rearguard", model=model, home_team_id="1", carrier=_carrier()
    )
    # the row is in no frame: no phantom frame, no false drop reason, no provenance row of its own
    assert got.n_frames_in == full.n_frames_in == 1
    assert got.drop_reasons == full.drop_reasons
    assert len(prov) == len(full_prov)
    assert got.n_frame_rows_left_out == 1 and full.n_frame_rows_left_out == 0
    # the counterfactual keeps the row unchanged
    assert len(cf) == len(full_cf)
    kept = cf[cf["player_id"].isin(["h1"])]
    assert len(kept) == 1
    assert (kept["x"].iloc[0], kept["y"].iloc[0]) == (frames["x"].iloc[r], frames["y"].iloc[r])


def test_the_duel_rating_report_carries_the_count_of_the_extraction() -> None:
    base = {"game_id": "1", "period_id": 1, "team_id": "10", "player_id": "100", "result_id": 1}
    rows = [
        {"type_id": 9, "time_seconds": 5.0},
        {"type_id": 7, "time_seconds": 5.1, "team_id": "20", "player_id": "200", "result_id": 0},
        {"type_id": 9, "time_seconds": 59.0, "player_id": "300"},
        {"type_id": 7, "time_seconds": 60.0, "team_id": "20", "player_id": "400", "result_id": 0},
    ]
    actions = pd.DataFrame([{**base, **r, "action_id": i} for i, r in enumerate(rows)])
    assert _quiet(compute_duel_ratings, actions)[1].n_actions_left_out == 0
    got = _quiet(compute_duel_ratings, _missing(actions, {0: "period_id", 2: "time_seconds"}))[1]
    assert got.n_actions_left_out == 2


def test_the_rest_defense_report_counts_a_frame_row_with_no_period_and_not_one_with_no_time() -> None:
    actions, frames = make_rest_defense_fixture()
    r = int(frames.index[(~frames["is_ball"]) & frames["frame_id"].eq(100)][1])  # a player row of frame 100
    full = _quiet(compute_rest_defense, actions, frames)[1]
    no_period = _quiet(compute_rest_defense, actions, _missing(frames, {r: "period_id"}))[1]
    no_time = _quiet(compute_rest_defense, actions, _missing(frames, {r: "time_seconds"}))[1]
    assert full.n_frame_rows_left_out == 0
    assert no_period.n_frame_rows_left_out == 1
    assert no_time.n_frame_rows_left_out == 0  # the row still keys its frame


def _gk_actions() -> pd.DataFrame:
    """One keeper pass (player 99, team 7) in period 1."""
    row = dict(game_id="g", period_id=1, action_id=1, type_id=22, player_id="99", team_id="7")
    return pd.DataFrame([row | dict(start_x=10.0, start_y=34.0, end_x=25.0, end_y=34.0)])


def _gk_frames() -> pd.DataFrame:
    """The keeper's frame: the keeper, four team-mates, one opponent and the ball."""
    rows = [_keeper_row(1), _p(1, 11, 7, 30.0, 20.0), _p(1, 12, 7, 30.0, 48.0), _p(1, 13, 7, 50.0, 34.0)]
    return to_typed_ids(pd.DataFrame([*rows, _p(1, 14, 7, 40.0, 10.0), _p(1, 21, 8, 20.0, 34.0), _ball(1)]))


def _gk_option_set(frames: pd.DataFrame) -> ReconstructedOptionSet:
    params = GkDecisionParams(reachability_min_xpass=0.0)
    return ReconstructedOptionSet(
        _gk_actions(), frames, xpass=_FakeXPass(), params=params, keeper_ids=["99"], frame_convention="per_action_ltr"
    )


def test_the_gk_decision_report_counts_a_frame_row_with_no_period() -> None:
    frames = _gk_frames()

    def run(f: pd.DataFrame) -> Any:
        return _quiet(compute_gk_decision_value, _gk_option_set(f))

    full, got, removed = run(frames), run(_missing(frames, {4: "period_id"})), run(frames.drop(index=4))
    assert full[1].n_frame_rows_left_out == 0
    assert got[1].n_frame_rows_left_out == 1
    assert full[1].n_scored == got[1].n_scored == 1  # non-vacuity: the decision is scored
    pd.testing.assert_frame_equal(got[0], removed[0])  # the row is in no frame: as absent


# One field, one meaning on every path: a path that returns before the main count, or that takes its counts from the
# caller, counts the same rows as the main path.


def _left_out(link: Callable[..., Any], actions: pd.DataFrame, frames: pd.DataFrame) -> int:
    """The frame-row count of the report of ``link``."""
    return _quiet(link, actions, frames)[1].n_frame_rows_left_out


def test_the_link_report_counts_the_frame_rows_of_a_call_with_no_action() -> None:
    frames = _two_players(4)
    no_action = pd.DataFrame([_action_row(0, 1, 0.0)]).iloc[:0]
    assert _left_out(link_actions_to_frames, no_action, frames) == 0
    assert _left_out(link_actions_to_frames, no_action, _missing(frames, {5: "period_id"})) == 1
    # a table without the column has no period in any row: counted, not refused (the call with no action returns)
    assert _left_out(link_actions_to_frames, no_action, frames.drop(columns="period_id")) == len(frames) == 8


def test_the_elastic_link_report_counts_the_frame_rows_of_a_call_with_no_action() -> None:
    frames, actions = _alignable()
    players = np.flatnonzero(~frames["is_ball"].astype(bool).to_numpy())  # positions of the player rows
    out = _missing(frames, {int(players[len(players) // 3]): "time_seconds"})
    assert _left_out(link_actions_to_frames_elastic, actions.iloc[:0], frames) == 0
    assert _left_out(link_actions_to_frames_elastic, actions.iloc[:0], out) == 1


def test_the_gk_decision_report_counts_the_frame_rows_when_the_caller_gives_its_own_drops() -> None:
    drops = {"no_frame": 0, "fov_cropped": 0}  # the caller's adapter drops, without the frame rows
    option_set = _gk_option_set(_missing(_gk_frames(), {4: "period_id"}))
    report = _quiet(compute_gk_decision_value, option_set, extra_drops=drops)[1]
    assert report.n_frame_rows_left_out == 1
    assert report.n_scored == 1  # non-vacuity: the decision is scored


# A frame-row count counts rows, not frames: each counter below meets a whole frame of more than one
# row with the value missing, and its count equals the rows of that frame that the function reads.


def _frame_out(frames: pd.DataFrame, frame_id: Any, col: str = "period_id") -> tuple[pd.DataFrame, int]:
    """``frames`` with ``col`` missing on every row of the frame ``frame_id``, and the number of those rows."""
    out = frames.copy()
    out[col] = out[col].astype("float64")
    rows = out["frame_id"].eq(frame_id).to_numpy(dtype=bool)
    out.loc[rows, col] = np.nan
    return out, int(rows.sum())


def test_the_ghost_frames_report_counts_the_rows_of_a_whole_frame() -> None:
    frames = multi_frame_in_domain(6)
    model = _fitted_model()[0]
    out, k = _frame_out(frames, sorted(frames["frame_id"].unique())[2])
    full = _quiet(build_ghost_frames, frames, model=model, home_team_id="1")[2]
    got = _quiet(build_ghost_frames, out, model=model, home_team_id="1")[2]
    assert k > 1 and got.n_frame_rows_left_out == k
    assert got.n_frames_in == full.n_frames_in - 1  # the frame is gone, not a phantom
    assert got.n_frames_scored + sum(got.drop_reasons.values()) == got.n_frames_in


def test_the_link_reports_count_the_rows_of_a_whole_frame() -> None:
    frames = _two_players(4)  # two rows a frame
    actions = pd.DataFrame([_action_row(a, 1, float(a)) for a in range(4)])
    out, k1 = _frame_out(frames, 1)
    out, k2 = _frame_out(out, 2, "time_seconds")
    assert _quiet(link_actions_to_frames, actions, out)[1].n_frame_rows_left_out == k1 + k2 == 4
    diag = _quiet(validate_time_base, actions, _frame_out(frames, 2)[0], on_mismatch="ignore")
    assert diag.n_frame_rows_left_out == 2
    eframes, eactions = _alignable()
    eout, k = _frame_out(eframes, sorted(eframes["frame_id"].unique())[len(eframes["frame_id"].unique()) // 3])
    assert k > 1 and _quiet(link_actions_to_frames_elastic, eactions, eout)[1].n_frame_rows_left_out == k


def test_the_keeper_report_counts_the_rows_of_a_whole_frame() -> None:
    # roster: frame 0 holds a seed row of each team and the ball row, which the path does not read (2 rows read)
    roster = _quiet(
        resolve_keeper_identities,
        _roster_actions(),
        _frame_out(_roster_frames(), 0)[0],
        identity="roster",
        roster={10: 901, 20: 902},
    )[1]
    assert roster.n_frame_rows_left_out == 2
    # native: frame 1 holds two keeper rows; the link leaves both out
    native_frames, k = _frame_out(_native_frames(), 1)
    native = _quiet(resolve_keeper_identities, _native_actions(), native_frames, identity="native")[1]
    assert k == 2 and native.n_frame_rows_left_out == k


def test_the_coordination_report_counts_the_rows_of_a_whole_frame() -> None:
    frames = make_coordination_match(seconds=60.0, hz=10.0, provider="sportec")
    params = dataclasses.replace(CoordinationParams(), n_surrogates=5, welch_segment_s=20.0)
    ids = sorted(frames["frame_id"].unique())
    out, k = _frame_out(frames, ids[len(ids) // 2])
    assert k > 1 and _quiet(compute_team_coordination, out, params=params).report.n_frame_rows_left_out == k


def test_the_rest_defense_reports_count_the_rows_of_a_whole_frame() -> None:
    model, _ = _fit_toy()
    two = pd.concat([_committed_frame(), _committed_frame().assign(frame_id=1001)], ignore_index=True)
    carrier = pd.concat([_carrier(), _carrier().assign(frame_id=1001)], ignore_index=True)
    out, k = _frame_out(two, 1001)
    full = build_restdefense_ghost_frames(two, which="rearguard", model=model, home_team_id="1", carrier=carrier)[2]
    got = build_restdefense_ghost_frames(out, which="rearguard", model=model, home_team_id="1", carrier=carrier)[2]
    assert k > 1 and got.n_frame_rows_left_out == k
    assert (full.n_frames_in, got.n_frames_in) == (2, 1)
    actions, frames = make_rest_defense_fixture()
    rout, rk = _frame_out(frames, 103)
    assert rk > 1 and _quiet(compute_rest_defense, actions, rout)[1].n_frame_rows_left_out == rk


def test_the_gk_decision_report_counts_the_rows_of_a_whole_frame() -> None:
    frames = pd.DataFrame([_keeper_row(1), _p(1, 11, 7, 30.0, 20.0), _p(1, 21, 8, 20.0, 34.0), _ball(1)])
    out, k = _frame_out(frames, 1)
    report = _quiet(compute_gk_decision_value, _gk_option_set(out))[1]
    assert k == 4 and report.n_frame_rows_left_out == k
    assert report.n_no_frame == 1  # non-vacuity: the decision has no frame
