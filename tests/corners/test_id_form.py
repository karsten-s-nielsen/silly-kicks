"""Each public function of ``corners`` that reads an id refuses a table with another form, and names the adapter. A
missing id has one answer at each place that joins, groups, looks up or tests an id, for each mark of pandas."""

from __future__ import annotations

import functools
import inspect
import itertools

import numpy as np
import pandas as pd
import pytest

from silly_kicks import corners as C
from silly_kicks.spadl.config import actiontype_id
from silly_kicks.typed_ids import require_typed_ids
from tests.corners import test_keeper
from tests.id_gate._population import derive_population
from tests.spadl import test_restart_kicks as kicks

_ONE = pd.DataFrame({"game_id": ["7"], "corner_id": 0, "period_id": 1, "time_seconds": 10.0, "original_event_id": "e"})
_KICK = {"type_id": actiontype_id["corner_crossed"], "start_x": 105.0, "start_y": 68.0}
_CORNER = {"source_provider": "statsbomb", "corner_source": "spadl_corner", "t_outcome": 16.0, "kicker_player_id": "a2"}
_CORNER |= {"corner_kind": "direct", "t_init": 9.8, "t_target": 12.1}
_MOMENTS = ["init", "target"]
_ACTS = pd.DataFrame({"game_id": "7", "action_id": [3, 4, 5], "period_id": 1, "time_seconds": 12.5, "result_id": 1})
TABLES = {
    "corners": pd.concat([test_keeper.corner_table()] * 2, ignore_index=True).assign(**_CORNER, original_event_id="e"),
    "frames": test_keeper.keeper_frames().assign(original_event_id="e"),
    "contacts": _ONE.assign(time_seconds=11.5, frame_id=115, player_id="d1", contact_source="motion"),
    "gi": _ONE,
    "actions": _ACTS.assign(team_id=list("BAB"), type_id=[actiontype_id[t] for t in ("keeper_claim", "shot", "shot")]),
    "features": _ONE.assign(routine_feat_0=1.0),
    "chance_quality": _ONE.assign(n_shots=3.0, n_goals=1.0, sum_xg=0.5),
    "keeper": pd.DataFrame({"game_id": ["7", "8"], "gk_detected_fraction": 0.5}),
    "events": kicks._actions(kicks._GAP, kicks._frames({(150, 180): (104.6, 0.4)}, undetected=range(150, 181))),
    "possessions": kicks._given()["possessions"],
    "snapshots": _ONE.assign(player_id="a1", x=90.0, y=30.0, detected=True).merge(
        pd.DataFrame({"moment": _MOMENTS}), "cross"
    ),
    "runs": _ONE.assign(player_id="a1", x_i=90.0, y_i=30.0, x_t=99.0, y_t=34.0),
}


def _identify(events, possessions):
    return C.identify_corners(events, provider="skillcorner", possessions=possessions)


def _snapshots(corners, frames):
    """The picture of the kick with the two steps that read it, and the players of the corner's team at two times."""
    kick = frames[frames["frame_id"].eq(100)].assign(source_provider="snapshot")
    windows = C.add_corner_windows(corners.assign(corner_source="sb360_event"), kick, TABLES["contacts"])
    pair = C.FrameSnapshots(frames).canonical_pair(1, corners["attacking_team_id"].iat[0], "left", 10.0, 12.1)
    return C.add_corner_gk(windows, kick).assign(players=None if pair is None else len(pair))


def _numbered(actions):
    """Two corners of one game, or of none."""
    return C.identify_corners(pd.concat([actions.tail(1)] * 2).assign(**_KICK), provider="sportec")


def _rows(actions, frames):
    return C.prepare_corner_routine_training_data(actions.assign(**_KICK), frames, provider="sportec")


def _runs(snapshots):
    return pd.DataFrame({"n_runs": [len(C.corner_places_and_runs(snapshots)[2])]})


#: The public functions with a table that reads an id. Each argument is a name of ``TABLES``.
CALLS = {
    "identify_corners": _identify,
    "identify_corners: tokens": lambda events, gi: C.identify_corners(events, provider="skillcorner", gi=gi),
    "add_corner_windows": C.add_corner_windows,
    "add_corner_gk": C.add_corner_gk,
    "compute_corner_gk_coverage": C.compute_corner_gk_coverage,
    "compute_corner_chance_quality": C.compute_corner_chance_quality,
    "aggregate_chance_quality_by_feature": C.aggregate_chance_quality_by_feature,
    "cluster_corner_routines": C.cluster_corner_routines,
    "FrameSnapshots": C.FrameSnapshots,
    "prepare_corner_routine_training_data": _rows,
    "corner_places_and_runs": _runs,
    "corner_term_matrix": lambda runs: C.corner_term_matrix(runs, C.RunZoneModel()),
    "compute_corner_run_encoding": functools.partial(C.compute_corner_run_encoding, model=C.RunZoneModel()),
    "compute_corner_routine_features": lambda gi: C.compute_corner_routine_features(gi, model=C.CornerRoutineModel()),
}


def _tables(call):
    return {name: TABLES[name] for name in inspect.signature(call).parameters if name in TABLES}


@pytest.mark.parametrize(("call", "name"), [(call, name) for call in CALLS for name in _tables(CALLS[call])])
def test_a_whole_number_id_is_refused_and_the_adapter_is_named(call, name):
    tables = _tables(CALLS[call])
    with pytest.raises(TypeError, match=r"game_id is not in the one text form .* silly_kicks\.typed_ids\.to_typed_ids"):
        CALLS[call](**tables | {name: tables[name].assign(game_id=8).astype({"game_id": object})})  # of no other table


def test_no_public_function_is_left_out():
    entries = [e for e in derive_population().entries if e.module.startswith("silly_kicks.corners.")]
    reads_no_id = {"reflect_corners_to_canonical_side"}
    assert {e.owner[1] if e.owner else e.name for e in entries} - reads_no_id == {c.partition(":")[0] for c in CALLS}


MARKS = {"nan": np.nan, "None": None, "NA": pd.NA}
#: A call, the ids that get lost (``.a1``: in the rows that name a1), and values of the last row, as in 4.166.0.
#: ADR-155 changes two: a corner whose game is ``None`` has no contact, and one with no team has an answer on pandas 2.
PLACES = [
    (C.add_corner_windows, "corners.game_id gi.game_id", {"first_possession_time": 10.0, "first_contact_time": None}),
    (C.add_corner_windows, "corners.kicker_player_id", {"first_contact_time": 11.5}),
    (C.add_corner_windows, "contacts.player_id frames.player_id", {"winner_team_id": None}),
    (_snapshots, "corners.attacking_team_id frames.team_id", {"t_init": None, "players": None}),
    (_snapshots, "corners.original_event_id frames.original_event_id", {"gk_setup_source": "no_tracking"}),
    (_snapshots, "frames.player_id.a1", {"players": 4}),
    (_identify, "events.game_id.native", {"t_kick_earliest": None}),
    (_identify, "events.original_event_id possessions.original_event_id", {"t_kick_latest": None}),
    (_numbered, "actions.game_id", {"corner_id": 1}),
    (_rows, "frames.player_id", {"moment": "target"}),
    (_runs, "snapshots.game_id", {"n_runs": 1}),
    (_runs, "snapshots.player_id", {"n_runs": 1}),
    (C.compute_corner_chance_quality, "corners.game_id actions.game_id", {"n_shots": 0, "n_goals": 0}),
    (C.compute_corner_chance_quality, "actions.game_id.A", {"n_shots": 1, "n_goals": 1}),
    (C.aggregate_chance_quality_by_feature, "features.game_id chance_quality.game_id", {"weighted_mean_n_shots": 3.0}),
    (C.compute_corner_gk_coverage, "keeper.game_id", {"n_corners": 2}),
    (C.add_corner_gk, "corners.game_id actions.game_id", {"gk_setup_source": "no_tracking", "gk_intervention": None}),
    (C.add_corner_gk, "corners.attacking_team_id", dict(gk_setup_source="direction_unresolved", gk_intervention=None)),
    (C.add_corner_gk, "actions.game_id", {"gk_intervention_type": "none"}),
    (C.add_corner_gk, "actions.team_id", {"gk_intervention_type": "none"}),
    (C.add_corner_gk, "frames.team_id.gkA", {"gk_setup_source": "keeper_ambiguous"}),
    (C.add_corner_gk, "frames.player_id.gk", {"gk_setup_source": "keeper_ambiguous", "gk_detected_fraction": None}),
    (C.add_corner_gk, "frames.team_id.a1", {"gk_setup_n_attackers_within_2m": 0}),
    (C.add_corner_gk, "frames.player_id.a1", {"gk_setup_n_attackers_within_2m": 0}),
]


@pytest.mark.parametrize(("mark", "other"), itertools.product(MARKS, MARKS))
@pytest.mark.parametrize(("call", "lost", "expected"), PLACES)
def test_a_missing_id_has_one_answer_for_each_mark(call, lost, expected, mark, other):
    """The lost ids get the two marks in turn, so two tables, and two rows of one table, hold two marks."""
    tables, marks = _tables(call), itertools.cycle([MARKS[mark], MARKS[other]])
    for place in lost.split():
        name, column, *who = place.split(".")
        gone = tables[name].isin(who).any(axis=1) | (not who)
        ids = [next(marks) if g else i for i, g in zip(tables[name][column], gone, strict=True)]
        tables[name] = tables[name].assign(**{column: pd.Series(ids, index=gone.index, dtype=object)})
    require_typed_ids("the next function", answer := call(**tables))  # a table of the library is an input of it too
    row = answer.iloc[-1]
    assert {c: None if pd.isna(row[c]) else row[c] for c in expected} == expected
