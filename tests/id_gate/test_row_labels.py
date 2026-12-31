"""The row labels of a caller, in the strict packages (ADR-155).

Two matches joined with a plain ``pd.concat`` have each row label two times. A strict package takes a row by its place:
the values are those of a table with a label for each row, and an output with the labels of the caller keeps them.
"""

from __future__ import annotations

from functools import cache, partial
from typing import Any
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from silly_kicks import positioning
from silly_kicks.corners import FrameSnapshots
from silly_kicks.gkdv import _probe as keeper
from silly_kicks.restdefense import _arms as arms
from silly_kicks.restdefense import _probe as rearguard
from silly_kicks.restdefense import build_restdefense_ghost_frames
from silly_kicks.typed_ids import to_typed_ids
from tests.corners.test_keeper import keeper_frames
from tests.gkdv._fixtures import multi_frame_in_domain
from tests.id_gate import test_id_gate as G
from tests.id_gate import test_missing_value_gate as M
from tests.restdefense._fixtures import make_fitted_xt, make_rest_defense_fixture
from tests.restdefense.test_counterfactual import _carrier, _committed_frame
from tests.test_typed_ids import NO_CHECK, reached_functions
from tests.tracking.test_ghost_gk import _fitted_model
from tests.tracking.test_ghost_outfield_model import _fit_toy

FIRST = 10**9  # no table of a gate has such a label
REACHED = {name for name, _ in reached_functions()}
#: The functions with no call here. Each was read: it takes no row by its label.
READ = {
    *(NO_CHECK["they read no id"] + " " + NO_CHECK["they are protocols with no code"]).split(),
    *(
        "causal._confounders.join_layer2_confounders causal.opportunities.build_opportunities "
        "coordination._signals._build_coordination_signals coordination._signals.build_coordination_signals "
        "coordination._windows.resolve_stoppages corners._effectiveness.aggregate_chance_quality_by_feature "
        "corners._encode.compute_corner_run_encoding corners._routines.cluster_corner_routines "
        "corners._routines.compute_corner_routine_features corners._windows.add_corner_windows "
        "gk_decision._compute.summarize_gk_decision gk_decision._optionset.SkillCornerGIOptionSet.__init__ "
        "gk_decision._reconstruct.ReconstructedOptionSet.__init__ gkdv._arms.delta_das_batch "
        "gkdv._arms.delta_threat_suppression_batch gkdv._engine.provenance_to_targets "
        "gkdv._metric.aggregate_by_keeper positioning._compute.summarize_positioning_gap "
        "positioning._constraints.ReachabilityConstraint.is_feasible positioning._objectives.ThreatObjective.score "
        "restdefense._arms.merge_rest_defense restdefense._compute.summarize_rest_defense "
        "territorial_defense._arms.arm_a_threat_suppressed "
        "territorial_defense._compute.compute_territorial_defense "
        "territorial_defense._engine.classify_arm_a_domain territorial_defense._engine.select_arm_a_domain "
        "territorial_defense._probe.paired_vector_controls"
    ).split(),
}
#: Tests alone reach these two.
PROBES = ["restdefense._probe.impose_rearguard_dose", "restdefense._probe.paired_vector_controls"]
CALLED = [*sorted(REACHED - READ), *PROBES]


@cache
def _more() -> dict[str, tuple[Any, dict[str, pd.DataFrame]]]:
    """The calls that the gates have no builder for, and one whose answer they cannot read."""
    gk, line, xt = _fitted_model()[0], _fit_toy()[0], make_fitted_xt()
    a, f, g, h = map(to_typed_ids, (*make_rest_defense_fixture(), multi_frame_in_domain(3), _committed_frame()))
    goal_line, one = {"home_team_id": "1", "dose": "saturating_goalline"}, g[g["frame_id"] == g["frame_id"].iloc[0]]
    k_dose = partial(keeper.impose_defending_keeper_dose, model=gk, **goal_line)
    moved = {"model": line, "which": "rearguard", "carrier": _carrier()}
    l_dose = partial(rearguard.impose_rearguard_dose, **moved, **goal_line)
    assert len(k_dose(g)[1]) and len(l_dose(h)[1])  # a dose with no target moves no row
    capped = positioning.CappedContribution(positioning.PressureObjective(), cap=9.0)
    both, search = positioning.WeightedSum([(capped, 1.0)]), positioning.SimulatedAnnealing(positioning.SAParams(20))
    task = {"movable": one["player_id"].dropna().tolist()[:3], "objective": both, "constraints": []}

    k_arm = partial(arms.rest_defense_gk_deterrent, xt=xt, ghost_gk_model=gk, home_team_id="1")
    l_arm = partial(arms.rest_defense_outfield_deterrent, xt=xt, ghost_outfield_model=line, home_team_id="1")
    ghosts = partial(build_restdefense_ghost_frames, **moved, home_team_id="1")
    find = partial(positioning.optimise_positions, **task, optimizer=search, seed=0)

    def controls(module: Any) -> Any:
        return lambda **tables: module.paired_vector_controls(**tables, r=2, rng=np.random.default_rng(0))

    def snapshots(frames: pd.DataFrame) -> Any:
        return FrameSnapshots(frames).canonical_pair(1, "A", "left", 10.0, 12.0)

    return {
        "gkdv._probe.impose_defending_keeper_dose": (k_dose, {"frames": g}),
        "gkdv._probe.paired_vector_controls": (controls(keeper), {"frames": g, "targets": k_dose(g)[1]}),
        PROBES[0]: (l_dose, {"frames": h}),
        PROBES[1]: (controls(rearguard), {"frames": h, "targets": l_dose(h)[1]}),
        "restdefense._counterfactual.build_restdefense_ghost_frames": (ghosts, {"frames": h}),
        "restdefense._arms.rest_defense_gk_deterrent": (k_arm, {"actions": a, "frames": f}),
        "restdefense._arms.rest_defense_outfield_deterrent": (l_arm, {"actions": a, "frames": f}),
        "positioning._objectives.CappedContribution.score": (capped.score, {"frame": one}),
        "positioning._objectives.WeightedSum.score": (both.score, {"frame": one}),
        "positioning._optimizer.SimulatedAnnealing.optimize": (
            lambda frame: search.optimize(frame, **task, rng=np.random.default_rng(0)),
            {"frame": one},
        ),
        "positioning._solve.optimise_positions": (find, {"frame": one}),
        "corners._encode.FrameSnapshots.__init__": (snapshots, {"frames": keeper_frames()}),
    }


def _twice(row: Any) -> Any:
    """Two rows that stand three apart share a label: a player shares it with the ball, a keeper or an opponent."""
    return row // 6 * 3 + row % 3


def _labelled(kw: dict[str, Any], label: Any) -> dict[str, Any]:
    return {
        k: v.set_axis(FIRST + label(np.arange(len(v))), axis=0) if isinstance(v, pd.DataFrame) else v
        for k, v in kw.items()
    }


def test_each_function_that_a_caller_reaches_has_a_call_here_or_was_read() -> None:
    """A new function gets a case below by itself. It is red until it has a call, or stands in ``READ``."""
    assert READ <= REACHED - _more().keys() - {key.removeprefix("silly_kicks.") for key in M.KEYS}


@pytest.mark.parametrize(
    "name", [pytest.param(n, marks=[pytest.mark.slow] * (f"silly_kicks.{n}" in G.SLOW)) for n in CALLED]
)
def test_a_row_label_that_stands_two_times_names_no_other_row(name: str) -> None:
    fn, kw = _more()[name] if name in _more() else M._call_of(f"silly_kicks.{name}")
    one, two = (M._outcome(fn, _labelled(kw, label)) for label in (np.asarray, _twice))
    assert (one.raised, two.raised) == (None, None)
    assert M._norm(two.value) == M._norm(one.value)
    for a, b in zip(M._tables(one.value), M._tables(two.value), strict=True):
        given = [FIRST + _twice(x - FIRST) if isinstance(x, int) and x >= FIRST else x for x in a.index.tolist()]
        assert b.index.tolist() == given  # the label of the caller, or the label that the function makes
        columns = set(getattr(a, "columns", ()))
        whole = [v for v in kw.values() if isinstance(v, pd.DataFrame) and len(v) == len(a) and set(v) <= columns]
        assert not whole or FIRST in a.index  # a table that holds a whole table of the caller has its labels


@pytest.mark.parametrize("labels", [[5, 6, 7], [5, 5, 7]])
def test_an_objective_and_a_constraint_of_the_caller_get_its_labels(labels: list[int]) -> None:
    f, one = keeper_frames().head(3).set_axis(labels, axis=0), Mock(**{"score.return_value": 0.0})
    positioning.optimise_positions(f, movable=f["player_id"].tolist(), objective=one, constraints=[one])
    assert {(n, *args[-1].index) for n, args, _ in one.mock_calls} == {("score", *labels), ("is_feasible", *labels)}
