"""The row labels of a caller, in the strict packages (ADR-155).

Two matches joined with a plain ``pd.concat`` have each row label two times. A table that the caller sorted has the
labels 0 to n-1 in another order, and a value that goes to a row by its label is then on another row, with no error.
A strict package takes a row by its place: the values are those of a table with a label for each row, and an output
with the labels of the caller keeps them.
"""

from __future__ import annotations

import importlib
from functools import cache, partial
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from silly_kicks import positioning
from silly_kicks.atomic.spadl import add_names as add_atomic_names
from silly_kicks.atomic.vaep import formula as atomic_formula
from silly_kicks.calibration import _features as features
from silly_kicks.calibration._xt import fit_frozen_xt
from silly_kicks.corners import FrameSnapshots
from silly_kicks.gkdv import _probe as keeper
from silly_kicks.match_outcome._collapse import collapse_team_xgs
from silly_kicks.restdefense import _arms as arms
from silly_kicks.restdefense import _probe as rearguard
from silly_kicks.restdefense import build_restdefense_ghost_frames
from silly_kicks.shot_stopping import compute_shot_stopping
from silly_kicks.spadl import add_names
from silly_kicks.spadl import config as spadlconfig
from silly_kicks.typed_ids import TEXT_ID_ENDINGS, to_typed_ids
from silly_kicks.vaep import VAEP
from silly_kicks.vaep import formula as vaep_formula
from silly_kicks.vaep.adjusted import adjusted_value
from silly_kicks.vaep.feature_framework import actiontype_categorical
from silly_kicks.win_probability import WinProbabilityModel
from silly_kicks.xsuccess import XSuccessModel
from silly_kicks.xsuccess._features import xsuccess_features
from silly_kicks.xtgk import (
    EmpiricalPossessionValue,
    GateConfig,
    PressureLevels,
    apply_resolved_gk_geometry,
    compute_xt_gk_v2,
    frame_present_null_pressure_count,
    run_gate_both_orientations,
    run_gate_with_ladder,
)
from silly_kicks.xthreat import (
    GridSpec,
    KDEParams,
    compute_holdout_nll,
    compute_holdout_nll_per_group,
    kde_smoothed_transition_matrix,
    singh_transition_matrix,
)
from tests.calibration.conftest import _single_match
from tests.corners.test_keeper import keeper_frames
from tests.gkdv._fixtures import multi_frame_in_domain
from tests.id_gate import _inputs as I
from tests.id_gate import test_id_gate as G
from tests.id_gate import test_missing_value_gate as M
from tests.id_gate._population import IDS_ALONE, NO_CHECK
from tests.restdefense._fixtures import make_fitted_xt, make_rest_defense_fixture
from tests.restdefense.test_counterfactual import _carrier, _committed_frame
from tests.test_typed_ids import reached_functions
from tests.tracking.test_ghost_gk import _fitted_model
from tests.tracking.test_ghost_outfield_model import _fit_toy
from tests.xtgk.conftest import three_band_cohort
from tests.xtgk.test_metric import _StubRho, _StubTurnover, _StubV

FIRST = 10**9  # no table of a gate has such a label
REACHED = {name for name, _ in reached_functions()}
KEYS = {key.removeprefix("silly_kicks.") for key in M.KEYS}  # the missing-value gate calls them
#: They take actions and read no id, and no gate can call them.
NO_ID = set(
    (
        "match_outcome._collapse.collapse_team_xgs vaep.feature_framework.actiontype_categorical "
        "xsuccess._features.xsuccess_features xtgk._diagnostics.frame_present_null_pressure_count "
        "xtgk._metric.compute_xt_gk_v2 xtgk._resolved_geometry.apply_resolved_gk_geometry "
        "xthreat._eval.compute_holdout_nll xthreat._transitions.kde_smoothed_transition_matrix "
        "xthreat._transitions.singh_transition_matrix"
    ).split()
)
#: The functions with no call here. Each was read: it takes no row by its label.
READ = (
    {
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
    - KEYS
    - NO_ID
)
#: They give a sorted table, with a new label for each row.
SORTED = {
    "atomic.spadl.utils.add_gk_distribution_metrics",
    "calibration._features.enrich_full",
    "calibration._features.enrich_invariant",
    "xtgk._retention_training.gk_retention_cohort",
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
        **_event_calls(xt),
    }


def _event_calls(xt: Any) -> dict[str, tuple[Any, dict[str, pd.DataFrame]]]:
    """The same for the packages that read events."""
    a, f, home = _single_match()
    carrier, trial = (
        {"carrier_params": {"tolerance_m": 3.0, "beta": 0.5, "gamma": 1.0}},
        {"k3": 2.0, "pre_seconds": 2.0, "min_displacement_m": 4.0},
    )
    base, links = features.enrich_invariant(actions=a, frames=f, xt=xt, **carrier)
    full = partial(features.enrich_full, xt=xt, home_team_id=home, **carrier, **trial)
    patch = partial(features.patch_trial_columns, home_team_id=home, **trial)
    two = to_typed_ids(add_names(I.fixture("SP")))
    one = two[two["game_id"] == two["game_id"].iloc[0]].reset_index(drop=True)
    grid, game = GridSpec(16, 12), pd.Series({"game_id": one["game_id"][0], "home_team_id": one["team_id"][0]})
    per_game = partial(compute_holdout_nll_per_group, singh_transition_matrix(two, grid), grid=grid)
    vaep, xs, p = VAEP(), XSuccessModel.bundled(), np.linspace(0.1, 0.9, len(one))
    vaep.fit(vaep.compute_features(game, one), vaep.compute_labels(game, one), random_state=0)
    rates: list[Any] = [(vaep.compute_features, ()), (vaep.rate, ()), (vaep.rate_adjusted, (xs,))]
    impact = partial(vaep.rate_ximpact, win_prob_model=WinProbabilityModel.bundled())
    kicks = to_typed_ids(three_band_cohort()).assign(
        is_gk_distribution=True, no_value=np.nan, xt_gk_origin_x=5.0, xt_gk_origin_y=34.0, xt_gk_dest_x=40.0
    )
    kicks["xt_gk_dest_y"] = kicks["end_y"]
    gate = {"xg_column": "xg", "pressure_column": "pressure", "cfg": GateConfig(effect_floor=0.005, n_min=3)}
    shots = two.assign(
        psxg=0.3,
        defending_gk_player_id="k" + two["game_id"],
        defending_gk_team_id="t",
        shot_blocked=pd.array([pd.NA] * len(two), "boolean"),
    )
    return {
        "calibration._features.enrich_invariant": (
            partial(features.enrich_invariant, xt=xt, **carrier),
            {"actions": a, "frames": f},
        ),
        "calibration._features.enrich_full": (full, {"actions": a, "frames": f}),
        "calibration._features.patch_trial_columns": (patch, {"base_actions": base, "frames": f, "links": links}),
        "calibration._xt.fit_frozen_xt": (
            lambda corpus_actions: fit_frozen_xt(corpus_actions, exclude_match_ids=[game["game_id"]], source="a").xt.xT,
            {"corpus_actions": two},
        ),
        "shot_stopping._compute.compute_shot_stopping": (
            partial(compute_shot_stopping, psxg_column="psxg"),
            {"actions": shots},
        ),
        "vaep.adjusted.adjusted_value": (
            partial(adjusted_value, p_scores_success=p, p_concedes_fail=p / 2, xsuccess=p[::-1]),
            {"actions": one},
        ),
        **{
            f"vaep.base.VAEP.{fn.__name__}": (
                lambda game_actions, fn=fn, more=more: fn(game, game_actions, *more),
                {"game_actions": one},
            )
            for fn, more in rates
        },
        "vaep.base.VAEP.rate_ximpact": (lambda game_actions: impact(game, game_actions, xs), {"game_actions": one}),
        "xtgk._empirical.EmpiricalPossessionValue.fit": (
            lambda actions: (
                EmpiricalPossessionValue().fit(actions, xg_column="xg", pressure_column="pressure")._surfaces
            ),
            {"actions": to_typed_ids(three_band_cohort())},
        ),
        "xthreat._eval.compute_holdout_nll_per_group": (per_game, {"holdout": two}),
        "xtgk._diagnostics.run_gate_with_ladder": (partial(run_gate_with_ladder, **gate), {"actions": kicks}),
        "xtgk._diagnostics.run_gate_both_orientations": (
            partial(run_gate_both_orientations, **gate),
            {"actions": kicks},
        ),
        "match_outcome._collapse.collapse_team_xgs": (
            partial(collapse_team_xgs, xg_column="psxg"),
            {"shots": shots.assign(possession_id=np.arange(len(shots)) // 3)},
        ),
        "vaep.feature_framework.actiontype_categorical": (
            partial(actiontype_categorical, spadl_cfg=spadlconfig),
            {"actions": one},
        ),
        "xsuccess._features.xsuccess_features": (xsuccess_features, {"actions": one}),
        "xtgk._diagnostics.frame_present_null_pressure_count": (
            partial(frame_present_null_pressure_count, pressure_col="no_value", frame_present_col="is_gk_distribution"),
            {"actions": kicks},
        ),
        "xtgk._metric.compute_xt_gk_v2": (
            partial(
                compute_xt_gk_v2,
                possession_value=_StubV(),
                retention=_StubRho(0.8),
                turnover_cost=_StubTurnover(),
                pressure_levels=PressureLevels().fit(kicks["pressure"]),
            ),
            {"actions": kicks, "retention_features": kicks[["pressure"]]},
        ),
        "xtgk._resolved_geometry.apply_resolved_gk_geometry": (apply_resolved_gk_geometry, {"actions": kicks}),
        "xthreat._eval.compute_holdout_nll": (
            partial(compute_holdout_nll, singh_transition_matrix(two, grid), grid=grid),
            {"holdout": two},
        ),
        "xthreat._transitions.kde_smoothed_transition_matrix": (
            partial(kde_smoothed_transition_matrix, grid=grid, params=KDEParams()),
            {"actions": two},
        ),
        "xthreat._transitions.singh_transition_matrix": (partial(singh_transition_matrix, grid=grid), {"actions": two}),
    }


def _id_columns(table: Any) -> list[str]:
    return [str(c) for c in table if str(c).endswith(TEXT_ID_ENDINGS)] if isinstance(table, pd.DataFrame) else []


def _once(row: Any) -> Any:
    return FIRST + row


def _twice(row: Any) -> Any:
    """Two rows that stand three apart share a label: a player shares it with the ball, a keeper or an opponent."""
    return FIRST + row // 6 * 3 + row % 3


def _in_another_order(row: Any) -> Any:
    """Each row has the label of its neighbour, so the labels are those of a fresh table."""
    return row ^ 1


def _labelled(kw: dict[str, Any], label: Any) -> dict[str, Any]:
    def new(v: Any) -> Any:
        if isinstance(v, list):
            return [new(one) for one in v]
        return v.set_axis(label(np.arange(len(v))), axis=0) if isinstance(v, (pd.DataFrame, pd.Series)) else v

    return {k: new(v) for k, v in kw.items()}


def test_each_function_that_a_caller_reaches_has_a_call_here_or_was_read() -> None:
    """A new function gets a case below by itself. It is red until it has a call, or stands in ``READ``."""
    assert READ <= REACHED - _more().keys() - KEYS


def _marks(name: str) -> list[pytest.MarkDecorator]:
    return [pytest.mark.slow] * (f"silly_kicks.{name}" in G.SLOW)


@pytest.mark.parametrize("label", [_twice, _in_another_order])
@pytest.mark.parametrize("name", [pytest.param(n, marks=_marks(n)) for n in CALLED])
def test_a_row_is_taken_by_its_place_and_not_by_its_label(name: str, label: Any) -> None:
    fn, kw = _more()[name] if name in _more() else M._call_of(f"silly_kicks.{name}")
    one, two = (M._outcome(fn, _labelled(kw, by)) for by in (_once, label))
    assert (one.raised, two.raised) == (None, None)
    assert M._norm(two.value) == M._norm(one.value)
    for a, b in zip(M._tables(one.value), M._tables(two.value), strict=True):
        if name in SORTED:
            continue
        given = [label(x - FIRST) if isinstance(x, int) and x >= FIRST else x for x in a.index.tolist()]
        assert b.index.tolist() == given  # the label of the caller, or the label that the function makes
        columns = set(getattr(a, "columns", ()))
        whole = [v for v in kw.values() if isinstance(v, pd.DataFrame) and len(v) == len(a) and set(v) <= columns]
        assert not whole or FIRST in a.index  # a table that holds a whole table of the caller has its labels


@pytest.mark.parametrize("name", [pytest.param(n, marks=_marks(n)) for n in CALLED])
def test_an_id_column_may_be_a_category_that_names_an_id_with_no_row(name: str) -> None:
    """A frame stores its team so (ADR-106), and a part of a table keeps the categories of the whole."""

    def wide(v: Any) -> Any:
        if isinstance(v, list):
            return [wide(one) for one in v]
        ids = _id_columns(v)
        return v.assign(**{c: v[c].astype("category").cat.add_categories("nobody") for c in ids}) if ids else v

    fn, kw = _more()[name] if name in _more() else M._call_of(f"silly_kicks.{name}")
    plain, category = (M._outcome(fn, given) for given in (kw, {k: wide(v) for k, v in kw.items()}))
    assert (plain.raised, category.raised) == (None, None)
    assert M._norm(category.value) == M._norm(plain.value)


#: They write into the table of their caller, by their contract (ADR-045).
IN_PLACE = ("atomic.vaep.features.play_left_to_right", "vaep.features.core.play_left_to_right")


@pytest.mark.parametrize("name", [pytest.param(n, marks=_marks(n)) for n in CALLED])
def test_a_call_does_not_change_a_table_of_its_caller(name: str) -> None:
    """The check gives the table of the caller back if it replaces nothing, so a write into it reaches the caller."""
    fn, kw = _more()[name] if name in _more() else M._call_of(f"silly_kicks.{name}")
    mine, before = ({k: M.V._fresh(v) for k, v in kw.items()} for _ in range(2))
    fn(**mine)
    pairs: list[Any] = [*zip(M._tables(mine), M._tables(before), strict=True)]
    assert all(a.equals(b) and a.index.equals(b.index) for a, b in pairs) == (name not in IN_PLACE)


#: Each function with the check, or with a table that it gives to one.
REFUSING = [n for n in CALLED if n not in {*IDS_ALONE, *PROBES, *NO_CHECK["they read no id"].split()}]


@pytest.mark.parametrize("name", [pytest.param(n, marks=_marks(n)) for n in REFUSING])
def test_one_id_column_of_numbers_is_refused(name: str) -> None:
    """Also by a function that gives its table to one that checks it."""
    fn, kw = _more()[name] if name in _more() else M._call_of(f"silly_kicks.{name}")
    tables = {k: v if isinstance(v, list) else [v] for k, v in kw.items()}
    ids = [(k, c) for k, (table, *_) in tables.items() for c in _id_columns(table)]
    assert ids
    for k, c in ids:
        new = [table.assign(**{c: pd.factorize(table[c])[0]}) for table in tables[k]]
        with pytest.raises(TypeError, match=rf"{c} is not .*silly_kicks\.typed_ids"):
            fn(**{**kw, k: new if isinstance(kw[k], list) else new[0]})


NUMBERS = pd.DataFrame({"game_id": [7, 8], "team_id": [1, 2], "team_attacking_direction": "ltr"})
TEXT = to_typed_ids(NUMBERS)
#: The steps with a check of their own that stand behind a public function or a script. ``t`` has one id as a number.
STEPS: list[tuple[str, Any]] = [
    ("atomic.vaep.features.xt_xfns", lambda fn, t: fn(model=make_fitted_xt())[0]([t])),
    ("calibration._carrier_objective._prepare_match", lambda fn, t: fn(t, TEXT)),
    ("calibration._carrier_objective._prepare_match", lambda fn, t: fn(TEXT, t)),
    ("expected_passing._training._cross_val_metrics", lambda fn, t: fn(t)),
    ("match_outcome._training._match_scorelines", lambda fn, t: fn(t, "xg")),
    ("mcp.server._geometry_agrees", lambda fn, t: fn(SimpleNamespace(frames=t, home_team_id="1"))),
    ("vaep.feature_framework._play_left_to_right", lambda fn, t: fn([t], "1", kinds={})),
    ("vaep.features.context._goalscore", lambda fn, t: fn(t, goals=None, owngoals=None)),
    ("vaep.formula._by_place", lambda fn, t: fn(t, None, None)),
    ("win_probability._model._build_interval_training", lambda fn, t: fn(t, None, None, None)),
    ("win_probability._training._attach_strength", lambda fn, t: fn(t, {})),
    ("win_probability._training._chronological_strength", lambda fn, t: fn(t)),
    ("xsuccess._training._match_folds", lambda fn, t: fn(t)),
    ("xsuccess._training._study_arrays", lambda fn, t: fn(t)),
]
#: The same for the steps that take match ids and no table.
STEPS_OF_IDS: list[tuple[str, Any]] = [
    ("calibration._cv.match_cv_splits", lambda fn: fn(NUMBERS["game_id"])),
    ("expected_passing._training._training_rows", lambda fn: fn(I.fixture("SP"), 7)),
    ("xsuccess._objective._cv_splits", lambda fn: fn([0, 1], [7, 8])),
    ("xsuccess._training._training_rows", lambda fn: fn(I.fixture("SP"), 7)),
]


def _step(name: str) -> Any:
    module, step = f"silly_kicks.{name}".rsplit(".", 1)
    return getattr(importlib.import_module(module), step)


@pytest.mark.parametrize("column", ["game_id", "team_id"])
@pytest.mark.parametrize(("name", "call"), STEPS)
def test_a_step_with_a_check_of_its_own_refuses_one_id_column_of_numbers(name: str, call: Any, column: str) -> None:
    with pytest.raises(TypeError, match=rf"{column} is not .*silly_kicks\.typed_ids"):
        call(_step(name), TEXT.assign(**{column: NUMBERS[column]}))


@pytest.mark.parametrize(("name", "call"), STEPS_OF_IDS)
def test_a_step_that_takes_match_ids_refuses_a_number(name: str, call: Any) -> None:
    with pytest.raises(TypeError, match=r"silly_kicks\.typed_ids"):
        call(_step(name))


@pytest.mark.parametrize("name", sorted(NO_ID))
def test_a_function_that_reads_no_id_gives_one_answer_for_text_and_for_numbers(name: str) -> None:
    fn, kw = _more()[name]
    ids = {c for table in kw.values() for c in _id_columns(table)}
    assert ids  # the call has an id to read
    numbers = {k: v.assign(**{c: pd.factorize(v[c])[0] for c in ids & {*v}}) for k, v in kw.items()}
    text, number = (fn(**given) for given in (kw, numbers))
    if isinstance(text, pd.DataFrame):
        text, number = (out.drop(columns=ids, errors="ignore") for out in (text, number))
    assert M._norm(text) == M._norm(number)


ENRICH = ["calibration._features.enrich_invariant", "calibration._features.enrich_full"]
MARKS = (None, np.nan, pd.NA)


@pytest.mark.parametrize("name", ["vaep.base.VAEP.rate", *ENRICH])
def test_a_period_or_a_frame_as_text_is_its_number(name: str) -> None:
    fn, kw = _more()[name]
    keys = [(k, c) for k, v in kw.items() if isinstance(v, pd.DataFrame) for c in ("period_id", "frame_id") if c in v]
    assert keys
    for k, c in keys:
        assert M._norm(fn(**{**kw, k: kw[k].astype({c: str})})) == M._norm(fn(**kw)), (k, c)


@pytest.mark.parametrize("name", ENRICH)
def test_a_player_of_a_frame_with_no_team_has_one_answer_for_each_mark(name: str) -> None:
    fn, kw = _more()[name]
    team = kw["frames"]["team_id"].astype(object)
    none = np.arange(len(team)) % 3 == 0
    answers = [M._norm(fn(**{**kw, "frames": kw["frames"].assign(team_id=team.mask(none, m))})) for m in MARKS]
    assert answers[0] == answers[1] == answers[2]


@pytest.mark.parametrize("fn", ["value", "offensive_value", "defensive_value"])
@pytest.mark.parametrize(("formula", "names"), [(vaep_formula, add_names), (atomic_formula, add_atomic_names)])
def test_a_probability_belongs_to_the_action_in_its_place(formula: Any, names: Any, fn: str) -> None:
    actions = names(to_typed_ids(I.fixture("AT" if formula is atomic_formula else "SP")))
    scores, concedes = (pd.Series(np.random.default_rng(seed).random(len(actions))) for seed in (0, 1))
    want = getattr(formula, fn)(actions.reset_index(drop=True), scores, concedes)
    for label in (_once, _twice, _in_another_order):
        rows = label(np.arange(len(actions)))
        for given, p, q in (
            (actions.set_axis(rows, axis=0), scores, concedes),
            (actions, scores.set_axis(rows), concedes.set_axis(rows)),
        ):
            got = getattr(formula, fn)(given, p, q)
            assert got.index.equals(given.index)
            assert np.array_equal(got.to_numpy(), want.to_numpy(), equal_nan=True)
    for given, n in ((actions, len(actions) - 1), (actions[:0], 1)):
        with pytest.raises(ValueError, match="Length mismatch"):
            getattr(formula, fn)(given, scores[:n], concedes[:n])


@pytest.mark.parametrize("labels", [[5, 6, 7], [5, 5, 7]])
def test_an_objective_and_a_constraint_of_the_caller_get_its_labels(labels: list[int]) -> None:
    f, one = keeper_frames().head(3).set_axis(labels, axis=0), Mock(**{"score.return_value": 0.0})
    positioning.optimise_positions(f, movable=f["player_id"].tolist(), objective=one, constraints=[one])
    assert {(n, *args[-1].index) for n, args, _ in one.mock_calls} == {("score", *labels), ("is_feasible", *labels)}
