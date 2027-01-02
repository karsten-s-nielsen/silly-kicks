"""An action with no time (R) and the values of the other rows (ADR-141, ADR-146): one entry for each function.

Each value of a row is right or it is missing with a mark. The right value is the one that each place of R gives, and
the places come from :mod:`tests.invariants._no_time`. An entry has a table in which each answer is sure and, where a
place of R can change one, a table in which an answer is open.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pandas as pd
import pytest

from silly_kicks import tracking
from silly_kicks.atomic.spadl import config as atomicconfig
from silly_kicks.atomic.spadl import utils as atomic_su
from silly_kicks.causal.opportunities import build_opportunities
from silly_kicks.coordination import (
    CoordinationParams,
    compute_team_coordination,
    period_windows,
    possession_windows_from_actions,
)
from silly_kicks.corners import compute_corner_chance_quality, identify_corners
from silly_kicks.match_outcome import compute_match_outcome
from silly_kicks.restdefense import compute_rest_defense
from silly_kicks.restdefense._windows import select_rest_defense_samples
from silly_kicks.spadl import config as spadlconfig
from silly_kicks.spadl import utils as su
from silly_kicks.team_metrics import compute_team_kpis
from silly_kicks.tracking import features as tf
from silly_kicks.tracking import resolve_defended_goals
from silly_kicks.tracking.defensive_credit import DefensiveCreditParams, compute_defensive_credits
from silly_kicks.tracking.defensive_credit._rules import RuleContext, _resulting_shot
from silly_kicks.typed_ids import to_typed_ids
from silly_kicks.vaep import formula
from silly_kicks.vaep import labels as vaep_labels
from silly_kicks.win_probability import WinProbabilityModel, compute_win_probability, goal_leverage
from silly_kicks.win_probability._model import _build_interval_training
from silly_kicks.xg import xg_features
from silly_kicks.xtgk import EmpiricalPossessionValue, EmpiricalTurnoverValue, _empirical, _turnover
from silly_kicks.xtgk._possession_value import flat_zones
from silly_kicks.xtgk._retention_labels import retains
from tests._perf_structural import call_counter
from tests.causal._fixtures import META
from tests.coordination._fixtures import make_coordination_match
from tests.id_gate import test_id_gate as G
from tests.invariants._no_time import (
    IS_R,
    OPEN_ROWS,
    OWN_ROW,
    TWO_GAPS,
    Entry,
    _cell,
    actions,
    compare,
    frames,
    three_places,
)
from tests.tracking._add_star_catalogue import _ball_contact_scene, _elastic_sync_scene, _fresh_xt

pytestmark = pytest.mark.filterwarnings("ignore")


def _by_action(answers: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """``answers``, one row for each row of ``table`` in its order, named by the match and the action."""
    names = pd.MultiIndex.from_arrays([table["game_id"].astype("int64"), table["action_id"].to_numpy()])
    return answers.set_axis(names, axis=0)


def _members(table: pd.DataFrame) -> pd.DataFrame:
    """For each action the actions with a time in its possession up to its own place, and for R also the next one: the
    number of a possession is a name."""
    out: list = []
    for _, match in table.groupby("game_id", sort=False):
        timed, number = ~match[IS_R].to_numpy(dtype=bool), match["possession_id"].to_numpy(dtype=object)
        number = np.where(pd.isna(number), -1, number)
        for i, own in enumerate(number):
            last = i if timed[i] else next((k for k in range(i, len(match)) if timed[k]), i)
            held = np.flatnonzero(timed & (number == own))
            out.append(None if own == -1 else tuple(held[held <= last]))
    return _by_action(pd.DataFrame({"possession_id": pd.Series(out, dtype=object)}), table)


def _next_touch(table):
    return _by_action(su.resolve_next_touch_receiver(table).to_frame("receiver").reset_index(drop=True), table)


def _added(function, *columns, **arguments):
    """The columns that an ``add_*`` function gives."""

    def answers(table):
        out = function(table, **arguments)
        return _by_action(out[list(columns)], out)

    return answers


def _by_cell(table, at):
    """One value for each action from a fitted surface: each action of a made table starts in a cell of its own."""
    zones = flat_zones(table["start_x"], table["start_y"])
    return [at(int(zone)) for zone in zones]


#: The answers of a strict package: its tables hold text ids (ADR-155).
def _typed(answers):
    return lambda *tables: answers(*map(to_typed_ids, tables))


def _turnover_targets(window_seconds):
    """The xG that a turnover brings into the mean of its cell; missing for an action that is in no mean."""

    @_typed
    def answers(table):
        fitted = EmpiricalTurnoverValue(window_seconds=window_seconds, min_support=1).fit(
            table, xg_column="xg", pressure_column="pressure"
        )

        def at(zone):
            levels: list[Any] = [p for p in (1, 2, 3) if fitted.support(p).ravel()[zone]]
            return fitted.value(zone, levels[0]) if levels else np.nan

        return _by_action(pd.DataFrame({"target": _by_cell(table, at)}), table)

    return answers


@_typed
def _possession_outcomes(table):
    """The outcome that each action brings into the mean of its cell. A second match brings a known 1 into each cell,
    so a mean of 1 says that the action is in no mean."""
    table = su.add_possessions(table)
    ones = table.assign(game_id="-1", possession_id=0, type_id=spadlconfig.actiontype_id["pass"], xg=np.nan)
    shot = ones.iloc[[-1]].assign(type_id=spadlconfig.actiontype_id["shot"], xg=1.0, start_x=104.0, start_y=67.0)
    both = pd.concat([table, ones, shot], ignore_index=True)
    out = {}
    for aggregation in ("first_shot", "noisy_or", "sum"):
        fitted = EmpiricalPossessionValue().fit(
            both, xg_column="xg", pressure_column="pressure", aggregation=aggregation
        )
        means = _by_cell(table, lambda zone, f=fitted: sum(f.value(zone, p) for p in (1, 2, 3)))
        out[aggregation] = [np.nan if mean == 1.0 else 2 * mean - 1 for mean in means]
    return _by_action(pd.DataFrame(out), table)


def _labels(**arguments):
    """The labels of VAEP, as they are and with the xG."""

    @_typed
    def answers(table):
        if arguments.get("window") == "possession":
            table = su.add_possessions(table)
        out = {}
        for label in (vaep_labels.scores, vaep_labels.concedes):
            for column in (None, "xg"):
                name = f"{label.__name__}{' with xG' if column else ''}"
                out[name] = label(table, xg_column=column, **arguments).iloc[:, 0].astype(object).to_numpy()
        return _by_action(pd.DataFrame(out), table)

    return answers


@_typed
def _values(table):
    """The two chances of a row are never equal: with equal ones the VAEP value of the next row reads no gap."""
    k = np.arange(len(table))
    return _by_action(formula.value(table, pd.Series(0.01 * (k + 1)), pd.Series(0.003 * (k + 2))), table)


def _corners(table):
    out = identify_corners(to_typed_ids(table), provider="statsbomb")
    answers = out[["corner_id", "corner_kind", "attacking_team_id"]]
    return answers.set_axis(pd.MultiIndex.from_frame(out[["game_id", "action_id"]].astype("int64")), axis=0)


def _corner_chances(table):
    table = to_typed_ids(table)
    games = table["game_id"].unique()
    corners = pd.DataFrame({"game_id": games, "corner_id": 0, "period_id": 1, "t_kick": 10.0, "t_outcome": 16.0})
    out = compute_corner_chance_quality(corners, table, xg_column="xg")
    answers = out.drop(columns=["game_id", "corner_id", "chance_source"], errors="ignore")
    return answers.set_axis(pd.MultiIndex.from_frame(out[["game_id", "corner_id"]].astype("int64")), axis=0)


@_typed
def _shot_place(table):
    out = xg_features(table)
    return _by_action(out[["after_set_piece"]], table.loc[out.index])


def _figures_of_the_boundaries(table):
    given = su.add_possessions(table)
    out = su.boundary_metrics(heuristic=given["possession_id"], native=(table["team_id"] != 1).cumsum())
    return pd.DataFrame([dict(out)], index=pd.MultiIndex.from_tuples([(1, "match")]))


#: What an action that is linked to a frame says of it. R has another frame at each place (spec 3.7).
_LINK = frozenset({"frame_id", "time_offset_seconds", "n_candidate_frames", "link_quality_score"})


def _new(table, out):
    """The columns that a function adds to its actions."""
    return _by_action(out[[c for c in out.columns if c not in table.columns]], out)


def _named(out, *names):
    """A table whose rows are named by some of its columns."""
    return out.drop(columns=[*names, "game_id"]).set_axis(
        pd.MultiIndex.from_arrays([out["game_id"].astype("int64"), *(out[c].to_numpy() for c in names)]), axis=0
    )


def _figures(function, **arguments):
    """The figures of a match. A figure that the report calls open is read as missing."""

    @_typed
    def answers(table):
        out, report = function(table, xg_column="xg", with_range=True, **arguments)
        out = _named(out, "team_id").astype(float).drop(columns=["n_open_spells", "n_open_shots"], errors="ignore")
        for figure in report.open_figures:
            out.loc[(int(figure.game_id), figure.team_id), figure.figure] = np.nan
        return out

    return answers


def _games(table):
    return pd.DataFrame({"game_id": table["game_id"].unique(), "home_team_id": "1"})


@_typed
def _chances_to_win(table):
    """The probabilities. Those with the mark of an unknown end of the match are read as missing."""
    out, _ = compute_win_probability(table, model=WinProbabilityModel.bundled(), games=_games(table))
    chances = ["p_win", "p_draw", "p_loss"]
    out[chances] = out[chances].mask(out["win_prob_source"].eq("scored_end_unknown"))
    return _named(out[["game_id", "action_id", *chances, "win_prob_source"]], "action_id")


@_typed
def _leverage(table):
    out = goal_leverage(table, model=WinProbabilityModel.bundled(), games=_games(table))
    return _by_action(out.to_frame("leverage"), table)


@_typed
def _hazard_rows(table):
    """The training rows of the win probability, named by the match, the minutes to its end and the team."""
    x, y, games = _build_interval_training(table, _games(table), None, WinProbabilityModel().params)
    rows = pd.DataFrame(x, columns=["score", "left", "strength", "home", "red"]).assign(scored=y, game_id=games)
    return _named(rows.dropna().astype({"game_id": "int64"}), "left", "home")


@_typed
def _windows(table, pictures):
    """The windows, each named by its first second."""
    out = possession_windows_from_actions(table, pictures)
    columns = ["game_id", "start_time_s", "end_time_s", "attacking_team_id", "terminal_action", "terminal_team_id"]
    return _named(out[columns].astype(object), "start_time_s")


def _keeper_rows(table, pictures):
    x, _, meta = tracking.prepare_ghost_gk_training_data(
        pictures, home_team_id=1, actions=table, subsample_fps=None, return_meta=True
    )
    rows = pd.concat([meta[["game_id", "frame_id", "gk_team_id"]], x[["score_diff", "phase"]]], axis=1)
    return _named(rows, "frame_id", "gk_team_id")


def _outfield_rows(table, pictures):
    out = tracking.prepare_ghost_outfield_training_data(pictures, table, home_team_id=1, both_teams=True)
    return _named(
        out[["game_id", "frame_id", "team_id", "slot_index", "score_diff", "phase"]],
        "frame_id",
        "team_id",
        "slot_index",
    )


def _cross_rows(table, pictures):
    x, y, _, meta = tracking.prepare_xcross_training_data(pictures, table, home_team_id=1, return_meta=True)
    rows = meta[["game_id", "frame_id"]].assign(label=y, score=x["score_differential"].to_numpy())
    return _named(rows, "frame_id")


def _shot_rows(table, pictures):
    _, y, _, keys = tracking.prepare_xshot_training_data(pictures, table, home_team_id=1, return_keys=True)
    return _named(keys[["game_id", "frame_id"]].assign(label=y), "frame_id")


@_typed
def _spells(table, pictures):
    out = build_opportunities(pictures, table, home_team_id="1", model_metadata=META)
    return _named(out[["game_id", "entry_frame_id", "score_differential", "Z", "Y"]], "entry_frame_id")


def _stoppages(table, pictures):
    out = tracking.with_stoppage_state(pictures, spans=tracking.event_stoppage_spans(table))
    return _named(out.loc[out["is_ball"], ["game_id", "frame_id", "stoppage_state"]], "frame_id")


def _with_flags(table):
    """The columns that a credit reads beside those of SPADL, none of them known."""
    unknown = pd.array([pd.NA] * len(table), dtype="boolean")
    return table.assign(shot_blocked=unknown, cross_blocked=unknown, shot_on_target_derived=unknown)


def _receivers(table, pictures):
    out = tracking.prepare_receiver_training_data(table, pictures)
    return _named(out[["game_id", "action_id", "candidate_id", "label"]], "action_id", "candidate_id")


def _credit_rows(table, pictures):
    out = compute_defensive_credits(_with_flags(table), pictures, xg_column="xg", xt=_fresh_xt())
    return _named(out[["game_id", "action_id", "player_id", "rule", "signed_value"]], "action_id", "player_id", "rule")


_THROUGH_BALL = "1 pass 0 by=10 at=60,30 to=99,30"


def _secured(table):
    """The possession after each pass that takes out a line at x = 0, which no made action stands behind."""
    out = tracking.secured_reception(table, pd.Series(0.0, index=table.index))
    return _by_action(out.to_frame().reset_index(drop=True), table)


#: With each place of R in one possession with it, the fouls of team 2 are most of the possession of the free kick.
_FOUL_BEFORE_A_FOUL = actions("1 pass 1", "2 foul ?", "2 foul 9", "1 freekick_short 10", "1 pass 20", "1 pass 21")
_OPEN_ROWS_OF_TWO_TEAMS = actions("1 pass 1", "2 foul ?", "2 foul 9", "1 freekick_short 10", "1 pass ?", "1 pass 20")


@_typed
def _losses(table, pictures):
    goals = resolve_defended_goals(pictures)
    out = select_rest_defense_samples(table, pictures, goal_map=goals)
    out["gate_drop_reason"] = out["gate_drop_reason"].fillna("a sample")
    return _named(out[["game_id", "action_id", "is_possession_loss", "gate_drop_reason"]], "action_id")


_STOP_AND_GO = dataclasses.replace(CoordinationParams(), n_surrogates=0, welch_segment_s=20.0, max_stoppage_s=5.0)
_WINDOW_EDGES = (0.0, 18.0, 32.0, 48.0, 62.0, 98.0)


@_typed
def _coordination(table, pictures):
    """Each family of the coordination of the two teams in three windows of a caller, in one table."""
    one = period_windows(pictures).assign(window_source="caller")
    windows = pd.concat([one] * 3, ignore_index=True).assign(
        window_id=range(3), start_time_s=_WINDOW_EDGES[::2], end_time_s=_WINDOW_EDGES[1::2]
    )
    result = compute_team_coordination(
        pictures, windows=windows, actions=table, params=_STOP_AND_GO, levels=("team_team",)
    )
    parts = []
    for family in ("pair", "spectral", "cluster_team", "cluster_player", "team_sync", "rsi"):
        out = getattr(result, family)
        keys = [c for c in out.columns if not c.startswith("coord_")]
        names = out[keys].astype(object).map(str).agg("/".join, axis=1)
        parts.append(out.drop(columns=keys).astype(object).set_axis([f"{family}/{name}" for name in names], axis=0))
    both = pd.concat(parts)
    return both.set_axis(pd.MultiIndex.from_product([[1], both.index]), axis=0)


def _frames_to(end: float, step: float = 0.5):
    return frames(*np.arange(0.0, end + step / 2, step).round(3))


def _atomic(table):
    """A made table in the columns of Atomic-SPADL, row for row: its types have the same name in both."""
    kinds = table["type_name"].map(atomicconfig.actiontype_id).astype("int64")
    move = {"dx": table["end_x"] - table["start_x"], "dy": table["end_y"] - table["start_y"]}
    out = table.rename(columns={"start_x": "x", "start_y": "y"}).assign(type_id=kinds, **move)
    return out.drop(columns=["end_x", "end_y", "result_id", "result_name"])


def _seen(answers, pictures, tables, **named) -> dict[str, Any]:
    """An entry whose function reads the frames of one match."""
    seconds = tuple(sorted(pictures["time_seconds"].unique()))
    return {
        "answers": lambda table: answers(table, pictures),
        "tables": tables,
        "moments": seconds,
        "many": False,
        **named,
    }


REGISTRY: dict[str, Entry] = {
    "next touch": Entry(
        holds=("silly_kicks.spadl.utils.resolve_next_touch_receiver",),
        answers=_next_touch,
        tables={
            "sure": actions("1 pass 0 by=10", "1 pass ? by=11", "2 pass 5 by=20", "2 pass 9 by=21"),
            OWN_ROW: actions("1 pass 0 by=10", "1 pass ? by=11", "1 pass 5 by=12", "2 pass 9 by=21"),
        },
    ),
    "turnover": Entry(
        holds=("silly_kicks.xtgk._turnover.EmpiricalTurnoverValue.fit",),
        answers=_turnover_targets(None),
        tables={
            "sure": actions("1 pass 0 fail", "2 pass 1", "2 shot ? xg=0.4", "2 shot 6 xg=0.2", "1 goalkick 30"),
            OWN_ROW: actions("1 pass 0", "1 pass ? fail", "2 pass 4", "2 shot 6 xg=0.2", "1 goalkick 30"),
            "open": actions("1 pass 8 fail", "1 foul ?", "2 freekick_short 18", "2 shot 20 xg=0.3", "1 pass 40"),
            "two in a gap": actions("1 pass 8 fail", "1 foul ?", "1 foul ?", "2 shot 20 xg=0.3", "1 pass 40"),
            TWO_GAPS: actions(
                "1 pass 0", "2 goalkick ?", "2 pass 9", "2 pass 12 fail", "2 foul ?", "1 shot 20 xg=0.2", "1 pass 40"
            ),
        },
        limits=(7.0,),
        many=False,
    ),
    "turnover in a window": Entry(
        holds=("silly_kicks.xtgk._turnover.EmpiricalTurnoverValue.fit",),
        answers=_turnover_targets(10.0),
        tables={
            "sure": actions("1 pass 0 fail", "2 pass 1", "2 shot ? xg=0.4", "2 shot 6 xg=0.2", "1 goalkick 30"),
            OWN_ROW: actions("1 pass 0", "1 pass ? fail", "2 pass 4", "2 shot 6 xg=0.2", "1 goalkick 30"),
            "open": actions("1 pass 0 fail", "2 pass 5", "2 shot ? xg=0.4", "1 goalkick 14", "1 pass 16"),
            "last": actions("1 pass 0 fail", "2 pass 5", "2 shot ? xg=0.4"),
            "limit": actions("1 pass 0 fail", "2 pass 4", "2 pass ?", "2 pass 8", "2 shot 10 xg=0.4", "1 goalkick 14"),
        },
        limits=(7.0, 10.0),
        many=False,
    ),
    "possession value": Entry(
        holds=("silly_kicks.xtgk._empirical.EmpiricalPossessionValue.fit",),
        answers=_possession_outcomes,
        tables={
            "sure": actions("1 pass 0", "1 pass ?", "1 pass 4", "1 shot 6 xg=0.2", "2 goalkick 20", "2 pass 22"),
            "open": actions("1 pass 0", "1 pass 3", "1 shot ? xg=0.3", "1 pass 13", "2 pass 15"),
            "two in a gap": actions("1 pass 0", "1 pass 3", "1 pass ?", "1 shot ? xg=0.3", "1 pass 15", "2 pass 17"),
            TWO_GAPS: actions(
                "1 pass 0", "2 goalkick ?", "2 pass 9", "2 pass 12", "2 pass ?", "2 shot 20 xg=0.2", "1 pass 40"
            ),
        },
        limits=(7.0,),
        many=False,
    ),
    "corners": Entry(
        holds=("silly_kicks.corners._identify.identify_corners",),
        answers=_corners,
        tables={"sure": actions("1 corner_crossed 5", "2 pass 9", "2 corner_short ?", "1 corner_crossed 60")},
    ),
    "retention": Entry(
        holds=("silly_kicks.xtgk._retention_labels.retains",),
        answers=_typed(lambda t: _by_action(retains(t).to_frame(), t)),
        tables={
            "sure": actions(
                "1 goalkick 0", "1 pass 2", "1 pass ?", "1 shot 5", "2 goalkick 25", "2 pass 27", "2 pass 45"
            ),
            "open": actions("1 goalkick 0", "1 pass 2", "2 pass ?", "2 pass 20", "2 pass 45"),
            "between the ends": actions(
                "1 pass 0", "1 foul 1", "2 freekick_short ?", "2 pass 9.5", "2 pass 13.5", "2 pass 30"
            ),
            "last": actions("1 goalkick 0", "1 pass 2", "2 pass ?"),
            "limit": actions("1 goalkick 0", "1 pass 2", "1 pass ?", "1 pass 6", "2 pass 10", "2 pass 30"),
            "two in a gap": actions("1 pass 0", "1 foul 1", "1 foul ?", "2 pass ?", "2 pass 13", "2 pass 30"),
            TWO_GAPS: actions(
                "1 pass 0", "2 goalkick ?", "2 pass 9", "2 pass 12", "1 pass ?", "1 pass 20", "2 pass 40"
            ),
        },
        limits=(7.0, 10.0),
    ),
    "labels in a time": Entry(
        holds=("silly_kicks.vaep.labels.scores", "silly_kicks.vaep.labels.concedes"),
        answers=_labels(window="time", window_seconds=10.0),
        tables={
            "sure": actions("1 pass 0", "2 pass 2", "1 shot ? xg=0.3", "2 pass 6", "2 pass 20"),
            "open": actions("1 pass 0", "2 pass 2", "1 shot 5 xg=0.1", "1 shot ? xg=0.5", "2 pass 30"),
            "last": actions("1 pass 0", "2 pass 2", "1 shot ? xg=0.3"),
            "limit": actions("1 pass 0", "2 pass 2", "1 pass ?", "1 pass 6", "1 shot 10 xg=0.2", "2 pass 30"),
            "two in a gap": actions("1 pass 0", "2 pass ?", "1 shot ? xg=0.2", "2 pass 14", "2 pass 30"),
        },
        limits=(10.0,),
    ),
    "labels in a possession": Entry(
        holds=("silly_kicks.vaep.labels.scores", "silly_kicks.vaep.labels.concedes"),
        answers=_labels(window="possession"),
        tables={
            "sure": actions("1 pass 0", "1 pass ?", "1 pass 4", "1 shot 6 xg=0.2", "2 goalkick 20", "2 pass 22"),
            "open": actions("1 pass 0", "1 pass 3", "1 shot ? xg=0.3", "1 pass 13", "2 pass 15"),
            "two in a gap": actions("1 pass 0", "1 pass 3", "1 pass ?", "1 shot ? xg=0.3", "1 pass 15", "2 pass 17"),
            TWO_GAPS: actions(
                "1 pass 0", "2 goalkick ?", "2 pass 9", "2 pass 12", "2 pass ?", "2 shot 20 xg=0.2", "1 pass 40"
            ),
        },
        limits=(7.0,),
    ),
    "chances after a corner": Entry(
        holds=("silly_kicks.corners._effectiveness.compute_corner_chance_quality",),
        answers=_corner_chances,
        tables={
            "sure": actions("1 corner_crossed 10", "1 shot ? xg=0.3", "2 pass 15", "2 pass 30"),
            "open": actions("1 corner_crossed 10", "2 clearance 13", "1 shot ? xg=0.3", "2 goalkick 40"),
            "last": actions("1 corner_crossed 10", "2 clearance 13", "1 shot ? xg=0.3"),
            "limit": actions("1 corner_crossed 10", "2 clearance ?", "2 pass 14", "1 shot 16 xg=0.3", "2 goalkick 40"),
        },
        limits=(6.0,),
        by_action=False,
    ),
    "role of the keeper": Entry(
        holds=("silly_kicks.spadl.utils.add_gk_role",),
        answers=_added(su.add_gk_role, "gk_role"),
        tables={
            "sure": actions(
                "2 shot 0", "1 keeper_save 1 by=1 at=3,34", "2 throw_in ?", "1 pass 6 by=1 at=5,34", "1 pass 9"
            )
        },
    ),
    "keeper before a shot": Entry(
        holds=("silly_kicks.spadl.utils.add_pre_shot_gk_context",),
        answers=_added(su.add_pre_shot_gk_context, "gk_was_distributing", "gk_was_engaged", "gk_actions_in_possession"),
        tables={
            "sure": actions(
                "2 keeper_save 0 by=1 at=3,34", "2 pass ?", "2 pass 3", "2 pass 4", "2 pass 5", "2 pass 6", "1 shot 7"
            ),
            "open": actions("1 pass 0", "2 keeper_save ? by=1 at=3,34", "1 pass 12", "1 shot 14"),
            "limit": actions("2 keeper_save 4 by=1 at=3,34", "1 pass ?", "1 pass 8", "1 shot 14"),
        },
        limits=(10.0,),
    ),
    "shot after a set piece": Entry(
        holds=("silly_kicks.xg._features.xg_features",),
        answers=_shot_place,
        tables={
            "sure": actions("1 freekick_crossed 0", "2 clearance 60", "1 freekick_crossed ?", "1 shot 65", "2 pass 90"),
            "open": actions("1 pass 0", "1 freekick_crossed ?", "2 clearance 30", "1 shot 35", "2 pass 60"),
            "limit": actions("1 freekick_crossed 5", "2 pass ?", "2 clearance 9", "1 shot 15", "2 pass 60"),
            OWN_ROW: actions("1 pass 0", "1 freekick_crossed 20", "1 shot ?", "2 goalkick 28"),
        },
        limits=(10.0,),
    ),
    "possessions": Entry(
        holds=("silly_kicks.spadl.utils.add_possessions",),
        answers=lambda t: _members(su.add_possessions(t)),
        tables={
            "sure": actions("1 pass 0", "1 pass 2", "2 pass ?", "2 pass 6", "1 pass 8", "1 pass ?", "1 pass 11"),
            "a start at each place": actions("1 pass 0", "1 pass 2", "1 pass ?", "1 pass 22", "1 pass 24"),
            "open": actions("1 pass 0", "1 pass 2", "1 pass ?", "1 pass 12", "1 pass 13", "2 pass 14"),
            "last": actions("1 pass 0", "1 pass 2", "1 pass ?"),
            "two in a gap": actions("1 pass 0", "1 pass ?", "1 pass ?", "1 pass 16", "2 pass 18"),
        },
        limits=(7.0,),
    ),
    "value": Entry(
        holds=tuple(f"silly_kicks.vaep.formula.{name}" for name in ("value", "offensive_value", "defensive_value")),
        answers=_values,
        tables={
            "sure": actions("1 pass 0", "1 pass ?", "1 pass 10", "2 corner_short ?", "1 shot_penalty ?", "2 pass 18"),
            "open": actions("1 pass 0", "1 pass ?", "1 pass 16", "2 pass 18"),
            "after the break": actions("1 pass 99", "1 pass ?", "2 pass 0 P2", "2 pass 18 P2"),
            "first": actions("1 pass ?", "1 pass 16", "2 pass 18"),
            "two in a gap": actions("1 pass 0", "1 pass ?", "2 pass ?", "1 pass 16", "2 pass 18"),
        },
        limits=(10.0,),
        many=False,
    ),
    "boundaries of the possessions": Entry(
        holds=("silly_kicks.spadl.utils.boundary_metrics",),
        answers=_figures_of_the_boundaries,
        tables={"sure": actions("1 pass 0", "1 pass 2", "2 pass ?", "2 pass 6", "1 pass 8")},
        many=False,
        by_action=False,
    ),
    "score at an action": Entry(
        holds=("silly_kicks.spadl.utils.add_game_state",),
        answers=_added(su.add_game_state, "game_state"),
        tables={"sure": actions("1 pass 0", "1 shot ?", "2 pass 5", "2 shot ?", "1 pass 9")},
        many=False,  # it reads one match
    ),
    "figures of a team": Entry(
        holds=("silly_kicks.team_metrics._compute.compute_team_kpis",),
        answers=_figures(compute_team_kpis),
        tables={
            "sure": actions(
                "1 pass 0", "2 pass 5", "1 pass 6", "1 pass ?", "1 pass 9", "2 pass 12", "1 shot 15", "2 pass 17"
            ),
            "open": actions("1 pass 0", "1 pass 5", "1 pass ?", "1 pass 17", "2 pass 20", "1 shot 22", "2 pass 24"),
        },
        limits=(5.0, 7.0, 10.0),
        by_action=False,
    ),
    "outcome of a match": Entry(
        holds=("silly_kicks.match_outcome._compute.compute_match_outcome",),
        answers=_figures(compute_match_outcome),
        tables={
            "sure": actions("1 shot 0", "2 pass 4", "2 shot ? fail xg=0.3", "2 pass 6", "1 shot 30"),
            "open": actions("1 shot 0 fail", "1 shot ? fail xg=0.3", "1 pass 12", "2 shot 30"),
        },
        limits=(7.0,),
        by_action=False,
    ),
    "probability to win": Entry(
        holds=("silly_kicks.win_probability._compute.compute_win_probability",),
        answers=_chances_to_win,
        tables={
            "sure": actions("1 pass 50", "1 shot ?", "2 pass 55", "2 pass ?", "1 pass 62", "2 pass 2700 P2"),
            "last": actions("1 pass 0", "2 pass 200", "2 pass 2990 P2", "1 pass ? P2"),
        },
        limits=(60.0,),
        moments=(60.0,),
        marks=frozenset({"unresolved_state", "scored_end_unknown"}),
        priced=frozenset({"last"}),  # the end is one of the whole match, so R has the mark too
    ),
    "leverage of a goal": Entry(
        holds=("silly_kicks.win_probability._compute.goal_leverage",),
        answers=_leverage,
        tables={"sure": actions("1 pass 50", "1 shot ?", "2 pass 55", "2 pass ?", "1 pass 62", "2 pass 2700 P2")},
        moments=(60.0,),
    ),
    "fit of the probability to win": Entry(
        holds=("silly_kicks.win_probability._model.WinProbabilityModel.fit",),
        answers=_hazard_rows,
        tables={
            "sure": actions("1 pass 50", "1 shot ?", "2 pass 58", "2 pass ?", "1 pass 62", "2 pass 2700 P2"),
            "open": actions("1 pass 50", "1 shot ?", "2 pass 62", "2 foul ? red_card", "2 pass 182", "2 pass 2700 P2"),
            "last": actions("1 pass 50", "1 shot 58", "2 pass 2990 P2", "1 pass ? P2"),
        },
        moments=(60.0, 120.0, 180.0),
        by_action=False,
        whole_rows=True,
    ),
    "score and phase, ghost keeper": Entry(
        holds=("silly_kicks.tracking._ghost_gk.prepare_ghost_gk_training_data",),
        **_seen(
            _keeper_rows,
            frames(1.0, 5.5, 12.0, 15.5),
            {
                "sure": actions("1 pass 0", "1 shot 2", "2 pass ?", "2 pass 9", "1 corner_short 14", "2 pass 40"),
                "open": actions("1 pass 0", "1 shot ?", "2 pass 9", "1 corner_short ?", "2 pass 40"),
                "last": actions("1 pass 0", "2 goalkick 4", "1 corner_short ?"),
                "two in a gap": actions("1 pass 0", "1 shot ?", "2 shot ?", "2 pass 9", "2 pass 40"),
            },
        ),
        limits=(10.0,),
        by_action=False,
        whole_rows=True,
    ),
    "score and phase, ghost outfield": Entry(
        holds=("silly_kicks.tracking._ghost_outfield.prepare_ghost_outfield_training_data",),
        **_seen(
            _outfield_rows,
            frames(1.0, 5.5, 12.0, 15.5),
            {
                "sure": actions("1 pass 0", "1 shot 2", "2 pass ?", "2 pass 9", "1 corner_short 14", "2 pass 40"),
                "open": actions("1 pass 0", "1 shot ?", "2 pass 9", "1 corner_short ?", "2 pass 40"),
            },
        ),
        limits=(10.0,),
        by_action=False,
        whole_rows=True,
    ),
    "label of xCross": Entry(
        holds=("silly_kicks.tracking._xcross_attempt.prepare_xcross_training_data",),
        **_seen(
            _cross_rows,
            frames(1.0, 3.0, 5.5, 7.0, 8.0, 12.0, 15.5),
            {
                "sure": actions("1 pass 0", "1 cross 3.5", "2 pass ?", "2 pass 9", "2 pass 40"),
                "open": actions("1 pass 0", "1 cross ?", "2 pass 6", "1 shot ?", "2 pass 13"),
                "last": actions("1 pass 0", "2 pass 6", "1 cross ?"),
            },
        ),
        limits=(1.0,),
        by_action=False,
        whole_rows=True,
    ),
    "label of xShot": Entry(
        holds=("silly_kicks.tracking._xshot_occurrence.prepare_xshot_training_data",),
        **_seen(
            _shot_rows,
            frames(1.0, 3.0, 5.5, 7.0, 8.0, 12.0, 15.5),
            {
                "sure": actions("1 pass 0", "1 shot 3.5", "2 pass ?", "2 pass 9", "2 pass 40"),
                "open": actions("1 pass 0", "1 shot 2", "1 shot ?", "2 pass 9", "2 pass 40"),
                "last": actions("1 pass 0", "2 pass 6", "1 shot ?"),
            },
        ),
        limits=(1.0,),
        by_action=False,
        whole_rows=True,
    ),
    "opportunities to cross": Entry(
        holds=("silly_kicks.causal.opportunities.build_opportunities",),
        **_seen(
            _spells,
            frames(1.0, 1.2, 1.4, 1.6),
            {
                "sure": actions("1 pass 0", "1 cross 1.5", "2 pass ?", "2 pass 9", "1 shot 12", "2 pass 60"),
                "open": actions("1 pass 0", "1 cross ?", "2 pass 20", "2 pass 60"),
                "open score": actions("2 shot 0 fail", "1 shot ?", "1 cross 1.5", "2 pass 60"),
            },
        ),
        limits=(1.0, 5.0, 10.0, 15.0),
        by_action=False,
        whole_rows=True,
    ),
    "dead ball at a frame": Entry(
        holds=("silly_kicks.tracking._stoppages.event_stoppage_spans",),
        **_seen(
            _stoppages,
            frames(1.0, 3.0, 5.5, 7.0, 8.0, 12.0, 15.5),
            {
                "sure": actions("1 pass 0", "2 throw_in 2", "2 pass ?", "2 pass 9", "1 goalkick 14", "1 pass 40"),
                "open": actions("1 pass 0", "2 throw_in ?", "2 pass 6", "1 shot ?", "2 pass 14", "1 pass 40"),
                "last": actions("1 pass 0", "2 pass 6", "1 throw_in ?"),
            },
        ),
        by_action=False,
        marks=frozenset({"unknown"}),
    ),
    "receiver of a pass": Entry(
        holds=("silly_kicks.tracking._receiver.prepare_receiver_training_data",),
        **_seen(
            _receivers,
            _frames_to(10.0),
            {"sure": actions("1 pass 0 by=10", "1 pass ? by=11", "2 pass 5 by=20", "1 pass 8 by=12", "1 pass 9 by=13")},
        ),
        whole_rows=True,
    ),
    "credits of the defence": Entry(
        holds=("silly_kicks.tracking.defensive_credit._orchestration.compute_defensive_credits",),
        **_seen(
            _credit_rows,
            frames(0.0, 2.0, 6.0, 12.0, 14.0, 20.0),
            {
                "sure": actions(
                    "1 pass 0", "1 take_on 2 by=10 at=93,62", "1 pass ?", "1 shot 6 fail xg=0.3", "2 goalkick 20"
                ),
                "open": actions(
                    "1 pass 0", "1 take_on 2 by=10 at=93,62", "1 shot ? fail xg=0.3", "2 goalkick 14", "2 pass 20"
                ),
                "open possession": actions(
                    "1 pass 0", "1 take_on 2 by=10 at=93,62", "1 pass ?", "1 shot 12 fail xg=0.3", "2 goalkick 20"
                ),
                "two in a gap": actions(
                    "1 take_on 2 by=10 at=93,62", "1 pass ?", "1 shot ? fail xg=0.3", "2 goalkick 12", "2 pass 14"
                ),
                TWO_GAPS: actions(
                    "2 pass 0",
                    "1 pass ?",
                    "1 take_on 6 by=10 at=93,62",
                    "1 pass ?",
                    "1 shot 14 fail xg=0.3",
                    "2 pass 20",
                ),
            },
        ),
        limits=(7.0,),
        whole_rows=True,
    ),
    "credit of an action": Entry(
        holds=("silly_kicks.tracking.features.add_defensive_credit",),
        **_seen(
            lambda t, f: _new(
                _with_flags(t), tf.add_defensive_credit(_with_flags(t), f, xg_column="xg", xt=_fresh_xt())
            ),
            frames(0.0, 2.0, 6.0, 12.0, 14.0, 20.0),
            {
                "sure": actions(
                    "1 pass 0", "1 take_on 2 by=10 at=93,62", "1 pass ?", "1 shot 6 fail xg=0.3", "2 goalkick 20"
                ),
                "open": actions(
                    "1 pass 0", "1 take_on 2 by=10 at=93,62", "1 shot ? fail xg=0.3", "2 goalkick 14", "2 pass 20"
                ),
                "open possession": actions(
                    "1 pass 0", "1 take_on 2 by=10 at=93,62", "1 pass ?", "1 shot 12 fail xg=0.3", "2 goalkick 20"
                ),
                OWN_ROW: actions("1 pass 0", "1 shot 2 fail xg=0.3", "2 goalkick ?", "2 pass 6"),
            },
        ),
        limits=(7.0,),
        never_for_r=_LINK,
        open_rows_go=True,
    ),
    "first contact after an action": Entry(
        holds=("silly_kicks.tracking._ball_contact.add_ball_contacts",),
        **_seen(
            lambda t, f: _new(t, tracking.add_ball_contacts(t, f)),
            _ball_contact_scene()[1],
            {
                "sure": actions("1 pass 0", "1 pass ?", "2 pass 0.3", "2 pass 0.6"),
                "open": actions("1 pass 0", "1 pass ?", "2 pass 0.7", "2 pass 0.9"),
                "last": actions("1 pass 0.1", "2 pass ?"),
                "limit": actions("1 pass 0", "1 pass ?", "2 pass 0.2", "2 pass 0.4", "2 pass 0.8"),
            },
        ),
        marks=frozenset({"not_known"}),
    ),
    "packing": Entry(
        holds=("silly_kicks.tracking.features.add_packing",),
        **_seen(
            lambda t, f: _new(t, tf.add_packing(t, f)),
            frames(0.0, 1.0, 3.0, 4.0, 8.0),
            {
                "sure": actions(_THROUGH_BALL, "1 pass ? by=11 at=99,30", "1 pass 1 by=12 at=100,30", "2 pass 8"),
                "open": actions(
                    _THROUGH_BALL, "1 pass 1 by=11 at=99,30", "1 pass 3 by=12 at=100,30", "2 tackle ?", "2 pass 9"
                ),
                "last": actions(_THROUGH_BALL, "1 pass 1 by=11 at=99,30", "1 pass 3 by=12 at=100,30", "2 tackle ?"),
                "limit": actions(
                    _THROUGH_BALL, "1 pass 1 by=11 at=99,30", "1 pass ? by=12 at=100,30", "1 pass 3 by=10", "2 tackle 4"
                ),
            },
        ),
        limits=(3.0,),
        never_for_r=_LINK,
        # They are read in the frame of the action, and R has none: each place has another frame.
        open_for_r=frozenset({"packing_made", "packing_net", "packing_goal_threat"}),
    ),
    "secured reception": Entry(
        holds=("silly_kicks.tracking._packing.secured_reception",),
        answers=_secured,
        tables={
            "sure": actions("1 pass 0", "1 pass 1", "1 pass ?", "1 pass 3", "2 pass 8", "2 pass 20"),
            "open": actions("1 pass 0", "1 pass 1", "1 pass 2", "2 pass ?", "2 pass 9", "1 pass 20"),
            # The free kick is in another possession than the pass if the reception is 7 s from the pass or the foul.
            "between the ends": actions(
                "1 pass 0", "1 pass ?", "1 foul 9", "2 freekick_short 9.5", "2 pass 10", "2 pass 30"
            ),
            "last": actions("1 pass 0", "1 pass 1", "1 pass 2", "2 pass ?"),
            "limit": actions("1 pass 0", "1 pass 1", "1 pass ?", "1 pass 2", "2 pass 4", "2 pass 20"),
            "two in a gap": actions(
                "1 pass 0", "1 pass 1", "1 pass 2", "1 foul ?", "2 pass ?", "2 pass 10", "2 pass 30"
            ),
            TWO_GAPS: actions(
                "1 pass 0", "1 pass ?", "1 pass 9", "1 pass 10", "1 pass 11", "2 pass ?", "2 pass 20", "1 pass 40"
            ),
        },
        limits=(3.0, 7.0),
    ),
    "runs off the ball": Entry(
        holds=("silly_kicks.tracking.features.add_off_ball_runs",),
        **_seen(
            lambda t, f: _new(t, tf.add_off_ball_runs(t, f, home_team_id=1, min_displacement_m=0.5)),
            _frames_to(12.0),
            {
                "sure": actions("1 pass 2.1", "1 pass ?", "2 pass 2.4", "2 pass 9"),
                "wide": actions("1 pass 2", "1 pass ?", "2 pass 9"),
            },
        ),
        limits=(1.5,),
    ),
    "values of the runs": Entry(
        holds=("silly_kicks.tracking.features.add_off_ball_run_values",),
        **_seen(
            lambda t, f: _new(t, tf.add_off_ball_run_values(t, f, _fresh_xt())),
            _frames_to(10.0),
            {"sure": actions("1 pass 0 by=10", "1 pass ? by=11", "2 pass 5 by=20", "1 pass 8 by=12", "1 pass 9 by=13")},
        ),
        never_for_r=_LINK,
    ),
    "elastic alignment": Entry(
        holds=(
            "silly_kicks.tracking._elastic_sync.align_events_to_frames",
            "silly_kicks.tracking.features.add_elastic_sync",
        ),
        **_seen(
            lambda t, f: _new(t, tf.add_elastic_sync(t, f)),
            _elastic_sync_scene()[1],
            {
                "three places": actions("1 pass 0.34 by=20", "1 pass ? by=21", "1 pass 1.82 by=22"),
            },
        ),
        own_places=three_places,
    ),
    "rest defence": Entry(
        holds=("silly_kicks.restdefense._compute.compute_rest_defense",),
        **_seen(
            _typed(
                lambda t, f: _named(
                    compute_rest_defense(t, f)[0].drop(columns=["period_id", "possession_id"]), "action_id"
                )
            ),
            frames(1.0, 2.0, 6.0, 12.0, 14.0, 16.0),
            {
                "sure": actions("1 pass 1", "1 pass 2", "1 pass ?", "1 pass 6", "2 pass 12"),
                "open": actions("1 pass 1", "1 pass 2", "1 pass ?", "2 pass 12", "2 pass 14"),
                OPEN_ROWS: actions("1 pass 1", "1 pass 2", "1 pass ?", "1 pass 14", "2 pass 16"),
            },
        ),
        limits=(7.0,),
        never_for_r=None,
    ),
    "loss of a possession": Entry(
        holds=("silly_kicks.restdefense._windows.select_rest_defense_samples",),
        **_seen(
            _losses,
            frames(1.0, 2.0, 10.0, 12.0, 20.0, 21.0),
            {
                "open": actions("1 pass 1", "1 pass 2", "1 pass ?", "2 pass 12", "2 pass 14"),
                "open owner": _FOUL_BEFORE_A_FOUL,
                "last": actions("1 pass 1", "1 pass 2", "2 pass ?"),
                OPEN_ROWS: actions("1 pass 1", "1 pass 2", "1 pass ?", "1 pass ?", "1 pass 10", "2 pass 12"),
                TWO_GAPS: _OPEN_ROWS_OF_TWO_TEAMS,
            },
        ),
        limits=(7.0,),
        marks=frozenset({"unlinked", "not_in_possession"}),
        open_for_r=frozenset({"is_possession_loss"}),
    ),
    "window of a possession": Entry(
        holds=("silly_kicks.coordination._windows.possession_windows_from_actions",),
        **_seen(
            _windows,
            _frames_to(30.0),
            {
                "sure": actions("1 pass 0", "1 pass 2", "1 pass ?", "1 pass 6", "2 pass 8", "1 pass 11"),
                "open": actions("1 pass 0", "1 pass 2", "2 pass ?", "2 pass 6", "1 pass 11"),
                "a start at each place": actions("1 pass 0", "1 pass 2", "1 pass ?", "1 pass 22", "2 pass 24"),
                "open start": actions("1 pass 0", "1 pass 2", "1 pass ?", "1 pass 12", "1 pass 13", "2 pass 14"),
            },
        ),
        limits=(7.0,),
        by_action=False,
        open_rows_go=True,  # a window with an open edge is not in the table
    ),
    "coordination of the teams": Entry(
        holds=("silly_kicks.coordination._compute.compute_team_coordination",),
        **_seen(
            _coordination,
            make_coordination_match(
                seconds=100.0, hz=5.0, provider="skillcorner", oscillation_cpm=6.0, n_outfield=6, with_gk=False
            ),
            {
                "sure": actions(
                    "2 foul 20", "1 freekick_short 30", "1 pass ?", "1 pass 36", "2 foul 50", "1 freekick_short 60"
                ),
                "open": actions(
                    "1 pass 20", "2 foul ?", "1 freekick_short 30", "2 foul 50", "1 freekick_short 60", "1 pass 90"
                ),
                "last": actions("1 pass 1", "2 foul 50", "1 freekick_short 60", "1 pass 90", "2 throw_in ?"),
            },
            moments=_WINDOW_EDGES,
        ),
        limits=(5.0,),
        by_action=False,
        marks=frozenset({"stoppage_open", "events_open", "not_scored"}),
        priced=frozenset({"open", "last"}),  # a row reads a whole segment or run
    ),
}


def _atomic_twins() -> dict[str, Entry]:
    """The atomic form of three functions, on the atomic form of their tables."""
    twins = {
        "possessions": (lambda t: _members(atomic_su.add_possessions(t)), "add_possessions"),
        "role of the keeper": (_added(atomic_su.add_gk_role, "gk_role"), "add_gk_role"),
        "keeper before a shot": (
            _added(
                atomic_su.add_pre_shot_gk_context, "gk_was_distributing", "gk_was_engaged", "gk_actions_in_possession"
            ),
            "add_pre_shot_gk_context",
        ),
    }
    return {
        f"{name}, atomic": Entry(
            holds=(f"silly_kicks.atomic.spadl.utils.{function}",),
            answers=answers,
            tables={kind: _atomic(table) for kind, table in REGISTRY[name].tables.items()},
            limits=REGISTRY[name].limits,
        )
        for name, (answers, function) in twins.items()
    }


REGISTRY |= _atomic_twins()
#: The kinds of table in which each answer of another row is sure. In each other one a place changes an answer.
SURE = ("sure", "limit", OWN_ROW)
CASES = [(name, kind) for name, entry in REGISTRY.items() for kind in entry.tables]


@pytest.mark.parametrize(("name", "kind"), CASES)
def test_an_answer_is_the_one_of_each_place_or_missing(name, kind):
    entry = REGISTRY[name]
    found = compare(entry, entry.tables[kind], kind)
    if kind in SURE:
        assert not found.open_others, "the table is not sure"
    else:
        assert found.open_others or found.open_own, "no place changes an answer"
    assert not found.faults, "\n".join(found.faults)


#: The outputs of R that do not need its time (spec 3.7), and for each a made table in which R has it.
OF_R = [
    ("possessions", "sure", "possession_id"),
    ("possessions, atomic", "sure", "possession_id"),
    ("next touch", OWN_ROW, "receiver"),
    ("retention", "sure", "retains"),
    *(("credit of an action", OWN_ROW, f"defensive_credit_{part}") for part in ("net", "plus", "minus")),
    ("credit of an action", OWN_ROW, "n_defensive_credits"),
    ("turnover", OWN_ROW, "target"),
    ("turnover in a window", OWN_ROW, "target"),
    ("shot after a set piece", OWN_ROW, "after_set_piece"),
    ("labels in a time", "sure", "scores"),
    ("labels in a time", "sure", "concedes"),
    ("score at an action", "sure", "game_state"),
    ("value", "sure", "offensive_value"),
    ("probability to win", "sure", "p_win"),
    ("leverage of a goal", "sure", "leverage"),
    ("elastic alignment", "three places", "elastic_frame_id"),
    ("runs off the ball", "sure", "n_off_ball_runners_pre_window"),
    ("labels in a possession", "sure", "scores"),
    ("labels in a possession", "sure", "concedes"),
]


@pytest.mark.parametrize(("name", "kind", "output"), OF_R)
def test_an_action_with_no_time_has_each_output_that_does_not_need_it(name, kind, output):
    """The comparison finds a lost value of R in a table that gives R one at each place, and in no other table."""
    entry = REGISTRY[name]
    assert output in compare(entry, entry.tables[kind], kind).sure_own


HELD = frozenset(function for entry in REGISTRY.values() for function in entry.holds)
#: The held functions that are no entry of the gate of the missing values.
HELD_BY_NAME = frozenset(
    {
        "silly_kicks.restdefense._windows.select_rest_defense_samples",
        "silly_kicks.spadl.utils.boundary_metrics",
    }
)
#: A function that reads the time of another row through a held one, and that one.
THROUGH = {
    f"silly_kicks.{function}": f"silly_kicks.{held}"
    for function, held in {
        "atomic.spadl.utils.add_gk_distribution_metrics": "atomic.spadl.utils.add_gk_role",
        "atomic.tracking.features.add_off_ball_run_values": "tracking.features.add_off_ball_run_values",
        "atomic.tracking.features.add_packing": "tracking.features.add_packing",
        "corners._training.prepare_corner_routine_training_data": "corners._identify.identify_corners",
        "spadl.utils.add_gk_distribution_metrics": "spadl.utils.add_gk_role",
        "tracking._ghost_gk.compute_ghost_gk": "tracking._ghost_gk.prepare_ghost_gk_training_data",
        "tracking._ghost_gk.serve_ghost_gk_positions": "tracking._ghost_gk.prepare_ghost_gk_training_data",
        "tracking._ghost_outfield.serve_ghost_outfield_positions": (
            "tracking._ghost_outfield.prepare_ghost_outfield_training_data"
        ),
        "tracking._run_features.run_tracking_features": "tracking.features.add_packing",
        "tracking._xcross_attempt.add_xcross_attempt": "tracking._xcross_attempt.prepare_xcross_training_data",
        "tracking._xcross_attempt.compute_xcross_attempt": "tracking._xcross_attempt.prepare_xcross_training_data",
        "tracking.features.add_ghost_gk": "tracking._ghost_gk.prepare_ghost_gk_training_data",
        "tracking.utils.link_actions_to_frames_elastic": "tracking._elastic_sync.align_events_to_frames",
        "vaep.base.VAEP.compute_labels": "vaep.labels.scores",
        "xg._compute.add_xg": "xg._features.xg_features",
        "xtgk._retention_training.gk_retention_cohort": "spadl.utils.add_possessions",
    }.items()
}
#: A function whose other rows can change when an action is absent and not when its time is missing, and why.
NO_OTHER_TIME = {
    "silly_kicks.atomic.spadl.base.convert_to_atomic": "the row that it makes beside R has no time either",
    "silly_kicks.tracking._link_identity.linked_frame_rows": "it refuses the links of another table",
    "silly_kicks.tracking._link_identity.pointers_by_action_row": "it refuses the links of another table",
    "silly_kicks.tracking._run_values.detect_off_ball_runs": "each action has its own slice of the frames",
    "silly_kicks.tracking.utils.add_sync_score": "it refuses the links of another table",
    "silly_kicks.tracking.utils.validate_time_base": "it gives a report on the table",
}
KNOWN = HELD | THROUGH.keys() | NO_OTHER_TIME.keys()


def test_the_registry_holds_each_function():
    """The gate of the missing values gives the population: each of its functions whose other rows one action with no
    time changes is in one of the three lists (``test_a_missing_value_changes_no_other_row`` asserts it)."""
    gate = {entry.key for entry in G.POPULATION.entries}
    assert HELD - gate == HELD_BY_NAME
    assert set(THROUGH.values()) <= HELD
    assert THROUGH.keys() | NO_OTHER_TIME.keys() <= gate
    assert len(KNOWN) == len(HELD) + len(THROUGH) + len(NO_OTHER_TIME), "a function is in two lists"


#: The step of an entry that a second reading of its table runs again, and how often one call of ``answers`` runs it.
ONE_READING = {
    "possessions": (su, "_compute_possession_boundaries", 1),
    "possessions, atomic": (su, "_compute_possession_boundaries", 1),
    "possession value": (_empirical, "_possession_outcomes", 3),
    "turnover": (_turnover, "_turnover_scan", 1),
    "labels in a possession": (vaep_labels, "_possession_labels", 4),
    "value": (formula, "_offensive_value", 1),
}


@pytest.mark.parametrize("name", ONE_READING)
def test_a_table_with_each_time_takes_one_scan(name, monkeypatch):
    """A table with no R costs what it cost before the rule."""
    module, step, n = ONE_READING[name]
    entry = REGISTRY[name]
    table = entry.at(entry.tables["sure"], "sure")[0].assign(**{IS_R: False})
    calls = call_counter(monkeypatch, module, step)
    entry.answers(table)
    assert calls["n"] == n


# ---- the windows that start at a row: the answers of made tables, by hand -------------------------------------------


@pytest.mark.parametrize(
    ("name", "column", "table", "row"),
    [
        ("retention", "retains", REGISTRY["retention"].tables["between the ends"], 0),
        ("secured reception", "packing_secured", REGISTRY["secured reception"].tables["between the ends"], 0),
        ("labels in a time", "scores", actions("1 pass 0", "1 pass ?", "1 shot ?", "1 pass 30"), 1),
    ],
)
def test_a_place_between_the_two_ends_can_decide(name, column, table, row):
    """With R at its earliest second and at its latest one the answer is the same, and another place gives another."""
    entry = REGISTRY[name]
    of = {k: _cell(entry.built(place)[column].iloc[row]) for k, place in enumerate(entry.at(table, "ends"))}
    assert of[0] == of[len(of) - 1] and len(set(of.values())) == 2
    assert _cell(entry.built(table)[column].iloc[row]) is None


@pytest.mark.parametrize(
    ("name", "column", "row", "want"),
    [
        ("retention", "retains", 0, 1),  # the ball is with the opponent 10 s after the row: out
        ("labels in a time", "scores", 0, 0),  # a goal 10 s after the row: out
        ("turnover in a window", "target", 0, 0.4),  # a shot 10 s after the loss: in
        ("secured reception", "packing_secured", 0, 0),  # the opponent has the ball 3 s after the reception: in
        ("keeper before a shot", "gk_was_engaged", 3, 1),  # the keeper 10 s before the shot: in
        ("shot after a set piece", "after_set_piece", 0, 1),  # a free kick 10 s before the shot: in
        ("chances after a corner", "n_shots", 0, 1),  # a shot at the last second of the corner: in
    ],
)
def test_a_row_at_the_limit_stays_on_its_side(name, column, row, want):
    """Two rows with a time keep the comparison of their function, also with an R at another place."""
    entry = REGISTRY[name]
    table = entry.tables["limit"]
    assert {_cell(entry.built(t)[column].iloc[row]) for t in (table, *entry.at(table, "limit"))} == {want}


# ---- the readers of a possession: the answers of made tables, by hand -----------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "secured reception",
        "packing",
        "first contact after an action",
        "window of a possession",
    ],
)
def test_a_game_spelled_two_ways_is_one_game(name):
    """The scans and the starts of the possessions read the key of a game, not its spelling (ADR-019)."""
    entry = REGISTRY[name]
    for table in entry.tables.values():
        spelled = table.assign(game_id=pd.Series([1, "1"] * len(table), dtype=object).iloc[: len(table)].to_numpy())
        got, want = (entry.answers(t).reset_index(drop=True) for t in (spelled, table))
        pd.testing.assert_frame_equal(got, want, check_dtype=False)


def _chain(table, pictures):
    """The shot that each action leads to in its possession, as the credits of the defence read it; -1 for none."""
    fixed = {"xg_column": "xg", "xt": None, "blocked_column": "shot_blocked", "params": DefensiveCreditParams()}
    whole = RuleContext.build_single(table, pictures, idx=0, **fixed)
    out = []
    for i in range(len(table)):
        ctx = dataclasses.replace(whole, idx=i, acting_team_id=table["team_id"].iloc[i], undetermined=[])
        shot = _resulting_shot(ctx)
        out.append(np.nan if ctx.undetermined else -1 if shot is None else shot["action_id"])
    return _by_action(pd.DataFrame({"shot": out}), table)


READERS = {name: REGISTRY[name] for name in ("possession value", "turnover", "labels in a possession")} | {
    "loss": REGISTRY["loss of a possession"],
    "credit": REGISTRY["credit of an action"],
    "chain": Entry(holds=(), **_seen(_chain, frames(0.0), {})),
}
_GOAL_AFTER = actions("1 pass 0", "1 pass 1", "1 pass 2", "1 shot ? xg=0.3", "1 pass 22")
_GOAL_BEFORE = actions("1 pass 0", "1 shot 1 xg=0.5", "1 shot ? xg=0.3", "1 pass 22")
_OWN_GOAL = actions("1 pass 0", "1 pass 1", "1 bad_touch ? owngoal", "1 pass 22")
_OWN_GOAL["xg"] = [np.nan, np.nan, 0.3, np.nan]
_FIRST_OWN_GOAL = actions("1 pass 0", "1 bad_touch 1 owngoal", "1 bad_touch ? owngoal", "1 pass 22")
_FIRST_OWN_GOAL["xg"] = [np.nan, 0.5, 0.3, np.nan]
_NO_SHOT = actions("1 pass 0", "1 shot 1 xg=0.5", "1 pass ?", "1 pass 22")
#: The open row stands before the possession that it can join.
_OPEN_START = actions("1 pass 0", "2 goalkick ?", "2 pass 9", "2 shot 10 xg=0.3")
_TAKE_ON = "1 take_on 2 by=10 at=93,62"
_BESIDE_ONE = actions(
    "1 pass 0", "2 goalkick ?", "2 pass 9", "2 pass 12", "2 pass ?", "2 shot 20 xg=0.2", "1 pass 40"
)  # two open rows beside the possession of the rows 2 and 3
_NOT, _YES, _OPEN = 0.0, 1.0, None


@pytest.mark.parametrize(
    ("reader", "column", "table", "want"),
    [
        ("possession value", "first_shot", _GOAL_AFTER, [_OPEN, _OPEN, _OPEN, 0, 0]),
        ("possession value", "noisy_or", _GOAL_AFTER, [_OPEN, _OPEN, _OPEN, 0, 0]),
        ("possession value", "sum", _GOAL_AFTER, [_OPEN, _OPEN, _OPEN, 0, 0]),
        ("possession value", "first_shot", _GOAL_BEFORE, [0.5, _OPEN, 0, 0]),
        ("possession value", "noisy_or", _NO_SHOT, [0.5, 0, 0, 0]),
        ("possession value", "sum", _NO_SHOT, [0.5, 0, 0, 0]),
        ("possession value", "first_shot", _OPEN_START, [0, _OPEN, 0.3, 0]),
        ("possession value", "sum", _BESIDE_ONE, [0, _OPEN, _OPEN, _OPEN, _OPEN, 0, 0]),
        ("possession value", "first_shot", _BESIDE_ONE, [0, _OPEN, _OPEN, _OPEN, _OPEN, 0, 0]),
        ("possession value", "noisy_or", _BESIDE_ONE, [0, _OPEN, _OPEN, _OPEN, _OPEN, 0, 0]),
        ("labels in a possession", "scores", _GOAL_AFTER, [_OPEN, _OPEN, _OPEN, _YES, _NOT]),
        ("labels in a possession", "scores with xG", _GOAL_AFTER, [_OPEN, _OPEN, _OPEN, 0.3, 0]),
        ("labels in a possession", "scores", _GOAL_BEFORE, [_YES, _YES, _YES, _NOT]),
        ("labels in a possession", "scores with xG", _GOAL_BEFORE, [0.5, 0.5, 0.3, 0]),
        ("labels in a possession", "scores", _OPEN_START, [_NOT, _OPEN, _YES, _YES]),
        ("labels in a possession", "scores", _BESIDE_ONE, [_NOT, _OPEN, _OPEN, _OPEN, _OPEN, _YES, _NOT]),
        ("labels in a possession", "concedes", _OWN_GOAL, [_OPEN, _OPEN, _YES, _NOT]),
        ("labels in a possession", "concedes with xG", _OWN_GOAL, [_OPEN, _OPEN, 0.3, 0]),
        ("labels in a possession", "concedes", _FIRST_OWN_GOAL, [_YES, _YES, _YES, _NOT]),
        ("labels in a possession", "concedes with xG", _FIRST_OWN_GOAL, [0.5, 0.5, 0.3, 0]),
        # the ball can be back with team 1 at its foul, before the shot of team 2, or the foul is in the possession
        (
            "turnover",
            "target",
            actions("1 pass 8 fail", "1 foul ?", "2 freekick_short 18", "2 shot 20 xg=0.3", "1 pass 40"),
            [_OPEN, _OPEN, _OPEN, _OPEN, _OPEN],
        ),
        (
            "turnover",
            "target",
            actions("1 pass 0 fail", "2 pass 1", "2 shot 2 xg=0.2", "2 shot ? xg=0.4", "2 pass 22"),
            [0.2, _OPEN, _OPEN, _OPEN, _OPEN],  # the other rows are no turnover
        ),
        ("loss", "is_possession_loss", _GOAL_AFTER, [_NOT, _NOT, _OPEN, _OPEN, _YES]),
        ("loss", "is_possession_loss", _OPEN_START, [_YES, _OPEN, _NOT, _YES]),
        # the price: the rows 5 and 6 stand in one possession in no reading but the two open rows can join it
        ("loss", "is_possession_loss", _BESIDE_ONE, [_YES, _OPEN, _OPEN, _OPEN, _OPEN, _OPEN, _OPEN]),
        ("chain", "shot", _GOAL_AFTER, [_OPEN, _OPEN, _OPEN, -1, -1]),
        ("chain", "shot", _GOAL_BEFORE, [1, _OPEN, -1, -1]),
        ("chain", "shot", _OPEN_START, [-1, _OPEN, 3, -1]),
        ("chain", "shot", _BESIDE_ONE, [-1, _OPEN, _OPEN, _OPEN, _OPEN, -1, -1]),
        ("credit", "defensive_credit_net", actions(_TAKE_ON, "1 shot ? fail xg=0.3", "1 pass 22"), [_OPEN, _OPEN, 0]),
        ("credit", "n_defensive_credits", actions(_TAKE_ON, "1 shot ? fail xg=0.3", "1 pass 22"), [_OPEN, _OPEN, 0]),
        (
            "credit",
            "defensive_credit_net",
            actions(_TAKE_ON, "1 pass 6", "1 shot 12 fail xg=0.2", "1 shot ? fail xg=0.3", "1 pass 20"),
            [-0.2, 0, _OPEN, _OPEN, 0],  # the frame of the shot at 12 s decides no credit, at each place of the other
        ),
    ],
)
def test_a_shot_that_can_be_in_my_possession_is_missing_and_not_zero(reader, column, table, want):
    """A row with no number can belong to the possession beside it, so "no shot follows" is not sure. An answer that
    each reading of the possessions gives stays, though a row beside it is open."""
    got = READERS[reader].built(table)[column]
    assert [_cell(value) for value in got] == want


def test_a_turnover_search_ends_with_the_period():
    """A time counts from the start of its period, so the shot after the break is no answer to a loss before it."""
    table = actions("1 pass 0", "1 pass 40 fail", "2 shot 2 P2 xg=0.4", "1 pass 30 P2")
    assert READERS["turnover"].built(table)["target"].tolist()[1] == 0.0


def _drawn(seed: int) -> pd.DataFrame:
    """A made table of 6 to 9 actions with one R in a first gap, and for each second seed another in a later one."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(6, 10))
    kinds = rng.choice(["pass", "pass fail", "shot", "shot fail", "goalkick", "freekick_short", "throw_in", "foul"], n)
    seconds = np.cumsum(rng.choice([1, 2, 3, 5, 7, 8], n)).astype(str)
    first = int(rng.integers(1, n - 3))
    seconds[[first, *([first + 2] if seed % 2 else [])]] = "?"
    rows = []
    for team, kind, second in zip(rng.choice([1, 1, 2], n), kinds, seconds, strict=True):
        kind, *result = kind.split()
        rows.append(" ".join([str(team), kind, second, *result]))
    return actions(*rows)


@pytest.mark.parametrize(
    ("reader", "seeds"),
    [
        ("possession value", (*range(12), 14)),
        ("turnover", (5, 14, 46)),
        ("labels in a possession", (2, 5, 14)),
        ("loss", (1, 3, 5, 6)),
        ("chain", (2, 5, 14)),
    ],
)
def test_no_reader_of_a_possession_keeps_a_wrong_answer(reader, seeds):
    """Drawn tables with an R in one gap and in two, against a sweep of the places. A sure value that goes missing is
    the price that the spec names, and no fault here. The seeds hold a table with an open answer for each reader."""
    found = [compare(READERS[reader], _drawn(seed), TWO_GAPS) for seed in seeds]
    assert not [fault for verdict in found for fault in verdict.faults]
    assert sum(verdict.open_others for verdict in found) > 0, "no place changes an answer"
