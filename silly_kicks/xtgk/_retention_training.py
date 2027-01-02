"""The training rows of the rho retention model (ADR-036 Part 3): one match's keeper distributions and their labels."""

from __future__ import annotations

import numpy as np
import pandas as pd

from silly_kicks._missing import float_values
from silly_kicks.spadl import add_possessions
from silly_kicks.spadl import config as spadlconfig
from silly_kicks.typed_ids import require_typed_ids
from silly_kicks.xtgk._resolved_geometry import apply_resolved_gk_geometry
from silly_kicks.xtgk._retention_features import extract_retention_features
from silly_kicks.xtgk._retention_labels import retains

_WINDOW_S = 10.0  # the seconds of play that decide the label


def gk_retention_cohort(actions: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
    """One match's actions with the columns that the training rows read: the possession, the pressure on the actor, and
    the resolved place of each distribution of a keeper.

    Examples
    --------
    One match::

        from silly_kicks.xtgk import gk_retention_cohort

        cohort = gk_retention_cohort(actions, frames)
    """
    from silly_kicks.tracking import (
        add_pressure_on_actor,
        gk_distribution_mask,
        link_actions_to_frames,
        resolve_restart_geometry,
    )

    actions, frames = require_typed_ids("gk_retention_cohort", actions, frames)
    links = link_actions_to_frames(actions, frames)[0]  # once, for the pressure, the domain and the geometry
    pressure = add_pressure_on_actor(actions, frames, links=links, methods=("bekkers_pi",))
    domain = gk_distribution_mask(actions, frames, resolve_gk="robust")
    goal_kick = (spadlconfig.actiontype_id["goalkick"],)
    place = resolve_restart_geometry(
        actions, frames=frames, links=links, impute_types=goal_kick, distrust_native_origin=True
    )
    columns = {"enriched_start_x": "xt_gk_origin_x", "enriched_start_y": "xt_gk_origin_y"}
    columns |= {"enriched_end_x": "xt_gk_dest_x", "enriched_end_y": "xt_gk_dest_y"}
    places = {name: place[column].where(domain) for column, name in columns.items()}
    rows = actions.assign(pressure=pressure["pressure_on_actor__bekkers_pi"], is_gk_distribution=domain, **places)
    return apply_resolved_gk_geometry(add_possessions(rows))


def prepare_gk_retention_training_data(
    actions: pd.DataFrame, *, pressure_column: str = "pressure", return_left_out: bool = False
) -> tuple:
    """Build (features, labels, groups) from a full attack-LTR action stream.

    Domain = **goal-kicks** (the GK-distribution subset that needs no keeper identity) UNION the materialized
    ``is_gk_distribution`` flag (= tracking.gk_distribution_mask, resolve_gk="robust"; NULLs coalesced
    to False -- the rollout population is out of scope, not dropped). ``retains`` is computed on the FULL
    stream then masked. Drops geometry-unscoreable + truncated-window (NaN-label) rows, and a row whose own action
    has no time: its label can be sure, but its pressure is not known. A time counts whatever its ``time_source`` says,
    as in the shipped model.

    ``return_left_out=True`` adds the number of rows that go because an action has no time, by cause: ``time`` for the
    row's own action, ``label`` for an open label where the period goes on for the whole window.

    Examples
    --------
    The rows of one match, from its actions and frames::

        from silly_kicks.xtgk import gk_retention_cohort, prepare_gk_retention_training_data

        X, y, groups = prepare_gk_retention_training_data(gk_retention_cohort(actions, frames))
    """
    actions = require_typed_ids("prepare_gk_retention_training_data", actions)
    mask = actions["type_id"].to_numpy() == spadlconfig.actiontype_id["goalkick"]
    if "is_gk_distribution" in actions.columns:
        mask = mask | actions["is_gk_distribution"].fillna(False).to_numpy(dtype=bool)
    X_full = extract_retention_features(actions, pressure_column=pressure_column)
    y_full = retains(actions, window_seconds=_WINDOW_S).to_numpy(dtype=float)  # 1.0 / 0.0 / NaN (truncated windows)
    seconds = pd.Series(float_values(actions["time_seconds"]), index=actions.index)
    keys = [actions[k] for k in ("game_id", "period_id") if k in actions.columns]
    last = seconds.groupby(keys).transform("max") if keys else seconds.max()
    whole_window = (last - seconds >= _WINDOW_S).to_numpy(dtype=bool)
    domain = np.asarray(mask, dtype=bool)
    X = X_full.loc[domain].reset_index(drop=True)
    y = y_full[domain]
    groups = (actions["game_id"].to_numpy() if "game_id" in actions.columns else np.zeros(len(actions)))[domain]
    placed = np.isfinite(X["length"].to_numpy()) & np.isfinite(X["dest_x"].to_numpy())
    timed = np.isfinite(seconds.to_numpy()[domain])
    keep = placed & timed & np.isfinite(y)
    rows = X.loc[keep].reset_index(drop=True), y[keep].astype(int), groups[keep]
    if not return_left_out:
        return rows
    open_label = placed & timed & ~np.isfinite(y) & whole_window[domain]
    return *rows, {"time": int((placed & ~timed).sum()), "label": int(open_label.sum())}
